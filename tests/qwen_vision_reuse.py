"""Live Qwen4 Prime regression on a fresh, isolated loopback server.

Start one slot with --cap 262144 --lanes 8 --side-cap 32768, KV8 and pool mode.
Run once per fresh server, optionally with --control on the earlier build.
"""
import argparse
import base64
import io
import json
import random
import urllib.request
from itertools import groupby
from pathlib import Path

from PIL import Image


def swatch(color):
    buf = io.BytesIO()
    Image.new("RGB", (512, 512), color).save(buf, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": uri}},
        {"type": "text", "text": "Name the solid color of this image. Just one lowercase word."},
    ]}


def user(text):
    return {"role": "user", "content": text}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--control", action="store_true", help="require a cold first image and edited prefix")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/v1"
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with http.open(url + "/models", timeout=20) as r:
        model = json.load(r)["data"][0]["id"]
    with http.open(url + "/metrics", timeout=20) as r:
        assert json.load(r)["requests_total"] == 0, "use a fresh test server"
    rows = {}

    def tokenize(messages):
        body = {"messages": messages, "enable_thinking": False}
        req = urllib.request.Request(url.removesuffix("/v1") + "/tokenize", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with http.open(req, timeout=20) as response:
            return json.load(response)["tokens"]

    def ask(name, messages, expected, **opts):
        body = {"model": model, "messages": messages, "max_tokens": 24,
                "temperature": 0, "enable_thinking": False, **opts}
        req = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with http.open(req, timeout=180) as response:
            data = json.load(response)
        choice, u = data["choices"][0], data["usage"]
        text = choice["message"]["content"]
        rows[name] = {"prompt": u["prompt_tokens"], "cached": u["prompt_tokens_details"]["cached_tokens"],
                      "prefill_ms": u["dankattn"]["prefill_ms"], "answer": text.strip().lower()}
        print(name, rows[name], flush=True)
        assert choice["finish_reason"] == "stop" and text.strip().lower() == expected
        if opts.get("logprobs"):
            assert choice["logprobs"]["content"][0]["top_logprobs"]
        return {"role": "assistant", "content": text}

    # Hold the slot with a distinct conversation. Start the long text on
    # a lane, then send its first image while that lane is idle.
    ask("stale", [user("orange " * 3000 + "What is 7 times 13? Digits only.")], "91")
    rng = random.Random(19)
    prefix = "".join(rng.choice((" oak", " elm", " pine", " ash")) for _ in range(35400))
    suffix = " tree" * 4300
    question = " What is 19 times 17? Digits only."
    start = [user(prefix + suffix + question)]
    history = start + [ask("text", start, "323")]
    red = history + [swatch("red")]
    blue = history + [swatch("blue")]
    ids = tokenize(red)
    assert ids == tokenize(blue), "only the pixels should change"
    # One run of 256 placeholders for the 512 by 512 swatch.
    (pad,) = [token for token, group in groupby(ids) if sum(1 for _ in group) == 256]
    offset = ids.index(pad)
    answer = ask("first", red, "red")
    ask("follow", red + [answer, user("What was the solid color? One lowercase word.")], "red")
    ask("changed", blue, "blue")
    # The next request cannot borrow from a lane. The slot still needs
    # its own checkpoint below the image after either kind of fork.
    ask("live-exact", red, "red", logprobs=True, top_logprobs=1)
    # Displace the slot so only the original text lane can help the edit.
    ask("unrelated", [swatch("green")], "green")
    edited = [user(prefix + " leaf" * 4300 + question), history[1], swatch("blue")]
    ask("edited", edited, "blue")
    # Whole-row logprob sampling stays on its original path.
    ask("exact", history + [swatch("red")], "red", logprobs=True, top_logprobs=1)
    if args.out:
        args.out.write_text(json.dumps(rows, indent=2) + "\n")
    assert rows["follow"]["cached"] >= rows["first"]["prompt"]
    assert rows["changed"]["prompt"] == rows["first"]["prompt"]
    assert rows["changed"]["cached"] <= offset
    assert 32768 <= rows["live-exact"]["cached"] <= offset
    assert rows["exact"]["cached"] == 32768
    assert not rows["unrelated"]["cached"]
    if args.control:
        assert rows["first"]["cached"] == rows["edited"]["cached"] == 0
    else:
        assert rows["text"]["prompt"] <= rows["first"]["cached"] <= offset
        assert 32768 <= rows["edited"]["cached"] < rows["text"]["prompt"] - 2048
    print("QWEN VISION REUSE PASSED", flush=True)


if __name__ == "__main__":
    main()
