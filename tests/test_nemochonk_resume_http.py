"""Live cache check. Start a fresh NemoChonk server with DANKATTN_NC_RESUME=1.

Run python3 tests/test_nemochonk_resume_http.py [--url http://localhost:8345]
Use --words 100000 with a large context to exercise a long primary conversation.
"""
import argparse
import json
import os
import time
import urllib.request
import uuid


def chat(args, label, messages, limit):
    payload = dict(model=args.model, messages=messages, temperature=0, max_tokens=limit,
                   reasoning_effort="low", stream=True, stream_options={"include_usage": True})
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(args.url.rstrip("/") + "/v1/chat/completions",
                                 json.dumps(payload).encode(), headers)
    reply = {"role": "assistant", "content": ""}
    usage = ttft = None
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=args.timeout) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                for field in ("reasoning_content", "content"):
                    if part := delta.get(field):
                        if ttft is None:
                            ttft = (time.monotonic() - start) * 1000
                        reply[field] = reply.get(field, "") + part
    assert usage and ttft is not None, f"{label} missing usage or streamed text"
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    prompt = usage["prompt_tokens"]
    generated = usage["completion_tokens"]
    print(f"{label:14} cached {cached}/{prompt}, generated {generated}, TTFT {ttft:.1f} ms")
    return reply, prompt, generated, cached, ttft


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8345")
    parser.add_argument("--model", default="nemochonk")
    parser.add_argument("--words", type=int, default=2048)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--max-retry-ms", type=float, default=1000)
    args = parser.parse_args()
    tag = uuid.uuid4().hex
    messages = [{"role": "user", "content": f"Record {tag}." + " blue" * args.words +
                 "\nReply with exactly these words and nothing else: The sky is blue today."}]
    _, n, _, cold, first_ms = chat(args, "initial", messages, 128)
    assert cold == 0, "expected a fresh conversation"
    reply, retry_n, generated, reused, retry_ms = chat(args, "exact retry", messages, 128)
    assert retry_n == reused == n, "retry missed the prompt checkpoint"
    assert retry_ms <= args.max_retry_ms, f"retry TTFT {retry_ms:.1f} ms (cold {first_ms:.1f} ms)"
    assert generated > 1, "need a multi-token assistant reply"
    messages.extend([reply, {"role": "user", "content": "Repeat your answer."}])
    _, turn_n, _, reused, _ = chat(args, "continuation", messages, 32)
    assert reused == n + generated < turn_n, "assistant tokens were reprocessed"
    side = [{"role": "user", "content": f"Give a short title for a story about a cat. ID {tag}"}]
    _, side_n, _, reused, _ = chat(args, "side request", side, 16)
    assert reused == 0
    _, returned, _, reused, _ = chat(args, "return", messages, 32)
    assert returned == reused == turn_n, "side request evicted the main conversation"
    _, returned, _, reused, _ = chat(args, "side retry", side, 16)
    assert returned == reused == side_n, "main conversation evicted the side request"


if __name__ == "__main__":
    main()
