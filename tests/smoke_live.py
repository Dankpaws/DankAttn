#!/usr/bin/env python3
"""Live loopback integration smoke test for DankAttn's OpenAI front end + C++ engine.
Verifies /health, /v1/models, deterministic /v1/chat/completions ("17 * 19" -> 323),
and (when the server reports vision=true) a synthetic solid-red PNG image read.

Usage:
  python3 tests/smoke_live.py [--base-url http://127.0.0.1:8398] [--skip-vision]
"""
import argparse
import base64
import io
import json
import sys
import urllib.error
import urllib.request


def _req(url: str, payload=None, timeout: int = 60):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode())


def _red_png_data_url() -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), (220, 20, 20)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8344")
    ap.add_argument("--skip-vision", action="store_true")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    # 1. /health
    st, health = _req(f"{base}/health", timeout=15)
    if st != 200 or health.get("state") != "up":
        print(f"FAIL  /health: status={st} body={health}")
        return 1
    print(f"ok    /health: state={health.get('state')}")

    # 2. /v1/models
    st, models = _req(f"{base}/v1/models", timeout=15)
    data = models.get("data") or []
    if st != 200 or not data:
        print(f"FAIL  /v1/models: status={st} body={models}")
        return 1
    m0 = data[0]
    model_id = m0.get("id", "default")
    has_vision = bool(m0.get("vision") or (m0.get("capabilities") or {}).get("vision"))
    print(f"ok    /v1/models: id={model_id} vision={has_vision}")

    # 3. Deterministic text chat completion
    st, chat = _req(f"{base}/v1/chat/completions", {
        "model": model_id,
        "messages": [{"role": "user", "content": "Compute 17 * 19. Reply with only the integer."}],
        "temperature": 0.0,
        "max_tokens": 32,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    text = (((chat.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    if st != 200 or "323" not in text:
        print(f"FAIL  chat smoke: status={st} content={text!r}")
        return 1
    print(f"ok    chat smoke: {text!r}")

    # 4. Vision smoke (when enabled)
    if has_vision and not args.skip_vision:
        st, vchat = _req(f"{base}/v1/chat/completions", {
            "model": model_id,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _red_png_data_url()}},
                    {"type": "text", "text": "What single color is this solid square? Reply with one word."},
                ],
            }],
            "temperature": 0.0,
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False},
        })
        vtext = (((vchat.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        if st != 200 or "red" not in vtext.lower():
            print(f"FAIL  vision smoke: status={st} content={vtext!r}")
            return 1
        print(f"ok    vision smoke: {vtext!r}")
    else:
        print("skip  vision smoke (vision not enabled on /v1/models or --skip-vision)")

    print("LIVE SMOKE PASSED")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"FAIL  smoke exception: {e}", file=sys.stderr)
        sys.exit(1)
