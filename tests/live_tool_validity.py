"""Local Studio check. Run with --url http://127.0.0.1:8344/v1.

The model may answer the reasoning probe normally. Use --require-recovery with
a replay engine to require an observed answer_continuations count.
"""
import argparse
import json
import urllib.error
import urllib.request

import jsonschema

SCHEMA = {"type": "object", "properties": {
    "path": {"type": "string"}, "line": {"type": "integer"},
    "numbered": {"type": "boolean"}, "view": {"type": "string", "enum": ["short", "full"]}},
    "required": ["path", "line", "numbered", "view"], "additionalProperties": False}
TOOL = {"type": "function", "function": {"name": "read_line", "strict": True,
        "description": "Read one line from the fixture.", "parameters": SCHEMA}}
EXPECTED = dict(path="123", line=7, numbered=False, view="short")


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def stream_reply(lines):
    msg = {"role": "assistant", "content": "", "reasoning_content": ""}
    calls, finishes, usage = {}, [], {}
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        check("error" not in event, str(event.get("error")))
        usage = event.get("usage") or usage
        for choice in event["choices"]:
            if choice.get("finish_reason"):
                finishes.append(choice["finish_reason"])
            delta = choice["delta"]
            for key in ("content", "reasoning_content"):
                msg[key] += delta.get(key) or ""
            for part in delta.get("tool_calls", []):
                call = calls.setdefault(part["index"], {"type": "function", "function": {"name": "", "arguments": ""}})
                if part.get("id"):
                    call["id"] = part["id"]
                for k in ("name", "arguments"):
                    call["function"][k] += part.get("function", {}).get(k) or ""
    else:
        raise RuntimeError("SSE ended before [DONE]")
    check(len(finishes) == 1, "missing or duplicate finish")
    if calls:
        msg["tool_calls"] = [calls[i] for i in range(len(calls))]
    return msg, finishes[0], usage


def chat(url, model, stream, messages, **options):
    body = dict(messages=messages, model=model, stream=stream, temperature=0, seed=17, **options)
    if stream:
        body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as reply:
            if stream:
                msg, finish, usage = stream_reply(reply)
            else:
                response = json.load(reply)
                choice = response["choices"][0]
                msg, finish, usage = choice["message"], choice["finish_reason"], response["usage"]
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} {exc.read().decode()[:500]}") from exc
    check("<|im_end|>" not in (msg.get("reasoning_content") or ""), "terminal token in reasoning")
    check(msg.get("tool_calls") or (msg.get("content") or "").strip(), "empty completion")
    return msg, finish, usage


def exercise(url, model, stream, limit):
    messages = [{"role": "user", "content":
        'Call read_line once with path "123", line 7, numbered false, view "short". '
        'Then reply with only the returned value.'}]
    msg, finish, _ = chat(url, model, stream, messages, tools=[TOOL], tool_choice="required",
                          parallel_tool_calls=False, enable_thinking=False, max_tokens=512)
    calls = msg.get("tool_calls", [])
    check(finish == "tool_calls" and len(calls) == 1, "expected a single tool call")
    call = calls[0]
    check(call.get("id") and call["function"]["name"] == "read_line", "wrong call")
    args = json.loads(call["function"]["arguments"])
    jsonschema.validate(args, SCHEMA)
    check(args == EXPECTED, f"unexpected arguments {args}")
    messages.extend([msg, {"role": "tool", "tool_call_id": call["id"], "content": "GREEN_72"}])
    answer, finish, _ = chat(url, model, stream, messages, tools=[TOOL], tool_choice="none",
                             enable_thinking=False, max_tokens=128)
    check(finish == "stop" and answer["content"].strip() == "GREEN_72", "tool result lost")

    probe = [{"role": "user", "content": "Think through the product of 37 and 43, then answer with only the number."}]
    answer, finish, usage = chat(url, model, stream, probe, enable_thinking=True, max_tokens=limit)
    check(finish == "stop" and answer["content"].strip() == "1591", "reasoning probe failed")
    count = usage["dankattn"].get("answer_continuations", 0)
    check(count in (0, 1) and usage["completion_tokens"] <= limit, "recovery exceeded its budget")
    print("SSE" if stream else "JSON", "PASS", "recovery observed" if count else "normal stop, recovery unobserved")
    return args, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--max-tokens", type=int, default=20000)
    parser.add_argument("--require-recovery", action="store_true")
    opts = parser.parse_args()
    url = opts.url.rstrip("/")
    with urllib.request.urlopen(url + "/models", timeout=30) as resp:
        model = json.load(resp)["data"][0]["id"]
    plain, a = exercise(url, model, False, opts.max_tokens)
    streamed, b = exercise(url, model, True, opts.max_tokens)
    check(plain == streamed, "arguments differ by transport")
    if opts.require_recovery:
        check(a == b == 1, "expected a recovery on both transports")


if __name__ == "__main__":
    main()
