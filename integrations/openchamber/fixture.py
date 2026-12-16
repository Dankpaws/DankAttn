"""Synthetic chat and native responses. No model, scoring or actual task execution."""

import asyncio
import json
import time

from aiohttp import web

from adapter import TOOLS


async def chat(request):
    body = await request.json()
    names = [x["function"]["name"] for x in body.get("tools", [])]
    messages = body["messages"]
    text = str([m for m in messages if m["role"] == "user"][-1:])
    tool = next((t for t in TOOLS if f"fixture-{t}" in text), "solve")
    name = f"dankattn_{tool}"
    inputs = {"prompt": f"fixture-{tool} test"}
    if "fixture-write" in text:
        name = "write"
        inputs = {"path": "new.txt", "content": "disposable file\n"}
    use = name in names and messages[-1]["role"] != "tool"
    if "fixture-group" in text:
        start = max(i for i, m in enumerate(messages) if m["role"] == "user")
        index = sum(m["role"] == "tool" for m in messages[start:])
        sequence = ("solve", "verify", "solve")
        use = index < len(sequence)
        if use:
            name = f"dankattn_{sequence[index]}"
            inputs["prompt"] = f"fixture-group step {index + 1}"
            use = name in names
    with request.app["log"].open("a") as f:
        print(
            json.dumps(
                {"tools": names, "use": use, "native": body.get("native"), "last": messages[-1]["role"]}
            ),
            file=f,
        )
    delta = {"role": "assistant"}
    if use and name == "dankattn_verify":
        inputs["candidates"] = ["fixture solution"]
    if use:
        delta["tool_calls"] = [
            {
                "index": 0,
                "type": "function",
                "id": f"call_{time.time_ns()}",
                "function": {"name": name, "arguments": json.dumps(inputs)},
            }
        ]
    else:
        delta["content"] = "Synthetic fixture complete."
    chunk = {
        "id": "chatcmpl-fixture",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": body["model"],
    }
    lines = []
    for content, finish in [(delta, None), ({}, "tool_calls" if use else "stop")]:
        lines.append(
            "data: "
            + json.dumps(dict(chunk, choices=[{"index": 0, "delta": content, "finish_reason": finish}]))
        )
    return web.Response(text="\n\n".join(lines + ["data: [DONE]", ""]), content_type="text/event-stream")


async def native(request):
    tool = request.match_info["tool"]
    body = await request.json()
    for _ in range(5 if body["prompt"].startswith("fixture-group") else 50):
        if request.transport is None or request.transport.is_closing():
            with request.app["log"].open("a") as f:
                print(json.dumps({"disconnected": tool}), file=f)
            return web.Response(status=499)
        await asyncio.sleep(0.1)
    return web.json_response(
        {
            "tool": tool,
            "answer": "SYNTHETIC_RESULT",
            "candidates": ["SYNTHETIC_RESULT", "FIXTURE_ALTERNATIVE"],
            "metadata": {"mode": body["mode"], "verified": True, "stages": [{"stage": "FIXTURE_ONLY"}]},
        }
    )


async def launch(out):
    app = web.Application()
    app["log"] = out / "fixture.jsonl"
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_post("/v1/native/{tool}", native)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    return runner, f"http://127.0.0.1:{runner.addresses[0][1]}/v1"
