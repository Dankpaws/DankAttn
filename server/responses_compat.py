"""OpenAI Responses API (/v1/responses) adapter for DankAttn.

Registered automatically by `engine_frontend.register_common_routes` so every DankAttn server
(Hy4, Inkling2, ERNIE-5.5, Flash-Next) supports native OpenAI Responses API clients (e.g. OpenAI
Agents SDK, Codex CLI, OpenCode/OpenChamber Responses providers) without an external proxy.
"""
from __future__ import annotations

import json
from json_schema_dfa import exact_dumps
import time
import uuid
from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse


def _resp_err(status: int, err_type: str, msg: str, code: str | None = None):
    return JSONResponse(
        {"error": {"message": msg, "type": err_type, "param": None, "code": code or err_type}},
        status_code=status,
    )


def _convert_content_parts(content):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    out = []
    has_image = False
    for p in content:
        if isinstance(p, str):
            out.append({"type": "text", "text": p})
            continue
        if not isinstance(p, dict):
            continue
        pt = p.get("type")
        if pt in ("input_text", "output_text", "text"):
            out.append({"type": "text", "text": p.get("text", "")})
        elif pt == "input_image":
            has_image = True
            url = p.get("image_url")
            if isinstance(url, dict):
                out.append({"type": "image_url", "image_url": url})
            elif isinstance(url, str):
                out.append({"type": "image_url", "image_url": {"url": url}})
        elif pt == "image_url":
            has_image = True
            out.append(p)
    if has_image:
        return out
    return "".join(x.get("text", "") for x in out if x.get("type") == "text")


def responses_to_chat(body: dict, default_model: str) -> dict:
    """Translate an OpenAI /v1/responses request body into /v1/chat/completions."""
    # Stateless: nothing is stored, so a chained turn would silently run without its earlier context.
    if body.get("previous_response_id"):
        raise ValueError(
            "previous_response_id is not supported: this server does not store responses; "
            "send the full conversation in `input`"
        )
    msgs = []
    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions:
        msgs.append({"role": "system", "content": instructions})

    inp = body.get("input")
    if isinstance(inp, str):
        msgs.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        pending_tool_calls = []

        def _flush_tc():
            nonlocal pending_tool_calls
            if pending_tool_calls:
                msgs.append({"role": "assistant", "content": "", "tool_calls": pending_tool_calls})
                pending_tool_calls = []

        for item in inp:
            if isinstance(item, str):
                _flush_tc()
                msgs.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "function_call":
                args_val = item.get("arguments", "{}")
                if not isinstance(args_val, str):
                    args_val = json.dumps(args_val, ensure_ascii=False)
                pending_tool_calls.append({
                    "id": item.get("call_id") or item.get("id") or ("call_" + uuid.uuid4().hex[:12]),
                    "type": "function",
                    "function": {"name": item.get("name", ""), "arguments": args_val},
                })
                continue
            if itype == "function_call_output":
                _flush_tc()
                out_val = item.get("output", "")
                if not isinstance(out_val, str):
                    out_val = json.dumps(out_val, ensure_ascii=False)
                msgs.append({
                    "role": "tool",
                    "tool_call_id": item.get("call_id", ""),
                    "content": out_val,
                })
                continue
            if itype == "reasoning":
                continue
            _flush_tc()
            role = item.get("role", "user")
            if role == "developer":
                role = "system"
            msgs.append({"role": role, "content": _convert_content_parts(item.get("content", ""))})
        _flush_tc()

    if not msgs:
        raise ValueError("input must be a non-empty string or list of items")

    oai: dict = {
        "model": body.get("model") or default_model,
        "messages": msgs,
        "stream": bool(body.get("stream", False)),
    }
    if oai["stream"]:
        oai["stream_options"] = {"include_usage": True}

    if body.get("max_output_tokens") is not None:
        oai["max_tokens"] = body["max_output_tokens"]
    elif body.get("max_tokens") is not None:
        oai["max_tokens"] = body["max_tokens"]

    for k in (
        "parallel_tool_calls", "temperature", "top_p", "top_k", "min_p", "seed", "stop", "native",
        "frequency_penalty", "presence_penalty", "repetition_penalty", "logit_bias",
    ):
        if k in body and body[k] is not None:
            oai[k] = body[k]

    if body.get("tools"):
        oai_tools = []
        for t in body["tools"]:
            if not isinstance(t, dict):
                continue
            if t.get("type") == "function" and "function" in t and isinstance(t["function"], dict):
                oai_tools.append(t)
            elif t.get("type") == "function":
                oai_tools.append({
                    "type": "function",
                    "function": {
                        "name": t.get("name", ""),
                        "description": t.get("description", ""),
                        "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                        **({"strict": True} if t.get("strict") is True else {}),
                    },
                })
        if oai_tools:
            oai["tools"] = oai_tools

    tc = body.get("tool_choice")
    if tc is not None:
        if isinstance(tc, str):
            oai["tool_choice"] = tc
        elif isinstance(tc, dict) and tc.get("type") == "function":
            if "function" in tc and isinstance(tc["function"], dict):
                oai["tool_choice"] = tc
            elif isinstance(tc.get("name"), str):
                oai["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}

    reasoning = body.get("reasoning")
    if isinstance(reasoning, dict) and reasoning.get("effort"):
        oai["reasoning_effort"] = reasoning["effort"]

    text_cfg = body.get("text")
    if isinstance(text_cfg, dict) and isinstance(text_cfg.get("format"), dict):
        fmt = text_cfg["format"]
        ftype = fmt.get("type")
        if ftype == "json_object":
            oai["response_format"] = {"type": "json_object"}
        elif ftype == "json_schema":
            if not isinstance(fmt.get("schema"), dict):
                raise ValueError("text.format.schema must be a JSON schema object")
            oai["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": fmt.get("name", "response"),
                    "schema": fmt["schema"],
                    "strict": fmt.get("strict", True),
                },
            }

    return oai


def _make_usage(oai_usage: dict | None) -> dict:
    u = oai_usage or {}
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        cached = (u.get("dankattn") or {}).get("reused_prompt_tokens", 0)
    reasoning_toks = (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    in_tok = u.get("prompt_tokens", 0)
    out_tok = u.get("completion_tokens", 0)
    return {
        "input_tokens": in_tok,
        "input_tokens_details": {"cached_tokens": cached},
        "output_tokens": out_tok,
        "output_tokens_details": {"reasoning_tokens": reasoning_toks},
        "total_tokens": in_tok + out_tok,
    }


def _call_status(finish_reason):
    # Chat emits tool_calls only after the parser has closed the entire block.
    return "completed" if finish_reason == "tool_calls" else "incomplete"


def chat_to_responses(resp: dict, model_id: str) -> dict:
    """Convert a non-streaming OpenAI chat.completion dict into a Responses API response dict."""
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    output = []
    if msg.get("reasoning_content"):
        output.append({
            "id": "rs_" + uuid.uuid4().hex[:20],
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": msg["reasoning_content"]}],
        })
    text = msg.get("content") or ""
    if text or (not output and not msg.get("tool_calls")):
        output.append({
            "id": "msg_" + uuid.uuid4().hex[:20],
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        })
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        output.append({
            "id": "fc_" + uuid.uuid4().hex[:20],
            "type": "function_call",
            "status": _call_status(choice.get("finish_reason")),
            "call_id": tc.get("id") or ("call_" + uuid.uuid4().hex[:12]),
            "name": fn.get("name", ""),
            "arguments": fn.get("arguments", "{}"),
        })
    status = "incomplete" if choice.get("finish_reason") == "length" else "completed"
    if status == "incomplete":
        for item in output:
            if item is output[-1] or item["type"] == "function_call":
                item["status"] = status
    return {
        "id": "resp_" + uuid.uuid4().hex[:20],
        "object": "response",
        "created_at": resp.get("created") or int(time.time()),
        "status": status,
        "model": resp.get("model") or model_id,
        "output": output,
        "output_text": text,
        "usage": _make_usage(resp.get("usage")),
        "error": None,
        "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
    }


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def register_responses_routes(app, model_id: str, json_body_fn, payload_too_large_fn, PayloadTooLargeCls):
    """Attach POST /v1/responses to a DankAttn FastAPI app."""

    from engine_frontend import OwnedEventStream

    @app.post("/v1/responses")
    async def openai_responses(request: Request):
        try:
            body = await json_body_fn(request)
        except PayloadTooLargeCls as e:
            return payload_too_large_fn(str(e))
        if not isinstance(body, dict):
            return _resp_err(400, "invalid_request_error", "the request body must be a JSON object")
        from mongrel_kv_bridge import (
            MongrelKVRequestError,
            escape_untrusted_cache_salt,
            reject_unsupported_mongrel_kv_fields,
        )
        try:
            reject_unsupported_mongrel_kv_fields(body, endpoint="/v1/responses")
        except MongrelKVRequestError as e:
            return _resp_err(400, "invalid_request_error", str(e))
        if isinstance(body.get("prompt_cache_key"), str):
            body["prompt_cache_key"] = escape_untrusted_cache_salt(body["prompt_cache_key"])
        try:
            oai_body = responses_to_chat(body, model_id)
        except ValueError as e:
            return _resp_err(400, "invalid_request_error", str(e))

        chat_endpoint = None
        for route in app.routes:
            if getattr(route, "path", None) == "/v1/chat/completions" and "POST" in getattr(route, "methods", set()):
                chat_endpoint = route.endpoint
                break
        if chat_endpoint is None:
            return _resp_err(500, "server_error", "chat completions endpoint not registered")

        try:
            oai_bytes = exact_dumps(oai_body).encode("utf-8")
        except (ValueError, RecursionError):
            return _resp_err(400, "invalid_request_error", "invalid or deeply nested JSON")
        sent = [False]

        async def _recv():
            if not sent[0]:
                sent[0] = True
                return {"type": "http.request", "body": oai_bytes, "more_body": False}
            return await request.receive()

        sub_req = Request(request.scope, receive=_recv)
        res = await chat_endpoint(sub_req)

        if isinstance(res, JSONResponse):
            return res
        if isinstance(res, dict):
            return chat_to_responses(res, model_id)
        if not isinstance(res, StreamingResponse):
            return res

        resp_id = "resp_" + uuid.uuid4().hex[:20]
        created_at = int(time.time())

        async def _translate_sse():
            seq = 0

            def emit(ev_type: str, payload: dict) -> str:
                nonlocal seq
                p = dict(payload, type=ev_type, sequence_number=seq)
                seq += 1
                return _sse(ev_type, p)

            base_resp = {
                "id": resp_id,
                "object": "response",
                "created_at": created_at,
                "status": "in_progress",
                # Creation events precede all translated chat chunks.
                "model": getattr(res, "model_id", None) or model_id,
                "output": [],
                "usage": None,
                "error": None,
                "incomplete_details": None,
            }
            yield emit("response.created", {"response": dict(base_resp, status="in_progress")})
            yield emit("response.in_progress", {"response": dict(base_resp, status="in_progress")})

            output_items: list[dict] = []
            rs_idx: int | None = None
            rs_id: str | None = None
            rs_text = ""

            msg_idx: int | None = None
            msg_id: str | None = None
            msg_text = ""

            fc_map: dict[int, dict] = {}  # tool_call_index -> {out_idx, item_id, call_id, name, args}
            finish_reason = "stop"
            last_usage = None

            def _close_reasoning(status="completed"):
                nonlocal rs_idx
                if rs_idx is None:
                    return []
                item = {
                    "id": rs_id,
                    "type": "reasoning",
                    "status": status,
                    "summary": [{"type": "summary_text", "text": rs_text}],
                }
                output_items[rs_idx] = item
                ev = emit("response.output_item.done", {"output_index": rs_idx, "item": item})
                rs_idx = None
                return [ev]

            def _close_message(status="completed"):
                nonlocal msg_idx
                if msg_idx is None:
                    return []
                part = {"type": "output_text", "text": msg_text, "annotations": []}
                item = {
                    "id": msg_id,
                    "type": "message",
                    "status": status,
                    "role": "assistant",
                    "content": [part],
                }
                output_items[msg_idx] = item
                evs = [
                    emit("response.output_text.done", {"item_id": msg_id, "output_index": msg_idx, "content_index": 0, "text": msg_text}),
                    emit("response.content_part.done", {"item_id": msg_id, "output_index": msg_idx, "content_index": 0, "part": part}),
                    emit("response.output_item.done", {"output_index": msg_idx, "item": item}),
                ]
                msg_idx = None
                return evs

            async for raw in res.body_iterator:
                chunk_s = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
                # Upstream emits complete SSE records. Unicode separators
                # inside a JSON string are data, not SSE line boundaries.
                for line in chunk_s.replace("\r", "\n").split("\n"):
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:].strip()
                    if payload == "[DONE]":
                        continue
                    try:
                        ev = json.loads(payload)
                        if not isinstance(ev, dict):
                            raise ValueError
                    except ValueError:
                        ev = {"error": {"type": "api_error", "message": "Malformed upstream SSE event"}}
                    if "error" in ev:
                        yield emit("response.failed", {"response": dict(base_resp, status="failed", error=ev["error"])})
                        return
                    if ev.get("model"):
                        base_resp["model"] = ev["model"]
                    if ev.get("usage"):
                        last_usage = ev["usage"]
                    choices = ev.get("choices") or []
                    if not choices:
                        continue
                    ch = choices[0]
                    delta = ch.get("delta") or {}

                    if delta.get("reasoning_content"):
                        for e_str in _close_message():
                            yield e_str
                        if rs_idx is None:
                            rs_text = ""
                            rs_idx = len(output_items)
                            rs_id = "rs_" + uuid.uuid4().hex[:20]
                            item = {"id": rs_id, "type": "reasoning", "status": "in_progress", "summary": []}
                            output_items.append(item)
                            yield emit("response.output_item.added", {"output_index": rs_idx, "item": item})
                        rs_text += delta["reasoning_content"]
                        yield emit("response.reasoning_summary_text.delta", {
                            "item_id": rs_id, "output_index": rs_idx, "summary_index": 0,
                            "delta": delta["reasoning_content"],
                        })

                    if delta.get("content"):
                        for e_str in _close_reasoning():
                            yield e_str
                        if msg_idx is None:
                            msg_text = ""
                            msg_idx = len(output_items)
                            msg_id = "msg_" + uuid.uuid4().hex[:20]
                            item = {"id": msg_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []}
                            output_items.append(item)
                            yield emit("response.output_item.added", {"output_index": msg_idx, "item": item})
                            yield emit("response.content_part.added", {
                                "item_id": msg_id, "output_index": msg_idx, "content_index": 0,
                                "part": {"type": "output_text", "text": "", "annotations": []},
                            })
                        msg_text += delta["content"]
                        yield emit("response.output_text.delta", {
                            "item_id": msg_id, "output_index": msg_idx, "content_index": 0,
                            "delta": delta["content"],
                        })

                    if delta.get("tool_calls"):
                        for e_str in _close_reasoning():
                            yield e_str
                        for e_str in _close_message():
                            yield e_str
                        for tc in delta["tool_calls"]:
                            t_idx = int(tc.get("index", 0))
                            fn = tc.get("function") or {}
                            if t_idx not in fc_map:
                                out_idx = len(output_items)
                                item_id = "fc_" + uuid.uuid4().hex[:20]
                                call_id = tc.get("id") or ("call_" + uuid.uuid4().hex[:12])
                                name = fn.get("name", "")
                                rec = {"out_idx": out_idx, "item_id": item_id, "call_id": call_id, "name": name, "args": ""}
                                fc_map[t_idx] = rec
                                item = {
                                    "id": item_id, "type": "function_call", "status": "in_progress",
                                    "call_id": call_id, "name": name, "arguments": "",
                                }
                                output_items.append(item)
                                yield emit("response.output_item.added", {"output_index": out_idx, "item": item})
                            rec = fc_map[t_idx]
                            if fn.get("name") and not rec["name"]:
                                rec["name"] = fn["name"]
                            arg_d = fn.get("arguments")
                            if arg_d:
                                rec["args"] += arg_d
                                yield emit("response.function_call_arguments.delta", {
                                    "item_id": rec["item_id"], "output_index": rec["out_idx"], "delta": arg_d,
                                })

                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]

            status = "incomplete" if finish_reason == "length" else "completed"
            for e_str in _close_reasoning(status):
                yield e_str
            for e_str in _close_message(status):
                yield e_str
            for t_idx in sorted(fc_map):
                rec = fc_map[t_idx]
                item = {
                    "id": rec["item_id"], "type": "function_call",
                    "status": _call_status(finish_reason),
                    "call_id": rec["call_id"], "name": rec["name"], "arguments": rec["args"],
                }
                output_items[rec["out_idx"]] = item
                if item["status"] == "completed":
                    yield emit("response.function_call_arguments.done", {
                        "item_id": rec["item_id"], "output_index": rec["out_idx"], "arguments": rec["args"],
                    })
                yield emit("response.output_item.done", {"output_index": rec["out_idx"], "item": item})

            final_resp = dict(
                base_resp,
                status=status,
                output=output_items,
                output_text="".join(i["content"][0]["text"] for i in output_items if i["type"] == "message"),
                usage=_make_usage(last_usage),
                incomplete_details={"reason": "max_output_tokens"} if status == "incomplete" else None,
            )
            yield emit("response." + status, {"response": final_resp})

        async def close_chat():
            # The primed response owns resources even before its first event.
            close = getattr(res, "aclose", None) or getattr(res.body_iterator, "aclose", None)
            if close is not None:
                await close()

        return OwnedEventStream(_translate_sse(), close_chat)
