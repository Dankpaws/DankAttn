"""Anthropic Messages API (/v1/messages & /v1/messages/count_tokens) adapter for DankAttn.

Registered automatically by `engine_frontend.register_common_routes` so every DankAttn server
(Hy4, Inkling2, ERNIE-5.5, Flash-Next) supports native Anthropic SDK / Claude Code clients
without any external proxy.
"""
from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from json_schema_dfa import exact_dumps
import uuid
from fastapi import Request
from fastapi.responses import JSONResponse, Response, StreamingResponse


def _anthropic_err(status: int, err_type: str, msg: str):
    return JSONResponse({"type": "error", "error": {"type": err_type, "message": msg}}, status_code=status)


def _extract_system_text(sys_val) -> str:
    if isinstance(sys_val, str):
        return sys_val
    if isinstance(sys_val, list):
        parts = []
        for p in sys_val:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(p.get("text", ""))
        return "\n".join(parts)
    return ""


def _anthropic_image_to_openai(blk: dict) -> dict | None:
    """Convert an Anthropic `type: "image"` content block to an OpenAI `image_url` part."""
    src = blk.get("source")
    if not isinstance(src, dict):
        return None
    stype = src.get("type")
    if stype == "base64":
        data = src.get("data")
        if not isinstance(data, str) or not data:
            return None
        mt = src.get("media_type") or "image/png"
        return {"type": "image_url", "image_url": {"url": f"data:{mt};base64,{data}"}}
    if stype == "url":
        url = src.get("url")
        if not isinstance(url, str) or not url:
            return None
        return {"type": "image_url", "image_url": {"url": url}}
    return None


def anthropic_to_openai(body: dict, default_model: str) -> dict:
    """Translate an Anthropic /v1/messages request body into an OpenAI /v1/chat/completions body."""
    msgs = []
    sys_txt = _extract_system_text(body.get("system"))
    if sys_txt:
        msgs.append({"role": "system", "content": sys_txt})

    for m in body.get("messages") or []:
        role = m.get("role", "user")
        content = m.get("content")
        if isinstance(content, str):
            msgs.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            msgs.append({"role": role, "content": ""})
            continue

        text_parts = []
        content_parts = []
        has_media = False
        thinking_parts = []
        tool_calls = []
        tool_results = []
        for blk in content:
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype == "text":
                t = blk.get("text", "")
                text_parts.append(t)
                content_parts.append({"type": "text", "text": t})
            elif btype == "image":
                img_part = _anthropic_image_to_openai(blk)
                if img_part is not None:
                    has_media = True
                    content_parts.append(img_part)
            elif btype == "thinking" and role == "assistant":
                # sent back so the template can keep earlier reasoning (Qwen4 preserve_thinking)
                thinking_parts.append(blk.get("thinking", ""))
            elif btype == "tool_use":
                tool_calls.append({
                    "id": blk.get("id") or ("toolu_" + uuid.uuid4().hex[:12]),
                    "type": "function",
                    "function": {
                        "name": blk.get("name", ""),
                        "arguments": json.dumps(blk.get("input", {}), ensure_ascii=False),
                    },
                })
            elif btype == "tool_result":
                tr_content = blk.get("content", "")
                if isinstance(tr_content, list):
                    tr_parts = []
                    tr_has_media = False
                    for p in tr_content:
                        if not isinstance(p, dict):
                            continue
                        pt = p.get("type")
                        if pt == "text":
                            tr_parts.append({"type": "text", "text": p.get("text", "")})
                        elif pt == "image":
                            img_part = _anthropic_image_to_openai(p)
                            if img_part is not None:
                                tr_has_media = True
                                tr_parts.append(img_part)
                    if tr_has_media:
                        tr_content = tr_parts
                    else:
                        tr_content = "\n".join(p["text"] for p in tr_parts)
                else:
                    tr_content = str(tr_content)
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": blk.get("tool_use_id", ""),
                    "content": tr_content,
                })
        if role == "assistant":
            am: dict = {"role": "assistant", "content": content_parts if has_media else "".join(text_parts)}
            if thinking_parts:
                am["reasoning_content"] = "".join(thinking_parts)
            if tool_calls:
                am["tool_calls"] = tool_calls
            msgs.append(am)
        else:
            for tr in tool_results:
                msgs.append(tr)
            if content_parts or not tool_results:
                msgs.append({"role": role, "content": content_parts if has_media else "".join(text_parts)})

    oai: dict = {
        "model": body.get("model") or default_model,
        "messages": msgs,
        "max_tokens": body.get("max_tokens", 4096),
        "stream": bool(body.get("stream", False)),
    }
    if oai["stream"]:
        oai["stream_options"] = {"include_usage": True}
    for k in ("temperature", "top_p", "top_k", "seed", "native"):
        if k in body and body[k] is not None:
            oai[k] = body[k]
    if body.get("stop_sequences"):
        oai["stop"] = body["stop_sequences"]
    if body.get("tools"):
        oai["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                    **({"strict": True} if t.get("strict") is True else {}),
                },
            }
            for t in body["tools"]
            if isinstance(t, dict)
        ]
    tc = body.get("tool_choice")
    if isinstance(tc, dict):
        ttype = tc.get("type")
        if ttype == "auto":
            oai["tool_choice"] = "auto"
        elif ttype == "any":
            oai["tool_choice"] = "required"
        elif ttype == "none":
            oai["tool_choice"] = "none"
        elif ttype == "tool" and isinstance(tc.get("name"), str):
            oai["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}
    thinking = body.get("thinking")
    if isinstance(thinking, dict):
        if thinking.get("type") == "disabled":
            oai["enable_thinking"] = False
        elif thinking.get("type") == "enabled":
            oai["enable_thinking"] = True
            if isinstance(thinking.get("budget_tokens"), int):
                oai["thinking_budget"] = thinking["budget_tokens"]
        elif thinking.get("type") == "adaptive":
            oai["thinking"] = thinking
    oc = body.get("output_config")
    if isinstance(oc, dict) and isinstance(oc.get("effort"), str):
        oai["reasoning_effort"] = oc["effort"]  # low / medium / high / max
    for mk_key in (
        "mongrel_kv",
        "mongrel_kv_page",
        "mongrel_kv_page_handle",
        "mongrelkv_page_handle",
        "mongrel_kv_pages",
        "mongrel_kv_pos_offset",
        "tenant_id",
    ):
        if mk_key in body and body[mk_key] is not None:
            oai[mk_key] = body[mk_key]
    return oai


def _map_stop_reason(oai_finish: str | None) -> str:
    if oai_finish == "tool_calls":
        return "tool_use"
    if oai_finish == "length":
        return "max_tokens"
    return "end_turn"


def openai_to_anthropic(resp: dict, model_id: str) -> dict:
    """Convert a non-streaming OpenAI chat.completion dict into an Anthropic Message dict."""
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    blocks = []
    if msg.get("reasoning_content"):
        blocks.append({"type": "thinking", "thinking": msg["reasoning_content"]})
    if msg.get("content"):
        blocks.append({"type": "text", "text": msg["content"]})
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments", "{}")
        try:
            inp = json.loads(raw_args, parse_float=Decimal) if isinstance(raw_args, str) else raw_args
        except Exception:
            inp = {}
        blocks.append({
            "type": "tool_use",
            "id": tc.get("id") or ("toolu_" + uuid.uuid4().hex[:12]),
            "name": fn.get("name", ""),
            "input": inp if isinstance(inp, dict) else {},
        })
    if not blocks:
        blocks.append({"type": "text", "text": ""})
    usage = resp.get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        cached = (usage.get("dankattn") or {}).get("reused_prompt_tokens", 0)
    return {
        "id": "msg_" + uuid.uuid4().hex[:20],
        "type": "message",
        "role": "assistant",
        "model": resp.get("model") or model_id,
        "content": blocks,
        "stop_reason": "stop_sequence" if choice.get("stop_sequence") else _map_stop_reason(choice.get("finish_reason")),
        "stop_sequence": choice.get("stop_sequence"),
        "usage": {
            "input_tokens": max(0, usage.get("prompt_tokens", 0) - cached),
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": cached,
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def register_anthropic_routes(app, model_id: str, render_fn, tok, json_body_fn, payload_too_large_fn, PayloadTooLargeCls,
                              encode_fn=None):
    """Attach /v1/messages and /v1/messages/count_tokens to a DankAttn FastAPI app."""

    from engine_frontend import OwnedEventStream

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(request: Request):
        try:
            body = await json_body_fn(request)
        except PayloadTooLargeCls as e:
            return payload_too_large_fn(str(e))
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
            return _anthropic_err(400, "invalid_request_error", "messages must be a list")
        oai = anthropic_to_openai(body, model_id)
        try:
            ids = await asyncio.to_thread(
                (lambda: encode_fn(oai)) if encode_fn else (lambda: tok.encode(render_fn(oai), add_special_tokens=False).ids))
        except Exception as e:
            return _anthropic_err(400, "invalid_request_error", str(e))
        return {"input_tokens": len(ids)}

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        try:
            body = await json_body_fn(request)
        except PayloadTooLargeCls as e:
            return payload_too_large_fn(str(e))
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
            return _anthropic_err(400, "invalid_request_error", "messages must be a non-empty list")

        from mongrel_kv_bridge import (
            MongrelKVRequestError,
            enforce_chat_thinking_disabled,
            extract_anthropic_system_prompt,
            has_mongrel_kv_fields,
            messages_contain_multimodal_media,
        )
        if has_mongrel_kv_fields(body):
            try:
                extract_anthropic_system_prompt(body.get("system"))
                if messages_contain_multimodal_media(body.get("messages")):
                    raise MongrelKVRequestError(
                        "MongrelKV injection cannot be combined with multimodal media inputs"
                    )
                enforce_chat_thinking_disabled(body)
            except MongrelKVRequestError as exc:
                return _anthropic_err(400, "invalid_request_error", str(exc))

        # Locate the app's own /v1/chat/completions endpoint handler
        chat_endpoint = None
        for route in app.routes:
            if getattr(route, "path", None) == "/v1/chat/completions" and "POST" in getattr(route, "methods", set()):
                chat_endpoint = route.endpoint
                break
        if chat_endpoint is None:
            return _anthropic_err(500, "api_error", "chat completions endpoint not registered")

        oai_body = anthropic_to_openai(body, model_id)
        try:
            oai_bytes = exact_dumps(oai_body).encode("utf-8")
        except (ValueError, RecursionError):
            return _anthropic_err(400, "invalid_request_error", "invalid or deeply nested JSON")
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
            message = openai_to_anthropic(res, model_id)
            if any(block["type"] == "tool_use" for block in message["content"]):
                # FastAPI's default encoder rounds Decimal to float after validation.
                return Response(exact_dumps(message), media_type="application/json")
            return message
        if not isinstance(res, StreamingResponse):
            return res

        msg_id = "msg_" + uuid.uuid4().hex[:20]

        async def _translate_sse():
            started = False
            blk_idx = -1
            cur_kind = None  # "thinking" | "text" | ("tool", tool_index)
            stop_reason = "end_turn"
            stop_sequence = None
            out_tokens = 0
            in_tokens = 0
            cached_tokens = 0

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
                        yield _sse("error", {"type": "error", "error": {"type": "api_error", "message": str(ev["error"])}})
                        return
                    if not started:
                        started = True
                        yield _sse("message_start", {
                            "type": "message_start",
                            "message": {
                                "id": msg_id, "type": "message", "role": "assistant",
                                "model": ev.get("model") or model_id, "content": [],
                                "stop_reason": None, "stop_sequence": None,
                                "usage": {"input_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0},
                            },
                        })
                    if ev.get("usage"):
                        u = ev["usage"]
                        in_tokens = u.get("prompt_tokens", in_tokens)
                        out_tokens = u.get("completion_tokens", out_tokens)
                        c = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
                        if c is None:
                            c = (u.get("dankattn") or {}).get("reused_prompt_tokens", cached_tokens)
                        cached_tokens = c
                    choices = ev.get("choices") or []
                    if not choices:
                        continue
                    ch = choices[0]
                    delta = ch.get("delta") or {}
                    if delta.get("reasoning_content"):
                        if cur_kind != "thinking":
                            if cur_kind is not None:
                                yield _sse("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                            blk_idx += 1
                            cur_kind = "thinking"
                            yield _sse("content_block_start", {
                                "type": "content_block_start", "index": blk_idx,
                                "content_block": {"type": "thinking", "thinking": ""},
                            })
                        yield _sse("content_block_delta", {
                            "type": "content_block_delta", "index": blk_idx,
                            "delta": {"type": "thinking_delta", "thinking": delta["reasoning_content"]},
                        })
                    if delta.get("content"):
                        if cur_kind != "text":
                            if cur_kind is not None:
                                yield _sse("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                            blk_idx += 1
                            cur_kind = "text"
                            yield _sse("content_block_start", {
                                "type": "content_block_start", "index": blk_idx,
                                "content_block": {"type": "text", "text": ""},
                            })
                        yield _sse("content_block_delta", {
                            "type": "content_block_delta", "index": blk_idx,
                            "delta": {"type": "text_delta", "text": delta["content"]},
                        })
                    if delta.get("tool_calls"):
                        for tc in delta["tool_calls"]:
                            t_idx = int(tc.get("index", 0))
                            fn = tc.get("function") or {}
                            t_kind = ("tool", t_idx)
                            if cur_kind != t_kind:
                                if cur_kind is not None:
                                    yield _sse("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                                blk_idx += 1
                                cur_kind = t_kind
                                yield _sse("content_block_start", {
                                    "type": "content_block_start", "index": blk_idx,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": tc.get("id") or ("toolu_" + uuid.uuid4().hex[:12]),
                                        "name": fn.get("name", ""),
                                        "input": {},
                                    },
                                })
                            arg_d = fn.get("arguments")
                            if arg_d:
                                yield _sse("content_block_delta", {
                                    "type": "content_block_delta", "index": blk_idx,
                                    "delta": {"type": "input_json_delta", "partial_json": arg_d},
                                })
                    if ch.get("finish_reason"):
                        stop_sequence = ch.get("stop_sequence")
                        stop_reason = "stop_sequence" if stop_sequence else _map_stop_reason(ch["finish_reason"])

            if cur_kind is not None:
                yield _sse("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
            yield _sse("message_delta", {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": stop_sequence},
                "usage": {
                    "input_tokens": max(0, in_tokens - cached_tokens),
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": cached_tokens,
                    "output_tokens": out_tokens,
                },
            })
            yield _sse("message_stop", {"type": "message_stop"})

        async def close_chat():
            # The primed response owns resources even before its first event.
            close = getattr(res, "aclose", None) or getattr(res.body_iterator, "aclose", None)
            if close is not None:
                await close()

        return OwnedEventStream(_translate_sse(), close_chat)
