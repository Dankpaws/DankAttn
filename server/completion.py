"""One chat lifecycle for any number of choices. The engine owns tokens.
Each Choice owns its decoder, stop state, tool parser and terminal result.
Only the outer adapter knows whether the HTTP client asked for SSE.
"""
import asyncio
import json
from dataclasses import dataclass, field
from contextlib import aclosing
from decimal import Decimal

from fastapi.responses import Response
import engine_frontend as ef
from json_schema_dfa import parse_response_format, validate_json_schema


@dataclass
class Choice:
    index: int
    eid: int
    queue: asyncio.Queue
    sp: object
    parser: object
    held: str = ""
    in_tool: bool = False
    stopped: bool = False
    stop_sequence: str | None = None
    stats: dict | None = None
    result: dict | None = None
    schema: dict | None = None
    lps: list = field(default_factory=list)
    lp_starts: list = field(default_factory=list)
    pending_lp: dict | None = None
    reasoning_lps: list = field(default_factory=list)
    sent_reasoning_lp: int = 0
    sent_lp: int = 0
    fenced: bool | None = None

    def add_logprob(self, item):
        if not self.stopped:
            # The decoder determines the channel when the paired token arrives.
            self.pending_lp = ef.format_logprob_entry(self.sp.tok, *item[1:])

    def delta(self, **fields):
        if "reasoning_content" in fields:
            probs = self.reasoning_lps[self.sent_reasoning_lp:]
            self.sent_reasoning_lp = len(self.reasoning_lps)
            return fields, ({"reasoning_content": probs} if probs else None)
        # Keep records for buffered stop candidates until their text is visible.
        end = self.sent_lp
        visible = len(self.sp.content) - len(self.held)
        if "content" in fields:
            while end < len(self.lps) and self.lp_starts[end] < visible:
                end += 1
        probs = self.lps[self.sent_lp:end]
        self.sent_lp = end
        return fields, ({"content": probs} if probs else None)

    def token(self, item, stops, keep, marker, eng, schema=False):
        if self.stopped:
            return
        start = len(self.sp.content)
        reason, content = self.sp.push(item)
        channel = getattr(self.sp, "channel", "reasoning" if reason else "content" if content else None)
        if self.pending_lp is not None:
            if channel == "reasoning":
                self.reasoning_lps.append(self.pending_lp)
            elif channel == "content" and (not self.in_tool or hasattr(self.sp, "in_call")):
                self.lp_starts.append(start)
                self.lps.append(self.pending_lp)
            self.pending_lp = None
        switched = reason or channel in ("reasoning", "tool") or getattr(self.sp, "think", False)
        if switched and self.held and not self.in_tool:
            previous, self.held = self.held, ""
            yield self.delta(content=previous)
        if reason:
            yield self.delta(reasoning_content=reason)
        if not content:
            return
        match_tool_stops = stops and getattr(self.parser, "match_stops", False)
        if self.in_tool and self.parser and not match_tool_stops:
            if ds := self.parser.feed(content):
                yield self.delta(tool_calls=ds)
            return
        self.held += content
        cut = ef.find_stop_cut(self.held, stops)
        if cut is not None:
            # The decoder sees the whole token. Trim its suffix too, before parsing.
            self.sp.content = self.sp.content[:len(self.sp.content) - len(self.held) + cut]
            self.stop_sequence = next(s for s in stops if self.held.startswith(s, cut))
            self.held = self.held[:cut]
            # A token crossing the boundary still contributes visible text.
            while len(self.lps) > self.sent_lp and self.lp_starts[-1] >= len(self.sp.content):
                self.lp_starts.pop()
                self.lps.pop()
            self.stopped = True
            eng.cancel(self.eid)
        if marker and not self.in_tool and marker in self.held:
            self.in_tool = True
            pos = self.held.index(marker)
            before, self.held = self.held[:pos], self.held[pos:]
            boundary = len(self.sp.content) - len(self.held)
            while len(self.lps) > self.sent_lp and self.lp_starts[-1] >= boundary:
                self.lp_starts.pop()
                self.lps.pop()
            if before:
                yield self.delta(content=before)
        if self.in_tool:
            if self.parser:
                # Keep only a possible stop suffix so headers can stream immediately.
                end = len(self.held)
                if match_tool_stops and not self.stopped:
                    for n in range(min(keep, end), 0, -1):
                        if any(stop.startswith(self.held[-n:]) for stop in stops):
                            end -= n
                            break
                tool, self.held = self.held[:end], self.held[end:]
                if tool and (ds := self.parser.feed(tool)):
                    yield self.delta(tool_calls=ds)
            return
        if schema:
            # Only fenced JSON needs whole-answer normalization. Keep normal
            # grammar output streaming, including its original whitespace.
            if self.fenced is None:
                first = self.held.lstrip()
                if not first:
                    return
                self.fenced = first.startswith("`")
            if self.fenced:
                return
        # Hold only a possible delimiter. A complete tool span is parsed at EOF.
        if marker:
            for n in range(min(len(self.held), len(marker) - 1), 0, -1):
                if self.held.endswith(marker[:n]):
                    keep = max(keep, n)
                    break
        if len(self.held) > keep:
            end = len(self.held) - keep
            text, self.held = self.held[:end], self.held[end:]
            yield self.delta(content=text)

    def finish(self, parse, truncate, limit, strip, rf, want_lp):
        if not self.stopped and hasattr(self.sp, "flush_text"):
            reason, content = self.sp.flush_text()
            if reason:
                yield self.delta(reasoning_content=reason)
            self.held += content
        truncated = self.stopped or self.stats.get("length") or self.stats["generated"] >= limit
        content, calls = parse(self.sp, bool(truncated)) if truncate else parse(self.sp)
        if self.in_tool and self.parser:
            try:
                if self.held and (ds := self.parser.feed(self.held)):
                    yield self.delta(tool_calls=ds)
                self.parser.finish()
                if len(calls) != self.parser.closed_calls or not calls:
                    raise ef.ToolCallError("malformed_tool_call", "inconsistent Hy4 tool calls")
            except ef.ToolCallError:
                if not truncated:
                    raise
                # A partial second call invalidates the whole tool block.
                content = self.sp.content.split(self.parser.BLOCK_OPEN, 1)[0]
                calls = []
        tool_only = calls and not (content or "").strip()
        if rf and not tool_only:
            content, self.schema = check_schema(content, rf)
            if rf.get("strict") and not self.schema["valid"]:
                raise ef.ModelOutputError("invalid_structured_output", "Output failed JSON Schema validation")
        msg = {"role": "assistant", "content": content or None}
        if self.sp.reasoning:
            msg["reasoning_content"] = self.sp.reasoning
        if calls:
            msg["tool_calls"] = calls
        finish = "stop" if self.stopped and not calls else ef.finish_reason_of(self.stats, calls, limit)
        self.result = dict(index=self.index, message=msg, finish_reason=finish)
        if finish == "stop" and self.stop_sequence:
            self.result["stop_sequence"] = self.stop_sequence
        if want_lp:
            self.result["logprobs"] = {"content": self.lps}
            if self.reasoning_lps:
                self.result["logprobs"]["reasoning_content"] = self.reasoning_lps
        if self.in_tool and self.parser:
            return
        rest = content if self.fenced else self.held
        self.held = ""
        if self.in_tool and strip is not None:
            rest = strip.sub("", rest)
        if rest:
            yield self.delta(content=rest)
        if calls:
            yield self.delta(tool_calls=[dict(c, index=i) for i, c in enumerate(calls)])


def _reject_constant(value):
    raise ValueError(f"{value} is not a JSON number")


def check_schema(content, rf):
    cleaned = content or ""
    lines = cleaned.strip().split("\n")
    if cleaned.lstrip().startswith("```") and len(lines) >= 3 and lines[-1].strip() == "```":
        cleaned = "\n".join(lines[1:-1]).strip()
    try:
        value = json.loads(cleaned, parse_float=Decimal, parse_constant=_reject_constant)
    except (ValueError, ArithmeticError, RecursionError) as exc:
        return content, {"valid": False, "error": f"invalid json: {exc}"}
    ok, err = validate_json_schema(value, rf.get("schema"))
    return cleaned, {"valid": ok, **({"error": err} if err else {})}


def usage(choices):
    # Prompt billed once. Cache credit is conservative and independent of arrival order.
    rows = [c.stats for c in choices]
    st = dict(rows[0])
    st["reused"] = min(s["reused"] for s in rows)
    st["wall_ms"] = max(s["wall_ms"] for s in rows)
    for key in ("generated", "rounds", "accepted", "prefill_ms", "burst_tokens",
                "burst_chunks", "burst_rollbacks", "resumed"):
        st[key] = sum(s.get(key, 0) for s in rows)
    out = ef.make_usage(st, sum(c.sp.n_reasoning for c in choices))
    if len(rows) == 1 and "timings" in st and not st.get("resumed"):
        out["dankattn"].update(st["timings"])
    if any(c.schema is not None for c in choices):
        schemas = [c.schema for c in choices]
        out["dankattn"]["schema"] = schemas[0] if len(choices) == 1 else {
            "valid": all(s["valid"] for s in schemas if s is not None), "choices": schemas}
    return out


async def records(request, choices):
    """One outstanding read per choice. Never drain into another unbounded queue."""
    # ASGI receive is owned by while_connected or by the streaming response.
    # Keep polling only for callers without a receive channel.
    poll = request is not None and not hasattr(request, "receive")
    if len(choices) == 1:
        c = choices[0]
        watch = ef.Watch(c.queue, request) if poll else c.queue
        while c.stats is None:
            yield c, await watch.get()
        return
    tasks = {asyncio.create_task(c.queue.get()): c for c in choices}
    clock = asyncio.get_running_loop().time
    deadline = clock() + 1
    try:
        while tasks:
            timeout = max(0, deadline - clock()) if poll else None
            done, _ = await asyncio.wait(tasks, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            if poll and clock() >= deadline:
                if await request.is_disconnected():
                    raise ef.ClientGone
                deadline = clock() + 1
            for task in sorted(done, key=lambda t: tasks[t].index):
                c = tasks.pop(task)
                yield c, task.result()
                if c.stats is None:
                    tasks[asyncio.create_task(c.queue.get())] = c
    finally:
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


class EngineFailure(Exception):
    pass


async def _drain(source):
    async for _ in source:
        pass


async def complete(request, body, eng, lanes, *, rid, created, model_id, max_new,
                   stop_strs, parse_tools_for_sp, use_tools, tool_start=None,
                   tool_strip_re=None, tool_lookback=24, tool_stream_parser_factory=None,
                   stream_usage_mode=None, tools_take_truncated=False, on_end=None, response_format=None):
    choices = [Choice(i, eid, q, sp, tool_stream_parser_factory() if tool_stream_parser_factory else None)
               for i, (eid, q, sp) in enumerate(lanes)]
    stream = body.get("stream", False)
    mode = stream_usage_mode or ef.parse_stream_options(body)
    # The normalized schema holds the validator from admission. Adapters
    # without one populate it on the first choice and reuse it for the rest.
    rf = response_format or parse_response_format(body)
    strict = bool(rf and rf.get("strict"))
    want_lp = bool(body.get("logprobs"))
    keep = max((len(s) - 1 for s in stop_strs), default=0)
    marker = tool_start if use_tools else None
    meta = (rid, created, model_id)

    async def events():
        finished = 0
        announce = stream
        try:
            async with aclosing(records(request, choices)) as source:
                async for c, item in source:
                    if isinstance(item, tuple):
                        if item[0] == "logprob" and want_lp and not c.stopped:
                            c.add_logprob(item)
                        continue
                    if isinstance(item, dict):
                        # An adapter may continue this choice on the same queue.
                        # Its new id owns cancellation until the next END.
                        if on_end is not None and "error" not in item:
                            item = await on_end(c, item)
                            if item is None:
                                continue
                        c.stats = item
                        if "error" in item:
                            raise EngineFailure(item["error"])
                        deltas = c.finish(parse_tools_for_sp, tools_take_truncated, max_new,
                                          tool_strip_re, rf, want_lp)
                        if rf or use_tools:
                            deltas = await asyncio.to_thread(list, deltas)
                    else:
                        deltas = c.token(item, stop_strs, keep, marker, eng, bool(rf))
                    # An accepted token can be buffered by the decoder, stop matcher
                    # or tool parser. Send the role without waiting for visible text.
                    if announce:
                        announce = False
                        for choice in choices:
                            yield ef.make_sse_chunk(*meta, {"role": "assistant", "content": ""}, index=choice.index)
                    for delta, lp in deltas:
                        if stream and not strict:
                            yield ef.make_sse_chunk(*meta, delta, logprobs=lp, index=c.index)
                    if c.stats is not None:
                        # Strict SSE must publish exactly the validated message,
                        # including any fence removal, never speculative deltas.
                        if stream and strict:
                            delta = dict(c.result["message"])
                            delta.pop("role")
                            if "tool_calls" in delta:
                                delta["tool_calls"] = [dict(call, index=i) for i, call in enumerate(delta["tool_calls"])]
                            yield ef.make_sse_chunk(*meta, delta, logprobs=c.result.get("logprobs"), index=c.index)
                        finished += 1
                        if stream:
                            u = usage(choices) if finished == len(choices) and mode == "inline" else None
                            _, lp = c.delta()
                            yield ef.make_sse_chunk(*meta, {}, c.result["finish_reason"], u, lp, c.index,
                                                    stop_sequence=c.result.get("stop_sequence"))
            if stream and mode == "separate":
                yield ef.make_sse_usage_chunk(*meta, usage(choices))
        finally:
            for c in choices:
                if c.stats is None and not c.stopped:
                    eng.cancel(c.eid)

    async def sse(source, first):
        try:
            async with aclosing(source):
                yield first
                async for event in source:
                    yield event
                yield "data: [DONE]\n\n"
        except (EngineFailure, ef.ModelOutputError) as exc:
            err = exc.body() if isinstance(exc, ef.ModelOutputError) else ef.api_error(str(exc))[1]
            yield "data: " + json.dumps({"error": err}, ensure_ascii=False) + "\n\n"
        except ef.ClientGone:
            return

    try:
        source = events()
        if stream:
            # Prime before committing HTTP 200, so a refused first event keeps its status.
            try:
                first = await ef.while_connected(getattr(request, "receive", None), anext(source))
            except BaseException:
                # A simultaneous first token and disconnect can leave a
                # primed source with unfinished choices.
                await source.aclose()
                raise
            return ef.OwnedEventStream(sse(source, first), source.aclose, model_id=model_id)
        await ef.while_connected(getattr(request, "receive", None), _drain(source))
        return dict(id=rid, object="chat.completion", created=created, model=model_id,
                    choices=[c.result for c in choices], usage=usage(choices))
    except EngineFailure as exc:
        return ef.error_response(str(exc))
    except ef.ModelOutputError as exc:
        return ef.model_output_error(exc)
    except ef.ClientGone:
        return Response(status_code=499)


def text_logprobs(choice, start, end, echo_len):
    entries = choice.lps[start:end]
    if not entries:
        return None
    def label(entry):
        # Legacy completions key alternatives by text, so distinguish byte fragments.
        return bytes(entry["bytes"]).decode("utf8", "backslashreplace")

    return dict(tokens=[label(e) for e in entries],
                token_logprobs=[e["logprob"] for e in entries],
                top_logprobs=[{label(t): t["logprob"] for t in e["top_logprobs"]} for e in entries],
                text_offset=[echo_len + pos for pos in choice.lp_starts[start:end]])


async def complete_text(request, body, eng, lanes, tok, rid, created, model_id,
                        max_new, stops, top_lp, echo, mode):
    """Use the chat queue, stop matcher and accounting for legacy completions."""
    choices = [Choice(i, eid, q, ef.Splitter(tok, False, "", ()), None)
               for i, (eid, q) in enumerate(lanes)]
    stream = body.get("stream", False)
    keep = max((len(s) - 1 for s in stops), default=0)
    meta = dict(id=rid, object="text_completion", created=created, model=model_id)

    def chunk(choice, include_usage=False):
        data = dict(meta, choices=[] if choice is None else [choice])
        if include_usage:
            data["usage"] = usage(choices)
        return "data: " + json.dumps(data, ensure_ascii=False) + "\n\n"

    async def events():
        remaining = len(choices)
        try:
            if stream and echo:
                for c in choices:
                    yield chunk(dict(index=c.index, text=echo, logprobs=None, finish_reason=None))
            async with aclosing(records(request, choices)) as source:
                async for c, item in source:
                    if isinstance(item, tuple):
                        if item[0] == "logprob" and top_lp is not None:
                            c.add_logprob(item)
                        continue
                    start = c.sent_lp
                    if isinstance(item, dict):
                        c.stats = item
                        if "error" in item:
                            raise EngineFailure(item["error"])
                        deltas = c.finish(lambda sp: (sp.content, []), False, max_new, None, None, False)
                    else:
                        deltas = c.token(item, stops, keep, None, eng)
                    for delta, _ in deltas:
                        if stream:
                            lp = text_logprobs(c, start, c.sent_lp, len(echo))
                            yield chunk(dict(index=c.index, text=delta["content"], logprobs=lp, finish_reason=None))
                            start = c.sent_lp
                    if c.stats is not None:
                        remaining -= 1
                        fr = c.result["finish_reason"]
                        if stream:
                            yield chunk(dict(index=c.index, text="", logprobs=None, finish_reason=fr),
                                        remaining == 0 and mode == "inline")
                        else:
                            c.result = dict(index=c.index, text=echo + c.sp.content, finish_reason=fr,
                                            logprobs=text_logprobs(c, 0, len(c.lps), len(echo)))
            if stream:
                if mode == "separate":
                    yield chunk(None, True)
                yield "data: [DONE]\n\n"
        except EngineFailure as exc:
            if not stream:
                raise
            yield "data: " + json.dumps({"error": ef.api_error(str(exc))[1]}) + "\n\n"

    async def release():
        for c in choices:
            if c.stats is None and not c.stopped:
                eng.cancel(c.eid)

    if stream:
        return ef.OwnedEventStream(events(), release)
    try:
        await ef.while_connected(getattr(request, "receive", None), _drain(events()))
    except EngineFailure as exc:
        return ef.error_response(str(exc))
    except ef.ClientGone:
        return Response(status_code=499)
    finally:
        await release()
    return dict(meta, choices=[c.result for c in choices], usage=usage(choices))
