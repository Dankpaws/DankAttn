"""Unit and integration tests for DankAttn API & Client Parity features.

Run with:
  python3 -m unittest tests/test_api_parity.py -v
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import struct
import sys
import threading
import unittest
import uuid

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ROOT, "server"))

from fastapi import FastAPI, Request

import engine_frontend as ef
import anthropic_compat as ac
import responses_compat as rc


class _ASGIResp:
    def __init__(self, status_code: int, body: bytes):
        self.status_code = status_code
        self.content = body
        self.text = body.decode("utf-8", "replace")

    def json(self):
        return json.loads(self.text)


class TestClient:
    """Zero-dependency synchronous ASGI test client (no httpx required)."""

    def __init__(self, app):
        self.app = app

    def post(self, path: str, json: dict):
        return asyncio.run(self._call("POST", path, json))

    async def _call(self, method: str, path: str, payload: dict | bytes):
        import json as _json
        raw = payload if isinstance(payload, bytes) else _json.dumps(payload, ensure_ascii=False).encode("utf-8")
        sent = [False]
        status = [500]
        chunks = []

        done_ev = asyncio.Event()

        async def receive():
            if not sent[0]:
                sent[0] = True
                return {"type": "http.request", "body": raw, "more_body": False}
            await done_ev.wait()
            return {"type": "http.disconnect"}

        async def send(msg):
            if msg["type"] == "http.response.start":
                status[0] = msg["status"]
            elif msg["type"] == "http.response.body":
                chunks.append(msg.get("body", b""))
                if not msg.get("more_body", False):
                    done_ev.set()

        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
            "method": method, "scheme": "http", "path": path, "raw_path": path.encode("ascii"),
            "query_string": b"", "root_path": "", "server": ("127.0.0.1", 80), "client": ("127.0.0.1", 12345),
            "headers": [
                (b"host", b"127.0.0.1"),
                (b"content-type", b"application/json"),
                (b"content-length", str(len(raw)).encode("ascii")),
            ],
        }
        await self.app(scope, receive, send)
        return _ASGIResp(status[0], b"".join(chunks))


# ── Fake Tokenizer & Engine for isolated HTTP tests ──────────────────────────

class _Enc:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    """Byte-level reversible tokenizer for deterministic tests."""

    def encode(self, text: str, add_special_tokens: bool = False):
        return _Enc(list(text.encode("utf-8")))

    def decode(self, ids, skip_special_tokens: bool = False):
        return bytes(i & 0xFF for i in ids).decode("utf-8", "replace")

    def get_vocab_size(self, with_added_tokens: bool = True):
        return 256


class FakeEngineProc:
    """Minimal EngineProc double that emits a scripted token sequence per request."""

    def __init__(self, tok: FakeTokenizer, script_fn):
        self.tok = tok
        self.script_fn = script_fn
        self.default_stops = []
        self.state = {"state": "up", "restarts": 0, "pid": 1234, "since": 0.0, "idle_unload_s": 0.0}
        self.load = {"instance": "fake", "running": 0, "waiting": 0, "decode": 0, "prefill": 0, "prefill_us": 0}
        self.metrics = {
            "requests_total": 0, "requests_errors": 0,
            "prompt_tokens_total": 0, "reused_prompt_tokens_total": 0,
            "generated_tokens_total": 0, "spec_rounds_total": 0, "accepted_drafts_total": 0,
            "prefill_ms_total": 0.0, "wall_ms_total": 0.0,
            "last_decode_tps": 0.0, "last_prefill_tps": 0.0,
            "requests_resumed_total": 0,
        }
        self.load_lock = threading.Lock()
        self.submitted = []
        self._rid = 0

    submit_async = ef.EngineProc.submit_async

    def ensure_awake(self, timeout=60.0):
        return

    def metered(self, cb):
        return cb

    def cancel(self, rid):
        pass

    def submit(self, ids, max_new, spec, temp, top_p, top_k, seed, cb, **kwargs):
        self._rid += 1
        rid = self._rid
        self.submitted.append(dict(rid=rid, ids=list(ids), max_new=max_new, seed=seed, **kwargs))
        text, reused = self.script_fn(rid, ids, seed, kwargs)
        out_ids = self.tok.encode(text).ids[:max_new]
        for t in out_ids:
            cb(t)
        cb(dict(
            reused=reused, prompt=len(ids), generated=len(out_ids),
            rounds=1, accepted=0, length=(len(out_ids) >= max_new),
            prefill_ms=1.5, wall_ms=10.0,
        ))
        return rid


TOOL_RE = re.compile(r"<tool_call:opensource>\s*([^<\s]+)\s*(.*?)</tool_call:opensource>", re.S)
PARAM_RE = re.compile(r"<arg_key:opensource>(.*?)</arg_key:opensource>\s*<arg_value:opensource>(.*?)</arg_value:opensource>", re.S)
CALLS_RE = re.compile(r"<tool_calls:opensource>.*?(</tool_calls:opensource>|$)", re.S)


def _hy4_parse_tools(text, enabled=True):
    calls = []
    if not enabled:
        return text.strip(), calls
    for m in TOOL_RE.finditer(text):
        a = {}
        for p in PARAM_RE.finditer(m.group(2)):
            k, v = p.group(1).strip(), p.group(2)
            try:
                a[k] = json.loads(v)
            except Exception:
                a[k] = v
        calls.append({"id": "call_ref", "type": "function",
                      "function": {"name": m.group(1), "arguments": json.dumps(a, ensure_ascii=False)}})
    content = CALLS_RE.sub("", text).strip() if calls else text.strip()
    return content, calls


def _build_test_app(script_fn):
    tok = FakeTokenizer()
    eng = FakeEngineProc(tok, script_fn)
    app = FastAPI()

    def render(body):
        msgs = ef.normalize_messages(body)
        eff_tools, _, _, _ = ef.effective_tools(body)
        parts = [f"[{m['role']}]{m.get('content', '')}" for m in msgs]
        if eff_tools:
            parts.append("[tools]" + ",".join((t.get("function") or {}).get("name", "") for t in eff_tools))
        return "\n".join(parts)

    ef.register_common_routes(app, eng, "hy4-flash", 262144, lambda: 4, render, tok)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await ef.json_body(request)
        p = ef.parse_chat_params(body)
        prompt = render(body)
        ids = tok.encode(prompt).ids
        _, use_tools, _, _ = ef.effective_tools(body)
        loop = asyncio.get_running_loop()
        lanes = []
        for i in range(p["n"]):
            q: asyncio.Queue = asyncio.Queue()
            cb = eng.metered(lambda item, q_ref=q: loop.call_soon_threadsafe(q_ref.put_nowait, item))
            eid = eng.submit(
                ids, p["max_new"], True, p["temp"], p["top_p"], p["top_k"],
                (p["seed"] + i) & ((1 << 64) - 1), cb,
                penalties=p["penalties"], top_logprobs=p["top_logprobs"],
            )
            sp = ef.Splitter(tok, False, "</think:opensource>", ())
            lanes.append((eid, q, sp))
        return await ef.run_chat_completion_n(
            request, body, eng, lanes,
            rid="chatcmpl-test", created=1700000000, model_id="hy4-flash",
            max_new=p["max_new"], stop_strs=p["stop_strs"],
            parse_tools_for_sp=lambda sp_i: _hy4_parse_tools(sp_i.content, use_tools),
            use_tools=use_tools, tool_start="<tool_calls:opensource>", tool_strip_re=CALLS_RE,
            tool_stream_parser_factory=ef.Hy4StreamToolParser,
            stream_usage_mode=p["stream_usage_mode"],
        )

    return app, eng


# ── Tests ────────────────────────────────────────────────────────────────────

class TestEngineDelivery(unittest.IsolatedAsyncioTestCase):
    async def test_disconnect_during_prefill_and_stream_handoff(self):
        from parallel_2d import register_2d_routes

        async def exercise(path, payload, lanes, version, stream, after_first):
            app, eng = _build_test_app(None)
            if path in ("/v1/infill", "/v1/parallel"):
                register_2d_routes(app, eng, eng.tok, lambda _: ([1], False), lambda: 1, lambda: 2, "test")
            ef.install_security_middleware(app)
            loop = asyncio.get_running_loop()
            disconnected = asyncio.Event()
            cancelled = []
            eng.cancel = cancelled.append

            def submit(ids, limit, spec, t, p, k, seed, cb, **opts):
                eng._rid += 1
                if after_first:
                    cb(ord("Y"))
                elif eng._rid == lanes:
                    loop.call_soon_threadsafe(disconnected.set)
                return eng._rid  # Hold the request open until cancelled.

            eng.submit = submit
            data = json.dumps(dict(payload, stream=stream)).encode()
            body = [{"type": "http.request", "body": data, "more_body": False}]
            reading = False

            async def receive():
                nonlocal reading
                self.assertFalse(reading, "two concurrent ASGI receive owners")
                if body:
                    return body.pop()
                reading = True
                try:
                    await disconnected.wait()
                    return {"type": "http.disconnect"}
                finally:
                    reading = False

            async def send(event):
                if after_first and event["type"] == "http.response.body" and event.get("body"):
                    disconnected.set()

            scope = dict(type="http", asgi=dict(version="3.0", spec_version=version), http_version="1.1",
                         method="POST", path=path, query_string=b"", scheme="http",
                         headers=[(b"host", b"127.0.0.1"), (b"content-type", b"application/json")])
            await asyncio.wait_for(app(scope, receive, send), 2)
            self.assertTrue(disconnected.is_set())
            self.assertCountEqual(cancelled, range(1, lanes + 1))
            self.assertFalse(reading)

        messages = [dict(role="user", content="hello")]
        routes = [("/v1/chat/completions", dict(messages=messages, n=2), 2),
                  ("/v1/completions", dict(prompt="hi", n=2), 2),
                  ("/v1/messages", dict(messages=messages, max_tokens=8), 1),
                  ("/v1/responses", dict(input="hi"), 1),
                  ("/v1/infill", dict(code="[[EDIT:a]]+[[EDIT:b]]"), 2),
                  ("/v1/parallel", dict(prompt="hi", regions=[dict(id="a"), dict(id="b")]), 2)]
        for version in ("2.3", "2.4"):
            for path, payload, lanes in routes:
                for stream, after in ((False, False), (True, False), (True, True)):
                    with self.subTest(version=version, path=path, stream=stream, after_first=after):
                        await exercise(path, payload, lanes, version, stream, after)
            # A streaming request can wait for a nonstreaming skeleton before its first event.
            await exercise("/v1/parallel", dict(prompt="plan"), 1, version, True, False)

    async def test_already_buffered_result_skips_receive(self):
        from unittest.mock import AsyncMock
        receive = AsyncMock(return_value={"type": "http.disconnect"})
        q = asyncio.Queue()
        q.put_nowait("ready")
        self.assertEqual(await ef.while_connected(receive, q.get()), "ready")
        receive.assert_not_awaited()

    async def test_cancel_during_first_receive_handoff(self):
        closed = asyncio.Event()

        async def work():
            try:
                await asyncio.Event().wait()
            finally:
                closed.set()

        task = asyncio.create_task(ef.while_connected(asyncio.Event().wait, work()))
        asyncio.get_running_loop().call_soon(task.cancel)
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(closed.is_set())

    async def test_first_token_and_disconnect_in_same_turn(self):
        from unittest.mock import Mock
        q = asyncio.Queue()

        async def receive():
            q.put_nowait(ord("Y"))
            return {"type": "http.disconnect"}

        request = Request({"type": "http"}, receive=receive)
        eng = Mock()
        response = await ef.run_chat_completion_n(
            request, {"stream": True}, eng, [(11, q, ef.Splitter(FakeTokenizer(), False, "", ()))],
            rid="test", created=0, model_id="test", max_new=8, stop_strs=[],
            parse_tools_for_sp=None, use_tools=False)
        self.assertEqual(response.status_code, 499)
        eng.cancel.assert_called_once_with(11)

    async def test_busy_lanes_still_poll_disconnect(self):
        from completion import Choice, records
        from unittest.mock import AsyncMock, patch
        from types import SimpleNamespace
        lanes = [Choice(i, i, asyncio.Queue(), None, None) for i in range(2)]
        for lane in lanes:
            lane.queue.put_nowait(1)
        request = SimpleNamespace(is_disconnected=AsyncMock(return_value=True))
        loop = asyncio.get_running_loop()
        with patch.object(loop, "time", side_effect=iter(range(1000)).__next__):
            with self.assertRaises(ef.ClientGone):
                await anext(records(request, lanes))
        request.is_disconnected.assert_awaited_once()

    def test_stop_lookback_channel_boundaries_and_eof(self):
        from completion import Choice
        from nemochonk_chat import Reply

        class Tok(FakeTokenizer):
            def special(self, name):
                return {"[THINK]": 256, "[/THINK]": 257, "</s>": 258, "[TOOL_CALLS]": 259, "[ARGS]": 260}[name]

        sp = Reply(Tok())
        c = Choice(0, 1, None, sp, None)
        deltas = []
        for token in [65, 256, 82, 257, 66, 195]:
            deltas.extend(c.token(token, ["END"], 2, None, None))
        c.stats = dict(generated=6)
        deltas.extend(c.finish(lambda s: (s.content, []), False, 10, None, None, False))
        self.assertEqual([d for d, lp in deltas], [{"content": "A"}, {"reasoning_content": "R"}, {"content": "B�"}])

    async def test_blocked_cancel_writer_leaves_loop_free(self):
        from unittest.mock import Mock
        eng = ef.EngineProc.__new__(ef.EngineProc)
        eng.streams_lock, eng.write_lock = threading.Lock(), threading.Lock()
        eng.streams, eng.reqs, eng.pending = {1: Mock()}, {1: {}}, []
        eng._foreground_rids = None
        eng.engine = Mock()
        flushed = threading.Event()
        eng.engine.stdin.flush.side_effect = flushed.set
        eng.write_lock.acquire()
        watchdog = threading.Timer(2, eng.write_lock.release)
        watchdog.start()
        try:
            eng.cancel(1)
            await asyncio.sleep(0)
            self.assertTrue(eng.reqs[1]["cancelled"])
            eng.engine.stdin.write.assert_not_called()
        finally:
            watchdog.cancel()
            if eng.write_lock.locked():
                eng.write_lock.release()
        self.assertTrue(await asyncio.to_thread(flushed.wait, 1))
        eng.engine.stdin.write.assert_called_once_with(struct.pack("<II", 0x5843504F, 1))

    @staticmethod
    async def _wire_body(*chunks, return_raw=False, max_bytes=None):
        from types import SimpleNamespace

        async def stream():
            for chunk in chunks:
                yield chunk

        app = FastAPI()
        if max_bytes is not None:
            app.state.max_body_bytes = max_bytes
        return await ef.json_body(SimpleNamespace(app=app, stream=stream), return_raw=return_raw)

    async def test_wire_schema_precision_and_deep_input(self):
        from json_schema_dfa import exact_dumps
        from completion import check_schema

        parse = self._wire_body

        body = await parse(b'{"input":"test","text":{"format":{"type":"json_schema",'
                           b'"schema":{"minimum":1.00000000000000001}}},"parallel_tool_calls":false}')
        chat = rc.responses_to_chat(body, "test")
        self.assertIs(chat["parallel_tool_calls"], False)
        rf = ef.parse_chat_params(await parse(exact_dumps(chat).encode()))["response_format"]
        self.assertFalse(check_schema("1", rf)[1]["valid"])
        self.assertTrue(check_schema("1.00000000000000001", rf)[1]["valid"])
        del body["text"]["format"]["schema"]
        with self.assertRaises(ValueError):
            rc.responses_to_chat(body, "test")
        deep = "[" * 10000 + "]" * 10000
        self.assertIsNone(await parse(deep.encode()))
        self.assertFalse(check_schema(deep, rf)[1]["valid"])

    async def test_wire_json_depth_counts_every_container(self):
        self.assertIsNotNone(await self._wire_body(b"[" * 256 + b"]" * 256))
        for name, left, right in (("array", "[", "]"), ("object", '{"x":', "}"), ("mixed", '{"x":[', "]}")):
            at_limit = left * (256 // len(right)) + "0" + right * (256 // len(right))
            with self.subTest(name=name):
                self.assertIsNotNone(await self._wire_body(at_limit.encode()))
                for raw in ("[" + at_limit + "]", '{"ignored":' + at_limit + ',"ignored":0}'):
                    self.assertIsNone(await self._wire_body(raw.encode()))

        deep = b'{"prompt":"hello","extra":' + b"[" * 10000 + b"]" * 10000 + b"}"
        self.assertEqual(await self._wire_body(deep[:87], b"", deep[87:], return_raw=True), (None, deep))
        with self.assertRaises(ef.PayloadTooLarge):
            await self._wire_body(deep[:10000], deep[10000:], return_raw=True, max_bytes=len(deep) - 1)

    async def test_wire_integer_options_do_not_round_through_float(self):
        body = await self._wire_body(b'{"seed":18446744073709551615.0,"max_tokens":10e-1}')
        params = ef.parse_chat_params(body)
        self.assertEqual((params["seed"], params["max_new"]), (2**64 - 1, 1))
        for raw in (b'{"seed":1e-400}', b'{"max_tokens":2.00000000000000001}',
                    b'{"top_k":1e400}', b'{"n":1.0000000000000000000001}'):
            with self.assertRaises(ef.BadRequest):
                ef.parse_chat_params(await self._wire_body(raw))

    async def test_wire_json_width_and_quoted_brackets(self):
        code = "if (a > b) { x[b]++; }\n" * 4500
        for suffix in ("", "\\", '"'):
            text = code + suffix
            self.assertEqual(await self._wire_body(json.dumps({"prompt": text}).encode()), {"prompt": text})
            hidden = '{"prompt":' + json.dumps(text) + ',"unused":' + "[" * 256 + "]" * 256 + "}"
            self.assertIsNone(await self._wire_body(hidden.encode()))
        text = ('π[{\\"' * 400) + "\\\\"
        body = {"prompt": text, text: [{str(i): []} for i in range(1000)]}
        for encoding in ("utf-8", "utf-8-sig", "utf-16", "utf-32-be"):
            raw = json.dumps(body, ensure_ascii=False).encode(encoding)
            with self.subTest(encoding=encoding):
                chunks = [raw[i:i+17] for i in range(0, len(raw), 17)]
                self.assertEqual(await self._wire_body(*chunks, return_raw=True), (body, raw))
                deep = ('{"label":"' + "]" * 400 + '","input":' + "[" * 256 + "]" * 256 + "}").encode(encoding)
                self.assertIsNone(await self._wire_body(deep))

    async def test_wire_wide_siblings_do_not_hide_deep_values(self):
        # Count the initial '[' and an empty leaf even when most of the
        # brackets are subscripts inside a quoted code sample.
        sample = b'["' + b"function(x) { y[x]=x; } " * 200 + b'",'
        for space in (b"", b" ", b"\t", b"\n", b"\r"):
            for prefix, suffix in ((b"", b""), (b'{"key":', b"}")):
                with self.subTest(space=space, prefix=prefix):
                    count = 254 - len(suffix)
                    left = sample + prefix + (space + b"[") * count
                    right = b"]" * count + suffix + b"]"
                    self.assertIsNotNone(await self._wire_body(left + b"{}" + right))
                    self.assertIsNone(await self._wire_body(left + b"[{}]" + right))

        # Exercise the sparse scan with adjacent empty and nonempty siblings.
        head = b'{"padding":"' + b"x" * 33000 + b'","tree":'
        for space in (b"", b" ", b"\r\n"):
            for peers in (b"[],", b"[1],", b"[1],[],", b"[1],[2],"):
                with self.subTest(space=space, peers=peers):
                    left = b"[" + peers.replace(b",", b"," + space)
                    tree = left * 254 + b"[]" + b"]" * 254
                    self.assertIsNotNone(await self._wire_body(head + tree + b"}"))
                    hidden = head + b"[" + tree + b'],"tree":0}'
                    self.assertIsNone(await self._wire_body(hidden))
        # Removing all the siblings in one pass still consumes a level.
        wide = b"[" + b"{}," * 2000 + b"0]"
        for depth in (256, 257):
            raw = b"[" * (depth - 2) + wide + b"]" * (depth - 2)
            self.assertEqual(await self._wire_body(raw) is None, depth == 257)

    async def test_wire_escaped_quotes_across_scan_boundaries(self):
        for boundary in (128 * 1024, 256 * 1024):
            for delta in (-1, 0, 1, 2):
                for slashes in range(1, 5):
                    with self.subTest(boundary=boundary, delta=delta, slashes=slashes):
                        prefix = b'{"s":"' + b"[{" * 1000
                        prefix += b"x" * (boundary + delta - slashes - len(prefix))
                        prefix += b"\\" * slashes + b'"'
                        if slashes % 2:
                            prefix += b"}]" * 1000 + b'"'
                        self.assertEqual(prefix[boundary + delta], ord('"'))
                        prefix += b',"data":'
                        valid = prefix + b"[" * 255 + b"]" * 255 + b"}"
                        self.assertEqual(await self._wire_body(valid), json.loads(valid))
                        hidden = prefix + b"[" * 256 + b"]" * 256 + b',"data":null}'
                        self.assertIsNone(await self._wire_body(hidden[:boundary], hidden[boundary:]))

    async def test_wire_decoder_compatibility(self):
        from json_schema_dfa import WireFloat

        for suffix in ("", r', "escaped": "\ud800\udc00"', r', "literal": "\\ud800"'):
            text = '{"x":1,"n":-0.00000000000000001E-7,"x":2,"s":"🚲"' + suffix + '}'
            for encoding in ("utf-8", "utf-8-sig", "utf-16-le", "utf-32"):
                raw = text.encode(encoding)
                decoded, forwarded = await self._wire_body(raw[:3], raw[3:], return_raw=True)
                self.assertEqual(forwarded, raw)
                self.assertEqual(list(decoded.items()), list(json.loads(raw).items()))
                self.assertIsInstance(decoded["n"], WireFloat)
                self.assertEqual(decoded["n"].lexeme, "-0.00000000000000001E-7")
        for raw in (b'{"n":-Infinity}', b'{"n":NaN}', b'{"n":1e}', b'[1,]', b'{"a":"\xff"}'):
            self.assertEqual(await self._wire_body(raw, return_raw=True), (None, raw))

    async def test_unpaired_surrogates_rejected_before_tokenization(self):
        app, eng = _build_test_app(None)
        client = TestClient(app)
        for text in (r'"\ud800"', r'"hi\udfff"', r'"\ud800\ud800"', r'"\udc00\ud800"'):
            for message in ('{"prompt":' + text + '}', '{"prompt":"ok","meta":[{' + text + ':1}]}'):
                for encoding in ("utf-8", "utf-16", "utf-32"):
                    raw = message.encode(encoding)
                    self.assertEqual(await self._wire_body(raw[:4], raw[4:], return_raw=True), (None, raw))
                    res = await client._call("POST", "/v1/completions", raw)
                    self.assertEqual(res.status_code, 400)
                    self.assertEqual(res.json()["error"]["type"], "invalid_request_error")
        self.assertEqual(eng.submitted, [])

    async def test_message_parts_and_tool_names_are_checked(self):
        app, eng = _build_test_app(None)
        client = TestClient(app)
        def body(content):
            return {"messages": [{"role": "user", "content": content}]}

        for value in (None, 1, False, [], {}):
            part = {"type": "text", "text": value}
            for content in ([part], [{"type": "text", "text": "ok"}, part]):
                response = await client._call("POST", "/tokenize", body(content))
                self.assertEqual(response.status_code, 400)
            with self.assertRaises(ef.BadRequest):
                ef.normalize_messages(body([{"type": "image_url"}, part]), keep_vision=True)
        for content in (1, False, {}, [{"type": "text"}]):
            self.assertEqual((await client._call("POST", "/tokenize", body(content))).status_code, 400)
        for name in ([], {}):
            forced = dict(body("hi"), tools=[{"type": "function", "function": {"name": name}}],
                          tool_choice={"type": "function", "function": {"name": "lookup"}})
            self.assertEqual((await client._call("POST", "/tokenize", forced)).status_code, 400)
        text = [{"type": "text", "text": s} for s in ("hi", "", "🐈")]
        self.assertEqual(ef.normalize_messages(body(text)), body("hi🐈")["messages"])
        self.assertEqual(eng.submitted, [])

    async def test_wire_depth_rejects_ignored_fields_before_submission(self):
        app, eng = _build_test_app(None)
        value = 0
        for _ in range(256):
            value = [value]
        response = await TestClient(app)._call("POST", "/v1/completions", {"prompt": "hi", "extra": value})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(eng.submitted, [])

    def test_complex_schema_rejected_at_admission(self):
        schema = {"allOf": [{"type": "integer"} for _ in range(2100)]}
        with self.assertRaisesRegex(ef.BadRequest, "schema too complex"):
            ef.parse_chat_params({"response_format": {"type": "json_schema", "json_schema": {"schema": schema}}})

    async def test_cancel_during_second_choice(self):
        app, eng = _build_test_app(None)
        loop = asyncio.get_running_loop()
        entered, late_cancel = asyncio.Event(), asyncio.Event()
        release = threading.Event()
        cancelled = []

        def submit(*args, **kw):
            eng._rid += 1
            if eng._rid == 2:
                loop.call_soon_threadsafe(entered.set)
                assert release.wait(5)
            return eng._rid

        def cancel(rid):
            cancelled.append(rid)
            if rid == 2:
                loop.call_soon_threadsafe(late_cancel.set)

        eng.submit, eng.cancel = submit, cancel
        req = TestClient(app)._call("POST", "/v1/completions", dict(prompt=[1], n=3))
        task = asyncio.create_task(req)
        try:
            await asyncio.wait_for(entered.wait(), 3)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(cancelled, [1])
        finally:
            release.set()
        await asyncio.wait_for(late_cancel.wait(), 3)
        self.assertEqual(cancelled, [1, 2])
        self.assertEqual(eng._rid, 2)

    async def test_burst_shares_wakeup_and_rearms(self):
        class Loop:
            def __init__(self):
                self.ready = []

            def call_soon_threadsafe(self, fn):
                self.ready.append(fn)

        loop = Loop()
        q = asyncio.Queue()
        send = ef.queue_callback(loop, q)
        watch = ef.Watch(q, None)
        for batch in ([("logprob", 1, -1, []), 1, 2, 3, 4, 5], [6], [{"error": "done"}]):
            for item in batch:
                send(item)
                self.assertEqual(len(loop.ready), 1)
            loop.ready.pop()()
            self.assertEqual([await watch.get() for _ in batch], batch)
            self.assertTrue(q.empty())

    async def test_disconnect_before_buffered_token(self):
        class Request:
            async def is_disconnected(self):
                return True

        q = asyncio.Queue()
        q.put_nowait(42)
        watch = ef.Watch(q, Request())
        watch.at -= 2
        with self.assertRaises(ef.ClientGone):
            await watch.get()


class TestUsageAndStreamOptions(unittest.TestCase):
    def test_sse_text_matches_full_encoder(self):
        for field in ("content", "reasoning_content"):
            for index in (0, 7):
                for text in ("", "  ", 'a"b', "世界🌲", "\r\n\t\x00", "data: [DONE]\n\n"):
                    args = ('id""', 123, 'model"\n', {field: text}, None, None, None, index)
                    self.assertEqual(ef.make_sse_chunk(*args), ef._encode_chunk(*args))

    def test_make_usage_has_cached_tokens(self):
        u = ef.make_usage(
            dict(prompt=1000, reused=850, generated=42, rounds=10, accepted=30, prefill_ms=12.34, wall_ms=99.9),
            n_reasoning=12,
        )
        self.assertEqual(u["prompt_tokens_details"]["cached_tokens"], 850)
        self.assertEqual(u["completion_tokens_details"]["reasoning_tokens"], 12)
        self.assertEqual(u["dankattn"]["reused_prompt_tokens"], 850)

    def test_stream_options_separate_and_none(self):
        app, _ = _build_test_app(lambda rid, ids, seed, kw: ("hello world", 12))
        client = TestClient(app)

        # include_usage=True -> finish chunk has usage=None, trailing chunk has choices=[] and usage
        r = client.post("/v1/chat/completions", json={
            "model": "hy4-flash", "messages": [{"role": "user", "content": "hi"}],
            "stream": True, "stream_options": {"include_usage": True},
        })
        self.assertEqual(r.status_code, 200)
        evs = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ") and line != "data: [DONE]"]
        finish_ev = [e for e in evs if e["choices"] and e["choices"][0]["finish_reason"] == "stop"][0]
        self.assertNotIn("usage", finish_ev)
        self.assertEqual(evs[-1]["choices"], [])
        self.assertEqual(evs[-1]["usage"]["prompt_tokens_details"]["cached_tokens"], 12)

        # include_usage=False -> no usage anywhere
        r2 = client.post("/v1/chat/completions", json={
            "model": "hy4-flash", "messages": [{"role": "user", "content": "hi"}],
            "stream": True, "stream_options": {"include_usage": False},
        })
        evs2 = [json.loads(line[6:]) for line in r2.text.splitlines() if line.startswith("data: ") and line != "data: [DONE]"]
        self.assertTrue(all("usage" not in e for e in evs2))


class TestToolChoice(unittest.TestCase):
    TOOLS = [
        {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "write_file", "parameters": {"type": "object"}}},
    ]

    def test_responses_tools_forward_strict(self):
        from qwen4_grammar import wants_tool_grammar
        schema = {"type": "object", "properties": {"city": {"type": "string"}}}
        flat = {"type": "function", "name": "weather", "parameters": schema, "strict": True}
        nested = {"type": "function", "function": {"name": "legacy", "strict": True, "parameters": schema}}
        body = {"input": "hi", "tools": [flat, {"type": "function", "name": "search"},
                                         {"type": "function", "name": "lookup", "strict": False}, nested]}
        oai = rc.responses_to_chat(body, "qwen4-35b")
        tools = oai["tools"]
        self.assertEqual(tools[0]["function"], {"name": "weather", "description": "",
                                                 "parameters": schema, "strict": True})
        self.assertEqual(tools[3], nested)
        self.assertTrue(wants_tool_grammar(oai, tools[:1], "auto"))
        self.assertFalse(wants_tool_grammar(oai, tools[1:3], "auto"))

    def test_effective_tools_modes(self):
        t, u, m, fn = ef.effective_tools({"tools": self.TOOLS, "tool_choice": "none"})
        self.assertIsNone(t)
        self.assertFalse(u)
        self.assertEqual(m, "none")

        t, u, m, fn = ef.effective_tools({
            "tools": self.TOOLS,
            "tool_choice": {"type": "function", "function": {"name": "write_file"}},
        })
        self.assertTrue(u)
        self.assertEqual(len(t), 1)
        self.assertEqual(t[0]["function"]["name"], "write_file")
        self.assertEqual(fn, "write_file")

        with self.assertRaises(ef.BadRequest):
            ef.effective_tools({"tools": self.TOOLS, "tool_choice": {"type": "function", "function": {"name": "nope"}}})

        with self.assertRaises(ef.BadRequest):
            ef.effective_tools({"tool_choice": "required"})

    def test_anthropic_tools_forward_strict(self):
        schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
        body = {"max_tokens": 16, "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"name": "weather", "input_schema": schema, "strict": True},
                          {"name": "search", "input_schema": schema},
                          {"name": "lookup", "input_schema": schema, "strict": False}]}
        oai = ac.anthropic_to_openai(body, "qwen4-35b")
        fns = [t["function"] for t in oai["tools"]]
        self.assertEqual(fns[0], {"name": "weather", "description": "", "parameters": schema, "strict": True})
        self.assertNotIn("strict", fns[1])  # absent or false: the tool stays non-strict, as before
        self.assertNotIn("strict", fns[2])
        from qwen4_grammar import wants_tool_grammar  # tool_choice auto: only the strict tool turns the grammar on
        self.assertTrue(wants_tool_grammar(oai, oai["tools"], "auto"))
        self.assertFalse(wants_tool_grammar(oai, oai["tools"][1:], "auto"))

    def test_normalize_messages_injects_tool_choice_hint(self):
        msgs = ef.normalize_messages({
            "messages": [{"role": "user", "content": "hi"}],
            "tools": self.TOOLS,
            "tool_choice": {"type": "function", "function": {"name": "read_file"}},
        })
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn("read_file", msgs[0]["content"])


class TestHy4StreamToolParser(unittest.TestCase):
    def _assemble(self, deltas):
        by_idx = {}
        for d in deltas:
            idx = d["index"]
            rec = by_idx.setdefault(idx, {"id": None, "name": None, "arguments": ""})
            if "id" in d:
                rec["id"] = d["id"]
            fn = d.get("function") or {}
            if "name" in fn:
                rec["name"] = fn["name"]
            if "arguments" in fn:
                rec["arguments"] += fn["arguments"]
        return [by_idx[i] for i in sorted(by_idx)]

    def test_char_by_char_parity_with_parse_tools(self):
        xml = (
            "<tool_calls:opensource>\n"
            "<tool_call:opensource>write_file\n"
            "<arg_key:opensource>path</arg_key:opensource>"
            "<arg_value:opensource>/tmp/hello.py</arg_value:opensource>\n"
            "<arg_key:opensource>content</arg_key:opensource>"
            "<arg_value:opensource>def greet(name):\n    print(\"hello\\n\" + name)\n</arg_value:opensource>\n"
            "<arg_key:opensource>line</arg_key:opensource>"
            "<arg_value:opensource>42</arg_value:opensource>\n"
            "<arg_key:opensource>overwrite</arg_key:opensource>"
            "<arg_value:opensource>true</arg_value:opensource>\n"
            "<arg_key:opensource>meta</arg_key:opensource>"
            "<arg_value:opensource>{\"tags\": [\"a\", \"b\"], \"n\": null}</arg_value:opensource>\n"
            "</tool_call:opensource>\n"
            "<tool_call:opensource>get_time</tool_call:opensource>\n"
            "</tool_calls:opensource>"
        )
        p = ef.Hy4StreamToolParser()
        deltas = []
        streamed_chunks_before_close = 0
        for ch in xml:
            ds = p.feed(ch)
            deltas.extend(ds)
            if p.state == "val" and p.val_mode == "stream_str" and ds:
                streamed_chunks_before_close += 1
        deltas.extend(p.finish())

        # Verify large string argument actually streamed live before </arg_value:opensource>!
        self.assertGreater(streamed_chunks_before_close, 10)

        got = self._assemble(deltas)
        _, ref = _hy4_parse_tools(xml, enabled=True)
        self.assertEqual(len(got), len(ref))
        for g, r in zip(got, ref):
            self.assertEqual(g["name"], r["function"]["name"])
            self.assertEqual(json.loads(g["arguments"]), json.loads(r["function"]["arguments"]))

    def test_string_starting_with_true_prefix_streams_safely(self):
        xml = (
            "<tool_calls:opensource><tool_call:opensource>run\n"
            "<arg_key:opensource>cmd</arg_key:opensource>"
            "<arg_value:opensource>true && echo \"ok\"</arg_value:opensource>"
            "</tool_call:opensource></tool_calls:opensource>"
        )
        p = ef.Hy4StreamToolParser()
        deltas = []
        for ch in xml:
            deltas.extend(p.feed(ch))
        deltas.extend(p.finish())
        got = self._assemble(deltas)
        self.assertEqual(json.loads(got[0]["arguments"]), {"cmd": 'true && echo "ok"'})

    def test_hy4_tool_eof_and_truncation(self):
        opening = "<tool_calls:opensource>"
        call = ("<tool_call:opensource>lookup\n<arg_key:opensource>city</arg_key:opensource>"
                "<arg_value:opensource>Paris</arg_value:opensource></tool_call:opensource>")
        xml = opening + call + call + "</tool_calls:opensource>"
        for cut in range(len(opening), len(xml)):
            parser = ef.Hy4StreamToolParser()
            parser.feed(xml[:cut])
            with self.assertRaises(ef.ToolCallError, msg=cut):
                parser.finish()
        for n in (1, 2):
            for cut in (len(opening) + 3, xml.index("Paris") + 3, xml.rindex("Paris") + 3, len(xml)-1):
                text = "intro" + xml[:cut]
                app, _ = _build_test_app(lambda *args: (text, 0))
                client = TestClient(app)
                body = dict(messages=[dict(role="user", content="go")], max_tokens=len(text), n=n,
                            tools=[dict(type="function", function=dict(name="lookup", parameters={"type":"object"}))])
                url = "/v1/chat/completions"
                choices = client.post(url, json=body).json()["choices"]
                self.assertEqual(len(choices), n)
                for choice in choices:
                    self.assertEqual(choice["finish_reason"], "length")
                    self.assertEqual(choice["message"], {"role":"assistant", "content":"intro"})
                stream = client.post(url, json=dict(body, stream=True)).text
                chunks = [json.loads(line[6:])["choices"][0] for line in stream.splitlines()
                          if line.startswith("data: ") and line != "data: [DONE]"]
                self.assertEqual([c["finish_reason"] for c in chunks if c["finish_reason"]], ["length"]*n)
                error = client.post(url, json=dict(body, max_tokens=len(text)+1))
                self.assertEqual(error.json()["error"]["code"], "incomplete_tool_call")
                failed = client.post(url, json=dict(body, stream=True, max_tokens=len(text)+1)).text
                self.assertIn("incomplete_tool_call", failed)
                self.assertNotIn("[DONE]", failed)

    def test_streaming_http_with_prefix_text_and_tool_calls(self):
        xml = (
            "Let me check that file."
            "<tool_calls:opensource><tool_call:opensource>read_file\n"
            "<arg_key:opensource>path</arg_key:opensource>"
            "<arg_value:opensource>README.md</arg_value:opensource>"
            "</tool_call:opensource></tool_calls:opensource>"
        )
        app, _ = _build_test_app(lambda rid, ids, seed, kw: (xml, 5))
        client = TestClient(app)
        r = client.post("/v1/chat/completions", json={
            "model": "hy4-flash",
            "messages": [{"role": "user", "content": "read readme"}],
            "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
            "stream": True,
        })
        self.assertEqual(r.status_code, 200)
        evs = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ") and line != "data: [DONE]"]
        content_acc = "".join((e["choices"][0]["delta"].get("content") or "") for e in evs if e["choices"])
        self.assertEqual(content_acc, "Let me check that file.")
        tc_deltas = [tc for e in evs if e["choices"] for tc in (e["choices"][0]["delta"].get("tool_calls") or [])]
        self.assertGreaterEqual(len(tc_deltas), 2)
        args_acc = "".join((d.get("function") or {}).get("arguments", "") for d in tc_deltas)
        self.assertEqual(json.loads(args_acc), {"path": "README.md"})
        finish_reasons = [e["choices"][0]["finish_reason"] for e in evs if e["choices"] and e["choices"][0]["finish_reason"]]
        self.assertEqual(finish_reasons, ["tool_calls"])


class TestMultiChoiceAndEndpoints(unittest.TestCase):
    def test_chat_n_greater_than_one(self):
        app, _ = _build_test_app(lambda rid, ids, seed, kw: (f"ans-{seed % 10}", 4))
        client = TestClient(app)
        r = client.post("/v1/chat/completions", json={
            "model": "hy4-flash", "messages": [{"role": "user", "content": "hi"}],
            "n": 3, "seed": 10,
        })
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(len(data["choices"]), 3)
        self.assertEqual([c["index"] for c in data["choices"]], [0, 1, 2])
        self.assertEqual([c["message"]["content"] for c in data["choices"]], ["ans-0", "ans-1", "ans-2"])

    def test_completions_token_ids_bounded_by_vocab(self):
        seen = []
        app, _ = _build_test_app(lambda rid, ids, seed, kw: (seen.append(list(ids)) or "ok", 0))
        client = TestClient(app)
        for prompt in ([4294967295], [256], [104, 300], [-1], [[104, 256]]):
            r = client.post("/v1/completions", json={"model": "hy4-flash", "prompt": prompt, "max_tokens": 4})
            self.assertEqual(r.status_code, 400, prompt)
            self.assertIn("[0, 256)", r.json()["error"]["message"])
        self.assertEqual(seen, [], "an out-of-vocabulary prompt reached the engine")
        for prompt in ([104, 105], [[0, 255]]):
            r = client.post("/v1/completions", json={"model": "hy4-flash", "prompt": prompt, "max_tokens": 4})
            self.assertEqual(r.status_code, 200, prompt)
        self.assertEqual(seen, [[104, 105], [0, 255]])

    def test_completions_endpoint_non_stream_and_stream(self):
        app, _ = _build_test_app(lambda rid, ids, seed, kw: (" world!", 3))
        client = TestClient(app)
        r = client.post("/v1/completions", json={
            "model": "hy4-flash", "prompt": "hello", "max_tokens": 16, "echo": True,
        })
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertEqual(d["object"], "text_completion")
        self.assertEqual(d["choices"][0]["text"], "hello world!")
        self.assertEqual(d["usage"]["prompt_tokens_details"]["cached_tokens"], 3)

        rs = client.post("/v1/completions", json={
            "model": "hy4-flash", "prompt": "hello", "max_tokens": 16,
            "stream": True, "stream_options": {"include_usage": True},
        })
        self.assertEqual(rs.status_code, 200)
        evs = [json.loads(line[6:]) for line in rs.text.splitlines() if line.startswith("data: ") and line != "data: [DONE]"]
        txt = "".join(e["choices"][0]["text"] for e in evs if e["choices"])
        self.assertEqual(txt, " world!")
        self.assertEqual(evs[-1]["choices"], [])
        self.assertEqual(evs[-1]["usage"]["prompt_tokens_details"]["cached_tokens"], 3)

    def test_unicode_sse_and_out_of_range_numbers(self):
        text = "a\u2028b\u0085c\u2029d"
        app, _ = _build_test_app(lambda *args: (text, 0))
        client = TestClient(app)
        for url, body, kind in [
            ("/v1/responses", {"input": "hi"}, "response.output_text.delta"),
            ("/v1/messages", dict(messages=[dict(role="user", content="hi")], max_tokens=32),
             "content_block_delta"),
        ]:
            res = client.post(url, json=dict(body, stream=True))
            events = [json.loads(line[6:]) for line in res.text.split("\n") if line.startswith("data: ")]
            parts = [e["delta"] for e in events if e["type"] == kind]
            self.assertEqual("".join(d if isinstance(d, str) else d["text"] for d in parts), text)
        for value in [10**400, "inf", "-inf", "NaN"]:
            with self.assertRaises(ef.BadRequest):
                ef.parse_chat_params({"temperature": value})

    def test_truncated_items_and_repeated_reasoning(self):
        for msg, expected in [
            (dict(reasoning_content="R"), ["incomplete"]),
            (dict(reasoning_content="R", content="A"), ["completed", "incomplete"]),
            (dict(content="A"), ["incomplete"]),
        ]:
            out = rc.chat_to_responses(dict(choices=[dict(message=msg, finish_reason="length")]), "m")
            self.assertEqual([item["status"] for item in out["output"]], expected)

        app = FastAPI()

        @app.post("/v1/chat/completions")
        async def chat(request: Request):
            async def chunks():
                for key, text in [("reasoning_content", "R1"), ("content", "A"), ("reasoning_content", "R2")]:
                    yield "data: " + json.dumps(dict(choices=[dict(delta={key: text})])) + "\n\n"
                yield 'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n'
            return rc.StreamingResponse(chunks())

        rc.register_responses_routes(app, "m", Request.json, None, ValueError)
        res = TestClient(app).post("/v1/responses", json=dict(input="hi", stream=True))
        events = TestCompletionEdges.events(res)
        items = events[-1]["response"]["output"]
        self.assertEqual(items, [e["item"] for e in events if e["type"] == "response.output_item.done"])
        self.assertEqual([i["status"] for i in items], ["completed", "completed", "incomplete"])
        self.assertEqual(items[-1]["summary"][0]["text"], "R2")
        self.assertEqual(events[-1]["response"]["output_text"], "A")

    def test_responses_truncated_function(self):
        fragment = ("<tool_calls:opensource><tool_call:opensource>lookup\n"
                    "<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Par")
        app, _ = _build_test_app(lambda *args: (fragment, 0))
        res = TestClient(app).post("/v1/responses", json=dict(
            input="hi", stream=True, max_output_tokens=len(fragment),
            tools=[dict(type="function", name="lookup", parameters={"type": "object"})]))
        events = [json.loads(line[6:]) for line in res.text.split("\n") if line.startswith("data: ")]
        self.assertEqual(events[-1]["type"], "response.incomplete")
        self.assertNotIn("response.function_call_arguments.done", [e["type"] for e in events])
        self.assertEqual(events[-1]["response"]["output"][-1]["status"], "incomplete")

    def test_responses_endpoint_non_stream_and_stream(self):
        xml = (
            "<tool_calls:opensource><tool_call:opensource>get_weather\n"
            "<arg_key:opensource>city</arg_key:opensource>"
            "<arg_value:opensource>Paris</arg_value:opensource>"
            "</tool_call:opensource></tool_calls:opensource>"
        )
        app, _ = _build_test_app(lambda rid, ids, seed, kw: (xml, 9))
        client = TestClient(app)
        tools = [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}]

        # Non-streaming
        r = client.post("/v1/responses", json={
            "model": "hy4-flash", "input": "weather in paris", "tools": tools,
        })
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertEqual(d["object"], "response")
        self.assertEqual(d["status"], "completed")
        self.assertEqual(d["usage"]["input_tokens_details"]["cached_tokens"], 9)
        fcs = [it for it in d["output"] if it["type"] == "function_call"]
        self.assertEqual(len(fcs), 1)
        self.assertEqual(fcs[0]["name"], "get_weather")
        self.assertEqual(json.loads(fcs[0]["arguments"]), {"city": "Paris"})

        # Streaming
        rs = client.post("/v1/responses", json={
            "model": "hy4-flash", "input": "weather in paris", "tools": tools, "stream": True,
        })
        self.assertEqual(rs.status_code, 200)
        events = []
        for line in rs.text.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
        types = [e["type"] for e in events]
        self.assertIn("response.created", types)
        self.assertIn("response.function_call_arguments.delta", types)
        self.assertIn("response.completed", types)
        comp = [e for e in events if e["type"] == "response.completed"][0]
        self.assertEqual(comp["response"]["usage"]["input_tokens_details"]["cached_tokens"], 9)

    def test_responses_rejects_previous_response_id(self):
        app, eng = _build_test_app(lambda rid, ids, seed, kw: ("unused", 0))
        client = TestClient(app)
        r = client.post("/v1/responses", json={
            "model": "hy4-flash", "input": "and then?", "previous_response_id": "resp_abc123",
        })
        self.assertEqual(r.status_code, 400)
        err = r.json()["error"]
        self.assertEqual(err["type"], "invalid_request_error")
        self.assertIn("previous_response_id", err["message"])
        # without it the same request still goes through
        r2 = client.post("/v1/responses", json={"model": "hy4-flash", "input": "and then?"})
        self.assertEqual(r2.status_code, 200)

    def test_completed_tool_with_custom_stop(self):
        xml = "<tool_calls:opensource><tool_call:opensource>f\n</tool_call:opensource></tool_calls:opensource>END"
        app, _ = _build_test_app(lambda *args: (xml, 0))
        client = TestClient(app)
        tools = [dict(type="function", function=dict(name="f", parameters={"type": "object"}))]
        body = dict(messages=[dict(role="user", content="test")], stop="END", tools=tools)
        chat = client.post("/v1/chat/completions", json=body).json()
        self.assertEqual(chat["choices"][0]["finish_reason"], "tool_calls")
        body = dict(input="test", stop="END", tools=tools)
        response = client.post("/v1/responses", json=body).json()
        self.assertEqual(response["output"][-1]["status"], "completed")
        stream = client.post("/v1/responses", json=dict(body, stream=True))
        self.assertIn("response.function_call_arguments.done", stream.text)

    def test_anthropic_stop_and_cache(self):
        app, _ = _build_test_app(lambda *args: ("helloEND", 3))
        client = TestClient(app)
        body = dict(messages=[dict(role="user", content="test")], stop_sequences=["END"], max_tokens=16)
        msg = client.post("/v1/messages", json=body).json()
        stream = client.post("/v1/messages", json=dict(body, stream=True))
        delta = next(json.loads(line[6:]) for line in stream.text.splitlines()
                     if line.startswith("data: ") and '"message_delta"' in line)
        for info in (msg, delta["delta"]):
            self.assertEqual((info["stop_reason"], info["stop_sequence"]), ("stop_sequence", "END"))
        for usage in (msg["usage"], delta["usage"]):
            self.assertEqual(usage["cache_read_input_tokens"], 3)
            self.assertEqual(usage["input_tokens"], len("[user]test") - 3)

    def test_anthropic_exact_tool_arguments(self):
        from decimal import Decimal
        app = FastAPI()

        @app.post("/v1/chat/completions")
        async def chat(request: Request):
            args = '{"id":1.000000000000000001,"nested":[2e400]}'
            call = dict(function=dict(name="find", arguments=args))
            return dict(choices=[dict(message=dict(tool_calls=[call]), finish_reason="tool_calls")])

        ac.register_anthropic_routes(app, "m", None, None, Request.json, None, ValueError)
        res = TestClient(app).post("/v1/messages", json=dict(messages=[dict(role="user", content="test")]))
        self.assertEqual(res.status_code, 200, res.text)
        block = json.loads(res.text, parse_float=Decimal)["content"][0]
        self.assertEqual(block["input"], {"id": Decimal("1.000000000000000001"), "nested": [Decimal("2e400")]})

    def test_anthropic_cached_tokens_and_streaming_tools(self):
        xml = (
            "<tool_calls:opensource><tool_call:opensource>read_file\n"
            "<arg_key:opensource>path</arg_key:opensource>"
            "<arg_value:opensource>src/app.py</arg_value:opensource>"
            "</tool_call:opensource></tool_calls:opensource>"
        )
        app, _ = _build_test_app(lambda rid, ids, seed, kw: (xml, 7))
        client = TestClient(app)
        tools = [{"name": "read_file", "input_schema": {"type": "object"}}]

        r = client.post("/v1/messages", json={
            "model": "hy4-flash", "max_tokens": 512,
            "messages": [{"role": "user", "content": "read"}],
            "tools": tools, "tool_choice": {"type": "tool", "name": "read_file"},
        })
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertEqual(d["usage"]["cache_read_input_tokens"], 7)
        self.assertEqual(d["stop_reason"], "tool_use")

        rs = client.post("/v1/messages", json={
            "model": "hy4-flash", "max_tokens": 512,
            "messages": [{"role": "user", "content": "read"}],
            "tools": tools, "stream": True,
        })
        self.assertEqual(rs.status_code, 200)
        evs = [json.loads(line[6:]) for line in rs.text.splitlines() if line.startswith("data: ")]
        starts = [e for e in evs if e["type"] == "content_block_start" and e["content_block"]["type"] == "tool_use"]
        self.assertEqual(len(starts), 1)
        deltas = [e["delta"]["partial_json"] for e in evs if e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta"]
        self.assertEqual(json.loads("".join(deltas)), {"path": "src/app.py"})
        md = [e for e in evs if e["type"] == "message_delta"][0]
        self.assertEqual(md["usage"]["cache_read_input_tokens"], 7)


class TestCompletionEdges(unittest.TestCase):
    def client(self, events):
        app, eng = _build_test_app(None)
        eng.cancelled = []
        eng.cancel = eng.cancelled.append

        def submit(ids, limit, spec, t, p, k, seed, cb, **kw):
            eng._rid += 1
            for event in events(eng._rid):
                cb(event)
            return eng._rid

        eng.submit = submit
        return TestClient(app), eng

    @staticmethod
    def tokens(text, cached=0):
        for b in text.encode():
            yield ("logprob", b, -1., [(b, -1.)])
            yield b
        yield dict(prompt=10, generated=len(text.encode()), reused=cached, rounds=1, accepted=0,
                   length=False, prefill_ms=3, wall_ms=8)

    @staticmethod
    def events(res):
        return [json.loads(s[6:]) for s in res.text.split("\n") if s.startswith("data: ") and s != "data: [DONE]"]

    def test_cancel_silent_sibling_on_first_error(self):
        for stream in [True, False]:
            client, eng = self.client(lambda rid: [{"error": "engine exited"}] if rid == 1 else [])
            req = client._call("POST", "/v1/completions", dict(prompt="hi", n=2, stream=stream))
            res = asyncio.run(asyncio.wait_for(req, timeout=2))
            self.assertIn("error", res.text)
            self.assertEqual(eng.cancelled, [2])

    def test_reasoning_logprobs(self):
        for close_id in (33, None):
            with self.subTest(close_id=close_id):
                self.check_reasoning_logprobs(close_id)

    def check_reasoning_logprobs(self, close_id):
        from completion import Choice
        sp = ef.Splitter(FakeTokenizer(), True, "!", think_close_id=close_id)
        c = Choice(0, 1, None, sp, None)
        chunks = []
        for t in b"R!AB":
            c.add_logprob(("logprob", t, -1., []))
            chunks.extend(c.token(t, [], 0, None, None))
        self.assertEqual(list(chunks[0][1]), ["reasoning_content"])
        self.assertEqual(c.lp_starts, [0, 1])
        c.stats = dict(length=False, generated=4)
        list(c.finish(lambda s: (s.content, []), False, 10, None, None, True))
        lp = c.result["logprobs"]
        self.assertEqual([e["token"] for e in lp["content"]], ["A", "B"])
        self.assertEqual(lp["reasoning_content"], chunks[0][1]["reasoning_content"])

    def test_offsets_stop_buffer_and_usage(self):
        for text in ("abc", "abcSTOPmore"):
            for first in (1, 8):
                for stream in (False, True):
                    c, _ = self.client(lambda rid: self.tokens(text, first if rid == 1 else 9-first))
                    res = c.post("/v1/completions", json=dict(prompt="1234567890", n=2, echo=True,
                                 stream=stream, stop="STOP", logprobs=1, stream_options={"include_usage": True}))
                    records = self.events(res) if stream else [res.json()]
                    u = records[-1]["usage"]
                    self.assertEqual((u["prompt_tokens_details"]["cached_tokens"], u["dankattn"]["prefill_ms"]), (1, 6))
                    for i in (0, 1):
                        parts = [ch for e in records for ch in e["choices"] if ch["index"] == i]
                        self.assertEqual("".join(ch["text"] for ch in parts), "1234567890abc")
                        probs = [ch["logprobs"] for ch in parts if ch.get("logprobs")]
                        self.assertEqual([t for lp in probs for t in lp["tokens"]], list("abc"))
                        self.assertEqual([x for lp in probs for x in lp["text_offset"]], [10, 11, 12])

    def test_chat_stops_and_json_fences(self):
        url = "/v1/chat/completions"
        body = dict(messages=[dict(role="user", content="hi")])
        c, _ = self.client(lambda _: self.tokens("aSTOP"))
        for stream in (True, False):
            res = c.post(url, json=dict(body, stop="STOP", logprobs=True, stream=stream))
            rows = self.events(res) if stream else [res.json()]
            entries = [lp for e in rows for ch in e["choices"] for lp in (ch.get("logprobs") or {}).get("content", [])]
            self.assertEqual([e["token"] for e in entries], ["a"])
        c, _ = self.client(lambda _: self.tokens('```json\n{"x":1}\n```'))
        body["response_format"] = dict(type="json_object")
        plain = c.post(url, json=body).json()["choices"][0]["message"]["content"]
        events = self.events(c.post(url, json=dict(body, stream=True)))
        self.assertEqual(plain, '{"x":1}')
        self.assertEqual("".join(ch["delta"].get("content", "") for e in events for ch in e["choices"]), plain)


class TestPenaltyBinaryPacking(unittest.TestCase):
    def test_pack_penalties_flag_256(self):
        # Construct an EngineProc without spawning a subprocess
        ep = object.__new__(ef.EngineProc)
        ep.think_end = 0
        ep.think_force = []
        pkt = ep._pack(
            rid=1, ids=[10, 20], max_new=32, flags=256, stops=[],
            temp=0.7, top_p=0.9, top_k=0, seed=42,
            group=None, fpr_suffixes=None, think_budget=0, min_p=None,
            vision_imgs=None, top_logprobs=None,
            penalties=(0.5, 0.25, 1.1, ((100, -5.0), (200, 3.5))),
        )
        # Verify the trailing penalty + logit_bias block matches proto.h layout
        tail_sz = 16 + 2 * 8
        fp, pp, rp, nb = struct.unpack("<fffI", pkt[-tail_sz:-tail_sz + 16])
        self.assertAlmostEqual(fp, 0.5, places=5)
        self.assertAlmostEqual(pp, 0.25, places=5)
        self.assertAlmostEqual(rp, 1.1, places=5)
        self.assertEqual(nb, 2)
        t0, b0, t1, b1 = struct.unpack("<IfIf", pkt[-16:])
        self.assertEqual((t0, t1), (100, 200))
        self.assertAlmostEqual(b0, -5.0, places=5)
        self.assertAlmostEqual(b1, 3.5, places=5)


if __name__ == "__main__":
    unittest.main()
