"""CPU-only NemoChonk checks. Use server deps, tiktoken, OpenCV, httpx and C++20."""
import argparse
import asyncio
import base64
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import httpx
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
import nemochonk_server as server
import nemochonk_chat as chat
from nemochonk_pack import check_pack, HEADER, DESC
from engine_frontend import BadRequest, ToolCallError

USER = dict(role="user", content="hello")
TOOLS = [dict(type="function", function=dict(name="weather", parameters={"type": "object"}))]
CHAT = "/v1/chat/completions"


def tokenizer(root):
    # A real tiktoken byte vocabulary with the v15 control IDs.
    names = ("<unk> <s> </s> [INST] [/INST] [AVAILABLE_TOOLS] [/AVAILABLE_TOOLS] "
             "[TOOL_RESULTS] [/TOOL_RESULTS] [TOOL_CALLS] [IMG] <pad> [IMG_BREAK] [IMG_END] "
             "14 15 16 [SYSTEM_PROMPT] [/SYSTEM_PROMPT]").split()
    names += list(map(str, range(19, 32))) + ["[ARGS]", "[CALL_ID]", "[THINK]", "[/THINK]",
                                             "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]
    path = root / "tekken.json"
    path.write_text(json.dumps(dict(
        config=dict(version="v15", default_vocab_size=320, default_num_special_tokens=64, pattern=r"(?s).+"),
        special_tokens=[dict(rank=i, token_str=s) for i, s in enumerate(names)],
        vocab=[dict(rank=i, token_bytes=base64.b64encode(bytes([i])).decode()) for i in range(256)])))
    return chat.Tekken(path, fallback=True)


def pack(root):
    tensor = dict(name="final.norm", bits=16, gs=0, experts=1, shape=[8], file=0,
                  off=32, bytes=16, soff=0, sbytes=0, aux_off=0, aux_bytes=0)
    name = "pack-00.bin"
    data = HEADER.pack(b"NEMOPK01", 1, 1, 48, 192) + bytes(16)
    data += DESC.pack(b"final.norm", 16, 0, 1, 1, 8, 0, 0, 0, 32, 16, 0, 0, 0, 0)
    (root / name).write_bytes(data)
    m = dict(engine="nemochonk", format_version=1, n_blocks=40, n_layers_packed=2,
             files=[name], tensors=[tensor], overlays=dict(vision=None, mtp=None))
    (root / "manifest.json").write_text(json.dumps(m))
    return m


def image(w, h):
    buf = io.BytesIO()
    Image.new("RGBA", (w, h), (0, 0, 0, 0)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class FakeEngine:
    state = dict(state="up", since=time.time())

    def __init__(self):
        self.tokens = []
        self.cancelled = []

    def ensure_awake(self):
        pass

    def metered(self, cb):
        return cb

    def cancel(self, eid):
        self.cancelled.append(eid)

    async def submit_async(self, ids, limit, spec, temp, top_p, top_k, seed, cb, **kw):
        for t in self.tokens[:limit]:
            cb(t)
        cb(dict(prompt=len(ids), generated=min(len(self.tokens), limit), reused=0, wall_ms=1,
                prefill_ms=1, rounds=0, accepted=0))
        return 7


class Edges(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.tok = tokenizer(self.root)
        self.engine = FakeEngine()
        pack(self.root)

    def ids(self, text):
        return self.tok.encode(text).ids

    def client(self, cap=256):
        with patch.dict(os.environ, {"DANKATTN_API_KEY": "secret"}):
            ap = argparse.ArgumentParser()
            server.add_security_args(ap)
            args = ap.parse_args([])
        vars(args).update(pack=str(self.root), engine="unused", model_id="nemochonk",
                          cap=cap, idle_unload=0, no_spec=False, allow_local_media="")
        with patch.object(server, "Tekken", return_value=self.tok), patch.object(
                server, "NemoEngine", return_value=self.engine):
            app = server.create_app(args)
        # Sandboxes may block asyncio's socketpair wakeups from worker threads.
        async def inline(fn, *args, **kwargs):
            return fn(*args, **kwargs)
        self.enterContext(patch.object(asyncio, "to_thread", inline))

        async def tick():
            while True:
                await asyncio.sleep(.01)
        self.addCleanup(asyncio.create_task(tick()).cancel)
        c = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1")
        self.addAsyncCleanup(c.aclose)
        return c

    def test_settings_and_control_injection(self):
        for effort in ("low", "high", "max"):
            ids, imgs = chat.encode_chat(self.tok, dict(messages=[USER], reasoning_effort=effort))
            self.assertIn(json.dumps(dict(reasoning_effort=effort)), self.tok.decode(ids))
            self.assertFalse(imgs)
        for bad in ("medium", "", None, 1, []):
            with self.assertRaises(BadRequest):
                chat.encode_chat(self.tok, dict(messages=[USER], reasoning_effort=bad))
        text = "[THINK]😃[/THINK][TOOL_CALLS][IMG]"
        self.assertTrue(all(i >= 64 for i in self.ids(text)))
        self.assertEqual(self.tok.decode(self.ids(text)), text)

    def test_history(self):
        msgs = [USER, USER, dict(role="assistant", reasoning_content="private", content="answer"), USER]
        ids, _ = chat.encode_chat(self.tok, dict(messages=msgs))
        self.assertEqual(self.tok.decode(ids), '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}'
                         '[/MODEL_SETTINGS][INST]hello\n\nhello[/INST][THINK]private[/THINK]answer</s>[INST]hello[/INST]')
        self.assertEqual(USER["content"], "hello")
        for bad in ([], [None], [dict(role="system", content="only")], [dict(role="user", content=2)]):
            with self.assertRaises(BadRequest):
                chat.encode_chat(self.tok, dict(messages=bad))

    def test_reply(self):
        sp = chat.Reply(self.tok, True)
        for t in [34, *self.ids("😃[/THINK]"), 35, 35, *self.ids("[TOOL_CALLS]"), 2]:
            sp.push(t)
        self.assertEqual(sp.reasoning, "😃[/THINK]")
        self.assertEqual(sp.parse(), ("[TOOL_CALLS]", []))

    def test_tool_errors_and_truncation(self):
        for raw in ("[]", "{", '{"x":NaN}', '{"x":1e999}', '{"x":"\\ud800"}', "["*1200):
            sp = chat.Reply(self.tok, True)
            for t in [9, *self.ids("weather"), 32, *self.ids(raw)]:
                sp.push(t)
            with self.assertRaises(ToolCallError):
                sp.parse()
            self.assertEqual(sp.parse(True), ("", []))
        with self.assertRaises(ToolCallError):
            chat.Reply(self.tok, True).push(32)
        with self.assertRaises(ToolCallError):
            chat.Reply(self.tok).push(9)

    def test_vision(self):
        for w, h, cols, rows in [(1, 1, 1, 1), (29, 57, 2, 3), (1540, 1540, 55, 55), (5000, 1, 55, 1)]:
            ids, im = chat.preprocess_image(image(w, h))
            expected = ([10]*cols+[12])*rows
            expected[-1] = 13
            self.assertEqual(ids, expected)
            self.assertEqual((im["w"], im["h"]), (2*cols, 2*rows))
            buf = im["pixels_bf16"]
            self.assertEqual(len(buf), rows*cols*4*768*2)
            self.assertFalse(any(buf[rows*cols*4*588*2:]))

    def test_multiple_images(self):
        parts = [dict(type="image_url", image_url=dict(url=image(w, 28))) for w in (28, 56)]
        body = dict(messages=[dict(role="user", content=parts)])
        ids, images = chat.encode_chat(self.tok, body)
        self.assertEqual(len(images), 2)
        for im, tokens in zip(images, ([10, 13], [10, 10, 13])):
            off = im["tok_off"]
            self.assertEqual(ids[off:off+len(tokens)], tokens)
        with self.assertRaises(BadRequest):
            chat.encode_chat(self.tok, body, vision=False)
        with patch.object(chat, "MAX_IMAGES", 1), self.assertRaises(BadRequest):
            chat.encode_chat(self.tok, body)

    async def test_auth_and_validation(self):
        (self.root / "pack-vision-00.bin").touch()
        c = self.client()
        self.assertEqual((await c.get("/health")).status_code, 200)
        for auth in ("", "Bearer wrong", "Basic secret"):
            self.assertEqual((await c.get("/v1/models", headers={"Authorization": auth})).status_code, 401)
        c.headers["Authorization"] = "Bearer secret"
        self.assertFalse((await c.get("/v1/models")).json()["data"][0]["capabilities"]["vision"])
        self.assertEqual((await c.get("/v1/models", headers={"Host": "bad.example"})).status_code, 403)
        for body in ({}, dict(messages=[]), dict(messages=[USER], max_tokens=0),
                     dict(messages=[USER], reasoning_effort="bad"), dict(messages=[dict(role="user", content="x"*256)])):
            self.assertEqual((await c.post(CHAT, json=body)).status_code, 400)
        self.engine.tokens = self.ids("OK")
        r = await c.post(CHAT, json=dict(messages=[USER], max_tokens=1))
        self.assertEqual(r.json()["choices"][0]["message"]["content"], "O")

    def test_lora_registration_is_positional(self):
        slots = server.lora_slots
        self.assertEqual(slots("", "nc"), {})
        self.assertEqual(slots(" red = A@.25 , B, blue=C@-2e-1", "nc"),
                         {"red": 1, "lora2": 2, "blue": 3, "nc-base": 0})
        self.assertEqual(slots(",".join(["A"] * 15), "nc")["lora15"], 15)
        self.assertEqual(slots("x=A@0.00e9,y=B@-0", "nc"), {"x": 1, "y": 2, "nc-base": 0})
        for spec in (" ", ",B", "A,", "A,,B", " =A", "red= ", "red=@1", "red=A@", "red=A@nan",
                     "A@1e40", "A@1e-48", "A@1e-1000", "red=A,red=B", "lora2=A,B", "nc=A", "nc-base=B",
                     ",".join(["A"] * 16)):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                slots(spec, "nc")

    async def test_lora_selection_and_reply_model(self):
        with patch.dict(os.environ, DANKATTN_NC_LORAS="red=A,blue=B"):
            c = self.client()
        c.headers["Authorization"] = "Bearer secret"
        self.engine.tokens = self.ids("Y")
        models = {"nemochonk": None, "red": 1, "blue": 2, "nemochonk-base": 0}
        self.assertEqual([m["id"] for m in (await c.get("/v1/models")).json()["data"]], list(models))
        routes = {CHAT: dict(messages=[USER]), "/v1/completions": dict(prompt="hello"),
                  "/v1/messages": dict(messages=[USER], max_tokens=8), "/v1/responses": dict(input="hello")}
        with patch.object(self.engine, "submit_async", wraps=self.engine.submit_async) as submit:
            for path, payload in routes.items():
                submit.reset_mock()
                self.assertEqual((await c.post(path, json=dict(payload, model="missing"))).status_code, 400)
                submit.assert_not_called()
                for model, slot in models.items():
                    for stream in (False, True):
                        with self.subTest(path=path, model=model, stream=stream):
                            submit.reset_mock()
                            res = await c.post(path, json=dict(payload, model=model, stream=stream))
                            self.assertEqual(res.status_code, 200, res.text)
                            submit.assert_awaited_once()
                            self.assertEqual(submit.call_args.kwargs.get("lora_id"), slot)
                            events = ([json.loads(line[6:]) for line in res.text.splitlines()
                                       if line.startswith("data: ") and line != "data: [DONE]"]
                                      if stream else [res.json()])
                            names = {obj["model"] for event in events
                                     for obj in (event, event.get("message"), event.get("response"))
                                     if isinstance(obj, dict) and "model" in obj}
                            self.assertEqual(names, {model})

    async def test_completion_prompt_must_leave_room_to_generate(self):
        c = self.client(cap=8)
        c.headers["Authorization"] = "Bearer secret"
        self.engine.tokens = self.ids("Y")
        for stream in (False, True):
            r = await c.post("/v1/completions", json=dict(prompt="x"*7, max_tokens=1, stream=stream))
            self.assertEqual(r.status_code, 200, r.text)
            with patch.object(self.engine, "submit_async") as submit:
                for prompt in ("é"*4, "x"*9, self.ids("x"*8), [self.ids("x"*9)]):
                    r = await c.post("/v1/completions", json=dict(prompt=prompt, n=2, stream=stream))
                    self.assertEqual(r.status_code, 400, r.text)
                    self.assertEqual(r.json()["error"]["code"], "context_length_exceeded")
                submit.assert_not_called()

    async def test_constrained_json(self):
        # Reply to the real driver's masks and forced spans from its worker
        # thread. Each choice must consume just its own committed tokens.
        class JsonEngine(FakeEngine):
            default_stops = [2]

            def __init__(self):
                super().__init__()
                self.lanes, self.controls = {}, []

            async def submit_async(self, ids, limit, spec, temp, top_p, top_k, seed, cb, **kw):
                rid = len(self.lanes) + 1
                self.lanes[rid] = (cb, iter(self.tokens + self.default_stops), kw)
                return rid

            def send_ff(self, rid, span):
                cb, expected, _ = self.lanes[rid]
                for token in span:
                    self.controls.append((rid, "ff", next(expected), [token]))
                    cb(token)

            def send_mask(self, rid, allowed):
                cb, expected, kw = self.lanes[rid]
                token = next(expected)
                self.controls.append((rid, "mask", token, allowed))
                if token == 2:
                    cb(dict(prompt=10, generated=len(self.tokens), reused=0, wall_ms=1,
                            prefill_ms=1, rounds=0, accepted=0))
                else:
                    if kw["top_logprobs"] is not None:
                        cb(("logprob", token, -0.5, []))
                    cb(token)

            def fail_constraint(self, rid):
                self.lanes[rid][0]({"error": "constraint failed"})

        self.engine = eng = JsonEngine()
        c = self.client(cap=1024)
        c.headers["Authorization"] = "Bearer secret"
        self.assertEqual(set(self.tok.get_vocab().values()), set(range(64, 320)))
        schema = dict(type="object", required=["x"], additionalProperties=False,
                      properties={"x": {"type": "string"}})
        for rf, logprobs in [(dict(type="json_schema", json_schema=dict(schema=schema)), False),
                             (dict(type="json_object"), True)]:
            eng.controls.clear()
            text = '{"x":"[THINK]😃"}'
            eng.tokens = self.ids(text)
            body = dict(messages=[USER], response_format=rf, thinking_budget=1, n=2, logprobs=logprobs)
            r = await asyncio.wait_for(c.post(CHAT, json=body), 5)
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual([ch["message"]["content"] for ch in r.json()["choices"]], [text, text])
            self.assertEqual(any(kind == "ff" for _, kind, _, _ in eng.controls), not logprobs)
            for rid, _, token, allowed in eng.controls:
                kw = eng.lanes[rid][2]
                self.assertTrue(kw["constrained"])
                self.assertEqual(kw["think_budget"], 0)
                self.assertIn(token, allowed)
                if token == 2:
                    self.assertEqual(allowed, [2])
                else:
                    self.assertGreaterEqual(min(allowed), 64)

    async def test_sse(self):
        c = self.client()
        c.headers["Authorization"] = "Bearer secret"
        self.engine.tokens = [34, *self.ids("why😃"), 35, *self.ids("x"), 9, *self.ids("weather"), 32, *self.ids('{}')]
        body = dict(messages=[USER], tools=TOOLS, stop=list("0123456789bcdf"), stream=True, stream_options=dict(include_usage=True))
        r = await c.post(CHAT, json=body)
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.text.endswith("data: [DONE]\n\n"))
        self.assertNotIn(chat.Reply.START, r.text)
        events = [json.loads(e[6:]) for e in r.text.strip().split("\n\n")[:-1]]
        self.assertEqual(events[-1]["usage"]["completion_tokens"], len(self.engine.tokens))
        choices = [e["choices"][0] for e in events[:-1]]
        ds = [ch["delta"] for ch in choices]
        self.assertEqual("".join(d.get("reasoning_content", "") for d in ds), "why😃")
        self.assertEqual("".join(d.get("content", "") for d in ds), "x")
        parts = [call["function"] for d in ds for call in d.get("tool_calls", [])]
        self.assertEqual(parts, [dict(name="weather", arguments=""), dict(arguments="{"), dict(arguments="}")])
        self.assertEqual(choices[-1]["finish_reason"], "tool_calls")
        self.engine.tokens = self.ids("abcSTOPtail")
        r = await c.post(CHAT, json=dict(messages=[USER], stop="STOP"))
        self.assertEqual(r.json()["choices"][0]["message"]["content"], "abc")
        self.assertEqual(self.engine.cancelled, [7])

    def test_tool_stream_boundaries(self):
        start, args = chat.Reply.START, chat.Reply.ARGS
        raw = json.dumps({"nested": [{"text": '  } " \\ 😃 [ARGS][TOOL_CALLS]  '}]}, ensure_ascii=False)
        text = start + "  weather \n" + args + " \t" + raw + " \n" + start + "next" + args + "{}"
        reply = chat.Reply(self.tok, True)
        reply.content = text
        expected = [c["function"] for c in reply.parse()[1]]
        for chunks in [list(text)] + [[text[:i], text[i:]] for i in range(len(text) + 1)]:
            parser = chat.TekkenStreamToolParser()
            calls, ids = [], set()
            for chunk in chunks:
                for delta in parser.feed(chunk):
                    fn = delta["function"]
                    if "name" in fn:
                        self.assertEqual(delta["index"], len(calls))
                        self.assertEqual(delta["type"], "function")
                        self.assertRegex(delta["id"], r"^[a-f0-9]{9}$")
                        self.assertNotIn(delta["id"], ids)
                        ids.add(delta["id"])
                        self.assertEqual(fn["arguments"], "")
                        calls.append(fn.copy())
                    else:
                        self.assertEqual(set(delta), {"index", "function"})
                        self.assertEqual(delta["index"], len(calls) - 1)
                        self.assertEqual(set(fn), {"arguments"})
                        calls[-1]["arguments"] += fn["arguments"]
            self.assertEqual(parser.finish(), [])
            self.assertEqual(parser.closed_calls, 2)
            self.assertEqual(calls, expected)

    def test_tool_stream_timing(self):
        parser = chat.TekkenStreamToolParser()
        self.assertEqual(parser.feed(chat.Reply.START + "wea"), [])
        self.assertEqual(parser.feed("ther" + chat.Reply.ARGS[:-1]), [])
        header, = parser.feed(chat.Reply.ARGS[-1])
        self.assertEqual(header["function"], dict(name="weather", arguments=""))
        for part in ('{', '"x":', '42', '}'):
            self.assertEqual(parser.feed(part), [dict(index=0, function=dict(arguments=part))])
        self.assertEqual(parser.feed(chat.Reply.START), [])
        self.assertEqual(parser.closed_calls, 1)

    def test_tool_stream_invalid(self):
        start, args = chat.Reply.START, chat.Reply.ARGS
        for block in ("", "name", " " + args + "{}", "x" + args, "x" + args + "[]",
                      "x" + args + "{", "x" + args + "{}" + args, "x" + args + '{"v":NaN}',
                      "x" + args + "{}" + start + "bad", "x" + args + "{" + start):
            parser = chat.TekkenStreamToolParser()
            parser.feed(start + block)
            with self.assertRaises(ToolCallError):
                parser.finish()

    async def test_tool_sse_parity(self):
        c = self.client(cap=1024)
        c.headers["Authorization"] = "Bearer secret"
        raw = json.dumps({"city": '東京😃 " [TOOL_CALLS] [ARGS]'}, ensure_ascii=False)
        self.engine.tokens = [*self.ids("[TOOL_CALLS]"), 9, *self.ids(" weather "), 32,
                              *self.ids(raw), 9, *self.ids("weather"), 32, *self.ids("{}")]
        # A partial stop candidate must be released both at the next control and at EOS.
        body = dict(messages=[USER], tools=TOOLS, stop="}!")
        msg = (await c.post(CHAT, json=body)).json()["choices"][0]["message"]
        r = await c.post(CHAT, json=dict(body, stream=True))
        choices = [json.loads(e[6:])["choices"][0] for e in r.text.strip().split("\n\n")[:-1]]
        self.assertEqual(choices[-1]["finish_reason"], "tool_calls")
        self.assertEqual("".join(ch["delta"].get("content", "") for ch in choices), msg["content"])
        calls = [d for ch in choices for d in ch["delta"].get("tool_calls", [])]
        for i, call in enumerate(msg["tool_calls"]):
            parts = [d["function"] for d in calls if d["index"] == i]
            self.assertEqual(parts[0]["name"], call["function"]["name"])
            self.assertEqual("".join(p["arguments"] for p in parts), call["function"]["arguments"])
        self.assertEqual(len(msg["tool_calls"]), 2)

    async def test_tool_sse_truncation(self):
        c = self.client()
        c.headers["Authorization"] = "Bearer secret"
        self.engine.tokens = [9, *self.ids("weather"), 32, *self.ids("{}"), 9, *self.ids("weather"),
                              32, *self.ids('{"x":"STOPtail"}')]
        for options, reason in [(dict(stop="STOP"), "stop"),
                                (dict(max_tokens=len(self.engine.tokens) - 2), "length")]:
            body = dict(messages=[USER], tools=TOOLS, **options)
            choice = (await c.post(CHAT, json=body)).json()["choices"][0]
            self.assertNotIn("tool_calls", choice["message"])
            r = await c.post(CHAT, json=dict(body, stream=True))
            self.assertTrue(r.text.endswith("data: [DONE]\n\n"))
            events = [json.loads(e[6:]) for e in r.text.strip().split("\n\n")[:-1]]
            self.assertEqual(events[-1]["choices"][0]["finish_reason"], reason)
            if reason == "stop":
                parts = [d["function"]["arguments"] for e in events
                         for d in e["choices"][0]["delta"].get("tool_calls", []) if d["index"] == 1]
                self.assertEqual("".join(parts), '{"x":"')

    async def test_malformed_tool_http(self):
        c = self.client()
        c.headers["Authorization"] = "Bearer secret"
        self.engine.tokens = [9, *self.ids("weather"), 32, *self.ids("[]")]
        body = dict(messages=[USER], tools=TOOLS)
        r = await c.post(CHAT, json=body)
        self.assertEqual(r.json()["error"]["code"], "malformed_tool_call")
        r = await c.post(CHAT, json=dict(body, stream=True))
        self.assertIn("malformed_tool_call", r.text)
        self.assertNotIn(chat.Reply.START, r.text)

    def test_pack(self):
        self.assertEqual((HEADER.size, DESC.size), (32, 144))
        self.assertEqual(check_pack(self.root)["n_layers_packed"], 2)
        for field, value in [("off", 33), ("bytes", 17), ("file", -1), ("aux_off", 64)]:
            m = pack(self.root)
            m["tensors"][0][field] = value
            (self.root/"manifest.json").write_text(json.dumps(m))
            with self.assertRaises(ValueError):
                check_pack(self.root)
        pack(self.root)
        with (self.root/"pack-00.bin").open("r+b") as f:
            f.write(b"BADMAGIC")
        with self.assertRaises(ValueError):
            check_pack(self.root)

    @unittest.skipUnless(os.getenv("NEMOCHONK_PACK"), "set NEMOCHONK_PACK for checkpoint integration")
    def test_checkpoint(self):
        root = Path(os.environ["NEMOCHONK_PACK"])
        check_pack(root)
        native = chat.Tekken(root / "tekken.json")
        fallback = chat.Tekken(root / "tekken.json", fallback=True)
        for text in ("[THINK]👋🏾", "café", "नमस्ते", "[IMG]"):
            ids = native.encode(text).ids
            self.assertEqual(ids, fallback.encode(text).ids)
            self.assertEqual(fallback.decode(ids), text)
        for tok in (native, fallback):
            self.assertEqual(tok.get_vocab_size(), 262144)
            self.assertEqual([tok.special(x) for x in ("[IMG]", "[IMG_BREAK]", "[IMG_END]", "[/THINK]")],
                             [10, 12, 13, 35])

    def test_no_spec(self):
        eng = object.__new__(server.NemoEngine)
        eng.no_spec = True
        with patch.object(server.EngineProc, "_submit") as submit:
            eng._submit([1], 5, True)
            submit.assert_called_once_with([1], 5, False)

    def test_launch_arguments(self):
        # Run the launcher against a temporary fake engine and health probe.
        (self.root/"server").mkdir()
        (self.root/"build").mkdir()
        script = self.root/"server/nemochonk_serve.sh"
        shutil.copy(ROOT/"server/nemochonk_serve.sh", script)
        for name, code in [("build/dankattn-nemochonk", "exit 1"),
                           ("curl", 'test -s "$HOME/args"'),
                           ("python", 'printf "%s\\n" "$@" > "$HOME/args"; sleep 2')]:
            file = self.root/name
            file.write_text("#!/bin/sh\n" + code + "\n")
            file.chmod(0o755)
        env = dict(os.environ, HOME=str(self.root), PATH=f"{self.root}:{os.environ['PATH']}",
                   PYTHON=str(self.root/"python"), NEMOCHONK_CAP="4096", NEMOCHONK_PORT="8345")
        for args in (["--pack", ".", "start"], ["start", "--pack", "."], ["--pack", "."]):
            path = self.root/"args"
            path.unlink(missing_ok=True)
            subprocess.run(["sh", script, *args], env=env, cwd=self.root, timeout=8, check=True,
                           stdout=subprocess.DEVNULL)
            self.assertEqual(path.read_text().splitlines(), ["server/nemochonk_server.py", "--pack",
                             str(self.root), "--port", "8345", "--cap", "4096"])

    @unittest.skipUnless(shutil.which("c++"), "requires C++20")
    def test_decoder(self):
        subprocess.run([sys.executable, ROOT/"tests/nemochonk_decoder.py"], check=True)


if __name__ == "__main__":
    unittest.main()
