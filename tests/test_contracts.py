"""CPU contract tests. Also runnable unchanged against the pre-redesign tree."""
import asyncio
import ast
import json
import sys
import unittest
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1] / "server"
sys.path.insert(0, str(SERVER))
from fastapi import FastAPI
from fastapi.testclient import TestClient

import engine_frontend as ef
import parallel_2d as edits
import qwen4_tools as qt
from qwen4_chat import Qwen4Reply


class Tok:
    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class Request:
    async def is_disconnected(self):
        return False


class Engine:
    def __init__(self, script=()):
        self.script = iter(script)
        self.cancelled = []
        self.submitted = 0

    def metered(self, callback):
        return callback

    def submit(self, prompt, limit, spec, temp, p, k, seed, cb, **kw):
        self.submitted += 1
        result = next(self.script)
        if isinstance(result, Exception):
            raise result
        for item in result:
            cb(item)
        return self.submitted

    def cancel(self, rid):
        self.cancelled.append(rid)


def tokens(text, **kw):
    st = dict(prompt=12, reused=0, generated=len(text), prefill_ms=2, wall_ms=7,
              rounds=5, accepted=1, length=False)
    return [*map(ord, text), dict(st, **kw)]


async def complete(engine, scripts, stream, stops=(), **kw):
    lanes = []
    for idx, script in enumerate(scripts):
        q = asyncio.Queue()
        for item in script:
            q.put_nowait(item)
        lanes.append((idx+1, q, ef.Splitter(Tok(), False, "</think>")))
    return await ef.run_chat_completion_n(
        Request(), dict(stream=stream, **kw), engine, lanes, rid="id", created=1,
        model_id="model", max_new=500, stop_strs=stops, use_tools=True,
        tool_start=qt.CALL_OPEN, tool_strip_re=qt.STRIP_RE, tools_take_truncated=True,
        parse_tools_for_sp=lambda sp, truncated=False: qt.parse_content(sp.content, [], truncated=truncated))


async def collect(response):
    return [s async for s in response.body_iterator]


class Contracts(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_primed_chat_before_first_body(self):
        eng = Engine()
        response = await complete(eng, [[ord("x")], []], True)
        started = asyncio.Event()

        async def send(message):
            self.assertEqual(message["type"], "http.response.start")
            started.set()
            await asyncio.Event().wait()

        async def receive():
            await started.wait()
            return {"type": "http.disconnect"}

        await asyncio.wait_for(response({"type": "http", "asgi": {"spec_version": "2.3"}},
                                        receive, send), 2)
        self.assertEqual(eng.cancelled, [1, 2])

    async def test_answer_continuation(self):
        # A whole prompt isn't required to check ownership, room and exact ids.
        for closed in (False, True):
            eng, q = Engine(), asyncio.Queue()
            sp = Qwen4Reply(Tok(), True, 2, [0, 1], {})
            ids = [82, 83] + ([2] if closed else [])
            first = tokens("", generated=len(ids), reused=8)[0]
            for item in [*ids, 0, first]:
                q.put_nowait(item)

            async def submit(prefix, left):
                self.assertEqual((prefix, left), (([97, 2] if closed else [97, 82, 83, 2]), 2))
                for item in tokens("OK", length=True, prompt=len(prefix), reused=0):
                    q.put_nowait(item)
                return 7

            async def on_end(c, stats):
                return await sp.end(c, stats, [97], 5, submit)

            out = await ef.run_chat_completion_n(
                Request(), {}, eng, [(1, q, sp)], rid="id", created=1, model_id="q",
                max_new=5, stop_strs=[], use_tools=False, on_end=on_end,
                parse_tools_for_sp=lambda s: (s.content, []))
            self.assertEqual(out["choices"][0]["finish_reason"], "length")
            self.assertEqual(out["choices"][0]["message"],
                             {"role": "assistant", "content": "OK", "reasoning_content": "RS"})
            self.assertEqual(out["usage"]["completion_tokens"], 5)
            self.assertEqual(out["usage"]["total_tokens"], 17)
            self.assertEqual(out["usage"]["prompt_tokens_details"]["cached_tokens"], 8)
            self.assertEqual(eng.cancelled, [])

    async def test_cancel_during_continuation(self):
        eng, q = Engine(), asyncio.Queue()
        sp = Qwen4Reply(Tok(), True, 2, [0], {})
        for item in [82, 0, tokens("", generated=1)[0]]:
            q.put_nowait(item)

        async def submit(prefix, left):
            q.put_nowait(65)
            return 7

        async def on_end(c, stats):
            return await sp.end(c, stats, [97], 5, submit)

        res = await ef.run_chat_completion_n(
            Request(), {"stream": True}, eng, [(1, q, sp)], rid="id", created=1, model_id="q",
            max_new=5, stop_strs=[], use_tools=False, on_end=on_end,
            parse_tools_for_sp=lambda s: (s.content, []))
        await anext(res.body_iterator)  # role
        await anext(res.body_iterator)  # reasoning
        self.assertIn('"A"', await anext(res.body_iterator))
        await res.body_iterator.aclose()
        self.assertEqual(eng.cancelled, [7])

    def test_grammar_ownership(self):
        template = ef.JsonSchemaDFA({"type": "object"})
        a, b = [ef.ConstrainedDriver(None, None, {}, (), masker=object(), dfa=template)
                for _ in range(2)]
        self.assertTrue(a.dfa.feed('{"a":'))
        self.assertTrue(b.dfa.feed('{"b":2}'))
        self.assertTrue(b.dfa.is_complete())
        self.assertTrue(a.dfa.feed('1}'))
        self.assertTrue(a.dfa.is_complete())
        self.assertFalse(template.is_complete())

    def test_inkling_channel_contract(self):
        # Load only the adapter so this test does not need the pack or spawn a server.
        path = SERVER / "inkling2_server.py"
        node = next(n for n in ast.parse(path.read_text()).body
                    if isinstance(n, ast.ClassDef) and n.name == "InkSplitter")
        namespace = {}
        exec(compile(ast.Module([node], []), str(path), "exec"), namespace)
        cls = namespace["InkSplitter"]
        sp = cls.__new__(cls)
        sp.ps = type("Parser", (), {"push": lambda self, event: [event]})()
        self.assertEqual(sp.push(("reasoning", "private")), ("private", ""))
        self.assertEqual(sp.push(("content", "answer")), ("", "answer"))

    async def test_truncated_tools_never_surface_as_text(self):
        scripts = [tokens("intro" + qt.CALL_OPEN + "<function=x>", length=True), tokens("ok")]
        res = await complete(Engine(), scripts, False)
        self.assertEqual(res["choices"][0]["finish_reason"], "length")
        self.assertEqual(res["choices"][0]["message"]["content"], "intro")
        sse = "".join(await collect(await complete(Engine(), scripts, True)))
        self.assertNotIn("<function=", sse)
        self.assertIn("[DONE]", sse)

    async def test_bad_tool_one_terminal_error(self):
        scripts = [tokens("intro" + qt.CALL_OPEN + "unfinished"), tokens("ok")]
        res = await complete(Engine(), scripts, False)
        self.assertEqual(json.loads(res.body)["error"]["code"], "incomplete_tool_call")
        sse = "".join(await collect(await complete(Engine(), scripts, True)))
        self.assertEqual(sse.count("incomplete_tool_call"), 1)
        self.assertNotIn("[DONE]", sse)

    async def test_error_cancels_live_sibling(self):
        eng = Engine()
        res = await complete(eng, [[ord("A"), {"error": "engine exited"}], []], True)
        data = "".join(await asyncio.wait_for(collect(res), 1))
        self.assertIn("error", data)
        self.assertEqual(eng.cancelled, [2])

    async def test_refusal_before_headers(self):
        eng = Engine()
        res = await complete(eng, [[{"error": "group refused"}], []], True)
        self.assertEqual(res.status_code, 409)
        self.assertEqual(eng.cancelled, [2])

    async def test_stream_starts_with_buffered_delimiter(self):
        eng = Engine()
        res = await asyncio.wait_for(complete(eng, [[ord("S")]], True, stops=["STOP"]), 1)
        self.assertEqual(json.loads((await anext(res.body_iterator))[6:])["choices"][0]["delta"]["role"], "assistant")
        await res.body_iterator.aclose()
        self.assertEqual(eng.cancelled, [1])

    async def test_close_after_first_delta(self):
        eng = Engine()
        res = await complete(eng, [[65], [66]], True)
        await anext(res.body_iterator)
        await res.body_iterator.aclose()
        self.assertCountEqual(eng.cancelled, [1, 2])

    async def test_composed_schema_delivery(self):
        string = {"type": "string"}
        integer = {"type": "integer"}
        cases = [
            ({"anyOf": [string], "oneOf": [integer]}, False),
            ({"$ref": "#/$defs/missing"}, False),
            ({"type": "string", "anyOf": [string], "minLength": 2}, False),
            ({"const": "x", "type": "integer"}, False),
            ({"enum": ["x"], "type": "integer"}, False),
            ({"$defs": {"s": string}, "$ref": "#/$defs/s", "type": "integer"}, False),
            ({"anyOf": [string], "oneOf": [string]}, True),
            ({"oneOf": [string, {"const": "x"}]}, False),
        ]
        for schema, valid in cases:
            with self.subTest(schema=schema):
                rf = dict(type="json_schema", json_schema=dict(name="s", schema=schema))
                opts = dict(response_format=rf, stream_options={"include_usage": True})
                obj = await complete(Engine(), [tokens('"x"')], False, **opts)
                parts = await collect(await complete(Engine(), [tokens('"x"')], True, **opts))
                self.assertEqual(obj["usage"]["dankattn"]["schema"]["valid"], valid)
                self.assertEqual(json.loads(parts[-2][6:])["usage"], obj["usage"])

                rf["json_schema"]["strict"] = True
                obj = await complete(Engine(), [tokens('"x"')], False, **opts)
                parts = await collect(await complete(Engine(), [tokens('"x"')], True, **opts))
                if valid:
                    self.assertEqual(obj["choices"][0]["message"]["content"], '"x"')
                    self.assertIn("[DONE]", parts[-1])
                    self.assertEqual(json.loads(parts[1][6:])["choices"][0]["delta"]["content"], '"x"')
                else:
                    self.assertEqual(json.loads(obj.body)["error"]["code"], "invalid_structured_output")
                    self.assertEqual(json.loads(parts[-1][6:])["error"]["code"], "invalid_structured_output")
                    self.assertNotIn("[DONE]", "".join(parts))
                    for part in parts[:-1]:
                        self.assertFalse(json.loads(part[6:])["choices"][0]["delta"].get("content"))

    def test_schema_references_checked_before_submission(self):
        for ref in ("#/$defs/missing", "https://example.invalid/schema"):
            schema = {"anyOf": [{"type": "string"}, {"$ref": ref}]}
            with self.assertRaises(ef.BadRequest):
                ef.parse_chat_params(dict(response_format=dict(type="json_schema", json_schema=dict(schema=schema))))
            self.assertFalse(ef.validate_json_schema("x", schema)[0])

    def test_properties_do_not_force_object_type(self):
        props = {"properties": {"name": {"type": "string"}}, "required": ["name"]}
        for schema in (props, {"allOf": [props, {"type": ["object", "null"]}]},
                       {"$defs": {"fields": props}, "$ref": "#/$defs/fields", "type": ["object", "null"]}):
            dfa = ef.JsonSchemaDFA(schema)
            self.assertEqual(dfa.forced_prefix(), "")
            for value in (None, {"name": "ok"}):
                self.assertTrue(ef.validate_json_schema(value, schema)[0])
                candidate = dfa.clone()
                self.assertTrue(candidate.feed(json.dumps(value)) and candidate.is_complete())
            self.assertFalse(dfa.accepts_token("{}"))
            self.assertFalse(dfa.accepts_token('{"name":1}'))
        self.assertTrue(ef.JsonSchemaDFA(props).accepts_token("true"))
        obj = ef.JsonSchemaDFA({"type": "object", **props})
        self.assertFalse(obj.accepts_token("null"))
        self.assertTrue(obj.forced_prefix().startswith("{"))

    def test_schema_mask_intersections(self):
        for schema in ({"anyOf": [{"type": "string"}], "oneOf": [{"type": "integer"}]},
                       {"const": "x", "type": "integer"}, {"enum": ["x"], "type": "integer"},
                       {"$defs": {"s": {"type": "string"}}, "$ref": "#/$defs/s", "type": "integer"},
                       {"$defs": {"s": {"anyOf": [{"type": "string"}]}},
                        "$ref": "#/$defs/s", "anyOf": [{"type": "integer"}]},
                       {"anyOf": [{"$ref": "#"}, {"type": "integer"}]},
                       {"$ref": "#/$defs/missing"}):
            self.assertFalse(ef.JsonSchemaDFA(schema).feed('"x"'), schema)
        for key in ("anyOf", "allOf", "oneOf"):
            dfa = ef.JsonSchemaDFA({"type": "number", key: [{"type": "integer"}]})
            self.assertTrue(dfa.feed("42") and dfa.is_complete())
            self.assertFalse(dfa.feed(".1"))

    async def test_schema_and_usage_independent_of_finish_order(self):
        scripts = [tokens('{"x":1}', reused=9, burst_tokens=3, burst_chunks=1, burst_rollbacks=1),
                   tokens("[]", reused=1)]
        opts = dict(response_format={"type": "json_object"}, stream_options={"include_usage": True})
        obj = await complete(Engine(), scripts, False, **opts)
        parts = await collect(await complete(Engine(), scripts, True, **opts))
        usage = json.loads(parts[-2][6:])["usage"]
        self.assertEqual(obj["usage"], usage)
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 1)
        self.assertEqual(usage["dankattn"]["burst_tokens"], 3)
        self.assertEqual([s["valid"] for s in usage["dankattn"]["schema"]["choices"]], [True, False])

    async def test_stop_split_and_overlapping(self):
        for n in (1, 2, 8, 16):
            scripts = [tokens("abc💡STOPmore")] * n
            eng = Engine()
            out = await complete(eng, scripts, False, ("STOP", "TOP"))
            self.assertEqual([c["message"]["content"] for c in out["choices"]], ["abc💡"] * n)
            self.assertEqual(len(eng.cancelled), n)
            parts = await collect(await complete(Engine(), scripts, True, ("STOP", "TOP")))
            text = [""] * n
            for event in parts[:-1]:
                c = json.loads(event[6:])["choices"][0]
                text[c["index"]] += c["delta"].get("content", "")
            self.assertEqual(text, ["abc💡"] * n)

    async def test_plain_content_preserves_indentation_and_line_endings(self):
        for n in (1, 2, 8, 16):
            with self.subTest(n=n):
                wanted = (["    return 42\r\n", "\t", "1. Red\n", "  💡  "] * 4)[:n]
                scripts = [tokens(t, length=True) for t in wanted]
                out = await complete(Engine(), scripts, False)
                parts = await collect(await complete(Engine(), scripts, True))
                text = [""] * n
                for event in parts[:-1]:
                    for c in json.loads(event[6:])["choices"]:
                        text[c["index"]] += c["delta"].get("content", "")
                self.assertEqual(text, wanted)
                self.assertEqual([c["message"]["content"] for c in out["choices"]], text)

    def test_zero_limit_does_not_expand(self):
        with self.assertRaises(ef.BadRequest):
            ef.parse_chat_params({"max_tokens": 0})


class EditContracts(unittest.TestCase):
    def client(self, script):
        self.eng = Engine(script)
        app = FastAPI()
        edits.register_2d_routes(app, self.eng, Tok(), lambda _: ([1], False), lambda: 1, lambda: 2, "m")
        return TestClient(app)

    def test_stitch_original_positions_only(self):
        src = "a=[[EDIT:a]]\nb=[[MASK:b]]\nc=[[EDIT:a]]"
        got = edits._stitch_code(src, edits._extract_holes(src, None), {"a": "[[MASK:b]]", "b": "3"})
        self.assertEqual(got, "a=[[MASK:b]]\nb=3\nc=[[MASK:b]]")

    def test_indent_nested_crlf(self):
        src = "def f():\r\n    [[MASK:x]]\r\n"
        got = edits._stitch_code(src, edits._extract_holes(src, None), {"x": "if True:\n    return 4"})
        self.assertEqual(got, "def f():\r\n    if True:\r\n        return 4\r\n")

    def test_atomic_region_failure(self):
        for failure in ([{"error": "offline"}], tokens("partial", length=True)):
            client = self.client([failure, tokens("42")])
            r = client.post("/v1/infill", json={"code": "[[EDIT:a]] [[EDIT:b]]", "stream": True})
            self.assertIn("event: error", r.text)
            self.assertNotIn("event: done", r.text)
            self.assertIn(2, self.eng.cancelled)

    def test_atomic_setup_failure(self):
        r = self.client([[], ef.Unavailable("offline")]).post(
            "/v1/infill", json={"code": "[[EDIT:a]] [[EDIT:b]]"})
        self.assertEqual(r.status_code, 503)
        self.assertEqual(self.eng.cancelled, [1])

    def test_duplicate_or_unknown_regions_rejected_before_submit(self):
        c = self.client([tokens("1"), tokens("2")])
        r = c.post("/v1/parallel", json={"prompt": "two", "regions": [{"id": "x"}, {"id": "x"}]})
        self.assertEqual(r.status_code, 400)
        r = c.post("/v1/infill", json={"code": "[[EDIT:a]]", "holes": ["b"]})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.eng.submitted, 0)

    def test_success_matches_stream(self):
        results = [tokens("A"), tokens("B")]
        body = {"code": "[[EDIT:a]]+[[EDIT:b]]"}
        data = self.client(results).post("/v1/infill", json=body).json()
        stream = self.client(results).post("/v1/infill", json=dict(body, stream=True)).text
        final = json.loads(stream.split("event: done\ndata: ")[1])
        self.assertEqual(data["code"], "A+B")
        self.assertEqual(data["regions"], final["regions"])
        self.assertEqual(final["code"], data["code"])


if __name__ == "__main__":
    unittest.main()
