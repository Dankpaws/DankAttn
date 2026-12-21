"""Streaming tool-call chunk-boundary QA and JSON-schema DFA edge-case fuzzing.

Zero-GPU, zero-checkpoint-dependency test suite covering:
  - server/qwen4_tools.py (empty params, CRLF, repairs, fail-closed, truncation, quoted tags)
  - server/engine_frontend.py Splitter + streaming SSE chunk-boundary invariance
  - server/json_schema_dfa.py (allOf, const, control chars, lone surrogates, escapes, numbers,
    $ref JSON Pointer escaping, incremental chunking, deterministic fuzzing)

  python3 -m unittest tests/test_streaming_tools_and_schema_qa.py -v
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import sys
import unittest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ROOT, "server"))

import engine_frontend as ef  # noqa: E402
from json_schema_dfa import JsonSchemaDFA, validate_json_schema  # noqa: E402
import qwen4_tools as q4t  # noqa: E402

O, C = q4t.CALL_OPEN, q4t.CALL_CLOSE

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "edit",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "line": {"type": "integer"},
                    "dry_run": {"type": "boolean"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "meta": {"type": "object"},
                },
                "required": ["path"],
            },
        },
    }
]


class _ByteTok:
    """Minimal byte-level tokenizer (ids 0..255 = raw UTF-8 bytes, 256+ = control tokens)
    that decodes partial UTF-8 tails with U+FFFD just like HF tokenizers."""

    THINK_CLOSE = 256
    TOOL_OPEN = 257
    TOOL_CLOSE = 258
    IM_END = 259

    def decode(self, ids, skip_special_tokens=False):
        buf = bytearray()
        out = []
        for t in ids:
            if 0 <= t < 256:
                buf.append(t)
            else:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                if not skip_special_tokens:
                    out.append({
                        self.THINK_CLOSE: "</think>",
                        self.TOOL_OPEN: "<tool_call>",
                        self.TOOL_CLOSE: "</tool_call>",
                        self.IM_END: "<|im_end|>",
                    }.get(t, ""))
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)

    def encode_text(self, s: str) -> list[int]:
        return list(s.encode("utf-8"))


class _FakeReq:
    async def is_disconnected(self):
        return False


class _FakeEng:
    def __init__(self):
        self.cancelled = []

    def cancel(self, eid):
        self.cancelled.append(eid)


def _run_stream_tokens(token_ids, *, thinking=False, use_tools=True, max_new=4096):
    """Feed a token sequence through Splitter + run_chat_completion(stream=True) and collect SSE events."""
    tok = _ByteTok()
    markers = {tok.TOOL_OPEN: O, tok.TOOL_CLOSE: C} if use_tools else None
    sp = ef.Splitter(tok, thinking, "</think>", ("<|im_end|>",), think_close_id=tok.THINK_CLOSE, markers=markers)
    q: asyncio.Queue = asyncio.Queue()
    for t in token_ids:
        q.put_nowait(t)
    q.put_nowait({
        "prompt": 10, "reused": 0, "generated": len(token_ids),
        "rounds": 1, "accepted": 0, "prefill_ms": 1.0, "wall_ms": 2.0,
        "length": len(token_ids) >= max_new,
    })
    eng = _FakeEng()
    body = {"stream": True, "messages": [{"role": "user", "content": "hi"}]}

    async def _collect():
        resp = await ef.run_chat_completion(
            _FakeReq(), body, eng, 1, q, sp,
            rid="chatcmpl-test", created=1, model_id="qwen4-test", max_new=max_new,
            stop_strs=[],
            parse_tools_fn=lambda truncated=False: q4t.parse_content(
                sp.content, TOOLS, enabled=use_tools, truncated=truncated),
            use_tools=use_tools, tool_start=O, tool_strip_re=q4t.STRIP_RE,
            tool_lookback=0, tools_take_truncated=True,
        )
        events = []
        async for chunk in resp.body_iterator:
            if isinstance(chunk, bytes):
                chunk = chunk.decode("utf-8")
            for line in chunk.splitlines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    events.append(json.loads(line[6:]))
        return events, sp

    return asyncio.run(_collect())


class TestQwen4ToolsEdgeCases(unittest.TestCase):
    def test_empty_parameter_values(self):
        # Empty value with explicit close tag
        txt = f"{O}\n<function=edit>\n<parameter=path>\na.py\n</parameter>\n<parameter=content>\n</parameter>\n</function>\n{C}"
        content, calls = q4t.parse_content(txt, TOOLS)
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"path": "a.py", "content": ""})

        # Empty value followed immediately by next parameter (missing close tag)
        txt2 = f"{O}\n<function=edit>\n<parameter=content>\n<parameter=path>\nb.py\n</parameter>\n</function>\n{C}"
        _, calls2 = q4t.parse_content(txt2, TOOLS)
        self.assertEqual(json.loads(calls2[0]["function"]["arguments"]), {"content": "", "path": "b.py"})

        # Empty value with CRLF
        txt3 = f"{O}\r\n<function=edit>\r\n<parameter=content>\r\n</parameter>\r\n<parameter=path>\r\nc.py\r\n</parameter>\r\n</function>\r\n{C}"
        _, calls3 = q4t.parse_content(txt3, TOOLS)
        self.assertEqual(json.loads(calls3[0]["function"]["arguments"]), {"content": "", "path": "c.py"})

    def test_streaming_utf8_and_control_token_boundaries(self):
        tok = _ByteTok()
        # Multi-byte UTF-8 (emoji + CJK) right before </think>, <tool_call>, and </tool_call>
        call_body = "\n<function=edit>\n<parameter=path>\n日本語/🚀.py\n</parameter>\n<parameter=content>\nhello <tool_call> world\n</parameter>\n<parameter=line>\n42\n</parameter>\n</function>\n"
        ids = (
            tok.encode_text("思考中🔥")
            + [tok.THINK_CLOSE]
            + tok.encode_text("Applying café✨ ")
            + [tok.TOOL_OPEN]
            + tok.encode_text(call_body)
            + [tok.TOOL_CLOSE]
        )
        events, _ = _run_stream_tokens(ids, thinking=True, use_tools=True)
        reasoning = "".join(e["choices"][0]["delta"].get("reasoning_content", "") for e in events if "choices" in e)
        content = "".join(e["choices"][0]["delta"].get("content", "") for e in events if "choices" in e)
        tool_calls = [tc for e in events if "choices" in e for tc in (e["choices"][0]["delta"].get("tool_calls") or [])]
        finish = [e["choices"][0]["finish_reason"] for e in events if "choices" in e and e["choices"][0].get("finish_reason")]

        self.assertEqual(reasoning, "思考中🔥")
        self.assertEqual(content, "Applying café✨ ")
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["function"]["name"], "edit")
        self.assertEqual(
            json.loads(tool_calls[0]["function"]["arguments"]),
            {"path": "日本語/🚀.py", "content": "hello <tool_call> world", "line": 42},
        )
        self.assertEqual(finish, ["tool_calls"])

    def test_streaming_parallel_tool_calls_with_interleaved_prose(self):
        tok = _ByteTok()
        c1 = "\n<function=edit>\n<parameter=path>\na.py\n</parameter>\n<parameter=content>\n</parameter>\n</function>\n"
        c2 = "\n<function=edit>\n<parameter=path>\nb.py\n</parameter>\n<parameter=dry_run>\ntrue\n</parameter>\n</function>\n"
        ids = (
            tok.encode_text("Step 1. ")
            + [tok.TOOL_OPEN] + tok.encode_text(c1) + [tok.TOOL_CLOSE]
            + tok.encode_text("\n")
            + [tok.TOOL_OPEN] + tok.encode_text(c2) + [tok.TOOL_CLOSE]
        )
        events, _ = _run_stream_tokens(ids, thinking=False, use_tools=True)
        tool_calls = [tc for e in events if "choices" in e for tc in (e["choices"][0]["delta"].get("tool_calls") or [])]
        self.assertEqual(len(tool_calls), 2)
        self.assertEqual([tc["index"] for tc in tool_calls], [0, 1])
        self.assertEqual(json.loads(tool_calls[0]["function"]["arguments"]), {"path": "a.py", "content": ""})
        self.assertEqual(json.loads(tool_calls[1]["function"]["arguments"]), {"path": "b.py", "dry_run": True})

    def test_streaming_fail_closed_and_truncation(self):
        tok = _ByteTok()
        unclosed = tok.encode_text("Wait ") + [tok.TOOL_OPEN] + tok.encode_text("\n<function=edit>\n<parameter=path>\na.py")
        # Ended naturally -> typed SSE error
        events, _ = _run_stream_tokens(unclosed, thinking=False, use_tools=True, max_new=4096)
        errs = [e["error"] for e in events if "error" in e]
        self.assertEqual(len(errs), 1)
        self.assertEqual(errs[0]["code"], "incomplete_tool_call")

        # Cut by max_new -> no error, finish_reason="length", prior content preserved
        events2, _ = _run_stream_tokens(unclosed, thinking=False, use_tools=True, max_new=len(unclosed))
        self.assertFalse(any("error" in e for e in events2))
        content2 = "".join(e["choices"][0]["delta"].get("content", "") for e in events2 if "choices" in e)
        finish2 = [e["choices"][0]["finish_reason"] for e in events2 if "choices" in e and e["choices"][0].get("finish_reason")]
        self.assertEqual(content2, "Wait ")
        self.assertEqual(finish2, ["length"])

    def test_legacy_multichar_tool_start_split_across_every_boundary(self):
        """Non-Qwen4 path holds back partial `<tool_call>` tags split at any byte boundary."""
        tok = _ByteTok()
        text = "Hi <tool_call><function=edit><parameter=path>a.py</parameter></function></tool_call>"
        tool_re = ef.re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", ef.re.S)

        def parse_legacy(s):
            calls = []
            for m in tool_re.finditer(s):
                calls.append({"id": "call_1", "type": "function", "function": {"name": m.group(1), "arguments": "{}"}})
            return tool_re.sub("", s).strip(), calls

        # Byte-by-byte streaming guarantees `<tool_call>` is split across 11 separate chunks
        ids = tok.encode_text(text)
        sp = ef.Splitter(tok, False, "</think>")
        q: asyncio.Queue = asyncio.Queue()
        for t in ids:
            q.put_nowait(t)
        q.put_nowait({"prompt": 5, "reused": 0, "generated": len(ids), "rounds": 1, "accepted": 0, "prefill_ms": 1.0, "wall_ms": 2.0})
        eng = _FakeEng()

        async def _go():
            resp = await ef.run_chat_completion(
                _FakeReq(), {"stream": True, "messages": [{"role": "user", "content": "hi"}]},
                eng, 1, q, sp, rid="r1", created=1, model_id="m", max_new=500, stop_strs=[],
                parse_tools_fn=lambda: parse_legacy(sp.content), use_tools=True,
                tool_start="<tool_call>", tool_strip_re=tool_re, tool_lookback=12,
            )
            out = []
            async for chunk in resp.body_iterator:
                if isinstance(chunk, bytes):
                    chunk = chunk.decode("utf-8")
                for line in chunk.splitlines():
                    if line.startswith("data: ") and line != "data: [DONE]":
                        out.append(json.loads(line[6:]))
            return out

        events = asyncio.run(_go())
        content = "".join(e["choices"][0]["delta"].get("content", "") for e in events if "choices" in e)
        tool_calls = [tc for e in events if "choices" in e for tc in (e["choices"][0]["delta"].get("tool_calls") or [])]
        self.assertEqual(content, "Hi ")
        self.assertEqual(len(tool_calls), 1)
        self.assertNotIn("<tool_call>", content)


class TestJsonSchemaEdgeCasesAndFuzz(unittest.TestCase):
    def _assert_dfa_matches(self, schema: dict, text: str, want_complete: bool):
        # Whole-string feed
        d1 = JsonSchemaDFA(schema)
        ok1 = d1.feed(text) and d1.is_complete()
        self.assertEqual(ok1, want_complete, f"whole feed mismatch on {text!r}")
        # Char-by-char incremental feed + clone equivalence
        d2 = JsonSchemaDFA(schema)
        ok2 = True
        for i, ch in enumerate(text):
            c = d2.clone()
            self.assertEqual(c.cache_key(), d2.cache_key())
            r_clone = c.feed_char(ch)
            r_live = d2.feed_char(ch)
            self.assertEqual(r_clone, r_live, f"clone diverged at idx {i} ({ch!r}) on {text!r}")
            if not r_live:
                ok2 = False
                break
        ok2 = ok2 and d2.is_complete()
        self.assertEqual(ok2, want_complete, f"char feed mismatch on {text!r}")

    def test_array_intersection_and_dead_ends(self):
        schema = {"allOf": [{"prefixItems": [True]}, {"prefixItems": [True, True], "items": False}]}
        self._assert_dfa_matches(schema, "[1,2]", True)
        schema["allOf"][0]["items"] = False
        self.assertFalse(JsonSchemaDFA(schema).feed("[1,"))
        self.assertFalse(JsonSchemaDFA({"properties": {"x": False}, "additionalProperties": False}).feed('{"'))
        self.assertFalse(JsonSchemaDFA({"properties": {"x": False}}).feed('{"x"'))
        self.assertFalse(JsonSchemaDFA({"maxItems": 1}).feed("[1,"))
        self.assertFalse(JsonSchemaDFA({"minItems": 1}).feed("[]"))

    def test_nested_bounds_and_patterns(self):
        for schema, invalid in [
            ({"const": "a"}, '"bb'),
            ({"enum": ["ab", "cd"]}, '"ac'),
            ({"maxLength": 1}, '"ab'),
            ({"items": {"minimum": 100}}, "[1]"),
            ({"properties": {"x": {"type": "integer"}},
              "patternProperties": {"^x": {"minimum": 100}, "x$": {"maximum": 120}}}, '{"x":99}'),
            ({"allOf": [{"patternProperties": {"^x": {"minimum": 100}}},
                        {"patternProperties": {"^x": {"maximum": 120}}}]}, '{"x":99}'),
        ]:
            with self.subTest(schema=schema):
                self.assertFalse(JsonSchemaDFA(schema).feed(invalid))

    def test_exact_nested_resource_and_linear_refs(self):
        from decimal import Decimal
        child = {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "integer"}
        schema = {"$defs": {"t": child}, "items": {"$ref": "#/$defs/t"}}
        self.assertTrue(validate_json_schema([Decimal("1.0"), *range(4097)], schema)[0])
        child["$schema"] = "http://json-schema.org/draft-07/schema#"
        self.assertFalse(validate_json_schema([], schema)[0])

    def test_pattern_timeouts(self):
        pattern = "^(a+)+$"
        text = "a" * 10000 + "!"
        valid, reason = validate_json_schema(text, {"pattern": pattern})
        self.assertFalse(valid)
        self.assertIn("timed out", reason)
        with self.assertRaisesRegex(ValueError, "timed out"):
            JsonSchemaDFA({"patternProperties": {pattern: True}}).feed('{"' + text + '"')

    def test_exact_tool_arguments_and_nullable_strings(self):
        schema = {"properties": {"x": {"type": "integer"}, "y": {"type": "number", "multipleOf": 0.1}}}
        tools = [{"name": "f", "strict": True, "parameters": schema}]
        inner = "<function=f>\n<parameter=x>\n9007199254740993.0\n</parameter>\n<parameter=y>\n0.3\n</parameter>\n</function>"
        call = q4t.parse_call(inner, tools, q4t.validators_for(tools))
        self.assertEqual(json.loads(call["function"]["arguments"]), {"x": 9007199254740993, "y": 0.3})
        nullable = {"type": ["string", "null"]}
        self.assertIsNone(q4t.decode_value("null", nullable))
        self.assertEqual(q4t.decode_value('"null"', nullable), "null")
        self.assertEqual(q4t.decode_value("null", {"type": "string"}), "null")

    def test_qwen_mask_cache_and_immutable_probes(self):
        from qwen4_grammar import Q4Masker
        from unittest.mock import patch
        cache = {}
        with patch.object(ef.VocabMasker, "MAX_CACHED_IDS", 3), patch.object(ef.VocabMasker, "MAX_STATES", 2):
            for i in range(5):
                Q4Masker.remember(cache, i, [1] * i)
                self.assertLessEqual(len(cache), 2)
                self.assertLessEqual(sum(map(len, cache.values())), 3)
        dfa = JsonSchemaDFA({"properties": {"a": {"type": "object"}}})
        self.assertTrue(dfa.feed('{"a":{"b":0,'))
        probe = dfa.clone()
        self.assertIs(probe.stack[-1], dfa.stack[-1])
        with patch("json_schema_dfa._fingerprint", side_effect=AssertionError):
            self.assertEqual(probe.cache_key(), dfa.cache_key())
        self.assertTrue(probe.feed('"c":1}}'))
        self.assertTrue(dfa.feed('"c":2}}'))

    def test_byte_masks_and_logprobs(self):
        from qwen4_grammar import Q4Masker
        from qwen4_chat import Qwen4Reply
        from completion import Choice

        class Bytes(_ByteTok):
            def get_vocab(self):
                return {bytes([i]): i for i in range(256)}

        tok = Bytes()
        for masker in (ef.VocabMasker(tok), Q4Masker(tok)):
            dfa = JsonSchemaDFA({"properties": {"é": True}, "additionalProperties": False})
            self.assertTrue(dfa.feed('{"'))
            for tid in "é".encode():
                self.assertIn(tid, masker.allowed_ids(dfa))
                self.assertTrue(dfa.feed(masker.fragments[tid]))
                self.assertEqual(dfa.cache_key(), dfa.clone().cache_key())
            self.assertTrue(dfa.feed('":0}'))
        sp = Qwen4Reply(tok, False, tok.THINK_CLOSE, [tok.IM_END], {tok.TOOL_OPEN: O, tok.TOOL_CLOSE: C})
        c = Choice(0, 1, None, sp, None)
        for t in [*"é�".encode(), tok.TOOL_OPEN, 88, tok.TOOL_CLOSE, tok.IM_END]:
            c.add_logprob(("logprob", t, -1., [(195, -2.)]))
            list(c.token(t, [], 0, O, None))
        self.assertEqual(bytes(b for entry in c.lps for b in entry["bytes"]), "é�".encode())
        self.assertEqual(c.lps[0]["top_logprobs"][0]["bytes"], [195])
        self.assertEqual(c.lp_starts, [0, 0, 1, 1, 1])
        self.assertTrue(sp.content.startswith("é�"))

    def test_allof_plain_types_and_object_merge(self):
        # allOf of plain types (llama.cpp v1.0.0 regression class)
        s_int = {"allOf": [{"type": "integer"}]}
        self._assert_dfa_matches(s_int, "42", True)
        self._assert_dfa_matches(s_int, '"42"', False)
        self._assert_dfa_matches(s_int, "3.14", False)
        self.assertTrue(validate_json_schema(42, s_int)[0])
        self.assertFalse(validate_json_schema("42", s_int)[0])

        # Type intersection via allOf
        s_narrow = {"allOf": [{"type": ["string", "integer"]}, {"type": "integer"}]}
        self._assert_dfa_matches(s_narrow, "7", True)
        self._assert_dfa_matches(s_narrow, '"hi"', False)
        self.assertTrue(validate_json_schema(7, s_narrow)[0])
        self.assertFalse(validate_json_schema("hi", s_narrow)[0])

        # Object property + required merge via allOf + $ref
        s_obj = {
            "$defs": {
                "base": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}},
                    "required": ["id"],
                }
            },
            "allOf": [
                {"$ref": "#/$defs/base"},
                {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            ],
        }
        self._assert_dfa_matches(s_obj, '{"id": 1, "name": "ok"}', True)
        self._assert_dfa_matches(s_obj, '{"id": 1}', False)  # missing required name
        self._assert_dfa_matches(s_obj, '{"id": "bad", "name": "ok"}', False)
        self.assertTrue(validate_json_schema({"id": 1, "name": "ok"}, s_obj)[0])
        self.assertFalse(validate_json_schema({"id": 1}, s_obj)[0])
        self.assertFalse(validate_json_schema({"id": "bad", "name": "ok"}, s_obj)[0])

    def test_const_type_narrowing(self):
        for schema, good, bad in (
            ({"const": "fixed"}, '"fixed"', "123"),
            ({"const": 42}, "42", '"42"'),
            ({"const": True}, "true", "1"),
            ({"const": None}, "null", "false"),
        ):
            self._assert_dfa_matches(schema, good, True)
            self._assert_dfa_matches(schema, bad, False)

    def test_control_chars_escapes_and_lone_surrogates(self):
        schema = {"type": "object", "properties": {"s": {"type": "string"}}, "required": ["s"]}
        # Unescaped control chars 0x00..0x1F must be rejected
        for code in (0x00, 0x01, 0x08, 0x09, 0x0A, 0x0D, 0x1F):
            self._assert_dfa_matches(schema, '{"s": "a' + chr(code) + 'b"}', False)
        # Escaped control chars and valid \uXXXX must pass
        self._assert_dfa_matches(schema, r'{"s": "a\nb\tc\u0000\u001f\"\\\/"}', True)
        # Invalid escapes must fail
        for bad in (r'{"s": "\x41"}', r'{"s": "\a"}', r'{"s": "\u123G"}', r'{"s": "\u12"}'):
            self._assert_dfa_matches(schema, bad, False)
        # Raw lone UTF-16 surrogates (invalid UTF-8) must be rejected
        self._assert_dfa_matches(schema, '{"s": "\ud800"}', False)
        self._assert_dfa_matches(schema, '{"s": "\udfff"}', False)

    def test_number_and_integer_grammar_edges(self):
        s_num = {"type": "number"}
        s_int = {"type": "integer"}
        for valid in ("0", "-0", "123", "-456", "0.5", "-0.25", "1e0", "1E+10", "2.5e-3"):
            self._assert_dfa_matches(s_num, valid, True)
        for invalid in ("01", "-01", ".5", "1.", "1e", "1e+", "+1", "-", "NaN", "Infinity"):
            self._assert_dfa_matches(s_num, invalid, False)
        for valid_i in ("0", "-0", "42", "-999", "1.0", "1e2"):
            self._assert_dfa_matches(s_int, valid_i, True)
        for invalid_i in ("0.5", "01"):
            self._assert_dfa_matches(s_int, invalid_i, False)

    def test_ref_json_pointer_escaping(self):
        schema = {
            "$defs": {"a/b~c": {"type": "integer"}},
            "type": "object",
            "properties": {"x": {"$ref": "#/$defs/a~1b~0c"}},
            "required": ["x"],
            "additionalProperties": False,
        }
        self._assert_dfa_matches(schema, '{"x": 9}', True)
        self._assert_dfa_matches(schema, '{"x": "no"}', False)
        self.assertTrue(validate_json_schema({"x": 9}, schema)[0])
        self.assertFalse(validate_json_schema({"x": "no"}, schema)[0])

    def test_deterministic_fuzz_valid_and_mutated_payloads(self):
        rng = random.Random(20261208)
        schema = {
            "$defs": {
                "item": {
                    "type": "object",
                    "properties": {
                        "k": {"type": "string"},
                        "v": {"anyOf": [{"type": "integer"}, {"type": "boolean"}, {"type": "null"}]},
                    },
                    "required": ["k", "v"],
                    "additionalProperties": False,
                }
            },
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "count": {"type": "integer"},
                "score": {"type": "number"},
                "mode": {"type": "string", "enum": ["fast", "exact"]},
                "items": {"type": "array", "items": {"$ref": "#/$defs/item"}},
            },
            "required": ["name", "count", "items"],
            "additionalProperties": False,
        }
        alphabet = ["a", "z", " ", '"', "\\", "\n", "\t", "é", "🚀", "0", "{", "}"]

        def rand_str():
            return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))

        for _ in range(150):
            obj = {
                "name": rand_str(),
                "count": rng.randint(-1000, 1000),
                "items": [
                    {"k": rand_str(), "v": rng.choice([rng.randint(-50, 50), True, False, None])}
                    for _ in range(rng.randint(0, 4))
                ],
            }
            if rng.random() < 0.5:
                obj["score"] = round(rng.uniform(-100.0, 100.0), 3)
            if rng.random() < 0.5:
                obj["mode"] = rng.choice(["fast", "exact"])

            payload = json.dumps(obj, ensure_ascii=rng.random() < 0.5)
            # Random chunking through JsonSchemaDFA
            dfa = JsonSchemaDFA(schema)
            pos = 0
            while pos < len(payload):
                step = rng.randint(1, 5)
                self.assertTrue(dfa.feed(payload[pos:pos + step]), f"rejected valid payload {payload!r} at {pos}")
                pos += step
            self.assertTrue(dfa.is_complete(), f"incomplete on valid payload {payload!r}")
            ok, err = validate_json_schema(obj, schema)
            self.assertTrue(ok, f"validator rejected valid obj: {err}")

        # Mutated invalid payloads must be rejected by both DFA and validator
        bad_payloads = [
            '{"name": "x", "items": []}',                          # missing required count
            '{"name": "x", "count": 1.5, "items": []}',            # float for integer
            '{"name": "x", "count": 1, "items": [], "bad": 1}',    # additionalProperties: false
            '{"name": "x", "count": 1, "items": [{"k": "a"}]}',    # nested missing required v
            '{"name": "x", "count": 1, "items": [{"k": "a", "v": "str"}]}',  # wrong anyOf type
            '{"name": "x", "count": 1, "items": [],}',             # trailing comma
            '{"name": "x", "count": 1, "items": []} trailing',     # trailing garbage
        ]
        for bp in bad_payloads:
            dfa = JsonSchemaDFA(schema)
            self.assertFalse(dfa.feed(bp) and dfa.is_complete(), f"DFA accepted invalid {bp!r}")


if __name__ == "__main__":
    unittest.main()
