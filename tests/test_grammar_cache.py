"""Unit tests for shared grammar program, token-class, and mask caching."""
from __future__ import annotations

import gc
import io
import itertools
import json
import os
import struct
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "server")))

from engine_frontend import ConstrainedDriver, _advance_think  # noqa: E402
from json_schema_dfa import JsonSchemaDFA, MaskIds, VocabMasker, pack_u32_ids, validate_json_schema  # noqa: E402
from qwen4_grammar import Q4Masker, ToolGrammar  # noqa: E402
from qwen4_tools import CALL_CLOSE, CALL_OPEN  # noqa: E402
from tool_grammar import ernie_tool_grammar, hy4_tool_grammar  # noqa: E402


class _ToyTok:
    """Minimal HuggingFace-Tokenizer-compatible stub with single-char and merged pieces."""

    def __init__(self, pieces: list[str]):
        self._pieces = list(pieces)
        self._vocab = {p: i for i, p in enumerate(self._pieces)}

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self._pieces[i] for i in ids)


def _toy_tok() -> _ToyTok:
    chars = list(
        '{}[]":, \n\ttruefalsn0123456789.-_'
        'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ<>/=\\!?'
    )
    merged = [
        '{"', '":', '",', '"}', '[]', 'true', 'false', 'null',
        'city', 'unit', 'Austin', 'Boston', 'metric', 'imperial',
        'get_weather', 'search', 'query', 'limit', 'filters', 'tags',
        '<function=', '<parameter=', '</parameter>', '</function>',
        '\n</parameter>', '>\n', '": "', '", "',
        CALL_OPEN, CALL_CLOSE, "\ufdd2",
    ]
    seen = set()
    pieces = []
    for p in chars + merged:
        if p not in seen:
            seen.add(p)
            pieces.append(p)
    return _ToyTok(pieces)


SCHEMAS = [
    {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "limit": {"type": "integer"},
            "dry_run": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["city", "limit"],
        "additionalProperties": False,
    },
    {
        "$defs": {
            "filter": {
                "type": "object",
                "properties": {
                    "kind": {"enum": ["exact", "prefix"]},
                    "meta": {"const": {"v": 1}},
                },
                "required": ["kind", "meta"],
                "additionalProperties": False,
            }
        },
        "allOf": [
            {"type": "object", "properties": {"f": {"$ref": "#/$defs/filter"}}, "required": ["f"]},
        ],
    },
    {
        "anyOf": [
            {"const": {"x": 1}},
            {"const": [1, 2]},
        ]
    },
    {
        "type": "object",
        "properties": {
            "code": {"type": "string", "minLength": 2, "maxLength": 4},
            "pair": {"type": "array", "prefixItems": [{"type": "integer"}, {"type": "string"}], "items": False},
        },
        "patternProperties": {"^x_": {"type": "integer", "minimum": 0, "maximum": 9}},
        "required": ["code"],
        "additionalProperties": False,
    },
]

JSON_PREFIXES = [
    (SCHEMAS[0], '{"city":"Austin","limit":10,"dry_run":false,"tags":["a","b"]}'),
    (SCHEMAS[1], '{"f":{"kind":"exact","meta":{"v":1}}}'),
    (SCHEMAS[2], '{"x":1}'),
    (SCHEMAS[2], '[1,2]'),
    (SCHEMAS[3], '{"code":"ab","pair":[1,"ok"],"x_1":5}'),
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "unit": {"type": "string", "enum": ["metric", "imperial"]},
                    "filters": {
                        "type": "object",
                        "properties": {"limit": {"type": "integer"}},
                        "required": ["limit"],
                        "additionalProperties": False,
                    },
                },
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]


class _ByteTok(_ToyTok):
    def decode(self, ids, skip_special_tokens=False):
        return b"".join(self._pieces[i] for i in ids).decode("utf-8", "replace")


class TestGrammarCache(unittest.TestCase):
    def test_schema_key_and_exact_json_strings(self):
        from decimal import Decimal
        from json_schema_dfa import WireFloat, exact_dumps

        text = '"\\\b\f\n\r\t\0 café \U0001f9ed \ud812'
        value = {text: [text, True, False, None, -2, 0.125], "a": {"字": "Ω"}}
        for ascii_only, ordered, separators in itertools.product(
                (True, False), (True, False), ((",", ":"), (", ", ": "))):
            opts = dict(ensure_ascii=ascii_only, sort_keys=ordered, separators=separators)
            self.assertEqual(exact_dumps(value, **opts), json.dumps(value, **opts))
        literal = "1.0000000000000000000000000001"
        numbers = [WireFloat(literal), Decimal(literal)]
        self.assertEqual(exact_dumps({text: numbers}, ensure_ascii=True),
                         "{" + json.dumps(text) + ":[" + literal + "," + literal + "]}")

    def test_validated_responses_keep_independent_validators(self):
        import json_schema_dfa as js
        from engine_frontend import BadRequest, parse_chat_params

        def check(spec):
            body = {"response_format": {"type": "json_schema", "json_schema": {"schema": spec}}}
            return parse_chat_params(body)["response_format"]["schema"]

        spec = {"type": "array", "items": {"type": "string"}}
        with mock.patch.dict(os.environ, DANKATTN_GRAMMAR_CACHE="1"), \
                mock.patch.object(js, "_CHECKED_SCHEMAS", js._LRU(2)), \
                mock.patch.object(js, "_check_draft", wraps=js._check_draft) as inspect:
            first = check(spec)
            second = check(json.loads(json.dumps(spec)))
            self.assertEqual(inspect.call_count, 1)
            self.assertIsNot(first.validator, second.validator)
            self.assertTrue(first.validator.is_valid(["one"]))
            self.assertFalse(second.validator.is_valid([1]))
            spec["items"]["type"] = "invalid"
            for _ in range(2):
                with self.assertRaises(BadRequest):
                    check(spec)
            self.assertEqual(inspect.call_count, 3)
            spec["items"]["type"] = "string"
            with mock.patch.dict(os.environ, DANKATTN_GRAMMAR_CACHE="0"):
                check(spec)
            self.assertEqual(inspect.call_count, 4)
            check({"type": "integer"})
            check({"type": "boolean"})
            check(spec)
            self.assertEqual(inspect.call_count, 7)
            check({"type": ["string", "integer"]})
            with self.assertRaises(BadRequest):
                check({"type": ("string", "integer")})

    def test_large_tool_lists_reuse_only_successful_schema_checks(self):
        import json_schema_dfa as js
        from engine_frontend import BadRequest
        from qwen4_tools import validators_for

        tools = [{"function": {"name": f"fn{i}", "strict": True, "parameters": {
            "type": "object", "properties": {"n": {"const": i}}, "required": ["n"]}}}
                 for i in range(100)]
        with mock.patch.dict(os.environ, DANKATTN_GRAMMAR_CACHE="1"), \
                mock.patch.object(js, "_CHECKED_SCHEMAS", js._LRU(js._CHECKED_SCHEMAS.capacity)), \
                mock.patch.object(js, "_check_draft", wraps=js._check_draft) as check:
            first = validators_for(tools)
            second = validators_for(json.loads(json.dumps(tools)))
            self.assertEqual(check.call_count, len(tools))
            self.assertIsNot(first["fn0"], second["fn0"])
            spec = tools[0]["function"]["parameters"]
            spec["properties"]["n"]["const"] = -1
            edited = validators_for(tools[:1])
            self.assertTrue(edited["fn0"].is_valid({"n": -1}))
            self.assertFalse(first["fn0"].is_valid({"n": -1}))
            self.assertTrue(second["fn0"].is_valid({"n": 0}))
            with mock.patch.dict(os.environ, DANKATTN_GRAMMAR_CACHE="0"):
                validators_for(tools[:1])
            self.assertEqual(check.call_count, len(tools) + 2)
            # A tuple serializes exactly like the valid list in the cache.
            spec["required"] = ("n",)
            for _ in range(2):
                with self.assertRaises(BadRequest):
                    validators_for(tools[:1])
            self.assertEqual(check.call_count, len(tools) + 4)

    def test_checked_schemas_keep_supplementary_characters_distinct(self):
        import json_schema_dfa as js
        from engine_frontend import BadRequest, parse_chat_params
        from qwen4_tools import validators_for

        scalar, pair = "\U00010000", "\ud800\udc00"
        spec = {"required": [scalar, pair]}
        invalid = {"required": [scalar, scalar]}
        self.assertEqual(json.dumps(spec), json.dumps(invalid))
        with mock.patch.dict(os.environ, DANKATTN_GRAMMAR_CACHE="1"), \
                mock.patch.object(js, "_CHECKED_SCHEMAS", js._LRU(8)):
            parse_chat_params({"response_format": {"type": "json_schema", "json_schema": {"schema": spec}}})
            with self.assertRaises(BadRequest):
                parse_chat_params({"response_format": {"type": "json_schema", "json_schema": {"schema": invalid}}})
            with self.assertRaises(BadRequest):
                validators_for([{"function": {"name": "test", "parameters": invalid}}])

    def test_unenforced_tools_still_check_schemas_and_exact_numbers(self):
        import json_schema_dfa as js
        from engine_frontend import BadRequest
        from qwen4_tools import validators_for

        def read(spec, strict=False):
            fn = {"name": "tool", "strict": strict, "parameters": spec}
            return validators_for([{"function": fn}], strict_only=True)["tool"]

        for enabled in ("0", "1"):
            with mock.patch.dict(os.environ, DANKATTN_GRAMMAR_CACHE=enabled), \
                    mock.patch.object(js, "_CHECKED_SCHEMAS", js._LRU(32)), \
                    mock.patch.object(js, "_exact_validator", wraps=js._exact_validator) as build:
                valid = {"type": "object", "properties": {"x": {"const": None}}}
                self.assertIsNone(read(valid))
                for bad in (
                    {"type": "invalid"},
                    {"anyOf": [True, {"$ref": "#/missing"}]},
                    {"required": ("x",)},
                    {"type": "object", "properties": {"x": {"const": float("nan")}}},
                    {"const": float("inf")},
                    {"const": js.WireFloat("NaN")},
                ):
                    with self.assertRaises(BadRequest):
                        read(bad)
                build.assert_not_called()
                validator = read(valid, strict=True)
                build.assert_called_once()
                self.assertTrue(validator.is_valid({"x": None}))
                self.assertFalse(validator.is_valid({"x": 1}))

    def test_schema_check_keys_preserve_wire_floats_and_object_order_independence(self):
        import json_schema_dfa as js

        left = {"const": js.WireFloat("1.00000000000000001"), "title": "💡"}
        right = dict(left, const=js.WireFloat("1.00000000000000002"))
        self.assertEqual(float(left["const"]), float(right["const"]))
        self.assertNotEqual(js._check_fingerprint(left), js._check_fingerprint(right))
        for schema in (left, {"required": ["💡"], "type": "object"}):
            self.assertEqual(js._check_fingerprint(schema),
                             js._check_fingerprint(dict(reversed(schema.items()))))

    def test_meta_schema_matches_draft_on_nested_resources(self):
        import json_schema_dfa as js

        for nested in (True, False, {"type": "integer"}, {"minLength": 2.0},
                       {"type": "invalid"}, {"required": ["same", "same"]},
                       {"multipleOf": 0}, {"maxProperties": 0.5}, {"items": []},
                       {"anyOf": []}, {"pattern": "["}, {"$anchor": "bad anchor"}):
            for schema in (nested, {"properties": {"p": nested}}, {"anyOf": [True, nested]},
                           {"$defs": {"child": nested}}, {"prefixItems": [False, nested]}):
                with self.subTest(schema=schema):
                    try:
                        js.Draft202012Validator.check_schema(schema)
                    except js.SchemaError:
                        with self.assertRaises(js.SchemaError):
                            js._check_draft(js._exact_numbers(schema))
                    else:
                        js._check_draft(js._exact_numbers(schema))

    def test_meta_schema_checks_exact_counts_and_tiny_positive_divisors(self):
        import json_schema_dfa as js
        from request_json import decode_request

        for enabled in ("0", "1"):
            with mock.patch.dict(os.environ, DANKATTN_GRAMMAR_CACHE=enabled):
                for _ in range(2):
                    schema = decode_request(b'{"items":{"multipleOf":1e-400},"minItems":1.0}')
                    validator = js.schema_validator(schema)
                    self.assertTrue(js.valid_json_text("[3e-400]", validator))
                    self.assertFalse(js.valid_json_text("[3.5e-400]", validator))
                    for raw in (b'{"maxLength":-1e-400}',
                                b'{"items":{"minItems":1.00000000000000001}}',
                                b'{"anyOf":[true,{"minProperties":1e-400}]}'):
                        with self.assertRaises(ValueError):
                            js.schema_validator(decode_request(raw), check_only=True)

    def test_pattern_deadline_does_not_charge_python_thread_handoffs(self):
        import json_schema_dfa as js

        pattern = r"^value[0-9]+$"
        real = js._compile_pattern(pattern)
        with mock.patch.object(js, "_compile_pattern") as make:
            search = make.return_value.search
            search.side_effect = real.search
            self.assertTrue(js._matches(pattern, "value12"))
            self.assertFalse(js._matches(pattern, "valuex"))
            search.assert_called_with("valuex", concurrent=False, timeout=0.01)
            search.side_effect = TimeoutError()
            with self.assertRaisesRegex(ValueError, "schema pattern timed out"):
                js._matches(pattern, "value12")

        start = threading.Barrier(6)
        def check(offset):
            start.wait(timeout=10)
            for i in range(500):
                self.assertTrue(js._matches(pattern, f"value{offset + i}"))
                self.assertFalse(js._matches(pattern, f"value{offset + i}x"))
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(check, range(6)))

    def test_pattern_intersections_have_per_choice_budgets(self):
        letters = "abcdefghij"
        schema = {"type": "object", "additionalProperties": False,
                  "patternProperties": {ch: {"type": "integer"} for ch in letters}}
        keys = ["".join(chars) for n in range(1, len(letters) + 1)
                for chars in itertools.combinations(letters, n)]
        with mock.patch.dict(os.environ, DANKATTN_GRAMMAR_CACHE="1"):
            template = JsonSchemaDFA(schema)

            def check(key):
                cursor = JsonSchemaDFA(schema)
                self.assertIs(cursor.schema, template.schema)
                self.assertTrue(cursor.feed(json.dumps({key: 0})) and cursor.is_complete())

            for key in keys:
                check(key)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(check, reversed(keys)))

            # One choice can still exceed the bound. It cannot exhaust the
            # second choice, a later request or the shared template.
            first, second = [ConstrainedDriver(None, None, {}, (), masker=object(), dfa=template).dfa
                             for _ in range(2)]
            with self.assertRaisesRegex(ValueError, "expansion budget"):
                first.feed(json.dumps(dict.fromkeys(keys, 0)))
            self.assertTrue(second.feed('{"abcdefghij":0}') and second.is_complete())
            check(letters)

    def test_fragment_mapping_is_part_of_tokenizer_identity(self):
        with mock.patch.dict(os.environ, DANKATTN_GRAMMAR_CACHE="1"):
            dfa = JsonSchemaDFA({"const": "é"})
            self.assertTrue(dfa.feed(b'"\xc3'))
            for tails, expected in (([b"\xa9", b"\xa8"], 2), ([b"\xa8", b"\xa9"], 3)):
                masker = Q4Masker(_ByteTok([b'"', b"\xc3", *tails]))
                self.assertEqual(masker.allowed_ids(dfa), [expected])

    def test_property_probes_preserve_key_constraints(self):
        schema = {"type": "object", "maxProperties": 2, "additionalProperties": False,
                  "patternProperties": {"^x": {"type": "integer"}, "^xx": False},
                  "properties": {"é": True, "a": False}}
        for cache in ("0", "1"):
            with mock.patch.dict(os.environ, DANKATTN_GRAMMAR_CACHE=cache):
                dfa = JsonSchemaDFA(schema)
                self.assertTrue(dfa.feed('{"x":0,"'))
                original = dfa.cache_key()
                for piece in ('', 'x', 'x"', 'xx"', 'x2":false', 'x2":1,', 'a"', r'\u0078"',
                              'é":true}', '\ud800', '\0', r'x\ud83d\ude80":2}', b'\xc3', b'\xff'):
                    self.assertEqual(dfa.accepts_token(piece), dfa.clone().feed(piece), repr(piece))
                self.assertEqual(dfa.cache_key(), original)
                self.assertFalse(dfa.accepts_token('x"'))
                self.assertFalse(dfa.accepts_token('xx"'))
                self.assertFalse(dfa.accepts_token('x2":1,'))
                self.assertTrue(dfa.feed(r'x\ud83d') and dfa.feed(r'\ude80":2}') and dfa.is_complete())
                self.assertTrue(JsonSchemaDFA({"maxProperties": 0}).feed("{}"))
                self.assertFalse(JsonSchemaDFA({"maxProperties": 0}).feed('{"'))

    def test_property_fragments_respect_resolved_rules_and_dead_states(self):
        tok = _ByteTok([b'"', b'\xc3', b'\xa9', b'\xf0', b'a'])
        for cache in ("0", "1"):
            with mock.patch.dict(os.environ, DANKATTN_GRAMMAR_CACHE=cache):
                for extra in ({"$defs": {"no": False}, "additionalProperties": {"$ref": "#/$defs/no"}},
                              {"additionalProperties": False, "patternProperties": {"^x": False}}):
                    dfa = JsonSchemaDFA(dict(extra, properties={"é": True, "a": False}))
                    self.assertTrue(dfa.feed('{"'))
                    for masker in (Q4Masker(tok), VocabMasker(tok)):
                        self.assertEqual(masker.allowed_ids(dfa), [1])
                        split = dfa.clone()
                        self.assertTrue(split.feed(b'\xc3'))
                        self.assertEqual(masker.allowed_ids(split), [2])
                        self.assertTrue(split.feed(b'\xa9":1}') and split.is_complete())
                        self.assertFalse(dfa.accepts_token(b'\xf0'))
                        dead = dfa.clone()
                        self.assertFalse(dead.feed("a"))
                        self.assertFalse(dead.feed(b'\xc3'))
                        self.assertTrue(dead.dead)
                        self.assertEqual(masker.allowed_ids(dead), [])

    def test_qwen_embedded_json_bytes_cross_the_parameter_delimiter(self):
        tools = [{"name": "choose", "strict": True, "parameters": {
            "properties": {"obj": {"type": "object"}}, "required": ["obj"]}}]
        raw = '{"é":"🚲"}\n</parameter>\n</function>\n'.encode()
        for cache in ("0", "1"):
            with mock.patch.dict(os.environ, DANKATTN_GRAMMAR_CACHE=cache):
                start = ToolGrammar(tools, required=True, parallel=False)
                self.assertTrue(start.feed(CALL_OPEN + "\n<function=choose>\n<parameter=obj>\n"))
                target = start.clone()
                self.assertTrue(target.feed(raw.decode()) and target.feed(CALL_CLOSE) and target.is_complete())
                for i in range(len(raw) + 1):
                    state = start.clone()
                    self.assertTrue(state.feed(raw[:i]) and state.feed(raw[i:]) and state.feed(CALL_CLOSE), i)
                    self.assertEqual(state.cache_key(), target.cache_key())
                # Split inside the first key, then consume the rest in one token.
                masker = Q4Masker(_ByteTok([raw[:3], raw[3:], b'\xff', CALL_CLOSE.encode()]))
                split = start.clone()
                self.assertEqual(masker.allowed_ids(split), [0])
                self.assertTrue(split.feed(masker.fragments[0]))
                self.assertEqual(masker.allowed_ids(split), [1])
                self.assertTrue(split.feed(masker.fragments[1]))
                self.assertEqual(masker.allowed_ids(split), [3])
                for raw_bad in (b'{"\xff', ('{"' + CALL_OPEN + '":0}').encode(), b'{"x":\xc3'):
                    state = start.clone()
                    self.assertFalse(state.feed(raw_bad))
                    self.assertTrue(state.dead)
                    self.assertFalse(state.feed("{}"))

    def test_qwen_enum_split_across_byte_tokens(self):
        tok = _ByteTok([bytes([i]) for i in range(256)] + [CALL_OPEN.encode(), CALL_CLOSE.encode()])
        masker = Q4Masker(tok)
        choices = ["🚲", "🧪"]
        tools = [{"name": "choose", "strict": True, "parameters": {
            "properties": {"icon": {"enum": choices}}, "required": ["icon"]}}]
        grammar = ToolGrammar(tools, required=True, parallel=False)
        self.assertEqual(masker.allowed_ids(grammar), [256])
        self.assertTrue(grammar.feed(CALL_OPEN + "\n<function=choose>\n<parameter=icon>\n"))
        for text in choices:
            engine = mock.Mock()
            driver = ConstrainedDriver(engine, tok, {}, (258,), allow_ff=False, masker=masker, dfa=grammar)
            driver._handle_start(1)
            driver._handle_spec_probe(list(text.encode()))
            probe = engine.send_spec_masks.call_args.args[1]
            self.assertEqual(len(probe), 4)
            for i, tid in enumerate(text.encode()):
                self.assertIn(tid, engine.send_mask.call_args.args[1])
                driver._handle_token(tid)
                self.assertEqual(engine.send_mask.call_args.args[1], probe[i])
                if i < 3:
                    self.assertEqual(driver.dfa.forced_prefix(), "")
                    self.assertFalse(driver.dfa.clone().feed(b"\x00"))
            self.assertEqual(driver.dfa.buf, text)
            self.assertTrue(driver.dfa.feed("\n</parameter>\n</function>\n" + CALL_CLOSE))
            self.assertTrue(driver.dfa.is_complete())

    def test_default_on_and_opt_out(self):
        tok = _toy_tok()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DANKATTN_GRAMMAR_CACHE", None)
            dfa_on = JsonSchemaDFA(SCHEMAS[0])
            masker_on = VocabMasker(tok)
            q4_on = Q4Masker(tok)
            self.assertIsNotNone(dfa_on._grammar_id)
            self.assertIsNotNone(masker_on._tables)
            self.assertIsNotNone(q4_on._tables)

        with mock.patch.dict(os.environ, {"DANKATTN_GRAMMAR_CACHE": "0"}):
            dfa_off = JsonSchemaDFA(SCHEMAS[0])
            masker_off = VocabMasker(tok)
            q4_off = Q4Masker(tok)
            self.assertIsNone(dfa_off._grammar_id)
            self.assertIsNone(masker_off._tables)
            self.assertIsNone(q4_off._tables)

    def test_json_mask_parity(self):
        tok = _toy_tok()
        with mock.patch.dict(os.environ, {"DANKATTN_GRAMMAR_CACHE": "0"}):
            m_off = VocabMasker(tok)
        with mock.patch.dict(os.environ, {"DANKATTN_GRAMMAR_CACHE": "1"}):
            m_on = VocabMasker(tok)

        for schema, text in JSON_PREFIXES:
            with mock.patch.dict(os.environ, {"DANKATTN_GRAMMAR_CACHE": "0"}):
                d_off = JsonSchemaDFA(schema)
            with mock.patch.dict(os.environ, {"DANKATTN_GRAMMAR_CACHE": "1"}):
                d_on = JsonSchemaDFA(schema)

            c_off, c_on = {}, {}
            for i in range(len(text) + 1):
                ids_off = m_off.allowed_ids(d_off, eos_ids=(0,), cache=c_off)
                ids_on = m_on.allowed_ids(d_on, eos_ids=(0,), cache=c_on)
                self.assertEqual(ids_on, ids_off, f"mismatch at offset {i} in {text!r}")
                self.assertEqual(d_on.forced_prefix(), d_off.forced_prefix())
                self.assertEqual(d_on.is_complete(), d_off.is_complete())
                if i < len(text):
                    self.assertTrue(d_off.feed(text[i]))
                    self.assertTrue(d_on.feed(text[i]))

    def test_qwen4_tool_mask_parity(self):
        tok = _toy_tok()
        with mock.patch.dict(os.environ, {"DANKATTN_GRAMMAR_CACHE": "0"}):
            m_off = Q4Masker(tok)
        with mock.patch.dict(os.environ, {"DANKATTN_GRAMMAR_CACHE": "1"}):
            m_on = Q4Masker(tok)

        samples = [
            (
                dict(required=True, only=None, parallel=True),
                f"{CALL_OPEN}\n<function=get_weather>\n<parameter=city>\nAustin\n</parameter>\n"
                f"<parameter=unit>\nmetric\n</parameter>\n"
                f'<parameter=filters>\n{{"limit":5}}\n</parameter>\n</function>\n{CALL_CLOSE}',
            ),
            (
                dict(required=False, only=None, parallel=False),
                f"hello {CALL_OPEN}\n<function=search>\n<parameter=query>\nabc\n</parameter>\n</function>\n{CALL_CLOSE}",
            ),
        ]
        for kwargs, text in samples:
            with mock.patch.dict(os.environ, {"DANKATTN_GRAMMAR_CACHE": "0"}):
                g_off = ToolGrammar(TOOLS, **kwargs)
            with mock.patch.dict(os.environ, {"DANKATTN_GRAMMAR_CACHE": "1"}):
                g_on = ToolGrammar(TOOLS, **kwargs)

            c_off, c_on = {}, {}
            for i in range(len(text) + 1):
                self.assertEqual(
                    m_on.allowed_ids(g_on, eos_ids=(0,), cache=c_on),
                    m_off.allowed_ids(g_off, eos_ids=(0,), cache=c_off),
                    f"qwen4 mismatch at offset {i}",
                )
                self.assertEqual(g_on.forced_prefix(), g_off.forced_prefix())
                self.assertEqual(g_on.is_complete(), g_off.is_complete())
                self.assertEqual(g_on.accepts_eos(), g_off.accepts_eos())
                if i < len(text):
                    self.assertTrue(g_off.feed(text[i]))
                    self.assertTrue(g_on.feed(text[i]))

    def test_ernie_and_hy4_parity(self):
        tok = _toy_tok()
        with mock.patch.dict(os.environ, {"DANKATTN_GRAMMAR_CACHE": "0"}):
            m_off = VocabMasker(tok)
            e_off = ernie_tool_grammar(TOOLS, "named", "get_weather")
            h_off = hy4_tool_grammar(TOOLS, "named", "get_weather")
        with mock.patch.dict(os.environ, {"DANKATTN_GRAMMAR_CACHE": "1"}):
            m_on = VocabMasker(tok)
            e_on = ernie_tool_grammar(TOOLS, "named", "get_weather")
            h_on = hy4_tool_grammar(TOOLS, "named", "get_weather")

        ernie_text = '<ernie:tool_call>{"name":"get_weather","arguments":{"city":"Austin"}}</ernie:tool_call>'
        for i in range(len(ernie_text) + 1):
            self.assertEqual(m_on.allowed_ids(e_on, (0,)), m_off.allowed_ids(e_off, (0,)))
            if i < len(ernie_text):
                self.assertTrue(e_off.feed(ernie_text[i]))
                self.assertTrue(e_on.feed(ernie_text[i]))

        self.assertEqual(h_on.forced_prefix(), h_off.forced_prefix())
        self.assertEqual(m_on.allowed_ids(h_on, (0,)), m_off.allowed_ids(h_off, (0,)))

    def test_validate_frozen_const_and_enum(self):
        with mock.patch.dict(os.environ, {"DANKATTN_GRAMMAR_CACHE": "1"}):
            d_obj = JsonSchemaDFA({"const": {"x": 1}})
            d_arr = JsonSchemaDFA({"const": [1, 2]})
            d_enum = JsonSchemaDFA({"enum": [{"a": 1}, [2, 3], True, 1]})

        self.assertTrue(validate_json_schema({"x": 1}, d_obj.schema)[0])
        self.assertFalse(validate_json_schema({"x": True}, d_obj.schema)[0])
        self.assertFalse(validate_json_schema({"x": 2}, d_obj.schema)[0])

        self.assertTrue(validate_json_schema([1, 2], d_arr.schema)[0])
        self.assertFalse(validate_json_schema([True, 2], d_arr.schema)[0])

        self.assertTrue(validate_json_schema({"a": 1}, d_enum.schema)[0])
        self.assertTrue(validate_json_schema([2, 3], d_enum.schema)[0])
        self.assertTrue(validate_json_schema(True, d_enum.schema)[0])
        self.assertTrue(validate_json_schema(1, d_enum.schema)[0])
        self.assertFalse(validate_json_schema(False, d_enum.schema)[0])
        self.assertFalse(validate_json_schema({"a": True}, d_enum.schema)[0])

    def test_frozen_immutability_and_caller_mutation_isolation(self):
        src = {"type": "object", "properties": {"k": {"type": "string"}}, "required": ["k"]}
        with mock.patch.dict(os.environ, {"DANKATTN_GRAMMAR_CACHE": "1"}):
            dfa = JsonSchemaDFA(src)
            src["required"].append("other")
            with self.assertRaises(TypeError):
                dfa.schema["required"].append("mutated")
            self.assertEqual(list(dfa.schema["required"]), ["k"])

    def test_pack_u32_ids_and_advance_think(self):
        ids = MaskIds(100, [1, 42, 99])
        packed = pack_u32_ids(ids)
        self.assertEqual(packed, struct.pack("<3I", 1, 42, 99))
        self.assertIs(pack_u32_ids(ids), packed)
        self.assertEqual(pack_u32_ids([]), b"")
        self.assertEqual(pack_u32_ids([7]), struct.pack("<I", 7))

        buf = ""
        for chunk in ["hello ", "world ", "</th", "in"]:
            closed, buf, tail = _advance_think(buf, chunk, "</think>")
            self.assertFalse(closed)
            self.assertLessEqual(len(buf), len("</think>") - 1)
        closed, buf, tail = _advance_think(buf, "k>{\"a\":1}", "</think>")
        self.assertTrue(closed)
        self.assertEqual(buf, "")
        self.assertEqual(tail, '{"a":1}')

    def test_grammar_prof_emits_record(self):
        tok = _toy_tok()
        buf = io.StringIO()
        with mock.patch.dict(os.environ, {"DANKATTN_GRAMMAR_CACHE": "1", "DANKATTN_GRAMMAR_PROF": "1"}):
            with mock.patch.object(sys, "stderr", buf):
                masker = VocabMasker(tok)
                dfa = JsonSchemaDFA(SCHEMAS[0])
                masker.allowed_ids(dfa, (0,))
                del dfa
                gc.collect()
        self.assertIn("grammar_prof ", buf.getvalue())
        self.assertIn("mask_calls=1", buf.getvalue())

    def test_concurrent_cursors_isolated(self):
        tok = _toy_tok()
        with mock.patch.dict(os.environ, {"DANKATTN_GRAMMAR_CACHE": "0"}):
            m_off = VocabMasker(tok)
        with mock.patch.dict(os.environ, {"DANKATTN_GRAMMAR_CACHE": "1"}):
            m_on = VocabMasker(tok)

        errors: list[Exception] = []
        barrier = threading.Barrier(8)

        def worker(idx: int):
            try:
                schema, text = JSON_PREFIXES[idx % len(JSON_PREFIXES)]
                barrier.wait()
                with mock.patch.dict(os.environ, {"DANKATTN_GRAMMAR_CACHE": "1"}):
                    d_on = JsonSchemaDFA(schema)
                with mock.patch.dict(os.environ, {"DANKATTN_GRAMMAR_CACHE": "0"}):
                    d_off = JsonSchemaDFA(schema)
                for ch in text:
                    if m_on.allowed_ids(d_on, (0,)) != m_off.allowed_ids(d_off, (0,)):
                        raise AssertionError(f"thread {idx} mask mismatch")
                    d_on.feed(ch)
                    d_off.feed(ch)
                if not d_on.is_complete():
                    raise AssertionError(f"thread {idx} incomplete")
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
