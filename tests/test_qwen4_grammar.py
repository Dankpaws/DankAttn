"""Qwen4 constrained decoding (server/qwen4_grammar.py): the tool-call grammar, its masks over the real tokenizer,
and jump-forward spans. Needs $QWEN4_DIR (a Qwen/Qwen4-35B-A3B checkout) for the tokenizer tests.

  QWEN4_DIR=... python3 -m unittest tests/test_qwen4_grammar.py -v
"""
from __future__ import annotations

import os
import sys
import time
import unittest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ROOT, "server"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qwen4_grammar import MARKERS, ToolGrammar, wants_tool_grammar  # noqa: E402
from qwen4_tools import CALL_CLOSE as C, CALL_OPEN as O, parse_content  # noqa: E402
from test_qwen4_chat import COMPAT  # noqa: E402

W = {"type": "function", "function": {"name": "get_weather", "strict": True, "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                                     "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
    "required": ["city"], "additionalProperties": False}}}
R = {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}
P = {"type": "function", "function": {"name": "put", "strict": True, "parameters": {"type": "object", "properties": {
    "o": {"type": "object", "properties": {"k": {"type": "string"}}, "required": ["k"], "additionalProperties": False}},
    "required": ["o"], "additionalProperties": False}}}
GOOD = (O + "\n<function=get_weather>\n<parameter=city>\nNew York\n</parameter>\n<parameter=days>\n3\n</parameter>\n"
        "<parameter=unit>\ncelsius\n</parameter>\n</function>\n" + C)


class TestGrammar(unittest.TestCase):
    def test_accepts_and_rejects(self):
        cases = [
            (dict(tools=[W, R], required=True), GOOD, True),
            (dict(tools=[W], required=True), O + "\n<function=get_weather>\n<parameter=days>\n3\n</parameter>\n</function>", False),
            (dict(tools=[W], required=True), O + "\n<function=get_weather>\n<parameter=days>\nthree", False),
            (dict(tools=[W], required=True), O + "\n<function=get_weather>\n<parameter=unit>\nkelvin", False),
            (dict(tools=[W], required=True), O + "\n<function=get_weather>\n<parameter=zip>", False),
            (dict(tools=[W], required=True), O + "\n<function=rm>", False),
            (dict(tools=[W], required=True), "Sure." + GOOD, False),
            (dict(tools=[W], required=False), "Sure. " + GOOD, True),
            (dict(tools=[R], required=True), O + "\n<function=read>\n<parameter=anything>\nx <b> y\n</parameter>\n</function>\n" + C, True),
            (dict(tools=[P], required=True), O + '\n<function=put>\n<parameter=o>\n{"k": "a<b>\\nc"}\n</parameter>\n</function>\n' + C, True),
            (dict(tools=[W], required=True), O + "\n<function=get_weather>\n<parameter=city>\nx\n</parameter>\n<parameter=city>", False),
        ]
        for kw, text, want in cases:
            tools = kw.pop("tools")
            self.assertEqual(ToolGrammar(tools, **kw).feed(text), want, text)
        self.assertEqual(parse_content(GOOD, [W])[1][0]["function"]["arguments"], '{"city": "New York", "days": 3, "unit": "celsius"}')

    def test_end_rules(self):
        g = ToolGrammar([W], required=True, only="get_weather")
        g.feed(GOOD)
        self.assertTrue(g.is_complete())  # a named call: nothing may follow
        g = ToolGrammar([W, R], required=True)
        self.assertFalse(g.accepts_eos())  # required: the reply can't end before a call
        g.feed(GOOD)
        self.assertTrue(g.accepts_eos() and not g.is_complete())  # parallel calls may follow
        self.assertTrue(ToolGrammar([W], required=False).accepts_eos())  # auto: plain text may end the turn

    def test_forced_prefix(self):
        self.assertEqual(ToolGrammar([W], required=True, only="get_weather").forced_prefix(),
                         O + "\n<function=get_weather>\n<parameter=")
        self.assertEqual(ToolGrammar([W, R], required=True).forced_prefix(), O + "\n<function=")
        self.assertEqual(ToolGrammar([W], required=False).forced_prefix(), "")

    def test_free_parameter_name_classes(self):
        # model-free: on a toy vocabulary, the precomputed name classes allow exactly what a full scan allows
        from qwen4_grammar import REJECT, THINK_END, Q4Masker
        pieces = ["pa", "th", "path", "a b", "é", " ", "=", ">", ">\n", ">\nx", "p>", "x>\n", "\n", "<", "</", "a<b",
                  "<parameter=", O, C, THINK_END, REJECT]

        class View:
            def get_vocab(self):
                return {f"t{i}": i for i in range(len(pieces))}

            def decode(self, ids, skip_special_tokens=False):
                return "".join(pieces[i] for i in ids)

        m = Q4Masker(View())
        extend, close = m.name_classes()
        self.assertEqual(sorted(pieces[t] for t in extend), sorted(["pa", "th", "path", "a b", "é", " ", "="]))
        self.assertEqual(sorted(s for _, s in close), sorted([">", ">\n", ">\nx", "p>", "x>\n"]))
        head = O + "\n<function=read>\n<parameter="
        for text in ("", "pa", "path", "a b", "path>\nx\n</parameter>\n<parameter=", "path>\nx\n</parameter>\n<parameter=path"):
            g = ToolGrammar([R], required=True)
            self.assertTrue(g.feed(head + text), text)
            scan = [t for t in m.scan(g) if m.id_to_str[t] not in MARKERS]
            self.assertEqual(sorted(m.allowed_ids(g, (), {})), sorted(scan), text)

    def test_wants(self):
        self.assertFalse(wants_tool_grammar({}, [R], "auto"))
        self.assertTrue(wants_tool_grammar({}, [R], "required"))
        self.assertTrue(wants_tool_grammar({}, [R, W], "auto"))
        self.assertFalse(wants_tool_grammar({}, [W], "none"))


@unittest.skipIf(COMPAT is None, "set QWEN4_DIR to a Qwen/Qwen4-35B-A3B checkout")
class TestMasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qwen4_chat import SegmentTokenizer
        from qwen4_grammar import Q4Masker, TokView
        cls.st = SegmentTokenizer(os.path.join(COMPAT, "tokenizer.json"))
        cls.v = TokView(cls.st.full, cls.st.plain)
        cls.m = Q4Masker(cls.v)
        cls.eos = (cls.st.full.token_to_id("<|im_end|>"),)

    def test_natural_tokenization_of_a_call_is_always_allowed(self):
        for tools, text in (([W], GOOD), ([R], O + "\n<function=read>\n<parameter=path>\nsrc/a.py\n</parameter>\n</function>\n" + C)):
            g = ToolGrammar(tools, required=True)
            ids = [self.v.id_of[O]] + self.st.plain.encode(text[1:-1], add_special_tokens=False).ids + [self.v.id_of[C]]
            for t in ids:
                self.assertIn(t, self.m.allowed_ids(g, self.eos, {}), repr(self.v.decode([t])))
                g.feed(self.v.decode([t]))
            self.assertIn(self.eos[0], self.m.allowed_ids(g, self.eos, {}))

    def test_unicode_enum_round_trip(self):
        import json
        from engine_frontend import ConstrainedDriver
        from qwen4_tools import validators_for

        choices = ["🚲", "🧪"]
        tools = [{"name": "choose", "strict": True, "parameters": {
            "properties": {"icon": {"type": "string", "enum": choices}}, "required": ["icon"]}}]
        for value in choices:
            text = O + f"\n<function=choose>\n<parameter=icon>\n{value}\n</parameter>\n</function>\n" + C
            ids = self.v.encode(text).ids
            eng = _StubEng()
            grammar = ToolGrammar(tools, required=True, parallel=False)
            driver = ConstrainedDriver(eng, self.v, {}, self.eos, allow_ff=False, masker=self.m, dfa=grammar)
            driver._handle_start(1)
            for tid in ids:
                self.assertIn(tid, eng.masks[-1])
                driver._handle_token(tid)
            self.assertIn(self.eos[0], eng.masks[-1])
            _, calls = parse_content(self.v.decode(ids), tools, validators=validators_for(tools))
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"icon": value})

    def test_control_tokens_only(self):
        g = ToolGrammar([W], required=True)
        a = self.m.allowed_ids(g, self.eos, {})
        self.assertEqual(a, [self.v.id_of[O]])  # not "<" "tool" "_call" ">" in ordinary tokens
        self.assertEqual(self.v.encode(O + "\n<function=").ids[0], self.st.full.token_to_id("<tool_call>"))

    def test_masks_are_fast(self):
        g = ToolGrammar([W, P, R], required=True)
        for text in ("", O + "\n<function=get_weather>\n<parameter=city>\nNew", O + "\n<function=get_weather>\n<parameter=days>\n",
                     O + "\n<function=get_weather>\n", O + "\n<function=read>\n<parameter=pa"):
            s = g.clone()
            s.feed(text)
            t0 = time.time()
            self.m.allowed_ids(s, self.eos, {})
            self.assertLess(time.time() - t0, 0.25, text)

    def test_free_parameter_names_match_full_scan(self):
        # non-strict tools: the precomputed name classes allow exactly what a scan of the whole vocabulary allows
        head = O + "\n<function=read>\n<parameter="
        for text in ("", "pa", "path", "a b", "path>\nx\n</parameter>\n<parameter=", "path>\nx\n</parameter>\n<parameter=path"):
            g = ToolGrammar([R], required=True)
            self.assertTrue(g.feed(head + text), text)
            scan = [t for t in self.m.scan(g) if self.m.id_to_str[t] not in MARKERS]
            self.assertEqual(sorted(self.m.allowed_ids(g, self.eos, {})), sorted(scan), text)


class _StubEng:
    def __init__(self):
        self.ff, self.masks = [], []

    def send_ff(self, rid, ids):
        self.ff.append(list(ids))

    def send_mask(self, rid, ids):
        self.masks.append(list(ids))


@unittest.skipIf(COMPAT is None, "set QWEN4_DIR to a Qwen/Qwen4-35B-A3B checkout")
class TestJumpForwardHoldsLastToken(unittest.TestCase):
    """A forced span never includes its last token, so the model can merge it with what follows."""

    def test_driver(self):
        import engine_frontend as ef
        from qwen4_chat import SegmentTokenizer
        from qwen4_grammar import Q4Masker, TokView
        st = SegmentTokenizer(os.path.join(COMPAT, "tokenizer.json"))
        v = TokView(st.full, st.plain)
        m = Q4Masker(v)
        eng = _StubEng()
        g = ToolGrammar([W], required=True, only="get_weather")
        forced = g.forced_prefix()
        d = ef.ConstrainedDriver(eng, v, {}, (248046,), False, "", masker=m, dfa=g)
        d.rid = 1
        d._send_next()
        full = v.encode(forced).ids
        self.assertEqual(eng.ff, [full[:-1]])               # held back: the last token of the span
        self.assertIn(full[-1], eng.masks[-1])              # ...which the mask still allows
        self.assertTrue(forced.startswith(v.decode(eng.ff[0])))
        eng2 = _StubEng()
        d2 = ef.ConstrainedDriver(eng2, v, {}, (248046,), False, "", masker=m, dfa=ToolGrammar([W], required=True, only="get_weather"), ff_hold_last=False)
        d2.rid = 1
        d2._send_next()
        self.assertEqual(eng2.ff, [full])


if __name__ == "__main__":
    unittest.main()
