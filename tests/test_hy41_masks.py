"""The optional Hy4.1 mask cache must match the unconstrained scan in ID order."""
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "server")))
from hy41_masks import ToolMasks
from json_schema_dfa import VocabMasker
from tool_grammar import Hy4ToolGrammar as G


class TinyVocab:
    def __init__(self):
        self.pieces = ["", "<0xA0>", "�", "京", "🙂", "work", "work.", "work.config", "🎯", "東", "東京", "test"]
        self.pieces += list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_\t\r\n :/<>{}123456789")
        for delim in [G.VAL_CLOSE, G.CALL_OPEN, G.CALL_CLOSE, G.KEY_OPEN, G.KEY_CLOSE]:
            self.pieces += [delim, "<foo>" + delim, "foo" + delim + "bad"]
            for split in range(len(delim)):
                self.pieces.extend([delim[split:], delim[split:] + "x", delim[split:] + G.CALL_CLOSE])
        self.pieces = list(dict.fromkeys(self.pieces))

    def get_vocab(self):
        return {piece: i for i, piece in enumerate(self.pieces)}

    def decode(self, ids, skip_special_tokens=False):
        return "�" if ids == [1] else self.pieces[ids[0]]


def fn(name, keys=(), required=()):
    return dict(function=dict(name=name, parameters=dict(properties={k: {} for k in keys}, required=list(required))))


def cases():
    def arg(key, val):
        return G.KEY_OPEN + key + G.KEY_CLOSE + G.VAL_OPEN + val + G.VAL_CLOSE

    def turn(name, *args):
        return G.CALL_OPEN + name + "\n" + "".join(args) + G.CALL_CLOSE

    def doc(*calls):
        return " " + G.OUTER_OPEN + "\n".join(calls) + G.OUTER_CLOSE + " "

    a = fn("work", ["path", "path2"], ["path"])
    ab = fn("work.config", ["path", "東京"], ["東京"])
    b = fn("work", ["test"], ["test"])
    u = fn("東京🙂", ["🎯"], ["🎯"])
    yield [a], doc(turn("work", arg("path", "/tmp/<weird>file")))
    yield [a, ab], doc(turn("work.config", arg("東京", "a</arg_val<")), turn("work", arg("path", "x"), arg("path2", "")))
    yield [u, b], doc(turn("東京🙂", arg("🎯", "漢🎯🙂")), turn("work", arg("test", "bar")))
    yield [b], doc(turn("work", arg("test", "test")))
    yield [fn("work")], doc(turn("work", arg("arbitrary", "A" * 2)))
    yield [fn("work", ["path"], [])], doc(turn("work"))


class ToolMaskTest(unittest.TestCase):
    def setUp(self):
        self.ref = VocabMasker(TinyVocab())
        self.fast = ToolMasks(self.ref)

    def check(self, case):
        tools, text = case
        dfa = G(tools)
        for ix, ch in enumerate(text + " "):
            key = dfa.cache_key()
            eos = (2, 7) if ix % 2 else (4,)
            want = self.ref.allowed_ids(dfa, eos)
            got = self.fast.allowed_ids(dfa, eos)
            self.assertEqual(got, want, (key, ix))
            self.assertEqual(key, dfa.cache_key())
            self.assertEqual(got.vocab_size, self.ref.size)
            self.assertTrue(dfa.feed(ch), (key, ix))
        self.assertTrue(dfa.is_complete())
        self.assertEqual(self.fast.allowed_ids(dfa, (91,)), [91])
        self.assertEqual(self.fast.allowed_ids(dfa, (92,)), [92])

    def test_boundaries_schema_and_eviction(self):
        self.ref.MAX_STATES = 97
        self.ref.MAX_CACHED_IDS = 2500
        for case in cases():
            self.check(case)
        self.assertLessEqual(self.fast.count, self.ref.MAX_CACHED_IDS)
        self.assertLessEqual(len(self.fast.states), self.ref.MAX_STATES)

    def test_shared_concurrent_drivers(self):
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(self.check, cases()))

    def test_label_boundaries(self):
        v = TinyVocab()
        v.pieces.extend([
            " work", "  work ", "\twork.config", "\nwork." + G.KEY_OPEN,
            "work" + G.CALL_CLOSE, "work\t" + G.KEY_OPEN + "pa",
            "path" + G.KEY_CLOSE + G.VAL_OPEN + "😄", "patho", "pa<", "<a", "\r\n<to",
            "\t" + G.OUTER_OPEN + G.CALL_OPEN + "work", "a b", "t work", "two words",
            "config<", "workaround", "work <wrong", "work</", "z", "path12", "path2</a", "a東", "ab京", "世界", "  世界", "東a",
            " w", " \tword", " file", "o words", "w<", "w<a", "a b" + G.KEY_CLOSE,
        ])
        self.ref = VocabMasker(v)
        self.fast = ToolMasks(self.ref)
        for case in cases():
            self.check(case)
        for name,key in (("work", "path2"), ("t work", "two words"), ("workaround", "a b"),
                         ("w<a", "ab京"), ("東a", "a東"), ("test file", "  世界")):
            text = (G.OUTER_OPEN + G.CALL_OPEN + name + "\t" + G.KEY_OPEN + key + G.KEY_CLOSE
                    + " " + G.VAL_OPEN + "x" + G.VAL_CLOSE + G.CALL_CLOSE + G.OUTER_CLOSE)
            self.check(([fn(name,[key],[key]),fn("config")],text))

    def test_multi_tool_scope(self):
        tools = [fn(f"tool{i}", ["path", "note"], ["path"]) for i in range(96)]
        grammar = G(tools)
        scope = grammar.clone().tools.mask_scope
        self.assertIs(grammar.tools.mask_scope, scope)
        self.assertEqual(scope, G(list(reversed(tools))).tools.mask_scope)
        tools[3] = fn("tool3", ["path", "note"], ["note"])
        self.assertNotEqual(scope, G(tools).tools.mask_scope)
        self.assertEqual(self.fast.allowed_ids(grammar.clone()), self.ref.allowed_ids(grammar))

    def test_fallback(self):
        dfa = G([fn("work")])
        self.assertFalse(dfa.feed("!"))
        self.assertEqual(self.fast.allowed_ids(dfa), [])


if __name__ == "__main__":
    unittest.main()
