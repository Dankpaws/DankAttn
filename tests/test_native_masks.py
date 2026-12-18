"""CPU contracts for shared JSON masks, startup indexing and wire framing."""
import io
import struct
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import engine_frontend as ef
from json_schema_dfa import JsonSchemaDFA, MaskIds, VocabMasker


class Tokens:
    pieces = ['"', '1', 'a', 'abc', 'b', '雪', 'x"', 'a\\n', 'a\\z', 'a\n', 'a\ud800', '', 'null']

    def get_vocab(self):
        return {s: i for i, s in enumerate(self.pieces)}

    def decode(self, ids, **kwargs):
        return self.pieces[ids[0]]


def state(schema, prefix=""):
    d = JsonSchemaDFA(schema)
    assert d.feed(prefix)
    return d


class Masks(unittest.TestCase):
    def test_canonical_nested_reference_and_wire_reuse(self):
        ref = {"$ref": "#/$defs/value"}
        a = {"properties": {"x": ref}, "$defs": {"value": {"allOf": [{"type": "string"}]}}}
        b = {"$defs": {"value": {"allOf": [{"type": "string"}]}}, "properties": {"x": dict(ref)}}
        m = VocabMasker(Tokens())
        x, y = (state(s, '{"x":"') for s in (a, b))
        self.assertEqual(x.cache_key(), y.clone().cache_key())
        ids = m.allowed_ids(x, (17,), {})
        self.assertEqual(sorted(ids), [i for i, s in enumerate(Tokens.pieces) if s and x.accepts_token(s)])
        wire = ef._mask_wire(ids)
        with patch.object(y, "accepts_token", side_effect=AssertionError):
            hit = m.allowed_ids(y, (17,), {})
            self.assertIs(hit, ids)
            self.assertIs(ef._mask_wire(hit), wire)
        self.assertIsNot(m.allowed_ids(y, (18,)), ids)
        self.assertIsNot(VocabMasker(Tokens()).allowed_ids(y, (17,)), ids)
        other = dict(b, **{"$defs": {"value": {"type": "integer"}}})
        self.assertNotEqual(state(a).cache_key(), state(other).cache_key())

    def test_state_and_eos(self):
        m = VocabMasker(Tokens())
        schema = {"properties": {"a": {}, "b": {}}, "additionalProperties": False}
        states = [state(schema, p) for p in ('{"a', '{"b', '{"a":1,"', '{"b":1,"')]
        self.assertEqual(len({d.cache_key() for d in states}), 4)
        for d in states:
            self.assertEqual(sorted(m.allowed_ids(d)), [i for i, s in enumerate(Tokens.pieces)
                                                       if s and d.accepts_token(s)])
        done = state({}, 'null')
        self.assertEqual(m.allowed_ids(done, (31,)), [31])
        self.assertEqual(m.allowed_ids(done, (32,)), [32])
        self.assertFalse(done.feed('z'))
        self.assertEqual(m.allowed_ids(done, (32,)), [])

    def test_lru_and_id_budget(self):
        m = VocabMasker(Tokens())
        m.MAX_STATES = 2
        a, b, c = [state({"type": t}) for t in ("string", "integer", "null")]
        first, second = m.allowed_ids(a), m.allowed_ids(b)
        self.assertIs(m.allowed_ids(a), first)
        m.allowed_ids(c)
        self.assertIsNot(m.allowed_ids(b), second)
        m.MAX_CACHED_IDS = 1
        wide = state({}, '"')
        self.assertIsNot(m.allowed_ids(wide), m.allowed_ids(wide))

    def test_startup_race(self):
        entered, release = threading.Event(), threading.Event()

        class Tekken(Tokens):
            calls = 0

            def get_vocab(self):
                self.calls += 1
                entered.set()
                release.wait(5)
                return super().get_vocab()

        tok = Tekken()
        self.addCleanup(ef._MASKER_CACHE.pop, id(tok), None)
        ef.register_common_routes(FastAPI(), object(), "test", 4096, lambda: 1, None, tok)
        self.assertTrue(entered.wait(2))
        with ThreadPoolExecutor(2) as pool:
            request = pool.submit(ef.get_vocab_masker, tok)
            release.set()
            self.assertIs(request.result(3), ef.get_vocab_masker(tok))
        self.assertEqual(tok.calls, 1)

    def test_wire_boundaries(self):
        e = ef.EngineProc.__new__(ef.EngineProc)
        e.write_lock = threading.Lock()
        for size, values, magic in [
            (262144, [], b'OPMK'), (262144, range(100), b'OPMK'),
            (262144, range(8192), b'OPMK'), (262144, range(8193), b'OPMB'),
            (262144, range(262144), b'OPMB'), (65, [0, 7, 8, 31, 32, 63, 64], b'OPMB'),
            (32, [1, 32], b'OPMK'),
        ]:
            ids = MaskIds(size)
            ids.extend(values)
            self.assertEqual(ef._mask_wire(list(values), size), ef._mask_wire(ids))
            for rid in (1, 0xFFFFFFFF):
                e.engine = SimpleNamespace(stdin=io.BytesIO())
                e.send_mask(rid, ids)
                data = e.engine.stdin.getvalue()
                n = len(ids) if magic == b'OPMK' else (size + 31) // 32
                self.assertEqual(data[:12], struct.pack('<4sII', magic, rid, n))
                self.assertEqual(len(data), 12 + 4 * n)
                if magic == b'OPMK':
                    self.assertEqual(data[12:], struct.pack(f'<{n}I', *ids))
                else:
                    expected = bytearray(n * 4)
                    for i in values:
                        expected[i // 8] |= 1 << (i % 8)
                    self.assertEqual(data[12:], expected)


if __name__ == "__main__":
    unittest.main()
