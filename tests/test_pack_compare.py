"""CPU-only checks for the W4/Prime benchmark protocol and accounting."""
import io
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from pack_compare import check, request, summarize, words


class PackCompare(unittest.TestCase):
    def proc(self, reused=0):
        replies = words(1, 40, 1, 41, 1, 42, 1, 0xFFFFFFFF)
        replies += struct.pack("<6I2f", reused, 1024, 3, 2, 0, 1, 80., 400.)
        return SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(replies))

    def test_dependent_timings(self):
        proc = self.proc()
        with patch("pack_compare.time.perf_counter", side_effect=[0., .125, .25, .375]):
            out = request(proc, 1, bytes(4096), 0, False, 3)
        self.assertEqual(out["ttft_ms"], 125)
        self.assertEqual(out["intervals"], 2)
        self.assertEqual(out["decode_s"], .25)
        self.assertEqual(struct.unpack_from("<I", proc.stdin.getvalue(), 4112)[0], 8)
        out.update(pack="W4", spec=False, temp=0)
        result, = summarize([out, dict(out, decode_s=.75, ttft_ms=175)])
        self.assertEqual(result["tok_s"], 4)
        self.assertEqual(result["ttft_ms"], 150)
        self.assertEqual(result["prefill_tok_s"], 12800)

    def test_prediction_and_burst_receipt(self):
        proc = self.proc()
        stream = proc.stdout.read()
        proc.stdout = io.BytesIO(stream[:24] + words(1, 0xFFFFFFF8, 2, 1, 1) + stream[24:])
        ids = []
        with patch("pack_compare.time.perf_counter", side_effect=[0., .125, .25, .375]):
            result = request(proc, 1, bytes(4096), 0, True, 3, capture=ids, prediction=[40, 99, 42])
        self.assertEqual(ids, [40, 41, 42])
        self.assertEqual(struct.unpack_from("<I", proc.stdin.getvalue(), 4112)[0], 521)
        self.assertTrue(proc.stdin.getvalue().endswith(words(3, 40, 99, 42)))
        self.assertEqual([result[k] for k in ("burst_tokens", "burst_chunks", "burst_rollbacks")], [2, 1, 1])

    def test_reject_cache_hit(self):
        with self.assertRaisesRegex(ValueError, "reused=1"):
            request(self.proc(1), 1, bytes(4096), 1, True, 3)

    def test_check_within_each_pack(self):
        rows = [dict(pack=p, block=1, spec=s, sha256=p) for p in ("W4", "Prime") for s in (False, True)]
        check(rows)
        rows.append(dict(pack="Prime-generic", block=1, spec=False, sha256="different"))
        with self.assertRaisesRegex(ValueError, "generic"):
            check(rows)
        rows.pop()
        rows[-1]["sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "spec vs plain"):
            check(rows)


if __name__ == "__main__":
    unittest.main()
