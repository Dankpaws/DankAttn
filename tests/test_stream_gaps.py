import copy
import unittest

from check_stream_gaps import check, measure


class StreamGaps(unittest.TestCase):
    def setUp(self):
        self.row = dict(gen=3, arrival_ms=[400, 410, 510], prompt=10, reused=5,
                        sha256="a"*64, prompt_sha256="b"*64)
        self.report = dict(workload={"lanes": 8},
                           candidate=dict(requests={str(i): self.row.copy() for i in range(1, 9)}))

    def test_inclusive_threshold_and_prefill_exclusion(self):
        r = measure(self.row, 100)
        self.assertEqual((r["gaps"], r["gap_ms"]), (1, 100))
        self.assertAlmostEqual(r["tok_s"], 2000 / 110)
        self.assertEqual(measure(self.row, 101)["gaps"], 0)

    def test_stop_token(self):
        self.row["arrival_ms"].append(2000)
        self.assertEqual(measure(self.row, 100)["max_gap_ms"], 100)

    def test_bad_times(self):
        for times in ([1], [1, 3, 2], [1, 1, 1], [0, 1, float("nan")], [0, 1, 2, 3, 4]):
            with self.assertRaises(ValueError):
                measure(dict(self.row, arrival_ms=times), 100)

    def test_different_work(self):
        for key, value in (("sha256", "c"*64), ("prompt_sha256", "d"*64), ("reused", 0)):
            other = copy.deepcopy(self.report)
            other["candidate"]["requests"]["1"][key] = value
            with self.assertRaises(ValueError):
                check([self.report, other], 100, set())

    def test_required_history(self):
        self.assertEqual(len(check([self.report], 100, {"5"})[0]), 8)
        self.report["candidate"]["requests"]["5"]["reused"] = 0
        with self.assertRaises(ValueError):
            check([self.report], 100, {"5"})
        with self.assertRaises(ValueError):
            check([self.report], 100, {"99"})


if __name__ == "__main__":
    unittest.main()
