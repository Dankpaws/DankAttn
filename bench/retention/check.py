"""Validate paired local receipts against current sources; report raw outcomes."""
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

here = Path(__file__).resolve().parent
for path in sys.argv[1:]:
    d = json.loads(Path(path).read_text())
    assert d["fallback"] is False
    for name in ["probe.py", "select.cpp"]:
        assert d["sources"][name] == hashlib.sha256((here/name).read_bytes()).hexdigest()
    rows = d["rows"]
    modes = ["full", "recent", "rare", "query", "longest"]
    assert len(rows) == len(modes)*15
    full = {r["input_sha256"]: r for r in rows if r["mode"] == "full"}
    assert len(full) == 15
    print(path, d["utc"], d["length"], d["budget"])
    for mode in modes:
        group = [r for r in rows if r["mode"] == mode]
        assert {r["input_sha256"] for r in group} == set(full)
        lost = won = same = 0
        for r in group:
            f = full[r["input_sha256"]]
            assert r["expected"] == f["expected"]
            assert r["correct"] == (r["answer"].lower() == r["expected"])
            assert r["cache_bytes"] * d["length"] == f["cache_bytes"] * r["kept"]
            assert r["kept"] <= (d["length"] if mode == "full" else d["budget"])
            assert r["peak"] >= r["allocated"] >= r["cache_bytes"]
            assert -1e-5 <= r["kl"] < float("inf")
            lost += f["correct"] and not r["correct"]
            won += r["correct"] and not f["correct"]
            same += r["answer"].lower() == f["answer"].lower()
            if d["length"] <= d["budget"]:
                assert abs(r["kl"]) < 1e-5 and r["answer"] == f["answer"]
        print(mode, "correct", sum(r["correct"] for r in group), "lost/won", lost, won,
              "same", same, "retained", sum(r["retained"] for r in group),
              "median MiB (KV/live/peak)", *[round(median(r[k] for r in group)/2**20, 1)
                                            for k in ("cache_bytes", "allocated", "peak")],
              "median ms (prefill/compact/first), tok/s, KL",
              *[round(median(r[k] for r in group), 4) for k in
                ("prefill_ms", "compact_ms", "query_first_ms", "decode_tps", "kl")])
