"""Check paired observations without loading the model."""
import hashlib
import json
import sys
from pathlib import Path
from statistics import median

# Only these exact historical receipts predate the parallel pager.
ARCHIVED = {
    "16k": "fbacf794656e30a491779f61496a039a56e72878c3ebbd30097db8e663549c98",
    "8k": "cb884a2fafae9f13261af4df5b80c2a87a797550df6ea33d31e8e3c91df30873",
    "control": "9d49abb5534fe87d4570d230b0936b8d022ebee582dedfd744f78b2e2545acea",
    "wide": "cd0c1796dad275b04ad6c0d1dd223a4651f92b25b2440dfe7224797304fb3fc7",
}
ARCHIVED_PAGER = {
    "pager.cpp": "8cb0e4e76d03042cbdfb14184ebb68ea642c17e09ae1b0aaa786dfe4769a3bfb",
    "../../engine/core/kv_pager.h": "d694f6a3178d44632b557862ad30b12652fe30da5e584947ed9d783edec0504d",
}

root = Path(__file__).resolve().parent
receipts = Path(sys.argv[1]) if len(sys.argv) > 1 else root
paired = {}
for name in ("control", "8k", "16k", "wide"):
    raw = (receipts/f"native-{name}.json").read_bytes()
    d = json.loads(raw)
    archived = hashlib.sha256(raw).hexdigest() == ARCHIVED[name]
    assert {"reuse.py", "probe.py", "select.cpp", *ARCHIVED_PAGER} <= d["sources"].keys()
    for path, expected in d["sources"].items():
        if archived and path in ARCHIVED_PAGER:
            actual = ARCHIVED_PAGER[path]
            print(name, "archived", path, "SHA-256", actual)
        else:
            actual = hashlib.sha256((root/path).read_bytes()).hexdigest()
        assert actual == expected, f"{name}: source mismatch for {path}"
    n, b = d["length"], d["budget"]
    assert d["full_bytes"] - d["idle_bytes"] >= d["backing_bytes"]
    assert d["backing_bytes"] * b == d["arena_bytes"] * n
    assert len(d["rows"]) == 28
    print(name, "backing/arena MiB", d["backing_bytes"]/2**20, d["arena_bytes"]/2**20)
    for mode in ("longest", "linked"):
        rows = [r for r in d["rows"] if r["mode"] == mode]
        assert [r["query"] for r in rows] == list(range(14))
        assert rows[0]["hits"] == 0
        for i, r in enumerate(rows):
            pages = r["pages"]
            assert pages == sorted(set(pages)) and len(pages) == b//16
            assert pages[0] == 0 and pages[-1] == n//16-1
            assert r["read_bytes"] == (len(pages)-r["hits"])*d["arena_bytes"]//len(pages)
            assert r["live_bytes"]-d["idle_bytes"] >= d["arena_bytes"]
            assert 0 < r["restore_ms"] < r["total_ms"]
            if i:
                assert r["hits"] == len(set(pages).intersection(rows[i-1]["pages"]))
            if i >= 12:
                assert all(r[k] == rows[i-12][k] for k in ("pages","output","kl","full"))
            if n == b:
                assert r["full"] == r["output"] and abs(r["kl"]) < 1e-5
            else:
                assert r["live_bytes"] < d["full_bytes"]
        if b < n:
            assert sum(r["evictions"] for r in rows) > 0
        rows = rows[:12]
        key = (n, d["seed"])
        signature = (d["prompt_sha256"], [(r["full"], r["expected"]) for r in rows])
        assert paired.setdefault(key, signature) == signature
        for field in ("full", "output"):
            print(mode, field, "direct/alias", *[sum(r[field]==r["expected"] for r in rows
                                                     if r["kind"] == k) for k in ("direct","alias")])
        print("lost", sum(r["full"] == r["expected"] != r["output"] for r in rows),
              "median ms full/restore/total", *[round(median(r[k] for r in rows), 2)
                                               for k in ("full_ms","restore_ms","total_ms")],
              "live MiB", round(rows[0]["live_bytes"]/2**20, 2))
