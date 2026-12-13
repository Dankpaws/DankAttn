"""Exercise a shared starting checkpoint, late workers and a returning long turn on Prime.

Run on an idle Mac with a DFlash2 Prime pack and two stamped builds.
python3 tests/qwen_pool_turns.py --pack "$PACK" --base "$BASE/build/dankattn"
"""
import argparse
import json
import signal
from hashlib import sha256
from pathlib import Path

from qwen_pool_long import Engine, follow, prompt, timeout, words


def complete(e, rid):
    while rid in e.pending:
        e.next()


def first(e, rid):
    while not e.rows[rid]["tokens"]:
        assert rid in e.pending
        e.next()


def run(binary, args, case):
    e = Engine(binary, args, True)
    try:
        # Occupy slot 0, then fork a lead from a different lane's checkpoint.
        shared = prompt(1, 32768)
        lead = shared + prompt(2, 2795)
        # A short slot request can hand off to a spare narrow lane as
        # soon as the other conversation returns. Keep the slot busy.
        stale = prompt(3, 33001 if case.startswith("suffix") else 3600)
        e.send(1, stale, 16)
        e.drain()
        e.send(2, shared + prompt(4, 2315), 16)
        e.drain()
        e.send(3, lead, 128)
        first(e, 3)
        if case == "overlap":
            for i in (4, 5, 6):
                e.send(i, shared[:4096] + prompt(i, 29300 + i), 96)
            assert 3 in e.pending
        complete(e, 3)
        assert e.rows[3]["reused"] == len(shared), "expected a shared checkpoint"
        cont = follow(lead, e.rows[3], 1)
        if case == "suffix":
            # Returning on its original lane beside a decoding slot.
            e.send(8, follow(stale, e.rows[1], 1), 768)
            first(e, 8)
        if case in ("suffix", "suffix-control"):
            cont += prompt(9, 9890)
        e.send(7, cont, 32)
        first(e, 7)
        busy = sorted(e.pending - {7})
        e.drain()
        result = {"active_at_first": busy, "requests": {}}
        for rid, row in e.rows.items():
            ids = row.pop("tokens")
            assert ids and len(ids) == row["gen"], (rid, row)
            row["sha256"] = sha256(words(*ids)).hexdigest()
            result["requests"][rid] = row
        return result
    finally:
        e.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="build/dankattn")
    ap.add_argument("--pack", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--temperature", type=float, default=.7)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    args.cap, args.lanes = 262144, 8
    signal.signal(signal.SIGALRM, timeout)
    report = {}
    for case in ("overlap", "suffix"):
        report[case] = {}
        for label, binary in (("control", args.base), ("base", args.base), ("candidate", args.engine)):
            test = ("suffix-control" if case == "suffix" else "control") if label == "control" else case
            print(case, label, flush=True)
            row = report[case][label] = run(binary, args, test)
            print("lead", case, label, row["requests"][7]["first"], row["active_at_first"], flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    for case, tests in report.items():
        actual = tests["candidate"]
        rows = actual["requests"]
        assert rows[7]["reused"] >= rows[3]["prompt"], (case, "discarded lead")
        want_active = [4, 5, 6] if case == "overlap" else [8]
        assert actual["active_at_first"] == want_active, (case, "missed concurrency")
        for rid in (1, 2, 3, 7):
            assert rows[rid]["sha256"] == tests["control"]["requests"][rid]["sha256"], (case, rid)
        for rid in set(rows) - {7}:
            assert rows[rid]["sha256"] == tests["base"]["requests"][rid]["sha256"], (case, rid)
    print("QWEN POOL TURNS PASSED", flush=True)


if __name__ == "__main__":
    main()
