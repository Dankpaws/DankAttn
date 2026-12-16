"""Check candidate token delivery in one or more qwen_pool_long.py --out reports.

Use identical workloads and settings across launches. Exit 1 flags a gap at
or above the threshold, 2 rejects invalid or mismatched evidence. A gap can
include scheduling or host delays. It does not identify a GPU stall.
"""
import argparse
import json
import math
from pathlib import Path
import re


def measure(row, threshold):
    stamps = row["arrival_ms"]
    n = row["gen"]
    if type(n) is not int or n < 2 or not isinstance(stamps, list) or len(stamps) not in (n, n + 1):
        raise ValueError("need one timestamp per generated token and at least two tokens")
    if any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in stamps):
        raise ValueError("invalid timestamp")
    if any(a > b for a, b in zip(stamps, stamps[1:])):
        raise ValueError("timestamps out of order")
    # The binary protocol may emit a terminal stop token outside gen.
    stamps = stamps[:n]
    gaps = [round(b - a, 1) for a, b in zip(stamps, stamps[1:])]
    duration = stamps[-1] - stamps[0]
    if duration <= 0:
        raise ValueError("invalid delivery interval")
    if not 0 <= row["reused"] <= row["prompt"]:
        raise ValueError("invalid prefix length")
    for field in ("sha256", "prompt_sha256"):
        if not re.fullmatch("[a-f0-9]{64}", row[field]):
            raise ValueError("invalid digest")
    pauses = [g for g in gaps if g >= threshold]
    return dict(tok_s=1000 * (n - 1) / duration, max_gap_ms=max(gaps),
                gaps=len(pauses), gap_ms=sum(pauses), reused=row["reused"])


def check(reports, threshold, retained):
    reference = None
    results = []
    for report in reports:
        if report.get("control_diff"):
            raise ValueError("reply differs from the uninterrupted control")
        rows = report["candidate"]["requests"]
        if not rows or not isinstance(rows, dict):
            raise ValueError("empty or invalid request set")
        if not retained.issubset(rows):
            raise ValueError("missing retained request")
        stats = {}
        signatures = {}
        for key, row in rows.items():
            # The edge suite cancels these requests asynchronously.
            if key in ("13", "14"):
                continue
            stats[key] = measure(row, threshold)
            if key in retained and not row["reused"]:
                raise ValueError(f"cold request {key}")
            signatures[key] = tuple(row[k] for k in ("prompt_sha256", "sha256", "gen", "prompt", "reused"))
        if not stats or not retained.issubset(stats):
            raise ValueError("no measurable requests or cancelled retention probe")
        expected = set(range(1, 9))
        if report["workload"].get("edges"):
            expected.update([9, 10, 11, 12, 15, *range(16, 26), 30, 32, 33, 34])
        if report["workload"].get("stale"):
            expected.add(90)
        if set(map(str, expected)) != set(stats):
            raise ValueError("incomplete pool replay")
        signatures = (report["workload"], signatures)
        if reference is not None and signatures != reference:
            raise ValueError("different prompts, replies, token counts or prefix reuse")
        reference = signatures
        results.append(stats)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--threshold-ms", type=float, default=100)
    parser.add_argument("--require-reuse", action="append", default=[], metavar="REQUEST_ID")
    args = parser.parse_args()
    if not math.isfinite(args.threshold_ms) or args.threshold_ms <= 0:
        parser.error("threshold must be finite and positive")
    try:
        if len(set(p.resolve() for p in args.reports)) != len(args.reports):
            raise ValueError("duplicate report")
        results = check((json.loads(p.read_text()) for p in args.reports),
                        args.threshold_ms, set(args.require_reuse))
        print(json.dumps(results, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as e:
        parser.error(str(e))
    return int(any(r["gaps"] for run in results for r in run.values()))


if __name__ == "__main__":
    raise SystemExit(main())
