"""Validate each edit replay against plain decoding and report separate quality and timing results."""
import json
import math
from pathlib import Path
import re
import sys

from edit_replay import suite


def read(root, arm):
    pool = arm.startswith("pool")
    data = json.loads((root / (arm + ".json")).read_text())
    lines = (root / (arm + ".log")).read_text().splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("dankattn: serving (")]
    if len(starts) != 1 or not 0 < data["wall"] < math.inf:
        raise ValueError(f"{arm} missing server or invalid duration")
    lines = lines[starts[0]+1:]
    if pool and not any(line.startswith("dankattn: lane ") for line in lines):
        raise ValueError(f"{arm} no lane traffic")
    if any("exactness broken" in line for line in lines):
        raise ValueError(f"{arm} re-feed mismatch")
    digests = {}
    for line in lines:
        if line.startswith("EDIT_IDS "):
            _, seed, size, digest = line.split()
            if int(seed) in digests or not re.fullmatch("[a-f0-9]{64}", digest):
                raise ValueError(f"{arm} duplicate seed or malformed token digest")
            digests[int(seed)] = int(size), digest
    rows = {}
    for case, item in zip(suite(pool), data["rows"], strict=True):
        name = case.name
        if (item["seed"] != case.seed or item["name"] != name or case.seed not in digests or
                not 0 < item["seconds"] <= data["wall"] or
                not re.fullmatch("[a-f0-9]{64}", item["sha256"]) or
                not 0 < item["tokens"] <= digests[case.seed][0] <= item["tokens"]+1 or
                (case.expected is None and item["correct"] is not None) or
                (case.expected is not None and type(item["correct"]) is not bool)):
            raise ValueError(f"{arm} invalid result for {name}")
        rows[name] = (digests.pop(case.seed), item["sha256"], item["tokens"],
                      item["prompt"], item["finish"], item["correct"])
    if len(rows) != len(data["rows"]):
        raise ValueError(f"{arm} duplicate task name")
    if digests:
        raise ValueError(f"{arm} unexpected tokens")
    if arm.startswith("edit"):
        stats = [int(re.search(r" accepted=(\d+)", line)[1]) for line in lines if line.startswith("EDIT_STATS ")]
        if len(stats) != len(rows) or not sum(stats):
            raise ValueError(f"{arm} missing transform coverage")
        data["accepted"] = stats
    return rows, data


def report(root):
    result = {}
    plain, result["plain"] = read(root, "plain")
    for arm in ("stock", "edit", "edit2", "stock2", "off", "poolplain", "poolstock", "pooledit"):
        actual, result[arm] = read(root, arm)
        for name, signature in actual.items():
            if plain[name] != signature:
                raise ValueError(f"{arm} {name} differs from plain")
    out = {}
    for arm, data in result.items():
        rows = data["rows"]
        edits = [r for r in rows if r["correct"] is not None]
        seconds = sum(r["seconds"] for r in edits)
        out[arm] = dict(requests=len(rows), tasks=len(edits),
                        failures=[r["name"] for r in edits if not r["correct"]],
                        seconds=data["wall"], aggregate_tps=sum(r["tokens"] for r in rows)/data["wall"])
        if not arm.startswith("pool"):
            out[arm].update(edit_seconds=seconds, edit_tps=sum(r["tokens"] for r in edits)/seconds)
        if "accepted" in data:
            out[arm]["accepted"] = dict(zip((r["name"] for r in rows), data["accepted"]))
    return out


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
