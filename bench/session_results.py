"""Compare the complete tool loop and Git diff against plain decode."""
import json
import math
from pathlib import Path
import re
import sys


def read(root, arm):
    rows = json.loads((root / (arm + ".json")).read_text())
    log = (root / (arm + ".log")).read_text()
    if log.count("dankattn: serving (") != 1 or "exactness broken" in log:
        raise ValueError(f"{arm} server restarted or verification failed")
    log = log.split("dankattn: serving (", 1)[1]  # discard engine warm-up
    ids = re.findall(r"^EDIT_IDS (\d+) (\d+) ([a-f0-9]{64})$", log, re.M)
    turns = [turn for row in rows for turn in row["turns"]]
    if len(ids) != len(turns) or len({t["seed"] for t in turns}) != len(turns):
        raise ValueError(f"{arm} invalid turn count or seeds")
    for turn, (seed, n, sha) in zip(turns, ids, strict=True):
        if (int(seed) != turn["seed"] or not 0 < turn["tokens"] <= int(n) <= turn["tokens"] + 1
                or not 0 < turn.pop("seconds") < math.inf or not re.fullmatch("[a-f0-9]{64}", turn["sha256"])):
            raise ValueError(f"{arm} invalid turn {seed}")
        turn["raw"] = [int(n), sha]
    if [row["task"] for row in rows] != ["parser", "wrap", "options"]:
        raise ValueError(f"{arm} missing task")
    metrics = dict(seconds=0, tokens=sum(t["tokens"] for t in turns), turns=len(turns), tasks={})
    for row in rows:
        name = row["task"]
        seconds = row.pop("seconds")
        calls = [c for t in row["turns"] for c in t["calls"]]
        if (not 0 < seconds < math.inf or not row["passed"] or not row["tests"] or not row["writes"]
                or not row["diff"].startswith("diff --git ") or not re.fullmatch("[a-f0-9]{64}", row["file_sha256"])
                or calls[0:1] != ["read"] or calls[-1:] != ["test"] or row["turns"][-1]["finish"] != "stop"
                or ("edit" if name == "parser" else "write") not in calls):
            raise ValueError(f"{arm} failed {name}")
        metrics["seconds"] += seconds
        metrics["tasks"][name] = dict(seconds=seconds, calls=calls)
    if "edit" in arm:
        stats = re.findall(r"^EDIT_STATS .*? accepted=(\d+) ", log, re.M)
        compound = re.findall(r"^EDIT_RUN .*? compound=(\d+)$", log, re.M)
        if len(stats) != len(turns) or len(compound) != len(turns):
            raise ValueError(f"{arm} missing diagnostics")
        metrics.update(accepted=list(map(int, stats)), compound=list(map(int, compound)))
    return rows, metrics


def compare(root):
    result = {}
    plain, result["agentplain"] = read(root, "agentplain")
    for arm in ("agentstock", "agentedit", "agentprev", "agentedit2", "agentstock2"):
        rows, result[arm] = read(root, arm)
        if rows != plain:
            raise ValueError(f"{arm} differs from plain decode")
    return result


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1])), indent=2))
