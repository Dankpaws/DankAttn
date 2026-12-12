"""Compare the complete tool loop and Git diff against plain decode."""
import json
import math
from pathlib import Path
import re
import sys


def signatures(root, arm, turns):
    log = (root / (arm + ".log")).read_text()
    if log.count("dankattn: serving (") != 1 or "exactness broken" in log:
        raise ValueError(f"{arm} server restarted or verification failed")
    log = log.split("dankattn: serving (", 1)[1]  # discard engine warm-up
    ids = re.findall(r"^EDIT_IDS (\d+) (\d+) ([a-f0-9]{64})$", log, re.M)
    if len(ids) != len(turns) or len({t["seed"] for t in turns}) != len(turns):
        raise ValueError(f"{arm} invalid turn count or seeds")
    for turn, (seed, n, sha) in zip(turns, ids, strict=True):
        if (int(seed) != turn["seed"] or not 0 < turn["tokens"] <= int(n) <= turn["tokens"] + 1
                or not 0 < turn.pop("seconds") < math.inf or not re.fullmatch("[a-f0-9]{64}", turn["sha256"])):
            raise ValueError(f"{arm} invalid turn {seed}")
        turn["raw"] = [int(n), sha]
    return log


def read(root, arm):
    rows = json.loads((root / (arm + ".json")).read_text())
    turns = [turn for row in rows for turn in row["turns"]]
    log = signatures(root, arm, turns)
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


def multi(root, arm, *, distinct=False):
    import tempfile
    from multifile import Project, digest
    rows = json.loads((root / (arm + ".json")).read_text())
    turns = [t for row in rows for stage in row["stages"] for t in stage["turns"]]
    log = signatures(root, arm, turns)
    metrics = dict(seconds=0, tokens=sum(t["tokens"] for t in turns), turns=len(turns), stages={})
    if [row["task"] for row in rows] != ["contacts", "ledger"]:
        raise ValueError(f"{arm} missing project")
    for row in rows:
        task = row["task"]
        with tempfile.TemporaryDirectory() as tmp:
            repo = Project(Path(tmp), task, distinct=distinct)
        for stage, target in enumerate(repo.targets):
            result = row["stages"][stage]
            expected = repo.files if stage else repo.files[:2]
            events = result["events"]
            calls = [name for turn in result["turns"] for name in turn["calls"]]
            op = "edit" if stage else "write"
            seconds = result.pop("seconds")
            if (not 0 < seconds < math.inf or not result["passed"] or calls[-1:] != ["test"]
                    or "read" not in calls or result["turns"][-1]["finish"] != "stop"
                    or [name for name, _ in events] != calls or not result["diff"].startswith("diff --git ")
                    or any([op, path] not in events for path in expected)
                    or sorted(expected) != result["files"]
                    or result["hashes"] != [digest(t.encode()) for t in target]):
                raise ValueError(f"{arm} failed {task} stage {stage}")
            metrics["seconds"] += seconds
            metrics["stages"][task+str(stage)] = dict(seconds=seconds, calls=calls)
        if len(row["stages"]) != 2:
            raise ValueError(f"{arm} unexpected stage count")
    if "edit" in arm or "prev" in arm:
        stats = re.findall(r"^EDIT_STATS .*? accepted=(\d+) ", log, re.M)
        if len(stats) != len(turns):
            raise ValueError(f"{arm} missing transform statistics")
        metrics["accepted"] = list(map(int, stats))
    if "edit" in arm:
        locks = re.findall(r"^EDIT_RUN relocked=(\d+) ", log, re.M)
        if len(locks) != len(turns):
            raise ValueError(f"{arm} missing alignment statistics")
        metrics["relocked"] = list(map(int, locks))
    return rows, metrics


def compare_multi(root):
    result = {}
    plain, result["multiplain"] = multi(root, "multiplain")
    for arm in ("multistock", "multiprev", "multiedit", "multiedit2", "multiprev2", "multistock2"):
        rows, result[arm] = multi(root, arm)
        if rows != plain:
            raise ValueError(f"{arm} differs from plain decode")
    return result


def memory_hits(log):
    """Pair diagnostics with the corresponding request on the serial server."""
    hits = {}
    pending = None
    for line in log.splitlines():
        if line.startswith("EDIT_MEMORY lines="):
            if pending is not None:
                raise ValueError("duplicate memory diagnostics")
            pending = int(line.split("=")[1])
        elif line.startswith("EDIT_IDS ") and pending is not None:
            hits[int(line.split()[1])] = pending
            pending = None
    if pending is not None:
        raise ValueError("unmatched memory diagnostics")
    return hits


def compare_conflict(root):
    result = {}
    for arm in ("conflictplain", "conflictedit"):
        turns = json.loads((root / (arm + ".json")).read_text())
        seconds = sum(t["seconds"] for t in turns)
        log = signatures(root, arm, turns)
        if [t["seed"] for t in turns] != [500, 501] or not all(t["passed"] for t in turns):
            raise ValueError(f"{arm} wrong second-file change")
        if arm == "conflictplain":
            plain = turns
        elif turns != plain or memory_hits(log) != {500: 16, 501: 16}:
            raise ValueError(f"{arm} missing conflict or different continuation")
        result[arm] = dict(seconds=seconds, turns=len(turns), tokens=sum(t["tokens"] for t in turns))
    return result


def compare_memory(root):
    result = {}
    for prefix in ("multi", "distinct"):
        distinct = prefix == "distinct"
        plain, result[prefix+"plain"] = multi(root, prefix+"plain", distinct=distinct)
        for suffix in ("prev", "edit", "edit2", "prev2"):
            arm = prefix + suffix
            rows, metrics = multi(root, arm, distinct=distinct)
            if rows != plain:
                raise ValueError(f"{arm} differs from plain decode")
            log = (root / (arm + ".log")).read_text()
            expected = {}
            # Separate the affected calls from first-file generation and tests.
            raw = json.loads((root / (arm + ".json")).read_text())
            metrics["second_write_seconds"] = {}
            for row in raw:
                stage = row["stages"][0]
                _, second = dict.fromkeys(path for name, path in stage["events"] if name == "write")
                idx = stage["events"].index(["write", second])
                if any(len(t["calls"]) != 1 for t in stage["turns"][:idx+1]):
                    raise ValueError(f"{arm} expected one call per turn")
                turn = stage["turns"][idx]
                metrics["second_write_seconds"][row["task"]] = turn["seconds"]
                if "edit" in suffix:
                    expected[turn["seed"]] = 28
            metrics["memory_lines"] = memory_hits(log)
            if metrics["memory_lines"] != expected:
                raise ValueError(f"{arm} unexpected migration coverage")
            result[arm] = metrics
    return result


if __name__ == "__main__":
    check = compare_multi if "--multi" in sys.argv[2:] else compare
    if "--memory" in sys.argv[2:]:
        check = compare_memory
    if "--conflict" in sys.argv[2:]:
        check = compare_conflict
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
