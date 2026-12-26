"""Studio regression. Set NEMOCHONK_PACK and run with PYTHONPATH=server,
passing prompts.json with raw_code, raw_paris and chat_primes token arrays.
"""

import json
import os
import queue
import sys
import time
from pathlib import Path

from nemochonk_server import MIN_P, NemoEngine, Tekken

pack = os.environ["NEMOCHONK_PACK"]
tok = Tekken(Path(pack) / "tekken.json")
base = json.loads(Path(sys.argv[1]).read_text())
exe = str(Path("build/dankattn-nemochonk").resolve())
eng = NemoEngine(
    [exe, pack, "serve"],
    env=dict(
        os.environ,
        DANKATTN_CAP="1048576",
        DANKATTN_NC_CKPT_SLOTS="4",
        DANKATTN_NC_LANES="8",
        DANKATTN_NC_LANE_SPEC_MAX_B="4",
        DANKATTN_NC_LANE_DEPTH="4",
        DANKATTN_NC_LANE_ADAPTIVE="1",
    ),
    default_stops=[tok.special("</s>")],
    think_end=tok.special("[/THINK]"),
    think_force=[tok.special("[/THINK]")],
)
eng.ensure_awake(120)


def group(prompts, limits, spec, cancel=False, temp=0.0):
    streams = queue.Queue()
    jobs = []
    for i, (ids, n) in enumerate(zip(prompts, limits)):
        rid = eng.submit(
            ids,
            n,
            spec,
            temp,
            1.0,
            0,
            42,
            lambda x, i=i: streams.put((i, x)),
            min_p=MIN_P,
        )
        jobs.append({"id": rid, "out": []})
    completed = 0
    while completed < len(jobs):
        i, x = streams.get(timeout=90)
        if isinstance(x, int):
            jobs[i]["out"].append(x)
            if cancel and i == 1 and len(jobs[i]["out"]) == 6:
                eng.cancel(jobs[i]["id"])
        if isinstance(x, dict):
            assert "error" not in x, x
            jobs[i].update(x)
            completed += 1
    print(
        "spec",
        spec,
        "cancel",
        cancel,
        [(j["generated"], j["reused"], j["rounds"], j["accepted"]) for j in jobs],
        flush=True,
    )
    return jobs


def check_fork(cut, common, shorter, origin=0):
    # Enumerate legal cuts independently of the planner. For a custom build
    # pass its compile-time PFM. Otherwise check both standard tile sizes.
    configured = os.getenv("DANKATTN_NC_PFM")
    tiles = (int(configured),) if configured else (2048, 4096)
    expected = set()
    for tile in tiles:
        start = origin + (common - origin) // tile * tile
        end = min(shorter, start + tile)
        # A split needs two wide launches, each with room for a separate
        # terminal row. If impossible, keep the preceding full tile.
        eligible = [k for k in range(start + 18, common + 1) if end - k >= 18]
        expected.add(max(eligible, default=start))
    assert cut in expected, (cut, expected, common, shorter, origin)


try:
    prompts = [
        base["raw_code"],
        base["chat_primes"],
        base["raw_paris"],
        base["raw_code"],
    ]
    limits = [80, 96, 29, 17]
    # Short prompts avoid reusing an AR-only checkpoint in the spec control.
    batched = group(prompts, limits, True)
    assert sum(j["rounds"] for j in batched) > 0
    ref = group(prompts, limits, False)
    assert [j["out"] for j in batched] == [j["out"] for j in ref]
    stopped = group(prompts, limits, True, True)
    assert len(stopped[1]["out"]) < len(ref[1]["out"])
    for i in [0, 2, 3]:
        assert stopped[i]["out"] == ref[i]["out"]
    # Verify the next call after cancellation and assistant-end restore.
    suffix = (
        [tok.special("</s>"), tok.special("[INST]")]
        + tok.encode("Write a Python function to sort a list of integers.").ids
        + [tok.special("[/INST]")]
    )
    follow = [prompts[i] + stopped[i]["out"] + suffix for i in [0, 2]]
    resumed = group(follow, [18, 18], True)
    assert all(j["reused"] > len(prompts[0]) and j["generated"] > 0 for j in resumed)
    retry = group(follow, [18, 18], True)
    assert [j["out"] for j in resumed] == [j["out"] for j in retry]
    prompts = [base["chat_primes"] for _ in range(4)]
    lengths = [139, 167, 192, 224]
    mixed = group(prompts, lengths, True, temp=1.0)
    reference = group(prompts, lengths, False, temp=1.0)
    assert [j["out"] for j in mixed] == [j["out"] for j in reference]
    assert mixed[-1]["rounds"] and mixed[0]["generated"] == 139
    root = base["raw_code"] + tok.encode(" sample" * 4095).ids
    group([root], [1], True)
    for i, n in enumerate([1, 17, 255, 255, 511, 1031, 17, 31]):
        ids = root + tok.encode(" " + chr(97 + i) + " sample" * n).ids
        j = group([ids], [1], i != 6)[0]
        assert j["reused"] >= len(root), (i, len(root), j["reused"])
        again = group([ids], [1], False)[0]
        assert again["reused"] == len(ids) and again["out"] == j["out"]
    # The final shifted draft key lives in a full page. Borrow that page
    # for AR, then let two speculative readers supply different labels.
    aligned = tok.encode(" river" * 512).ids[:512]
    assert len(aligned) == 512
    original = group([aligned], [1], True)[0]
    ar = group([aligned], [1], False)[0]
    assert ar["reused"] == 512 and ar["out"] == original["out"]
    branches = [aligned + [label] + base["raw_code"] for label in (1011, 1022)]
    split = group(branches, [32, 32], True)
    assert all(j["reused"] == 512 and j["rounds"] for j in split)
    control = group(branches, [32, 32], False)
    assert [j["out"] for j in split] == [j["out"] for j in control]
    if os.getenv("DANKATTN_NC_BRANCH_CACHE") == "1":
        if os.getenv("DANKATTN_NC_BOUNDARY_LOGITS") == "1":
            # The original requests consume longer prompts. The next request
            # ends exactly at their branch point and needs the saved raw row.
            for n, temp in [(2000, 0.0), (2047, 0.0), (2048, 0.7), (2049, 0.0)]:
                root = [1] + [1600 + n] * (n - 1)
                pair = group([root + [3501]*128, root + [3502]*128], [1, 1], True)
                # Query the latest safe cut for logits on this build.
                cut = max(j["reused"] for j in pair)
                check_fork(cut, n, n + 128)
                root = root[:cut]
                hit = group([root], [32], True, temp=temp)[0]
                repeat = group([root], [32], True, temp=temp)[0]
                assert hit["reused"] == repeat["reused"] == cut
                assert hit["out"] == repeat["out"] and hit["rounds"]
        root = tok.encode(" garden" * 17000).ids
        left, right = root + base["chat_primes"], root + base["raw_code"]
        group([left], [8], True)
        fork = group([right], [32], True)[0]
        assert 16384 <= fork["reused"] <= len(root) and fork["rounds"]
        assert group([right], [32], False)[0]["out"] == fork["out"]
        root = tok.encode(" mountain" * 5001).ids
        pair = group([root + [1011] + base["raw_code"], root + [1022] + base["raw_code"]], [32, 32], True)
        check_fork(max(j["reused"] for j in pair), len(root), len(root) + 1 + len(base["raw_code"]))
        assert all(j["rounds"] for j in pair)
        # Sequential forks below 16K still retain one late boundary.
        short_root = tok.encode(" garden" * 12288).ids
        assert len(short_root) == 12288
        short_left = short_root + [1011] + base["raw_code"]
        short_right = short_root + [1022] + base["raw_code"]
        group([short_left], [8], True)
        short_fork = group([short_right], [16], True)[0]
        assert short_fork["reused"] == len(short_root), (short_fork["reused"], len(short_root))
        assert short_fork["rounds"]
        # All three mount the same warm ancestor before the first finishes
        # the common extension. The final twin should also mount exact logits.
        warm = tok.encode(" meadow" * 2049).ids
        group([warm], [1], True)
        shared = warm + tok.encode(" forest" * 6145).ids
        left, right = shared + [1011], shared + [1022]
        forks = group([left, right, right], [1, 1, 1], True)
        # One divergent row cannot run alone if it belongs to a wide tile.
        # Keep the twin exact and bound the unshared part of the middle fork.
        assert forks[0]["reused"] == len(warm) and forks[2]["reused"] == len(right)
        check_fork(forks[1]["reused"], len(shared), len(right), len(warm))
        assert forks[1]["out"] == forks[2]["out"] and forks[1]["generated"] == 1
        # A longer earlier waiter must not lend its decode delay to either
        # exact follower. A decode between mount and sample overwrites logits.
        unrelated = tok.encode(" desert" * 5010).ids
        identical = tok.encode(" waterfall" * 400).ids + base["raw_code"]
        group5 = group([base["raw_code"], unrelated] + [identical] * 3,
                       [64, 1, 1, 1, 1], True)
        assert all(j["reused"] == len(identical) for j in group5[-2:])
        assert group5[2]["out"] == group5[3]["out"] == group5[4]["out"]
    assert eng.state["restarts"] == 0
    print("lifecycle PASS")
finally:
    eng._sleep_req = True
    eng.engine.stdin.close()
    for _ in range(300):
        if not eng.state["pid"]:
            break
        time.sleep(0.1)
