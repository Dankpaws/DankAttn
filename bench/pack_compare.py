"""Time both Qwen4 packs on the binary serve protocol. No daemon or HTTP port."""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
import statistics
import struct
import subprocess
import time

from prime_decode import read, words

ROOT = Path(__file__).resolve().parents[1]


def emit(kind, **fields):
    print("BENCH_JSON " + json.dumps(dict(kind=kind, **fields), separators=(",", ":")), flush=True)


def request(proc, rid, prompt, temp, spec, count, *, capture=None, prediction=None):
    # Disable approximate acceptance. Compare every returned token across modes.
    flags = 8 | int(spec) | (512 if prediction is not None else 0)
    packet = words(0x5355504F, rid, len(prompt) // 4) + prompt + words(count, flags, 0)
    packet += struct.pack("<ffIQ", temp, .95, 20, 42)
    if prediction is not None:
        packet += words(len(prediction), *prediction)
    burst = (0, 0, 0)
    start = time.perf_counter()
    proc.stdin.write(packet)
    proc.stdin.flush()
    tokens = []
    while True:
        reply, token = read(proc.stdout, "II")
        if reply != rid:
            raise ValueError(f"unexpected request {reply}, expected {rid}")
        if token == 0xFFFFFFF8:
            burst = read(proc.stdout, "3I")
            continue
        if token == 0xFFFFFFFF:
            reused, n, generated, rounds, accepted, _, prefill, _ = read(proc.stdout, "6I2f")
            if reused or n != len(prompt) // 4 or generated != count or len(tokens) != count:
                raise ValueError(f"request {rid}: reused={reused} prompt={n} generated={generated}/{count}")
            if not spec and rounds != count - 1:
                raise ValueError(f"unexpected plain rounds {rounds}")
            if not math.isfinite(prefill) or prefill <= 0 or last <= first or rounds == 0:
                raise ValueError("invalid timings or round count")
            if capture is not None:
                capture.extend(tokens)
            return dict(burst_tokens=burst[0], burst_chunks=burst[1], burst_rollbacks=burst[2],
                        intervals=count - 1, decode_s=last - first, ttft_ms=(first - start) * 1e3,
                        prefill_ms=prefill, rounds=rounds, accepted=accepted,
                        sha256=hashlib.sha256(words(*tokens)).hexdigest())
        if token >= 0xFFFFFF00:
            raise ValueError(f"unexpected response {token:#x}")
        last = time.perf_counter()
        if not tokens:
            first = last
        tokens.append(token)


def summarize(rows):
    summaries = []
    for pack, spec, temp in dict.fromkeys((r["pack"], r["spec"], r["temp"]) for r in rows):
        group = [r for r in rows if (r["pack"], r["spec"], r["temp"]) == (pack, spec, temp)]
        intervals = sum(r["intervals"] for r in group)
        summaries.append(dict(pack=pack, spec=spec, temp=temp, requests=len(group),
                              tok_s=round(intervals / sum(r["decode_s"] for r in group), 2),
                              ttft_ms=round(statistics.median(r["ttft_ms"] for r in group), 2),
                              prefill_tok_s=round(1024000 * len(group) / sum(r["prefill_ms"] for r in group)),
                              tokens_per_round=round(intervals / sum(r["rounds"] for r in group), 3)))
    return summaries


def measure(engine, pack, label, full, generic=False):
    data = (ROOT / "tests/data/ids8k.bin").read_bytes()
    if len(data) != 8192 * 4:
        raise ValueError("need exactly 8192 fixture tokens")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPUS_", "DANKATTN_"))}
    env.update(DANKATTN_KV8="1", DANKATTN_WARM="0", DANKATTN_PCACHE="0",
               DANKATTN_POOL="0", DANKATTN_LANES="0", DANKATTN_SLOTS="1")
    if generic:
        env["DANKATTN_MM_ONE"] = "0"
    start = time.perf_counter()
    proc = subprocess.Popen([engine, pack, "serve", "8192"], env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    rows = []
    try:
        if read(proc.stdout, "II") != (0, 0xFFFFFFFD):
            raise ValueError("missing ready record")
        emit("startup", pack=label, seconds=time.perf_counter() - start)
        rid = 0
        references = {}
        for spec in ([False] if generic else [False, True]):
            # Use different warm-up blocks to avoid in-memory prefix reuse.
            for i, temp in enumerate([0, 0, 1, 1, 0, 1, 0] if full else [0, 0, 1]):
                rid += 1
                block = 7 if spec and not i else i
                prompt = data[4096 * block:4096 * (block + 1)]
                capture = references.setdefault(block, []) if i and not temp and not spec else None
                row = request(proc, rid, prompt, temp, spec, 64 if not i else (320 if full else 128),
                              capture=capture)
                if not i:
                    continue
                row.update(pack=label, spec=spec, temp=temp, block=block)
                emit("request", **row)
                rows.append(row)
        if not generic:
            # Reuse this pack's greedy controls, never a different pack's tokens.
            # Stale spans force the verifier to recover from wrong predictions.
            for block, stride in ([(1, 0), (4, 53), (1, 23)] if full else [(1, 53)]):
                rid += 1
                prompt = data[4096 * block:4096 * (block + 1)]
                target = references[block]
                prediction = target.copy()
                if stride:
                    for pos in range(stride, len(prediction), stride):
                        prediction[pos] = (prediction[pos] + 1) % 32000
                row = request(proc, rid, prompt, 0, True, len(target), prediction=prediction)
                matches = row["sha256"] == hashlib.sha256(words(*target)).hexdigest()
                emit("burst", pack=label, block=block, stride=stride, matches=matches,
                     tok_s=round(row["intervals"] / row["decode_s"], 2), **row)
                if not matches or not row["burst_chunks"]:
                    raise ValueError(f"{label} stride {stride}: missing burst or changed token IDs")
    finally:
        try:
            proc.stdin.close()
            proc.wait(timeout=30)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if proc.returncode:
        raise RuntimeError(f"engine exited with status {proc.returncode}")
    return rows


def check(rows, packs=("W4", "Prime")):
    def hashes(pack, spec):
        return {r["block"]: r["sha256"] for r in rows if r["pack"] == pack and r["spec"] == spec}
    failures = []
    for pack in packs:
        plain = hashes(pack, False)
        if not plain or plain != hashes(pack, True):
            failures.append(pack + " spec vs plain")
    if hashes("Prime-generic", False) and hashes("Prime-generic", False) != hashes("Prime", False):
        failures.append("Prime generic vs default")
    if failures:
        raise ValueError("token mismatch: " + ", ".join(failures))


def prime_checks(engine, pack):
    # Same KV8 and score fixture as the original Studio single-row comparison.
    golden = "5ee32f1c6ea5d0b4e021f1e11c7b806cba38fc34929f177c66433883f334d23d"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPUS_", "DANKATTN_"))}
    env.update(DANKATTN_KV8="1", DANKATTN_WARM="0", DANKATTN_CLI_CAP="32768")
    start = time.perf_counter()
    for m in ("4", "16"):
        v = subprocess.run([engine, pack, "vtest", ROOT / "tests/data/ids300.bin", "128", m],
                           env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        if b"128/128 bit-identical" not in v.stdout:
            raise ValueError(f"Prime vtest failed at {m} rows")
        emit("prime_vtest", rows=int(m), matches=128)
    h = hashlib.sha256()
    with subprocess.Popen([engine, pack, "score", ROOT / "tests/data/ids8k.bin", "-"],
                          env=env, stdout=subprocess.PIPE) as proc:
        for block in iter(lambda: proc.stdout.read(1 << 20), b""):
            h.update(block)
        if proc.wait():
            raise RuntimeError("Prime score process failed")
    emit("prime_score", sha256=h.hexdigest(), matches=h.hexdigest() == golden,
         checks_s=round(time.perf_counter() - start, 2))
    if h.hexdigest() != golden:
        raise ValueError("Prime differs from docs/benchmarks/data/2026-12-11-qwen4-engine/prime-checks.txt")


def pooled(engine, pack, label):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPUS_", "DANKATTN_", "PYTHONOPTIMIZE"))}
    cmd = [sys.executable, ROOT / "tests/qwen_pool_exact.py", engine, pack]
    # Separate solo parity from throughput. Exclude batch zero (warm-up).
    subprocess.run(cmd, env=env, check=True, timeout=600)
    result = subprocess.run(cmd + ["--bench"], env=env, check=True, stdout=subprocess.PIPE,
                            text=True, timeout=600)
    print(result.stdout, end="")
    rates = [float(v) for v in re.findall(r"tok/s=([0-9.]+)", result.stdout)]
    if len(rates) != 5 or min(rates) <= 0:
        raise ValueError("incomplete four-lane benchmark")
    emit("pool", pack=label, rates=rates[1:], tok_s=statistics.median(rates[1:]), solo_parity=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("w4", type=Path)
    parser.add_argument("prime", type=Path, nargs="?")
    parser.add_argument("--w4-only", action="store_true", help="explicitly skip Prime")
    parser.add_argument("--engine", type=Path, default=ROOT / "build/dankattn")
    parser.add_argument("--full", action="store_true", help="six 320-token requests per mode and Prime generic control")
    args = parser.parse_args()
    if bool(args.prime) == args.w4_only:
        parser.error("supply a Prime pack or request --w4-only")
    if args.prime and args.w4.samefile(args.prime):
        parser.error("expected two different pack directories")
    start = time.perf_counter()
    for name, pack in [("W4", args.w4), ("Prime", args.prime)]:
        if not pack:
            continue
        manifest = (pack / "manifest.json").read_bytes()
        emit("manifest", pack=name, directory=pack.name, sha256=hashlib.sha256(manifest).hexdigest(),
             df2=(pack / "dflash2_manifest.json").is_file())
    rows = measure(args.engine, args.w4, "W4", args.full)
    if args.prime:
        if args.full:
            rows += measure(args.engine, args.prime, "Prime-generic", True, generic=True)
        rows += measure(args.engine, args.prime, "Prime", args.full)
    check(rows, ("W4", "Prime") if args.prime else ("W4",))
    results = summarize(rows)
    for result in results:
        emit("summary", **result)
    emit("decode_pass", full=args.full, seconds=round(time.perf_counter() - start, 2))
    if args.full:
        pooled(args.engine, args.w4, "W4")
        if args.prime:
            prime_checks(args.engine, args.prime)
            pooled(args.engine, args.prime, "Prime")
    seconds = round(time.perf_counter() - start, 2)
    emit("pass", full=args.full, seconds=seconds)
    if path := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as out:
            mode = "full" if args.full else "quick"
            packs = "W4 and Prime" if args.prime else "W4 only"
            print(f"## {packs} {mode} benchmark · {seconds}s", file=out)
            print("Benchmark only. Run the release gate separately.", file=out)
            print("\nOne slot, KV8, 1,024 input tokens, no cache hits. Timed token IDs matched within each pack.", file=out)
            print("\n|Pack|Spec|T|Runs|Decode tok/s|Median TTFT ms|", file=out)
            print("|---|---|---|---:|---:|---:|", file=out)
            for r in results:
                print("|{pack}|{spec}|{temp}|{requests}|{tok_s}|{ttft_ms}|".format(**r), file=out)


if __name__ == "__main__":
    main()
