"""Collect a Qwen4 decode budget on an idle M5 Ultra. Preserve raw logs for comparisons."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import stage_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ids", type=Path, default=Path("tests/data/ids8k.bin"))
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=64)
    args = parser.parse_args()
    if args.context < 1 or args.steps < 1 or args.ids.stat().st_size // 4 < args.context * 4 + args.steps + 2:
        parser.error("need positive steps and context, and enough IDs for four lanes")
    args.output.mkdir(parents=True, exist_ok=False)

    def capture(mode, *params, **extra):
        path = args.output / (mode + ".txt")
        with path.open("w") as out, path.with_suffix(".err").open("w") as err:
            subprocess.run([args.engine.resolve(), args.pack, mode, args.ids, *map(str, params)],
                           stdout=out, stderr=err, check=True, env={**os.environ, **extra})
        return path

    ctx = args.context
    wall = capture("walltest", args.steps, ctx, WALLTEST_LANES="1,2,4").read_text()
    profile = capture("prof", 1, args.steps, DANKATTN_PROF_CTX=str(ctx)).read_text()
    graph = capture("sdump", 1, ctx, DANKATTN_AUDIT="1")
    head, stages, weights, predicted, measured, terms, unknown = stage_model.model(graph)
    if head["ctx"] != ctx or not stages:
        raise ValueError("missing or truncated stage graph")
    timings = re.findall(r"walltest (slot|lanes)\s+(\d+) rows?\s*:\s+wall\s+([\d.]+) ms\s+GPU\s+([\d.]+) ms", wall)
    if len(timings) != 4:
        raise ValueError("incomplete walltest")
    ops = re.findall(r"^\s+(\S+)\s+([\d.]+) ms\s+[\d.]+%", profile, re.M)
    if not ops:
        raise ValueError("no profiled operations")
    report = {
        "engine_sha256": hashlib.sha256(args.engine.read_bytes()).hexdigest(),
        "ids_sha256": hashlib.sha256(args.ids.read_bytes()).hexdigest(),
        "pack": args.pack.name, "context": ctx, "steps": args.steps,
        "walltest": {f"{name}_{n}": {"wall_ms": float(w), "gpu_ms": float(g),
                                      "outside_gpu_ms": round(float(w) - float(g), 3)}
                     for name, n, w, g in timings},
        "profiled_ms_includes_instrumentation": {k: float(v) for k, v in ops},
        "unprofiled_step_ms": float(re.search(r"step ([\d.]+) ms", profile)[1]),
        "stage_model": {"barrier_stages": stages, "weights_bytes": weights,
                        "predicted_ms": predicted, "measured_adjusted_ms": measured,
                        "residual_ms": measured - predicted, "terms_us": terms,
                        "unknown": {str(k): v for k, v in unknown.items()}},
    }
    result = json.dumps(report, indent=2)
    (args.output / "report.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
