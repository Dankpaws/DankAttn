#!/usr/bin/env python3
"""Mechanism model of one Qwen4 decode step from an `sdump` stage dump (see docs/hardware.md).

    DANKATTN_AUDIT=1 build/dankattn <pack> sdump <ids.bin> [M] [ctx] > step.csv
    python3 tools/stage_model.py step.csv [more.csv ...]

Every matmul dispatch is priced from hardware constants measured with bench/hwprobe and bench/mmlad (M5 Ultra 64-core,
macOS 27.0.1, GPU at its top P-state); other ops have no lab constants yet and use measured per-call costs (SMALL).
The printout is predicted vs measured step time and the predicted time per mechanism. Compare two builds by running it
on a dump of each (bench/ab_step.sh does both).
"""
import collections
import csv
import sys

# --- constants (us, bytes/us); where each comes from is in docs/hardware.md
T_DEP = 1.77     # a barrier between dependent dispatches (in-engine marginal empty stage)
T_ISS = 0.16     # a dispatch with no barrier (runs beside its predecessor)
T_FT = 0.56      # first touch of a cold streaming stage, beyond the barrier (hwprobe size: 2.64 - 2.08)
BW = 1.19e6      # cold streaming rate, bytes per us (hwprobe size, 16-64 MB slope)
SUB = 1.06       # mm2's per-simdgroup sub-streams vs one interleaved stream (hwprobe pattern)
T_SC = 1.8       # mm2 scale loads + epilogue per call (mmlad gdn.in: 27.15 lab - 23.1 stage - 1.5 sub-streams - 0.7 reduce)
TGRED = {1: 0.0, 2: 0.7, 4: 1.35, 8: 2.6, 16: 5.0}  # threadgroup-memory reduce by simdgroups (hwprobe tgred)
JOIN0, JOINF = 1.1, 0.03                             # split-K join: flat + per extra split (hwprobe join)
# measured per call (us, barrier included) on main d671c80, Prime M=1 ctx 1K: each op's `prof` time / its calls, minus the
# 2.45 us per dispatch that profiling's one-pass-per-op adds ((profiled sum - unprofiled step) / dispatches)
SMALL = {"argmax": 70.6, "attn_merge": 17.8, "attn_prep": 6.2, "attn_rows": 43.1, "copy": 0.6, "df2.tap": 3.8, "embed": 3.6,
         "gdn": 11.0, "hc_pre": 8.0, "lm.gather": 4.6, "lm.scatter": 1.6, "lm.select": 12.2, "ple_conv": 5.6,
         "ple_gate": 50.6, "route": 6.7}
# measured per added row per step (us), from prof at M=1 and M=16 on main d671c80 (Prime, ctx 1K), scaled from profiled to
# unprofiled time; "experts (beyond bytes)" is the routed-expert growth left after the bytes the model already counts
ROW_US = {"gdn": 53.8, "attn_rows": 51.5, "attn_blocks": 4.1, "route": 19.2, "hc_pre": 10.9, "lm.select": 5.0,
          "mm.dn": 29.0, "mm.up": 16.8, "mm.out": 10.3, "mm.moe.in": 10.2, "mm.moe.sdown": 8.4, "mm.in": 8.4,
          "experts (beyond bytes)": 111.9}
# fused epilogues the engine runs on these ops (mmlad MMLAD_EPI, cold, us per call over plain mm2): HC down silu(y/HC)
# frag (EPI 1), HC up stream mix (EPI 2)
EPI_US = {"mm.dn": 0.53, "mm.up": 0.98}
# ride-along weight prefetch (DANKATTN_RIDE, on by default on big GPUs): measured step saving, Prime M=1 ctx 1K, main d671c80
RIDE_MS = -0.194
KSET = {256, 320, 512, 640, 1024, 2048, 2560, 4096, 6144, 8192, 10240}


def shape(gx, tx, w):
    """(N, K, bits, sgs, nft) consistent with mm2's grid (gx = N/32/nft, tx = 32*sgs*nft) and the declared bytes."""
    for nft in (1, 2, 4):
        if tx % (32 * nft):
            continue
        sgs = tx // (32 * nft)
        if sgs not in TGRED or (nft > 1 and sgs * (nft // 2) >= 4):
            continue
        n = gx * 32 * nft
        for bits, per in ((16, 2.0), (8, 1 + 2 / 128), (8, 1 + 2 / 64), (4, 0.5 + 2 / 128), (4, 0.5 + 2 / 64)):
            k = w / (n * per)
            if abs(k - round(k)) < 1e-6 and round(k) in KSET:
                return n, int(round(k)), bits, sgs, nft
    return None


def load(path):
    head, ns = {}, []
    with open(path) as f:
        for line in f:
            if line.startswith("# sdump"):
                for kv in line.split()[2:]:
                    k, v = kv.split("=")
                    head[k] = float(v)
            elif line.startswith("# nslots"):
                ns = [int(x) for x in line.split()[2:]]
            elif line.startswith("idx,"):
                break
        rows = list(csv.DictReader(f, fieldnames=line.strip().split(",")))
    return head, ns, rows


def model(path):
    head, ns, rows = load(path)
    terms = collections.OrderedDict((k, 0.0) for k in (
        "dependency (barriers)", "issue (no barrier)", "first touch", "bytes at 1.19 TB/s", "sub-streams",
        "scales + epilogue", "threadgroup reduce", "split-K join", "other ops (measured, beyond floor)",
        "fused epilogues", "ride-along prefetch (measured)", "row-dependent (measured)"))
    unresolved = collections.Counter()
    layer, stages, wbytes = -1, 0, 0.0
    for r in rows:
        op = r["op"]
        if op == "copy_u32":  # sdump's own per-layer expert count copy, not in a served step
            continue
        if op == "route":
            layer += 1
        barrier = r["barrier"] == "1" or r["forced"] == "1"
        stages += barrier
        terms["dependency (barriers)" if barrier else "issue (no barrier)"] += T_DEP if barrier else T_ISS
        w = float(r["wbytes"])
        if w > 0 and r["indirect"] != "1":  # an indirect dispatch (pruned lm_head) declares bytes it doesn't read
            grouped = int(r["grouped"])
            gx, gy, tx = int(r["gx"]), int(r["gy"]), int(r["tx"])
            sh = shape(gx, tx, w)
            if not sh:
                unresolved[op] += 1
            sgs = sh[3] if sh else max(1, tx // 128)
            b = w * (ns[layer] if grouped and 0 <= layer < len(ns) else 1)
            wbytes += b
            terms["first touch"] += T_FT
            terms["bytes at 1.19 TB/s"] += b / BW
            terms["sub-streams"] += b / BW * (SUB - 1)
            terms["scales + epilogue"] += T_SC
            terms["threadgroup reduce"] += TGRED.get(sgs, 0.0)
            if not grouped and gy > 1:
                terms["split-K join"] += JOIN0 + JOINF * (gy - 1)
            terms["fused epilogues"] += EPI_US.get(op, 0.0)
        elif op in SMALL:
            terms["other ops (measured, beyond floor)"] += max(0.0, SMALL[op] - T_DEP)
    terms["row-dependent (measured)"] = (int(head["M"]) - 1) * sum(ROW_US.values())
    terms["ride-along prefetch (measured)"] = RIDE_MS * 1000
    measured = head["step_ms"] - 40 * T_DEP / 1000  # the dump's timed steps include its 40 copy stages
    return head, stages, wbytes, sum(terms.values()) / 1000, measured, terms, unresolved


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    for p in sys.argv[1:]:
        head, stages, wb, pred, meas, terms, unres = model(p)
        print(f"# {p}: M={int(head['M'])} ctx={int(head['ctx'])}  {stages} barrier stages, {wb / 1e9:.3f} GB weights")
        print(f"  predicted {pred:.3f} ms   measured {meas:.3f} ms   residual {meas - pred:+.3f} ms ({100 * (meas - pred) / meas:+.1f}%)"
              + (f"   unresolved matmul shapes: {dict(unres)}" if unres else ""))
        for k, v in terms.items():
            print(f"    {k:36s} {v / 1000:7.3f} ms")


if __name__ == "__main__":
    main()
