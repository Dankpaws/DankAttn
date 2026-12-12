#!/usr/bin/env python3
"""compare.py's "all"-span metrics, plus the per-position arrays so arms can be compared paired.

  python perpos.py <dir> --out quality.json --npz perpos.npz      # score one arm (dir: golden/ + eNN-dec.f16)
  python perpos.py --paired A.npz B.npz [--block 32 --boot 4000]  # B - A, block-bootstrap 95% CI

Metrics match compare.py (float64, reference truncated to engine vocab). The paired CI resamples blocks of
consecutive positions within chunks, since neighbouring positions share context.
"""
import argparse, glob, json, os
import numpy as np


def lsm(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def score(d, out, npz, vs=None):
    kl, top, ear, nll_g, nll_e, chunk, klvs, topvs = [], [], [], [], [], [], [], []
    for gp in sorted(glob.glob(os.path.join(d, "golden", "g*.npz"))):
        k = os.path.basename(gp)[1:3]
        ep = os.path.join(d, f"e{k}-dec.f16")
        if not os.path.exists(ep):
            continue
        g = np.load(gp)
        ids, Gall = g["ids"], g["logits"]
        T = len(ids)
        E16 = np.fromfile(ep, dtype=np.float16)
        V = E16.size // T
        E16 = E16.reshape(T, V)
        B16 = np.fromfile(os.path.join(vs, f"e{k}-dec.f16"), dtype=np.float16).reshape(T, V) if vs else None
        RB = 64  # row blocks: same numbers, a fraction of the memory (full float64 arrays OOMed 2026-12-09)
        for r0 in range(0, T, RB):
            r1 = min(T, r0 + RB)
            G = Gall[r0:r1].astype(np.float64); E = E16[r0:r1].astype(np.float64)
            lg, le = lsm(G[:, :V]), lsm(E)
            pg = np.exp(lg)
            kl.append((pg * (lg - le)).sum(-1)); ear.append(np.minimum(pg, np.exp(le)).sum(-1))
            top.append(G[:, :V].argmax(-1) == E.argmax(-1))
            n = min(r1, T - 1) - r0
            if n > 0:
                nxt = ids[r0 + 1: r0 + 1 + n]
                nll_g.append(-lg[np.arange(n), nxt]); nll_e.append(-le[np.arange(n), nxt])
            if vs:  # KL(vs || this arm): how far this arm moved the output from another arm, position by position
                Bb = B16[r0:r1].astype(np.float64)
                lb = lsm(Bb)
                klvs.append((np.exp(lb) * (lb - le)).sum(-1)); topvs.append(Bb.argmax(-1) == E.argmax(-1))
        chunk.append(np.full(T, int(k)))
    kl, top, ear, chunk = map(np.concatenate, (kl, top, ear, chunk))
    ng, ne = np.concatenate(nll_g), np.concatenate(nll_e)
    s = {"positions": int(kl.size), "kl_mean": float(kl.mean()), "kl_median": float(np.median(kl)),
         "kl_p99": float(np.percentile(kl, 99)), "top1": float(top.mean()), "ear": float(ear.mean()),
         "ear_p01": float(np.percentile(ear, 1)), "ppl_reference": float(np.exp(ng.mean())),
         "ppl_engine": float(np.exp(ne.mean()))}
    res = {"chunks": int(len(np.unique(chunk))), "spans": {"all": s}}
    if vs:
        kv, tv = np.concatenate(klvs), np.concatenate(topvs)
        res["vs"] = {"dir": vs, "kl_mean": float(kv.mean()), "kl_median": float(np.median(kv)),
                     "kl_p99": float(np.percentile(kv, 99)), "top1_agree": float(tv.mean())}
    print(json.dumps(res, indent=1))
    if out:
        json.dump(res, open(out, "w"), indent=1)
    if npz:
        extra = {"kl_vs": np.concatenate(klvs), "top_vs": np.concatenate(topvs)} if vs else {}
        np.savez_compressed(npz, kl=kl, top=top, ear=ear, chunk=chunk, **extra)


def paired(a, b, block, boot):
    A, B = np.load(a), np.load(b)
    assert np.array_equal(A["chunk"], B["chunk"]), "arms cover different positions"
    rng = np.random.default_rng(0)
    n = A["kl"].size
    starts = np.arange(0, n, block)  # chunk length 512 is a multiple of block, so blocks never straddle chunks
    res = {}
    for m in ("kl", "top", "ear"):
        d = B[m].astype(np.float64) - A[m].astype(np.float64)
        bm = np.array([d[s:s + block].mean() for s in starts])
        bs = bm[rng.integers(0, len(bm), size=(boot, len(bm)))].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        res[m] = {"A": float(A[m].mean()), "B": float(B[m].mean()), "B_minus_A": float(d.mean()),
                  "ci95": [float(lo), float(hi)], "resolved": bool(lo > 0 or hi < 0)}
    print(json.dumps({"A": a, "B": b, **res}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?"); ap.add_argument("--out"); ap.add_argument("--npz")
    ap.add_argument("--paired", nargs=2); ap.add_argument("--vs"); ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args()
    if a.paired:
        paired(*a.paired, a.block, a.boot)
    else:
        score(a.dir, a.out, a.npz, a.vs)
