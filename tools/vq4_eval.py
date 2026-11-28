"""2-bit 4D Vector-Quantization LUT (VQ4) evaluation vs scalar NF2 (WBITS=2) and Uniform2 (WBITS=20).

DankAttn's mm2.metal ALREADY unpacks 4 x 2-bit weights per byte via a single 256-entry
bfloat4 constant-memory lookup (`W2_LUT256_BF[256]`). Today that table is just the Cartesian
product of 4 scalar levels `{-1, -0.3, 0.3, 1}^4`. Replacing it with a learned 4D vector
codebook (256 centroids in R^4 via k-means over 4-weight tuples) keeps the EXACT same 2 bpw
footprint and the EXACT same 1-lookup Metal unpack kernel — zero extra bandwidth or ALU.

This script benchmarks scalar NF2 vs learned 4D VQ4 on realistic LLM expert weight matrices
(Gaussian, heavy-tailed Laplace/Student-t, and correlated channel blocks) and measures MSE,
SNR (dB), and matrix-vector output cosine/relative error.
"""
from __future__ import annotations

import numpy as np


NF2 = np.array([-1.0, -0.2998046875, 0.2998046875, 1.0], dtype=np.float32)
UNI2 = np.array([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0], dtype=np.float32)


def quant_scalar_w2(w: np.ndarray, gs: int, levels: np.ndarray) -> np.ndarray:
    N, K = w.shape
    g = w.reshape(N, K // gs, gs)
    amax = np.maximum(np.abs(g).max(-1, keepdims=True), 1e-12)
    # 13-clip RTN search (matching ERNIE-5.5 pack_ernie55.py)
    best_q = None
    best_err = None
    for r in np.linspace(0.55, 1.0, 10):
        s = amax * r
        wn = g / s
        idx = np.argmin(np.abs(wn[..., None] - levels), axis=-1)
        rec = levels[idx] * s
        err = ((rec - g) ** 2).sum(-1)
        if best_err is None:
            best_err, best_q = err, rec
        else:
            m = err < best_err
            best_err = np.where(m, err, best_err)
            best_q = np.where(m[..., None], rec, best_q)
    return best_q.reshape(N, K)


def train_vq4_codebook(w: np.ndarray, gs: int, n_iters: int = 25, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Learn a 256-entry 4D vector codebook over group-normalized 4-weight tuples."""
    rng = np.random.default_rng(seed)
    N, K = w.shape
    g = w.reshape(N, K // gs, gs)
    # Group RMS normalization (better utilizes 4D hypersphere than max-norm)
    rms = np.maximum(np.sqrt((g ** 2).mean(-1, keepdims=True)), 1e-12)
    gn = (g / rms).reshape(-1, 4)  # [M_tuples, 4]

    # Subsample for fast k-means++ initialization + Lloyd iterations
    M = gn.shape[0]
    sub_n = min(M, 65536)
    sub = gn[rng.choice(M, size=sub_n, replace=False)]

    # K-means++ init (256 centroids)
    C = np.empty((256, 4), dtype=np.float32)
    C[0] = sub[rng.integers(sub_n)]
    d2 = np.sum((sub - C[0]) ** 2, axis=1)
    for k in range(1, 256):
        probs = d2 / np.maximum(d2.sum(), 1e-12)
        C[k] = sub[rng.choice(sub_n, p=probs)]
        nd2 = np.sum((sub - C[k]) ** 2, axis=1)
        d2 = np.minimum(d2, nd2)

    # Lloyd's algorithm
    for _ in range(n_iters):
        # Distance via ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x.c
        c2 = np.sum(C ** 2, axis=1)[None, :]
        assign = np.argmin(c2 - 2.0 * (sub @ C.T), axis=1)
        for k in range(256):
            mask = assign == k
            if np.any(mask):
                C[k] = sub[mask].mean(axis=0)

    # Quantize all tuples with optimal per-group scale refinement
    c2 = np.sum(C ** 2, axis=1)[None, :]
    rec_all = np.empty_like(gn)
    bs = 65536
    for i in range(0, M, bs):
        blk = gn[i:i + bs]
        idx = np.argmin(c2 - 2.0 * (blk @ C.T), axis=1)
        rec_all[i:i + bs] = C[idx]
    rec_g = rec_all.reshape(N, K // gs, gs)
    # Closed-form optimal per-group f16 scale: s* = (g . rec_g) / (rec_g . rec_g)
    num = (g * rec_g).sum(-1, keepdims=True)
    den = np.maximum((rec_g ** 2).sum(-1, keepdims=True), 1e-12)
    s_opt = (num / den).astype(np.float16).astype(np.float32)
    return (rec_g * s_opt).reshape(N, K), C


def evaluate(name: str, w: np.ndarray, gs: int = 32):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1.0, (16, w.shape[1])).astype(np.float32)
    y_ref = x @ w.T
    w_norm = float(np.sum(w ** 2))
    y_norm = float(np.sum(y_ref ** 2))

    def metrics(w_hat):
        wmse = float(np.mean((w - w_hat) ** 2))
        snr = 10.0 * np.log10(w_norm / max(float(np.sum((w - w_hat) ** 2)), 1e-12))
        y_hat = x @ w_hat.T
        y_rel = float(np.sqrt(np.sum((y_ref - y_hat) ** 2) / max(y_norm, 1e-12)))
        return wmse, snr, y_rel

    nf2_w = quant_scalar_w2(w, gs, NF2)
    uni_w = quant_scalar_w2(w, gs, UNI2)
    vq4_w, _ = train_vq4_codebook(w, gs)

    m_uni = metrics(uni_w)
    m_nf2 = metrics(nf2_w)
    m_vq4 = metrics(vq4_w)
    print(f"\n[{name}] shape={w.shape} gs={gs} (all 2.0 bpw + f16 scales, 1 LUT lookup / 4 weights):")
    print(f"  W2 Uniform  : MSE={m_uni[0]:.6f}  SNR={m_uni[1]:6.2f} dB  MatmulRelErr={m_uni[2]:.4f}")
    print(f"  W2 NF2 RTN  : MSE={m_nf2[0]:.6f}  SNR={m_nf2[1]:6.2f} dB  MatmulRelErr={m_nf2[2]:.4f}")
    print(f"  VQ4 4D LUT  : MSE={m_vq4[0]:.6f}  SNR={m_vq4[1]:6.2f} dB  MatmulRelErr={m_vq4[2]:.4f}  "
          f"(SNR +{m_vq4[1] - m_nf2[1]:.2f} dB, MatmulErr {(1 - m_vq4[2] / m_nf2[2]) * 100:+.1f}%)")


if __name__ == "__main__":
    rng = np.random.default_rng(123)
    # 1. Standard i.i.d. Gaussian expert weights (like typical linear layers)
    w_gauss = rng.normal(0, 0.02, (512, 1024)).astype(np.float32)
    evaluate("Gaussian (i.i.d.)", w_gauss, gs=32)

    # 2. Heavy-tailed Student-t(df=4) weights (closer to real transformer outlier distributions)
    w_heavy = (rng.standard_t(df=4, size=(512, 1024)) * 0.015).astype(np.float32)
    evaluate("Heavy-tailed (Student-t df=4)", w_heavy, gs=32)

    # 3. Correlated channel-block weights (low-rank + noise, realistic trained MoE experts)
    U = rng.normal(0, 0.04, (512, 64)).astype(np.float32)
    V = rng.normal(0, 0.04, (64, 1024)).astype(np.float32)
    w_corr = (U @ V + rng.normal(0, 0.008, (512, 1024))).astype(np.float32)
    evaluate("Correlated Low-Rank + Noise", w_corr, gs=32)
