"""Importance statistics for a calibrated Qwen4 pack (the `calib-2048.pt` that convert/pack.py reads).

Runs the f32 golden reference (golden.py) over a short text set and saves, for every quantized weight
group, the per-input-channel sum of x^2 and the row count. convert/pack.py turns those into importance
weights for its clip search (a diagonal-Hessian proxy) and blends experts with few calibration rows with
their layer's mean. Sequences run one at a time with no cache between them. CPU only, no GPU needed.

  python3 qwen4/ref/calibrate.py <bf16 ckpt> <out.pt> FILE [FILE ...] [--seq 512] [--nseq 4] [--tokenizer PATH]

Each sequence is --seq tokens: the middle 256-token window of seq/256 consecutive files from the list,
wrapping around it. Files shorter than 256 tokens are skipped. Pass the files explicitly; the order is the
order given.

Validated on Qwen4-35B-A3B only. Other checkpoints of the same architecture should work but are untested.

The statistics behind the published calibrated Qwen4 packs (calib-2048.pt, sha256 b66729b1725e5351...) used
--seq 512 --nseq 4 over these files of DankAttn tag
v2026.12.03.1, in this order (from that checkout):

  python3 qwen4/ref/calibrate.py <ckpt> calib-2048.pt $(LC_ALL=C ls hy4/*.md ernie55/*.md server/*.py convert/*.py engine/*.h)

with the checkpoint's tokenizer-compat/tokenizer.json as the tokenizer. Rerunning it reproduces the inputs
exactly but the sums only to rounding on a different CPU or torch build: a Linux x86 rerun matched every
dense row count and the PLE statistics bit for bit, layer 0 to ~1e-7, and the last layers to ~0.2%. About 0.4%
of expert routing choices flipped on near-ties, so per-expert statistics differed by up to 6%. Calibrate a pack you compare against
another only with the same file list, or the comparison mixes calibration with the change under test.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import golden  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

WINDOW = 256


def find_tokenizer(root):
    for p in (os.environ.get("QWEN4_TOKENIZER"), os.path.join(root, "tokenizer.json"),
              os.path.join(root, "tokenizer-compat", "tokenizer.json")):
        if p and os.path.isfile(p):
            return p
    sys.exit(f"no tokenizer.json under {root}; pass --tokenizer")


def windows(per_file, seq, nseq):
    per_seq = seq // WINDOW
    for i in range(nseq):
        win = []
        for j in range(per_seq):
            p = per_file[(i * per_seq + j) % len(per_file)]
            o = (len(p) - WINDOW) // 2
            win += p[o:o + WINDOW]
        yield win


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ckpt", help="BF16 checkpoint directory")
    ap.add_argument("out", help="output .pt (dict with 's' and 'n')")
    ap.add_argument("files", nargs="+", help="calibration text files, in order")
    ap.add_argument("--seq", type=int, default=512, help="tokens per sequence, a multiple of 256")
    ap.add_argument("--nseq", type=int, default=4, help="number of sequences")
    ap.add_argument("--tokenizer", help="tokenizer.json (default: QWEN4_TOKENIZER, then the checkpoint's)")
    a = ap.parse_args()
    if a.nseq < 1:
        ap.error("--nseq must be at least 1")
    if a.seq < WINDOW or a.seq % WINDOW:
        ap.error(f"--seq must be a positive multiple of {WINDOW}")

    tok = Tokenizer.from_file(a.tokenizer or find_tokenizer(a.ckpt))
    per_file = []
    for f in a.files:
        with open(f, errors="ignore") as fh:
            ids = tok.encode(fh.read()).ids
        if len(ids) >= WINDOW:
            per_file.append(ids)
    if not per_file:
        sys.exit(f"no file has {WINDOW} tokens")
    print(f"{len(per_file)} of {len(a.files)} files used", flush=True)

    golden.STATS = golden.Stats()
    for i, win in enumerate(windows(per_file, a.seq, a.nseq)):
        golden.forward(a.ckpt, torch.tensor(win, dtype=torch.long), log=lambda s: None, stats_only=True)
        print("seq", i, "done", flush=True)
    if not golden.STATS.s or not golden.STATS.n:
        sys.exit("no calibration statistics collected")
    torch.save({"s": golden.STATS.s, "n": golden.STATS.n}, a.out)
    print("saved", len(golden.STATS.s), "stat sets")


if __name__ == "__main__":
    main()
