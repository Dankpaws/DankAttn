"""NemoChonk v1 payloads. N is output, K is input, expert is outermost."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from convert.layout import pack_scales


def fragments(x):
    """Same RN/RK as convert.layout, via a single contiguous transpose.

    N bits (high first): i3 i2 lane4 lane2 lane1
    K bits: i4 lane3 lane0 i1 i0. Output is [NF, KS, lane, i].
    """
    n, k = x.shape
    a = x.reshape(n // 32, 4, 2, 4, k // 32, 2, 2, 2, 4)
    return np.ascontiguousarray(a.transpose(0, 4, 2, 6, 3, 7, 5, 1, 8))


def mx4(w, scale):
    # Source byte pairs adjacent K. mm2 pairs rows 8 apart within each word.
    p = w.numpy()
    q = np.empty((len(p), p.shape[1] * 2), np.uint8)
    q[:, ::2], q[:, 1::2] = p & 15, p >> 4
    lanes = fragments(q).reshape(-1, 8)
    return lanes[:, :4] | (lanes[:, 4:] << 4), scale.numpy()


def mx8(w, scale):
    s = scale.numpy()
    if not np.all((s > 0) & np.isfinite(s) & ((s.view('u4') & 0x7fffff) == 0)):
        raise ValueError("expected positive power-of-two scales")
    q = (w.float().view(*scale.shape, 32) / scale[..., None]).clamp_(-448, 448)
    codes = q.to(torch.float8_e4m3fn).view(torch.uint8).reshape(w.shape)
    return fragments(codes.numpy()), (s.view('u4') >> 23).astype('u1')


def scales(e):
    """Return stock half slabs and exact exponents in the same order."""
    s = (e.astype('u4') << 23).view('f4')
    if not np.isfinite(s).all():
        raise ValueError("invalid UE8M0")
    return pack_scales(s), e.reshape(len(e) // 32, 32, -1).transpose(0, 2, 1).copy()
