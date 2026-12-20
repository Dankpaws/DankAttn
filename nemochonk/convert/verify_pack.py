#!/usr/bin/env python3
"""Use --pack DIR for standalone Day-0 or Prime integrity verification.

Without --pack, run the exhaustive two-block + MTP + Pixtral round trip.

Use --ref DIR for a checkout containing nemochonk_ref.py. --strict-mm2
also requires the unextended Metal half-only representation to be lossless.
"""
import argparse
import json
import math
import os
from pathlib import Path
import struct
import sys

# Keep standalone verification usable with only the server environment.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
if __name__ == "__main__" and any(arg.split("=", 1)[0] == "--pack" for arg in sys.argv[1:]):
    from server.nemochonk_pack import verify_pack

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest = verify_pack(args.pack)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error) as exc:
        parser.error(str(exc))
    print(f"Verified {len(manifest['files'])} shards, {len(manifest['tensors'])} tensors")
    sys.exit(0)

import numpy as np
import torch
from safetensors import safe_open

if __package__:
    from .pack_vision import base, pack_vision, vision
else:
    from pack_vision import base, pack_vision, vision

from convert.layout import RN, RK

# Invert the independently measured cooperative-tensor map, not the packer's transpose.
ORDER = torch.from_numpy(np.argsort((RN * 32 + RK).ravel()))
E2 = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.])
E4 = torch.tensor([(-1 if i & 128 else 1) * ((i & 7) / 512 if not (i & 120) else
                   (1 + (i & 7) / 8) * 2 ** (((i >> 3) & 15) - 7)) for i in range(256)])


def rows(lanes, k):
    tiles = lanes.reshape(-1, 1024).index_select(1, ORDER)
    return tiles.view(-1, k // 32, 32, 32).transpose(1, 2).reshape(-1, k)


def read(f, offset, count, dtype):
    f.seek(offset)
    data = bytearray(count * dtype.itemsize)
    if f.readinto(data) != len(data):
        raise EOFError(offset)
    return torch.frombuffer(data, dtype=dtype)


class CheckpointSlices:
    """Reuse safetensors headers while bounding resident mapped pages."""
    def __init__(self, source):
        self.source = source
        self.path = None
        self.used = 0

    def get(self, key, start, stop):
        path, _, shape, dt = self.source.info[key]
        if path != self.path or self.used >= 128 << 20:
            self.file = safe_open(path, "pt")
            self.path = path
            self.used = 0
        self.used += (stop - start) * math.prod(shape[1:]) * dt.itemsize
        return self.file.get_slice(key)[start:stop].clone()


def check_tensor(f, d, source, ref, ck):
    bits, k, key = d["bits"], d["K"], d["source"]
    offset = 0
    lost = 0
    for e in range(d["experts"]):
        for w in key if isinstance(key, list) else [key.format(e)]:
            shape = source.info[w][2]
            step = max(32, (4 << 20) // math.prod(shape[1:]) // 32 * 32)
            for start in range(0, shape[0], step):
                stop = min(start + step, shape[0])
                x = ck.get(w, start, stop)
                if bits in (16, 32):
                    dt = torch.bfloat16 if bits == 16 else torch.float32
                    actual = read(f, d["off"] + offset * dt.itemsize, x.numel(), dt).view_as(x)
                    expected = x.to(dt)
                    if d["aux_bytes"]:
                        half = read(f, d["aux_off"] + offset * 2, x.numel(), torch.float16)
                        stock = rows(half, k).bfloat16()
                        assert torch.equal(stock.view(torch.int16), x.half().bfloat16().view(torch.int16)), w
                        lost += (stock.view(torch.int16) != x.view(torch.int16)).sum().item()
                else:
                    count = (stop - start) * k
                    if bits == 41:
                        p = read(f, d["off"] + offset // 2, count // 2, torch.uint8).view(-1, 4)
                        codes = rows(torch.cat([p & 15, p >> 4], 1), k)
                        lut = E2
                        sk = w + "_scale"
                    else:
                        codes = rows(read(f, d["off"] + offset, count, torch.uint8), k)
                        lut = E4
                        sk = w.removesuffix("weight") + "qscale_weight"
                    s = ck.get(sk, start, stop)
                    expected = ref.mxfp4_dequant(x, s) if bits == 41 else ref.mxfp8_weight(x, s)
                    values = lut[codes.long()].view(-1, 32)
                    exp = read(f, d["aux_off"] + offset // 32, count // 32, torch.uint8)
                    sc = (exp.int() << 23).view(torch.float32)

                    def apply(scale):
                        slab = scale.view(-1, k // 32, 32).transpose(1, 2)
                        return (values * slab.reshape(-1, 1)).view(-1, k)

                    actual = apply(sc)
                    # The only permitted difference is scale underflow. Derive
                    # the mask from the checkpoint, independently of pack data.
                    if bits == 41:
                        original = (s.int() << 23).view(torch.float32)
                    else:
                        original = s
                    assert torch.equal(sc.view(-1, k // 32, 32).transpose(1, 2).reshape_as(s), original), w
                    half = sc.half()
                    if d["sbytes"]:
                        h = read(f, d["soff"] + offset // 16, count // 32, torch.float16)
                        assert torch.equal(half, h), w
                    stock = apply(half.float())
                    lost += (stock.view(torch.int32) != expected.view(torch.int32)).sum().item()
                    mask = (original >= 2.0 ** -24).float()
                    rounded = expected.view(*s.shape, 32) * mask[..., None]
                    assert torch.equal(stock.view(torch.int32), rounded.view_as(stock).view(torch.int32)), w
                assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), (w, start)
                offset += actual.numel()
    assert offset == np.prod(d["shape"])
    return lost


def check(out, source, ref):
    m = json.loads((out / "manifest.json").read_text())
    pattern = json.loads((out / "params.json").read_text())["hybrid_layer_pattern"]
    assert m["block_table"] == ref.Ref._parse_pattern(pattern)
    # Exercise the complete naming plan even when packing only two blocks.
    keys = set()
    for name, key, bits in [*base.trunk(source.table), *base.draft(), *vision()]:
        d = base.descriptor(source, name, key, bits)
        for e in range(d["experts"]):
            for w in key if isinstance(key, list) else [key.format(e)]:
                assert w not in keys, w
                keys.add(w)
                if bits == 41:
                    keys.add(w + "_scale")
                if bits == 80:
                    keys.add(w.removesuffix("weight") + "qscale_weight")
    assert keys == source.info.keys()
    assert m["n_layers_packed"] == 2
    specs = [*base.trunk(source.table[:2]), *base.draft(), *vision()]
    assert [(d["name"], d["source"], d["bits"]) for d in m["tensors"]] == specs
    for name in ("params.json", "tekken.json"):
        assert base.sha256(out / name) == m["provenance"]["source_sha256"][name]
    ck = CheckpointSlices(source)
    losses = {16: 0, 41: 0, 80: 0}
    for idx, file in enumerate(m["files"]):
        print("Checking", file, flush=True)
        path = out / file
        assert base.sha256(path) == m["provenance"]["pack_sha256"][file]
        tensors = [d for d in m["tensors"] if d["file"] == idx]
        with path.open("rb") as f:
            magic, version, count, table, size = base.HEADER.unpack(f.read(base.HEADER.size))
            assert (magic, version, count, size) == (b"NEMOPK01", 1, len(tensors), path.stat().st_size)
            assert table + count * base.DESC.size == size
            for i, d in enumerate(tensors):
                f.seek(table + i * base.DESC.size)
                rec = base.DESC.unpack(f.read(base.DESC.size))
                assert rec[0].rstrip(b"\0").decode() == d["name"]
                assert rec[1:5] == (d["bits"], d["gs"], len(d["shape"]), d["experts"])
                assert list(rec[5:5 + rec[3]]) == d["shape"]
                assert rec[9:] == tuple(d[x] for x in ("off", "bytes", "soff", "sbytes", "aux_off", "aux_bytes"))
                assert all(v % 16 == 0 for v in rec[9::2])
                lost = check_tensor(f, d, source, ref, ck)
                if lost:
                    losses[d["bits"]] += lost
    print("Exact payloads match reference bitwise:", len(specs), "tensors")
    print("Unmodified mm2 mismatched elements by WBITS:", losses)
    return losses


def main():
    cli = base.parser()
    root = Path("/mnt/lmcache-nvme")
    target = root / "nemochonk-minipack-test"
    cli.set_defaults(out=target if os.access(target if target.exists() else root, os.W_OK) else Path("build/minipack-test"))
    cli.add_argument("--ref", type=Path, default=Path.home() / "src/nemochonk-ref")
    cli.add_argument("--strict-mm2", action="store_true")
    cli.add_argument("--check-only", action="store_true")
    args = cli.parse_args()
    sys.path.insert(0, str(args.ref))
    import nemochonk_ref as ref

    source = base.Source(args.src)
    if not args.check_only:
        manifest = base.pack(source, args.out, 2, True)
        pack_vision(source, args.out, manifest)
    losses = check(args.out, source, ref)
    if args.strict_mm2 and any(losses.values()):
        raise SystemExit("Stock mm2 half storage cannot represent this checkpoint exactly")


if __name__ == "__main__":
    main()
