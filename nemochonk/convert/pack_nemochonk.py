#!/usr/bin/env python3
"""Stream a NemoChonk checkpoint into a native pack. --layers counts blocks.

python3 nemochonk/convert/pack_nemochonk.py --src CHECKPOINT --out PACK --layers 2 --with-mtp
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys

import torch

if __package__:
    from . import layout
else:
    import layout

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from server.nemochonk_pack import check_pack
from tools.pack_install import conversion

INDEX = "consolidated.safetensors.index.json"
HEADER = struct.Struct("<8sIIQQ")
DESC = struct.Struct("<64sIIII4I6Q")
MODEL = "NemoChonk-Nano-95B-A7B-Preview"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(8 << 20), b""):
            h.update(data)
    return h.hexdigest()


def blocks(pattern):
    table = []
    for i, c in enumerate(pattern):
        if c in "M*":
            table.append(dict(mixer="gdp" if c == "M" else "mqa", mix_sub=i,
                              ffn=None, ffn_sub=None))
        elif c in "-E" and table and not table[-1]["ffn"]:
            b = table[-1]
            b.update(ffn="dense" if c == "-" else "moe", ffn_sub=i if c == "-" else b["mix_sub"])
        else:
            raise ValueError(pattern)
    if len(table) != 40:
        raise ValueError(pattern)
    return table


class Source:
    """Read bounded row ranges directly, avoiding retained shard mmap pages."""
    def __init__(self, root):
        self.root = root
        self.table = blocks(json.loads((root / "params.json").read_text())["hybrid_layer_pattern"])
        index = json.loads((root / INDEX).read_text())["weight_map"]
        self.shards = sorted(set(index.values()))
        self.info = {}
        for name in self.shards:
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError(name)
            with (root / name).open("rb") as f:
                size = int.from_bytes(f.read(8), "little")
                if not 0 < size <= 100_000_000:
                    raise ValueError(name)
                header = json.loads(f.read(size))
                length = os.fstat(f.fileno()).st_size
            for key, entry in header.items():
                if key == "__metadata__":
                    continue
                shape = entry["shape"]
                dt = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}[entry["dtype"]]
                start, end = entry["data_offsets"]
                if (index[key] != name or not 0 <= start < end <= length - size - 8
                        or end - start != math.prod(shape) * dt.itemsize):
                    raise ValueError(key)
                self.info[key] = root / name, size + 8 + start, shape, dt
        if self.info.keys() != index.keys():
            raise ValueError("incomplete checkpoint")

    def read(self, key, start=0, count=None):
        path, offset, shape, dt = self.info[key]
        rows = shape[0] if count is None else count
        stride = math.prod(shape[1:]) * dt.itemsize
        data = bytearray(rows * stride)
        with path.open("rb") as f:
            f.seek(offset + start * stride)
            if start + rows > shape[0] or f.readinto(data) != len(data):
                raise ValueError(key)
        return torch.frombuffer(data, dtype=dt).view(rows, *shape[1:])


def connection(out, src, label):
    stem = "attention" if label == "attn" else "ffn"
    prefix = src + stem + "_connection."
    yield out + label + "_norm", src + stem + "_norm.weight", 16
    for suffix, path in (("read", "reader.read_logit"), ("write", "writer.write_logit"),
                         ("ret", "writer.discount.retention_logit")):
        yield out + label + "_" + suffix + "_logit", prefix + path, 32


def mqa(out, src):
    a = src + "attention."
    for w in ("wq", "wk", "wv", "wo"):
        yield out + "mqa." + w, a + w + ".weight", 80
    for short, full in (("q_in_norm", "q_input_norm"), ("k_norm", "k_norm")):
        for p in ("weight", "bias"):
            yield out + "idx." + short + "_" + p[0], a + "indexer." + full + "." + p, 16
    for w in ("wq_b", "wk", "weights_proj"):
        yield out + "idx." + w, a + "indexer." + w + ".weight", 80 if w == "wq_b" else 16


def moe(out, src, mtp=False):
    if not mtp:
        yield out + "short_read_logit", src + "shortcut_moe_reader.read_logit", 32
        yield out + "short_norm", src + "shortcut_moe_pre_norm.weight", 16
    yield out + "gate", src + "gate.weight", 16
    yield out + "router_biases", src + "router_biases", 32
    for suffix in ("down_proj", "up_proj", "norm"):
        name = "expert_norm" if suffix == "norm" else suffix
        yield out + name, src + "routed_expert_" + suffix + ".weight", 16
    for w in ("w1", "w2"):
        yield out + "shared_" + w, src + "shared_experts." + w + ".weight", 80
        yield out + "experts_" + w, src + "experts.{}." + w + ".weight", 41


def trunk(table):
    yield "embed.weight", "tok_embeddings.weight", 16
    yield "final.read_logit", "wide_residual_readout.read_logit", 32
    yield "final.norm", "norm.weight", 16
    yield "output.weight", "output.weight", 16
    for i, b in enumerate(table):
        out, src = f"b{i:02d}.", f"layers.{b['mix_sub']}."
        yield from connection(out, src, "attn")
        if b["mixer"] == "mqa":
            yield from mqa(out, src)
        else:
            g, a = out + "gdp.", src + "attention."
            yield g + "wqkv", [a + "w" + p + ".weight" for p in "qkv"], 16
            yield g + "qkv_conv", [a + p + "_conv1d.weight" for p in "qkv"], 16
            for w in ("wo_gate", "w_decay", "w_beta", "o_norm", "wo"):
                yield g + w, a + w + ".weight", 16
            for w in ("A_log", "dt_bias"):
                yield g + w.lower(), a + "decay." + w, 32
        if b["ffn"]:
            src = f"layers.{b['ffn_sub']}."
            yield from connection(out, src, "ffn")
            if b["ffn"] == "dense":
                for w in ("w1", "w2"):
                    yield out + "dense." + w, src + "ffn.ffn." + w + ".weight", 80
            else:
                yield from moe(out + "moe.", src)


def draft():
    src = "mtp_layers.0."
    for w in ("norm_e", "norm_h", "linear"):
        yield "mtp." + w, "mtp_" + w + ".weight", 80 if w == "linear" else 16
    yield "mtp.out_norm", "mtp_norm.weight", 16
    yield "mtp.attn_norm", src + "attention_norm.weight", 16
    yield "mtp.ffn_norm", src + "ffn_norm.weight", 16
    yield "mtp.short_norm", src + "shortcut_moe_pre_norm.weight", 16
    yield from mqa("mtp.", src)
    yield from moe("mtp.moe.", src, True)


def descriptor(source, name, key, bits):
    keys = key if isinstance(key, list) else [key.format(0)]
    shapes = [source.info[k][2] for k in keys]
    shape = [sum(s[0] for s in shapes), *shapes[0][1:]]
    if bits == 41:
        shape = [512, shape[0], shape[1] * 2]
    n, k = shape[-2:] if len(shape) >= 2 else (shape[0], 1)
    size = math.prod(shape)
    mx = bits in (41, 80)
    # Keep exact BF16 row-major for custom kernels. Aligned projections also
    # have a register-direct half view for unmodified mm2.
    half = (bits == 16 and len(shape) == 2 and n % 32 == k % 32 == 0
            and name not in ("embed.weight", "output.weight") and not name.endswith(".gate"))
    return dict(name=name, source=key, shape=shape, bits=bits, N=n, K=k,
                experts=512 if bits == 41 else 1, gs=32 if mx or half else 0,
                dtype={41: "mxfp4", 80: "mxfp8", 16: "bf16", 32: "f32"}[bits],
                kind="w" if mx else "raw", bytes=size * {41: 4, 80: 8, 16: 16, 32: 32}[bits] // 8,
                sbytes=size // 16 if mx else 0, aux_bytes=size // 32 if mx else size * 2 if half else 0,
                aux_dtype="ue8m0" if mx else "mm2_f16" if half else None)


def chunks(source, d):
    bits, key = d["bits"], d["source"]
    for e in range(d["experts"]):
        keys = key if isinstance(key, list) else [key.format(e)]
        for w in keys:
            shape = source.info[w][2]
            step = max(32, (4 << 20) // math.prod(shape[1:]) // 32 * 32)
            for start in range(0, shape[0], step):
                rows = min(step, shape[0] - start)
                x = source.read(w, start, rows)
                if bits in (41, 80):
                    sk = w + "_scale" if bits == 41 else w.removesuffix("weight") + "qscale_weight"
                    s = source.read(sk, start, rows)
                    if list(s.shape) != [rows, d["K"] // 32]:
                        raise ValueError(sk)
                    codes, exponents = (layout.mx4 if bits == 41 else layout.mx8)(x, s)
                    yield codes, *layout.scales(exponents)
                elif bits == 32:
                    yield x.float().numpy(), None, None
                else:
                    aux = layout.fragments(x.half().numpy()) if d["aux_bytes"] else None
                    yield x.view(torch.uint16).numpy(), None, aux


def align(n):
    return (n + 15) & ~15


def write_shard(source, path, tensors):
    with path.open("w+b") as f:
        end = HEADER.size
        for d in tensors:
            pos = []
            for off, size in (("off", "bytes"), ("soff", "sbytes"), ("aux_off", "aux_bytes")):
                d[off] = end if d[size] else 0
                pos.append(d[off])
                end = align(end + d[size])
            for parts in chunks(source, d):
                for i, a in enumerate(parts):
                    if a is not None:
                        f.seek(pos[i])
                        pos[i] += f.write(memoryview(a).cast("B"))
            if pos != [d["off"] + d["bytes"], d["soff"] + d["sbytes"], d["aux_off"] + d["aux_bytes"]]:
                raise ValueError(d["name"])
        f.seek(end)
        for d in tensors:
            shape = d["shape"]
            f.write(DESC.pack(d["name"].encode(), d["bits"], d["gs"], len(shape), d["experts"],
                              *shape, *([0] * (4 - len(shape))), d["off"], d["bytes"], d["soff"],
                              d["sbytes"], d["aux_off"], d["aux_bytes"]))
        f.seek(0)
        f.write(HEADER.pack(b"NEMOPK01", 1, len(tensors), end, end + DESC.size * len(tensors)))


def emit(source, out, manifest, specs, overlay=None):
    groups = [[]]
    size = HEADER.size
    for spec in specs:
        d = descriptor(source, *spec)
        total = sum(align(d[k]) for k in ("bytes", "sbytes", "aux_bytes")) + DESC.size
        if not overlay and size + total > 4 << 30:
            groups.append([])
            size = HEADER.size
        groups[-1].append(d)
        size += total
    for i, tensors in enumerate(groups):
        filename = f"pack-{overlay}-00.bin" if overlay else f"pack-{i:02d}.bin"
        print("Writing", filename, flush=True)
        path = out / filename
        tmp = path.with_suffix(".bin.partial")
        write_shard(source, tmp, tensors)
        tmp.replace(path)
        files = manifest["files"]
        if filename not in files:
            files.append(filename)
        idx = files.index(filename)
        for d in tensors:
            d.update(file=idx, sfile=idx)
        manifest["tensors"] = [d for d in manifest["tensors"] if d["file"] != idx] + tensors
        manifest["provenance"]["pack_sha256"][filename] = sha256(path)
        if overlay:
            manifest["overlays"][overlay] = filename


def new_manifest(source, layers):
    print("Hashing checkpoint", flush=True)
    hashes = {k: sha256(source.root / k) for k in [INDEX, "params.json", "tekken.json", *source.shards]}
    return dict(engine="nemochonk", format_version=1, n_blocks=len(source.table), n_layers_packed=layers,
                block_table=source.table, files=[], tensors=[], overlays=dict(mtp=None, vision=None),
                provenance=dict(source_sha256=hashes, pack_sha256={}))


def save(out, manifest):
    tmp = out / "manifest.json.partial"
    tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    tmp.replace(out / "manifest.json")


def validate_projector(manifest):
    # engine/nemochonk/vision.mm consumes this fixed Pixtral interface.
    shapes = {t["name"]: t["shape"] for t in manifest["tensors"] if t["bits"] == 16}
    for key, expected in (("vit.merging_layer", [2048, 8192]), ("vit.w_in", [3072, 2048]),
                          ("vit.w_out", [3072, 3072])):
        if shapes.get(key) != expected:
            raise ValueError(f"incompatible vision projector {key}, expected {expected}")
    if manifest["n_layers_packed"] and shapes.get("embed.weight", [0])[-1] != 3072:
        raise ValueError("vision requires text width 3072")


def retain_overlays(out, m, allow_cross_checkpoint_vision=False):
    path = out / "manifest.json"
    if not path.exists():
        return
    old = json.loads(path.read_text())
    if old.get("engine") != "nemochonk" or old.get("format_version") != 1:
        raise ValueError("incompatible manifest")
    prev, new = old["provenance"], m["provenance"]
    for kind, name in old["overlays"].items():
        if not name or m["overlays"].get(kind):
            continue
        origin = prev["source_sha256"]
        if kind == "vision":
            origin = prev.get("vision_source_sha256", origin)
        if origin != new["source_sha256"] and not (kind == "vision" and allow_cross_checkpoint_vision):
            raise ValueError(f"Cannot reuse {kind} with a different checkpoint. Choose a new --out.")
        i, j = old["files"].index(name), len(m["files"])
        m["files"].append(name)
        m["overlays"][kind] = name
        m["tensors"].extend(dict(t, file=j, sfile=j) for t in old["tensors"] if t["file"] == i)
        new["pack_sha256"][name] = prev["pack_sha256"].get(name)
        if kind in prev:
            new[kind] = prev[kind]
        if kind == "vision":
            validate_projector(m)
            new["vision_source_sha256"] = origin


def validate_overlays(stage, manifest):
    hashes = manifest["provenance"]["pack_sha256"]
    for name in manifest["overlays"].values():
        if name and (Path(name).name != name or name not in manifest["files"]
                     or sha256(stage / name) != hashes.get(name)):
            raise ValueError(f"{name}: overlay SHA-256 mismatch")


def validate_pack(stage):
    validate_overlays(stage, check_pack(stage))


def pack(source, out, layers, with_mtp, *, allow_cross_checkpoint_vision=False):
    if not 1 <= layers <= len(source.table):
        raise ValueError("--layers must be 1..40")
    with conversion(out, validate_pack) as stage:
        m = new_manifest(source, layers)
        for name in ("params.json", "tekken.json"):
            shutil.copyfile(source.root / name, stage / name)
            if sha256(stage / name) != m["provenance"]["source_sha256"][name]:
                raise ValueError(f"Checkpoint changed during conversion: {name}")
        emit(source, stage, m, trunk(source.table[:layers]))
        if with_mtp:
            emit(source, stage, m, draft(), "mtp")
        retain_overlays(out, m, allow_cross_checkpoint_vision)
        save(stage, m)
    return m


def parser():
    if sys.byteorder != "little":
        raise RuntimeError("little-endian host required")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=Path.home() / "models" / MODEL)
    p.add_argument("--out", type=Path, default=Path("/mnt/lmcache-nvme/nemochonk-pack"))
    p.add_argument("--allow-cross-checkpoint-vision", action="store_true")
    return p


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("--layers", type=int, default=40)
    cli.add_argument("--with-mtp", action="store_true")
    args = cli.parse_args()
    pack(Source(args.src), args.out, args.layers, args.with_mtp,
         allow_cross_checkpoint_vision=args.allow_cross_checkpoint_vision)
