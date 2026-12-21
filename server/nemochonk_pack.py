"""Validate NemoChonk v1 packs, repack as standalone Prime, or add optional overlays."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile

HEADER = struct.Struct("<8sIIQQ")
DESC = struct.Struct("<64sIIII4I6Q")
RANGES = ("off", "bytes", "soff", "sbytes", "aux_off", "aux_bytes")


PRIME = "gdp_w8a16"
LMHEAD_W8 = "lmhead_w8a16"
LATENT_W8 = "latent_w8a16"
LMHEAD_SHAPE = [262144, 3072]
LATENT_SHAPES = {"down_proj": [768, 3072], "up_proj": [3072, 768]}
MOE_BLOCKS = tuple(i for i in range(40) if i not in (0, 1, 2, 6, 11, 16, 21, 26, 31, 35, 38, 39))
SHARD_LIMIT = 4 << 30
GDP = "pack-gdp-q8-00.bin"
GDP_PREFIX = "gdp_q8."
# bits, group size, optional exact scale slab.
GDP_FORMATS = {"w8": (8, 64, None), "mxfp8": (80, 32, "ue8m0")}
GDP_SHAPES = {"wqkv": [16896, 3072], "wo_gate": [1536, 3072], "wo": [3072, 1536]}
GDP_BLOCKS = tuple(i for i in range(40) if i not in (3, 7, 12, 17, 22, 27, 32, 36))
HEAD = "pack-mtp-lmhead-00.bin"
KEY = "mtp.output_q4"
FORMATS = {"mxfp4": 42, "nf4": 43, "w4": 44}
NF4 = (-1, -.6961928, -.52507305, -.3949175, -.28444138, -.18477343, -.09105004, 0,
       .0795803, .1609302, .2461123, .33791524, .44070983, .562617, .72295684, 1)


def head_descriptor(source, index, fmt):
    if (source["bits"] != 16 or source["experts"] != 1 or len(source["shape"]) != 2
            or source["shape"][1] % 32):
        raise ValueError("expected BF16 output.weight with groups of 32")
    n, k = source["shape"]
    codes = n * k // 2
    return dict(name=KEY, source="output.weight", shape=[n, k], N=n, K=k,
                file=index, sfile=index, bits=FORMATS[fmt], gs=32, experts=1,
                kind="w", dtype=fmt, scale_dtype="ue8m0" if fmt == "mxfp4" else "f16",
                off=HEADER.size, bytes=codes, soff=HEADER.size + codes,
                sbytes=n * k // (32 if fmt == "mxfp4" else 16),
                aux_off=0, aux_bytes=0, aux_dtype=None)


def gdp_layout(m, index, fmt):
    if fmt not in GDP_FORMATS:
        raise ValueError("unsupported GDP format")
    bits, gs, aux_dtype = GDP_FORMATS[fmt]
    by_name = {t["name"]: t for t in m["tensors"]}
    pos = HEADER.size
    pairs = []
    for block in GDP_BLOCKS:
        if block >= m["n_layers_packed"]:
            break
        for suffix, shape in GDP_SHAPES.items():
            key = f"b{block:02}.gdp.{suffix}"
            src = by_name.get(key)
            if (not src or src["bits"] != 16 or src["experts"] != 1 or src["shape"] != shape
                    or src.get("dtype", "bf16") != "bf16" or m["files"][src["file"]] in m["overlays"].values()):
                raise ValueError(f"expected trunk BF16 {key}")
            n, k = shape
            if k % gs:
                raise ValueError("invalid GDP group size")
            size = n * k
            groups = size // gs
            scales_end = pos + size + 2 * groups
            t = dict(name=GDP_PREFIX + key, source=key, shape=shape, N=n, K=k,
                     file=index, sfile=index, bits=bits, gs=gs, experts=1,
                     kind="w", dtype=fmt, scale_dtype="f16", aux_dtype=aux_dtype,
                     off=pos, bytes=size, soff=pos + size, sbytes=2 * groups,
                     aux_off=scales_end if aux_dtype else 0, aux_bytes=groups if aux_dtype else 0)
            pairs.append((src, t))
            pos = scales_end + t["aux_bytes"]
    return pairs, pos


def sha256_range(f, offset, size):
    f.seek(offset)
    digest = hashlib.sha256()
    while size:
        chunk = f.read(min(size, 4 << 20))
        if not chunk:
            raise ValueError("truncated payload")
        digest.update(chunk)
        size -= len(chunk)
    return digest.hexdigest()


def check_pack(path, *, verify_gdp=True):
    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text())
    if (manifest.get("engine") != "nemochonk" or manifest.get("format_version") != 1
            or manifest.get("n_blocks") != 40 or not 1 <= manifest["n_layers_packed"] <= 40):
        raise ValueError("expected a NemoChonk v1 text pack")
    required = manifest.get("requires", [])
    if required not in ([], [PRIME], [PRIME, LMHEAD_W8], [PRIME, LMHEAD_W8, LATENT_W8]):
        raise ValueError("unsupported NemoChonk pack requirements")
    prime = PRIME in required
    lmhead_w8 = LMHEAD_W8 in required
    latent_w8 = LATENT_W8 in required
    files = manifest["files"]
    if not isinstance(files, list) or not files or len(set(files)) != len(files):
        raise ValueError("invalid shard list")
    if prime and GDP in files:
        raise ValueError("standalone GDP cannot have a GDP overlay")
    projections = {f"b{b:02}.gdp.{suffix}": shape for b in GDP_BLOCKS
                   if b < manifest["n_layers_packed"] for suffix, shape in GDP_SHAPES.items()} if prime else {}
    if lmhead_w8:
        projections["output.weight"] = LMHEAD_SHAPE
    if latent_w8:
        for b in MOE_BLOCKS:
            if b >= manifest["n_layers_packed"]:
                break
            for suffix, shape in LATENT_SHAPES.items():
                projections[f"b{b:02}.moe.{suffix}"] = shape
    overlays = set()
    for kind in ("vision", "mtp", "mtp_lmhead", "gdp_q8"):
        name = manifest["overlays"].get(kind)
        expected = f"pack-{kind.replace('_', '-')}-00.bin"
        if name != (expected if expected in files else None):
            raise ValueError(f"inconsistent {kind} overlay")
        if name:
            overlays.add(name)
    trunk = [name for name in files if name not in overlays]
    if not trunk or trunk != [f"pack-{i:02}.bin" for i in range(len(trunk))]:
        raise ValueError("invalid trunk shards")
    groups = [[] for _ in files]
    for tensor in manifest["tensors"]:
        i = tensor["file"]
        if type(i) is not int or not 0 <= i < len(files) or tensor.get("sfile", i) != i:
            raise ValueError("invalid shard index")
        groups[i].append(tensor)
    if HEAD in files:
        i = files.index(HEAD)
        source = next((t for t in manifest["tensors"] if t["name"] == "output.weight"), None)
        if not source or len(groups[i]) != 1:
            raise ValueError("invalid shadow head shard")
        head = groups[i][0]
        if head["dtype"] not in FORMATS:
            raise ValueError("invalid shadow head format")
        expected = head_descriptor(source, i, head["dtype"])
        if any(head.get(k) != v for k, v in expected.items()):
            raise ValueError("invalid shadow head metadata")
    seen = set()
    for name, tensors in zip(files, groups):
        shard = root / name
        if shard.is_symlink() or not shard.is_file() or not tensors:
            raise ValueError(f"missing or invalid shard {name}")
        with shard.open("rb") as f:
            magic, version, count, table, size = HEADER.unpack(f.read(HEADER.size))
            if (magic != b"NEMOPK01" or version != 1 or count != len(tensors)
                    or table < HEADER.size or table % 16 or size != shard.stat().st_size
                    or table + count * DESC.size != size):
                raise ValueError(f"invalid header in {name}")
            f.seek(table)
            spans = []
            for t in tensors:
                key = t["name"]
                shape = t["shape"]
                ranges = tuple(t[k] for k in RANGES)
                rec = DESC.unpack(f.read(DESC.size))
                if (key in seen or not 1 <= len(shape) <= 4 or min(shape) < 1
                        or rec[0] != key.encode("ascii").ljust(64, b"\0") or rec[0][-1]
                        or rec[1:5] != (t["bits"], t["gs"], len(shape), t["experts"])
                        or rec[5:9] != tuple(shape + [0] * (4 - len(shape))) or rec[9:] != ranges
                        or not t["bytes"]):
                    raise ValueError(f"invalid tensor descriptor {key}")
                n = math.prod(shape)
                bits = t["bits"]
                width = 4 if name == HEAD else {8: 8, 16: 16, 32: 32, 41: 4, 80: 8}.get(bits)
                if key in projections:
                    expected = projections.pop(key)
                    if (shape != expected or t["experts"] != 1 or bits != 8 or t["gs"] != 64
                            or [t.get("N"), t.get("K")] != shape or t.get("kind") != "w"
                            or t.get("dtype") != "w8" or t.get("scale_dtype") != "f16"
                            or t["soff"] != t["off"] + n or t["sbytes"] != n // 32
                            or t["aux_bytes"] or t["aux_off"] or t.get("aux_dtype") is not None):
                        raise ValueError(f"invalid standalone GDP layout for {key}")
                elif bits == 8 and name != GDP:
                    raise ValueError(f"unexpected W8 tensor {key}")
                if (not width or t["bytes"] * 8 != n * width or "\0" in key
                        or key.startswith("vit.") != (name == "pack-vision-00.bin")
                        or key.startswith(GDP_PREFIX) != (name == GDP)
                        or (key == KEY) != (name == HEAD)
                        or key.startswith("mtp.") != (name in ("pack-mtp-00.bin", HEAD))):
                    raise ValueError(f"invalid tensor layout for {key}")
                if bits in (41, 80) and (t["sbytes"] not in (0, n // 16) or t["aux_bytes"] * 32 != n):
                    raise ValueError(f"invalid MX scale lengths for {key}")
                seen.add(key)
                for off, length in zip(ranges[::2], ranges[1::2]):
                    if off == length == 0:
                        continue
                    if off < HEADER.size or off % 16 or not length or off + length > table:
                        raise ValueError(f"invalid range for {key}")
                    spans.append((off, off + length))
            spans.sort()
            if any(end > start for (_, end), (start, _) in zip(spans, spans[1:])):
                raise ValueError(f"overlapping payloads in {name}")
    if projections:
        raise ValueError("incomplete standalone GDP projections")
    if GDP in files:
        index = files.index(GDP)
        provenance = manifest["provenance"]
        info = provenance["gdp_q8"]
        pairs, table = gdp_layout(manifest, index, info["format"])
        if (groups[index] != [t for _, t in pairs] or info["gs"] != GDP_FORMATS[info["format"]][1]
                or (root / GDP).stat().st_size != table + len(pairs) * DESC.size):
            raise ValueError("invalid GDP overlay metadata")
        if verify_gdp:
            with (root / GDP).open("rb") as f:
                if sha256_range(f, 0, os.fstat(f.fileno()).st_size) != provenance["pack_sha256"][GDP]:
                    raise ValueError("GDP overlay SHA-256 mismatch")
            for src, _ in pairs:
                with (root / files[src["file"]]).open("rb") as f:
                    if sha256_range(f, src["off"], src["bytes"]) != info["source_sha256"][src["name"]]:
                        raise ValueError("GDP source SHA-256 mismatch")
    return manifest


def quantize(raw, fmt):
    import numpy as np

    x = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").reshape(-1, 32)
    peak = np.max(np.abs(x), axis=1)
    if not np.isfinite(peak).all():
        raise ValueError("non-finite output.weight")
    if fmt == "mxfp4":
        # E2M1 sign-magnitude, smallest normal power of two covering peak / 6.
        exp = np.ceil(np.log2(np.maximum(peak / 6, np.finfo("f4").tiny)))
        scales = (exp + 127).astype("u1")
        y = np.ldexp(x, -exp.astype("i4")[:, None])
        codes = np.searchsorted(np.array([.25, .75, 1.25, 1.75, 2.5, 3.5, 5], "f4"),
                                np.abs(y)).astype("u1")
        codes |= (y < 0).astype("u1") << 3
    else:
        scale = peak / (7 if fmt == "w4" else 1)
        if np.any(scale > 65504):
            raise ValueError("scale exceeds fp16 range")
        scales = np.where(peak == 0, 1, np.maximum(scale, 2**-24)).astype("<f2")
        y = x / scales[:, None]
        if fmt == "nf4":
            levels = np.array(NF4, "f4")
            codes = np.searchsorted((levels[:-1] + levels[1:]) / 2, y).astype("u1")
        else:
            codes = (np.rint(y).clip(-7, 7) + 8).astype("u1")
    return (codes[:, ::2] | (codes[:, 1::2] << 4)).tobytes(), scales.tobytes()


def add_mtp_lmhead(path, fmt):
    root = Path(path)
    manifest = root / "manifest.json"
    if manifest.is_symlink():
        raise ValueError("invalid manifest")
    original = manifest.read_bytes()
    m = check_pack(root)
    if HEAD in m["files"] or (root / HEAD).exists():
        raise ValueError("shadow head already exists")
    src = next((t for t in m["tensors"] if t["name"] == "output.weight"), None)
    if not src:
        raise ValueError("missing output.weight")
    t = head_descriptor(src, len(m["files"]), fmt)
    table = (t["soff"] + t["sbytes"] + 15) & ~15
    digest = hashlib.sha256()
    # Stage on the same filesystem. Link without clobbering, then publish JSON last.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        shard = Path(tmp) / HEAD
        source = root / m["files"][src["file"]]
        with source.open("rb") as f, shard.open("w+b") as out:
            f.seek(src["off"])
            out.write(HEADER.pack(b"NEMOPK01", 1, 1, table, table + DESC.size))
            pos, spos = t["off"], t["soff"]
            remaining = src["bytes"]
            while remaining:
                raw = f.read(min(remaining, 4 << 20))
                if not raw:
                    raise ValueError("truncated output.weight")
                digest.update(raw)
                codes, scales = quantize(raw, fmt)
                out.seek(pos)
                pos += out.write(codes)
                out.seek(spos)
                spos += out.write(scales)
                remaining -= len(raw)
            out.seek(table)
            out.write(DESC.pack(KEY.encode(), t["bits"], 32, 2, 1, *t["shape"], 0, 0,
                                *(t[k] for k in RANGES)))
            out.flush()
            os.fsync(out.fileno())
            packed = sha256_range(out, 0, table + DESC.size)
        m["files"].append(HEAD)
        m["tensors"].append(t)
        m["overlays"]["mtp_lmhead"] = HEAD
        provenance = m.setdefault("provenance", {})
        provenance.setdefault("pack_sha256", {})[HEAD] = packed
        provenance["mtp_lmhead"] = dict(source="output.weight", source_sha256=digest.hexdigest(),
                                         format=fmt, gs=32)
        publish(manifest, original, m, shard, source)


def publish(manifest, original, m, shard, source):
    staged = shard.parent / "manifest.json"
    with staged.open("w") as f:
        json.dump(m, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    staged.chmod(manifest.stat().st_mode & 0o777)
    shard.chmod(source.stat().st_mode & 0o666)
    if manifest.read_bytes() != original:
        raise ValueError("manifest changed during conversion")
    os.link(shard, manifest.parent / shard.name)
    try:
        os.replace(staged, manifest)
    except OSError:
        (manifest.parent / shard.name).unlink()
        raise


def quantize_gdp(raw, k, fmt):
    import numpy as np

    if fmt not in GDP_FORMATS:
        raise ValueError("unsupported GDP format")
    x = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").reshape(-1, GDP_FORMATS[fmt][1])
    peak = np.max(np.abs(x), axis=1)
    if not np.isfinite(peak).all():
        raise ValueError("non-finite GDP weight")
    if fmt == "w8":
        scale = np.maximum(peak / 127.0, 2.0**-24)
        scale[peak == 0] = 1
        with np.errstate(over="ignore"):
            scales = scale.astype("<f2")
        if not np.isfinite(scales).all():
            raise ValueError("GDP scale exceeds fp16 range")
        codes = np.rint(x / scales.astype("<f4")[:, None]).clip(-127, 127)
        return codes.astype("i1").tobytes(), scales.tobytes(), b""

    from convert.layout import pack_mxfp8_codes, pack_scales
    # Smallest normal power of two covering peak / 448. Preserve tiny
    # scales in UE8M0 even where the compatibility half slab underflows.
    mant, exp = np.frexp(peak)
    exp = np.where(peak == 0, 0, np.maximum(-126, exp - 9 + (mant > .875)))
    if np.any(exp > 15):
        raise ValueError("GDP scale exceeds fp16 range")
    # E4M3FN round-to-nearest-even, including the subnormal bin (step 2^-9).
    y = np.ldexp(np.abs(x), -exp[:, None])
    bins = np.maximum((y.view("<u4") >> 23).astype("i4") - 121, 0)
    units = np.rint(np.ldexp(y, 9 - bins)).astype("u1")
    codes = (bins.astype("u1") << 3) + units
    codes |= np.signbit(x).astype("u1") << 7
    e = exp.reshape(-1, k // 32)
    scales = pack_scales(np.ldexp(np.ones_like(e, dtype="f4"), e))
    aux = (e + 127).astype("u1").reshape(-1, 32, k // 32).transpose(0, 2, 1)
    return pack_mxfp8_codes(codes.reshape(-1, k)).tobytes(), scales.tobytes(), aux.tobytes()


def write_gdp(source, out, src, t, fmt):
    digest = hashlib.sha256()
    k = t["K"]
    with source.open("rb") as f:
        f.seek(src["off"])
        for row in range(0, t["N"], 256):
            rows = min(256, t["N"] - row)
            length = rows * k * 2
            raw = f.read(length)
            if len(raw) != length:
                raise ValueError("truncated GDP source")
            digest.update(raw)
            payloads = quantize_gdp(raw, k, fmt)
            for offset, count, payload in zip(RANGES[::2], RANGES[1::2], payloads, strict=True):
                stride = t[count] // t["N"]
                if len(payload) != rows * stride:
                    raise ValueError("invalid GDP chunk size")
                out.seek(t[offset] + row * stride)
                out.write(payload)
    return digest.hexdigest()


def add_gdp_q8(path, fmt="w8"):
    root = Path(path)
    manifest = root / "manifest.json"
    if manifest.is_symlink():
        raise ValueError("invalid manifest")
    original = manifest.read_bytes()
    m = check_pack(root, verify_gdp=False)
    if GDP in m["files"] or os.path.lexists(root / GDP):
        raise ValueError("GDP overlay already exists")
    pairs, table = gdp_layout(m, len(m["files"]), fmt)
    size = table + len(pairs) * DESC.size
    hashes = {}
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        shard = Path(tmp) / GDP
        with shard.open("w+b") as out:
            out.write(HEADER.pack(b"NEMOPK01", 1, len(pairs), table, size))
            for src, t in pairs:
                source = root / m["files"][src["file"]]
                hashes[src["name"]] = write_gdp(source, out, src, t, fmt)
            out.seek(table)
            for _, t in pairs:
                out.write(DESC.pack(t["name"].encode(), t["bits"], t["gs"], 2, 1, *t["shape"],
                                    0, 0, *(t[k] for k in RANGES)))
            out.flush()
            os.fsync(out.fileno())
            packed = sha256_range(out, 0, size)
        m["files"].append(GDP)
        m["tensors"].extend(t for _, t in pairs)
        m["overlays"]["gdp_q8"] = GDP
        provenance = m.setdefault("provenance", {})
        provenance.setdefault("pack_sha256", {})[GDP] = packed
        provenance["gdp_q8"] = dict(format=fmt, gs=GDP_FORMATS[fmt][1], source_sha256=hashes)
        publish(manifest, original, m, shard, source)


def file_hash(path):
    with path.open("rb") as f:
        return sha256_range(f, 0, os.fstat(f.fileno()).st_size)


def verify_pack(root):
    """Check the binary tables and stream every shard through SHA-256."""
    m = check_pack(root)
    if PRIME not in m.get("requires", []):
        gdp_layout(m, 0, "w8")  # Check every expected BF16 projection.
    provenance = m["provenance"]
    for name in m["files"]:
        if file_hash(root / name) != provenance["pack_sha256"][name]:
            raise ValueError(f"SHA-256 mismatch for {name}")
    for name in ("params.json", "tekken.json"):
        if file_hash(root / name) != provenance["source_sha256"][name]:
            raise ValueError(f"SHA-256 mismatch for {name}")
    return m


def w8_descriptor(src, shape):
    if (src["bits"] != 16 or src["experts"] != 1 or src["shape"] != shape
            or src.get("dtype", "bf16") != "bf16"):
        raise ValueError(f"expected trunk BF16 {src['name']}")
    n, k = shape
    if k % 64:
        raise ValueError("invalid W8 group size")
    size = n * k
    return dict(name=src["name"], source=src.get("source", src["name"]), shape=shape, N=n, K=k,
                file=0, sfile=0, bits=8, gs=64, experts=1, kind="w", dtype="w8",
                scale_dtype="f16", aux_dtype=None, off=0, bytes=size, soff=size,
                sbytes=size // 32, aux_off=0, aux_bytes=0)


def prime_shards(m):
    # Reuse the overlay quantization layout but retain canonical names and
    # checkpoint sources (including the three concatenated Q/K/V matrices).
    replacements = {}
    if PRIME not in m.get("requires", []):
        replacements = {src["name"]: t for src, t in gdp_layout(m, 0, "w8")[0]}
    out_src = next((t for t in m["tensors"]
                    if t["name"] == "output.weight" and m["files"][t["file"]] not in m["overlays"].values()), None)
    if out_src and out_src["bits"] == 16:
        replacements["output.weight"] = w8_descriptor(out_src, LMHEAD_SHAPE)
    by_name = {t["name"]: t for t in m["tensors"] if m["files"][t["file"]] not in m["overlays"].values()}
    for b in MOE_BLOCKS:
        if b >= m["n_layers_packed"]:
            break
        for suffix, shape in LATENT_SHAPES.items():
            key = f"b{b:02}.moe.{suffix}"
            lat_src = by_name.get(key)
            if lat_src and lat_src["bits"] == 16:
                replacements[key] = w8_descriptor(lat_src, shape)
    group = []
    end = HEADER.size
    for src in m["tensors"]:
        if m["files"][src["file"]] in m["overlays"].values():
            continue
        t = dict(src)
        if src["name"] in replacements:
            t.update(replacements[src["name"]], name=src["name"], source=src.get("source", src["name"]))
        size = sum((t[key] + 15) & ~15 for key in RANGES[1::2])
        if group and end + size + (len(group) + 1) * DESC.size > SHARD_LIMIT:
            yield group, end
            group = []
            end = HEADER.size
        for off, length in zip(RANGES[::2], RANGES[1::2]):
            t[off] = end if t[length] else 0
            end += (t[length] + 15) & ~15
        group.append((src, t))
    yield group, end


def write_prime_shard(root, files, path, group, table):
    with path.open("wb") as out:
        size = table + len(group) * DESC.size
        out.write(HEADER.pack(b"NEMOPK01", 1, len(group), table, size))
        for src, t in group:
            source = root / files[src["file"]]
            if t["bits"] == 8 and src["bits"] == 16:
                write_gdp(source, out, src, t, "w8")
                continue
            with source.open("rb") as f:
                for off, length in zip(RANGES[::2], RANGES[1::2]):
                    remaining = src[length]
                    if not remaining:
                        continue
                    f.seek(src[off])
                    out.seek(t[off])
                    while remaining:
                        chunk = f.read(min(remaining, 4 << 20))
                        if not chunk:
                            raise ValueError("truncated source tensor")
                        remaining -= out.write(chunk)
        out.seek(table)
        for _, t in group:
            shape = t["shape"]
            out.write(DESC.pack(t["name"].encode(), t["bits"], t["gs"], len(shape), t["experts"],
                                *shape, *([0] * (4 - len(shape))), *(t[k] for k in RANGES)))


def repack_prime(root, dest):
    if os.path.lexists(dest):
        raise ValueError("Prime destination already exists")
    m = verify_pack(root)
    if m.get("requires", []) not in ([], [PRIME], [PRIME, LMHEAD_W8]):
        raise ValueError("expected Day-0 BF16 or Prime v1 pack")
    trunk_names = {t["name"] for t in m["tensors"] if m["files"][t["file"]] not in m["overlays"].values()}
    has_output = "output.weight" in trunk_names
    has_latent = any(f"b{b:02}.moe.down_proj" in trunk_names for b in MOE_BLOCKS if b < m["n_layers_packed"])
    reqs = [PRIME]
    if has_output:
        reqs.append(LMHEAD_W8)
    if has_latent:
        if not has_output:
            raise ValueError("latent W8A16 requires output.weight")
        reqs.append(LATENT_W8)
    provenance = dict(m["provenance"], pack_sha256={})
    for key in ("mtp_lmhead", "gdp_q8"):
        provenance.pop(key, None)
    overlays = {k: m["overlays"].get(k) for k in ("mtp", "vision")}
    result = dict(m, requires=reqs, files=[], tensors=[], provenance=provenance, overlays=overlays)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "pack"
        out.mkdir()
        for name in ("params.json", "tekken.json", "LICENSE.md"):
            if name != "LICENSE.md" or (root / name).exists():
                shutil.copyfile(root / name, out / name)
        for i, (group, table) in enumerate(prime_shards(m)):
            name = f"pack-{i:02}.bin"
            print("Writing", name, flush=True)
            write_prime_shard(root, m["files"], out / name, group, table)
            result["files"].append(name)
            result["tensors"].extend(dict(t, file=i, sfile=i) for _, t in group)
            provenance["pack_sha256"][name] = file_hash(out / name)
        for name in filter(None, overlays.values()):
            idx = len(result["files"])
            shutil.copyfile(root / name, out / name)
            result["files"].append(name)
            result["tensors"].extend(dict(t, file=idx, sfile=idx) for t in m["tensors"]
                                     if m["files"][t["file"]] == name)
            provenance["pack_sha256"][name] = m["provenance"]["pack_sha256"][name]
        (out / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
        check_pack(out)
        out.rename(dest)
    before = sum((root / name).stat().st_size for name in m["files"])
    after = sum((dest / name).stat().st_size for name in result["files"])
    print(f"Prime shards: {after} bytes ({(before - after) / 2**30:.2f} GiB saved)")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pack", type=Path)
    actions = cli.add_mutually_exclusive_group()
    actions.add_argument("--prime", type=Path, metavar="DEST", help="write a new standalone W8A16 pack")
    actions.add_argument("--add-gdp-q8", action="store_true")
    actions.add_argument("--add-mtp-lmhead", action="store_true")
    cli.add_argument("--format", choices=(*FORMATS, *GDP_FORMATS))
    args = cli.parse_args(argv)
    try:
        if args.prime:
            if args.format:
                cli.error("--prime always uses W8A16")
            repack_prime(args.pack, args.prime)
        elif args.add_gdp_q8:
            add_gdp_q8(args.pack, args.format or "w8")
        elif args.add_mtp_lmhead:
            if args.format in GDP_FORMATS:
                cli.error("unsupported draft head format")
            add_mtp_lmhead(args.pack, args.format or "mxfp4")
        else:
            check_pack(args.pack)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error) as exc:
        sys.exit(f"invalid NemoChonk pack: {exc}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
