#!/usr/bin/env python3
"""Losslessly strip redundant FP16 scale slabs from NemoChonk MXFP4/MXFP8 shards.

Trunk MX kernels read exact UE8M0 bytes from `aux_off` (`aux_bytes == elems // 32`).
The duplicate FP16 slab (`soff`, `sbytes == elems // 16`) underflows on small scales and is
redundant there. Overlay layouts can require both slabs and are copied verbatim.

All shards and both required metadata files must have recorded SHA-256 hashes.
The destination must not exist. The source pack is never modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from server.nemochonk_pack import check_pack
from tools import pack_install

HEADER = struct.Struct("<8sIIQQ")
DESC = struct.Struct("<64sIIII4I6Q")
CHUNK = 16 * 1024 * 1024


def align16(n: int) -> int:
    return (n + 15) & ~15


def copy_range(src, dst, src_off: int, nbytes: int, *, exponents=False) -> None:
    if nbytes == 0:
        return
    src.seek(src_off)
    rem = nbytes
    while rem:
        buf = src.read(min(rem, CHUNK))
        if not buf:
            raise EOFError(f"short read at {src_off} ({rem} bytes remaining)")
        if exponents and 255 in buf:
            raise ValueError("invalid UE8M0 exponent 255")
        if dst is not None:
            dst.write(buf)
        rem -= len(buf)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while buf := f.read(CHUNK):
            h.update(buf)
    return h.hexdigest()


def is_trunk_shard(name: str, index: int, overlays: set[str]) -> bool:
    # v1 numbers trunk shards independently of overlays. Only opt in known
    # trunk names. In particular GdpLayout.matches requires both MXFP8 slabs.
    return name not in overlays and name == f"pack-{index:02}.bin"


def copy_synced(src: Path, dst: Path) -> None:
    with src.open("rb") as reader, dst.open("xb") as writer:
        shutil.copyfileobj(reader, writer, CHUNK)
        writer.flush()
        os.fsync(writer.fileno())


def strip_shard(src_path: Path, dst_path: Path, manifest_tensors: list[dict]) -> int:
    saved = 0
    by_name = {t["name"]: t for t in manifest_tensors}
    with src_path.open("rb") as src:
        magic, ver, count, table_off, file_bytes = HEADER.unpack(src.read(HEADER.size))
        if magic != b"NEMOPK01" or ver != 1:
            raise ValueError(f"{src_path}: unsupported header {magic!r} v{ver}")
        if (file_bytes != os.fstat(src.fileno()).st_size or table_off < HEADER.size
                or table_off + count * DESC.size != file_bytes
                or count != len(manifest_tensors) or len(by_name) != count):
            raise ValueError(f"{src_path}: invalid shard size or descriptor count")
        src.seek(table_off)
        descs = [list(DESC.unpack(src.read(DESC.size))) for _ in range(count)]

        pending = by_name.copy()
        for d in descs:
            name = d[0].rstrip(b"\0").decode("ascii")
            t = pending.pop(name, None)
            fields = ("off", "bytes", "soff", "sbytes", "aux_off", "aux_bytes")
            if (not t or not 1 <= d[3] <= 4
                    or d[1:5] != [t["bits"], t["gs"], len(t["shape"]), t["experts"]]
                    or d[5:9] != t["shape"] + [0] * (4 - d[3])
                    or d[9:] != [t[k] for k in fields] or t.get("sfile", t["file"]) != t["file"]):
                raise ValueError(f"{src_path}: manifest descriptor mismatch for {name}")
            for offset, length in zip(d[9::2], d[10::2]):
                if length and (offset < HEADER.size or offset % 16 or offset + length > table_off):
                    raise ValueError(f"{src_path}: invalid payload range for {name}")
            if t["bits"] in (41, 80):
                elems = math.prod(t["shape"])
                if (elems <= 0 or elems % 32 or t["gs"] != 32 or t["aux_bytes"] != elems // 32
                        or t.get("aux_dtype", "ue8m0") != "ue8m0"
                        or t["sbytes"] not in (0, elems // 16)):
                    raise ValueError(f"{src_path}: invalid MX scales (UE8M0 aux_bytes) for {name}")

        out_descs = []
        with dst_path.open("xb") as dst:
            dst.write(b"\0" * HEADER.size)
            pos = HEADER.size
            for d in descs:
                raw_name, bits, gs, rank, experts = d[:5]
                shape = d[5:9]
                off, nbytes, soff, sbytes, aux_off, aux_bytes = d[9:15]
                name = raw_name.split(b"\0", 1)[0].decode("ascii")
                t = by_name[name]
                new_off = new_soff = new_aux_off = 0
                new_sbytes = sbytes

                if nbytes:
                    new_off = pos
                    copy_range(src, dst, off, nbytes)
                    pos = align16(pos + nbytes)
                    dst.write(b"\0" * (pos - (new_off + nbytes)))

                if bits in (41, 80) and sbytes:
                    saved += sbytes
                    new_sbytes = 0
                elif sbytes:
                    new_soff = pos
                    copy_range(src, dst, soff, sbytes)
                    pos = align16(pos + sbytes)
                    dst.write(b"\0" * (pos - (new_soff + sbytes)))

                if aux_bytes:
                    new_aux_off = pos
                    copy_range(src, dst, aux_off, aux_bytes, exponents=bits in (41, 80))
                    pos = align16(pos + aux_bytes)
                    dst.write(b"\0" * (pos - (new_aux_off + aux_bytes)))

                out_descs.append((
                    raw_name, bits, gs, rank, experts, *shape,
                    new_off, nbytes, new_soff, new_sbytes, new_aux_off, aux_bytes,
                ))
                t["off"], t["bytes"] = new_off, nbytes
                t["soff"], t["sbytes"] = new_soff, new_sbytes
                t["aux_off"], t["aux_bytes"] = new_aux_off, aux_bytes

            new_table_off = pos
            for rec in out_descs:
                dst.write(DESC.pack(*rec))
            new_file_bytes = new_table_off + len(out_descs) * DESC.size
            dst.seek(0)
            dst.write(HEADER.pack(magic, ver, count, new_table_off, new_file_bytes))
            dst.flush()
            os.fsync(dst.fileno())
    return saved


def write_pack(src: Path, dst: Path) -> int:
    manifest = check_pack(src)
    overlays = {name for name in manifest["overlays"].values() if name}
    if not overlays.issubset(manifest["files"]) or any(
            name and kind not in ("mtp", "vision", "mtp_lmhead", "gdp_q8")
            for kind, name in manifest["overlays"].items()):
        raise ValueError("unlisted or unsupported overlay shard")
    provenance = manifest.get("provenance", {})
    hashes = provenance.get("pack_sha256", {})
    for extra in ("params.json", "tekken.json"):
        copy_synced(src / extra, dst / extra)
        if provenance.get("source_sha256", {}).get(extra) != sha256_file(dst / extra):
            raise ValueError(f"{extra}: missing or mismatched source SHA-256")

    total_saved = 0
    trunk_index = 0
    for idx, fname in enumerate(manifest["files"]):
        before = (src / fname).stat()
        if not hashes.get(fname) or sha256_file(src / fname) != hashes[fname]:
            raise ValueError(f"{fname}: missing hash or source SHA-256 mismatch")
        if is_trunk_shard(fname, trunk_index, overlays):
            tensors = [t for t in manifest["tensors"] if t["file"] == idx]
            saved = strip_shard(src / fname, dst / fname, tensors)
            trunk_index += 1
        else:
            copy_synced(src / fname, dst / fname)
            with (dst / fname).open("rb") as f:
                for t in manifest["tensors"]:
                    if t["file"] != idx:
                        continue
                    if t["bits"] in (41, 80):
                        copy_range(f, None, t["aux_off"], t["aux_bytes"], exponents=True)
                    elif t["bits"] == 42:
                        copy_range(f, None, t["soff"], t["sbytes"], exponents=True)
            saved = 0
        after = (src / fname).stat()
        if not os.path.samestat(before, after) or before.st_mtime_ns != after.st_mtime_ns:
            raise ValueError(f"{fname}: source changed during stripping")
        digest = sha256_file(dst / fname)
        if fname in overlays and digest != hashes[fname]:
            raise ValueError(f"{fname}: copy SHA-256 mismatch")
        hashes[fname] = digest
        total_saved += saved
        print(f"{fname}: stripped {saved / (1024**3):.3f} GiB", flush=True)

    partial = dst / "manifest.json.partial"
    with partial.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    partial.replace(dst / "manifest.json")
    check_pack(dst)
    return total_saved


def convert(src: Path, dst: Path) -> int:
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(f"destination already exists: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=f".{dst.name}.") as tmp:
        stage = Path(tmp)
        saved = write_pack(src, stage)
        with pack_install.publication_lock(dst):
            if dst.exists() or dst.is_symlink():
                raise FileExistsError(f"destination already exists: {dst}")
            stage.rename(dst)
    return saved


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    args = p.parse_args()
    total_saved = convert(args.src, args.dst)
    print(f"TOTAL stripped: {total_saved / (1024**3):.3f} GiB ({total_saved} bytes)")


if __name__ == "__main__":
    main()
