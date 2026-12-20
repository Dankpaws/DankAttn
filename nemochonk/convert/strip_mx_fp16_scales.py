#!/usr/bin/env python3
"""Losslessly strip redundant FP16 scale slabs from NemoChonk MXFP4/MXFP8 shards.

All NemoChonk MX kernels read exact UE8M0 bytes from `aux_off` (`aux_bytes == elems // 32`).
The duplicate FP16 slab (`soff`, `sbytes == elems // 16`) underflows on small scales and is
never bound by the engine for bits in (41, 80).

Writes a new pack directory; never mutates the source pack.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
from pathlib import Path

HEADER = struct.Struct("<8sIIQQ")
DESC = struct.Struct("<64sIIII4I6Q")
CHUNK = 16 * 1024 * 1024


def align16(n: int) -> int:
    return (n + 15) & ~15


def copy_range(src, dst, src_off: int, nbytes: int) -> None:
    if nbytes == 0:
        return
    src.seek(src_off)
    rem = nbytes
    while rem:
        buf = src.read(min(rem, CHUNK))
        if not buf:
            raise EOFError(f"short read at {src_off} ({rem} bytes remaining)")
        dst.write(buf)
        rem -= len(buf)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while buf := f.read(CHUNK):
            h.update(buf)
    return h.hexdigest()


def strip_shard(src_path: Path, dst_path: Path, manifest_tensors: list[dict]) -> int:
    saved = 0
    by_name = {t["name"]: t for t in manifest_tensors}
    with src_path.open("rb") as src:
        magic, ver, count, table_off, file_bytes = HEADER.unpack(src.read(HEADER.size))
        if magic != b"NEMOPK01" or ver != 1:
            raise ValueError(f"{src_path}: unsupported header {magic!r} v{ver}")
        src.seek(table_off)
        descs = [list(DESC.unpack(src.read(DESC.size))) for _ in range(count)]

        tmp_path = dst_path.with_suffix(".bin.partial")
        out_descs = []
        with tmp_path.open("wb") as dst:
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

                if bits in (41, 80) and sbytes and aux_bytes:
                    saved += sbytes
                    new_sbytes = 0
                elif sbytes:
                    new_soff = pos
                    copy_range(src, dst, soff, sbytes)
                    pos = align16(pos + sbytes)
                    dst.write(b"\0" * (pos - (new_soff + sbytes)))

                if aux_bytes:
                    new_aux_off = pos
                    copy_range(src, dst, aux_off, aux_bytes)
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
        tmp_path.replace(dst_path)
    return saved


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    args = p.parse_args()

    src, dst = args.src.resolve(), args.dst.resolve()
    if src == dst:
        raise ValueError("src and dst must differ")
    dst.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((src / "manifest.json").read_text())

    for extra in ("params.json", "tekken.json"):
        if (src / extra).exists():
            shutil.copyfile(src / extra, dst / extra)

    total_saved = 0
    for idx, fname in enumerate(manifest["files"]):
        tensors = [t for t in manifest["tensors"] if t["file"] == idx]
        saved = strip_shard(src / fname, dst / fname, tensors)
        manifest["provenance"]["pack_sha256"][fname] = sha256_file(dst / fname)
        total_saved += saved
        print(f"{fname}: stripped {saved / (1024**3):.3f} GiB", flush=True)

    # Validate overlay shards referenced in manifest even if not in files[]
    for ov_name in (manifest.get("overlays") or {}).values():
        if ov_name and ov_name not in manifest["files"] and (src / ov_name).exists():
            shutil.copyfile(src / ov_name, dst / ov_name)

    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"TOTAL stripped: {total_saved / (1024**3):.3f} GiB ({total_saved} bytes)")


if __name__ == "__main__":
    main()
