#!/usr/bin/env python3
"""Quality cost of W4 per dense group of a Qwen4 pack: one group at a time, delta NLL against the pack itself.

Measurement only. A variant is a copy of the pack with the chosen dense W8 tensors requantized to W4 g64. W4 is
symmetric per group with a clip search, as in convert/layout.quantize. The variant quantizes twice (W8 -> W4), so
it approximates a W4 conversion from the bf16 source. Only the shards that hold chosen tensors and manifest.json are
written. Every other file is a symlink into the source pack, and the source pack is never modified.

  w4_sweep.py groups PACK                          dense W8 tensors per group (no GPU)
  w4_sweep.py pack PACK OUT GROUP[,GROUP...]       write one variant to OUT
  w4_sweep.py sweep BIN PACK IDS WORK [GROUP ...]  per group: write the variant under WORK, run
                                                   `BIN <variant> nll <ids>`, delete it, and report the delta
                                                   against `BIN PACK nll <ids>`
      --tokens N    first N ids of IDS (uint32, e.g. from tools/mkids.py; default 4096)
      --json FILE   write results as they come
      --keep        keep the variants
      --dry-run     print the plan, run nothing

Groups (default: each one alone): gdn gdnin gdnout shared hc attn lmhead ple. Join with commas to combine
(e.g. gdnin,ple), or use "all". The engine picks W4 from the manifest, so no kernel or flag change is needed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import pack_install

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "convert"))
from layout import RK, RN, dequant, pack_codes, pack_scales, quantize  # noqa: E402

PAGE, GS = 16384, 64
GROUPS = {
    "gdn": r"L\d+\.gdn\.(in|out)",
    "gdnin": r"L\d+\.gdn\.in",
    "gdnout": r"L\d+\.gdn\.out",
    "shared": r"L\d+\.moe\.(in|sdown)",  # moe.in also holds the router rows
    "hc": r"(L\d+\.[am]hc|mix)\.(dn|up)",
    "attn": r"L\d+\.attn\.(in|o)",
    "lmhead": r"lm_head",
    "ple": r"L\d+\.ple\.kv",
}
SWEEP = ("gdnin", "gdnout", "gdn", "attn", "shared", "hc", "lmhead", "ple")
NLL = re.compile(r"nll\s+(\S+)\s+over\s+(\d+)\s+tokens")


def parse_groups(spec: str) -> list[str]:
    names = list(GROUPS) if spec == "all" else spec.split(",")
    bad = [g for g in names if g not in GROUPS]
    if bad or not names:
        raise SystemExit(f"unknown group {','.join(bad) or spec!r}; groups: {' '.join(GROUPS)} or all")
    return names


def dense_w8(man: dict, names: list[str]) -> list[str]:
    """Dense (non-expert) W8 integer tensors matching the groups, codes and scales in one shard."""
    pats = [GROUPS[g] for g in names]
    return [n for n, t in man["tensors"].items()
            if t.get("kind") == "w" and t.get("experts") == 1 and t.get("bits") == 8 and "dtype" not in t
            and t["file"] == t["sfile"] and any(re.fullmatch(p, n) for p in pats)]


def unpack8(buf: bytes, N: int, K: int) -> np.ndarray:
    """Inverse of layout.pack_codes(q, 8)."""
    e = np.frombuffer(buf, np.int8).reshape(N // 32, K // 32, 32, 32)
    q = np.empty_like(e)
    q[:, :, RN, RK] = e
    return q.transpose(0, 2, 1, 3).reshape(N, K)


def requant(codes: bytes, scales: bytes, t: dict):
    """W8 codes + scales -> (W4 g64 codes, scales, relative MSE of W4 vs the W8 weights)."""
    N, K, gs8 = t["N"], t["K"], t["gs"]
    s8 = np.frombuffer(scales, np.float16).reshape(N // 32, K // gs8, 32).transpose(0, 2, 1)
    s8 = s8.reshape(N, K // gs8).astype(np.float32)

    def chunk(n0):
        n = min(512, N - n0)
        w = dequant(unpack8(codes[n0 * K:(n0 + n) * K], n, K), s8[n0:n0 + n], gs8)
        q4, s4 = quantize(w, 4, GS)
        err = float(((dequant(q4, s4, GS) - w) ** 2).sum(dtype=np.float64))
        return pack_codes(q4, 4).tobytes(), pack_scales(s4).tobytes(), err, float((w ** 2).sum(dtype=np.float64))

    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
        parts = list(ex.map(chunk, range(0, N, 512)))
    return (b"".join(p[0] for p in parts), b"".join(p[1] for p in parts),
            sum(p[2] for p in parts) / max(sum(p[3] for p in parts), 1e-30))


def build(src: Path, out: Path, names: list[str], log=print) -> dict:
    """Write the variant; returns {tensor: rel_mse}."""
    with pack_install.in_place(out):
        return _build(src, out, names, log)


def _build(src, out, names, log):
    man = json.loads((src / "manifest.json").read_text())
    ten = man["tensors"]
    chosen = set(dense_w8(man, names))
    if not chosen:
        raise SystemExit(f"no dense W8 tensors for {','.join(names)} in {src}")
    files = sorted({ten[n]["file"] for n in chosen})
    # every byte range of the rewritten shards, in file order: (file, offset, size, tensor, "codes" | "scales")
    pieces = []
    for n, t in ten.items():
        if t.get("file") in files:
            pieces.append((t["file"], t["off"], t["bytes"], n, "codes"))
        if t.get("kind") == "w" and t.get("sfile") in files:
            pieces.append((t["sfile"], t["soff"], t["sbytes"], n, "scales"))
    pieces.sort()
    for i in files:  # refuse shards with bytes the tensor table does not describe: rewriting would move them
        end, size = 0, (src / man["files"][i]).stat().st_size
        for f, off, nb, n, _ in pieces:
            if f == i:
                if off < end or off - end >= PAGE:
                    raise SystemExit(f"{man['files'][i]}: unexpected layout at {n} (offset {off}); not rewriting")
                end = off + nb
        if size - end >= PAGE:
            raise SystemExit(f"{man['files'][i]}: {size - end} trailing bytes not in the tensor table; not rewriting")
    out.mkdir(parents=True)
    t0, maps, new, mse = time.time(), {i: np.memmap(src / man["files"][i], np.uint8, "r") for i in files}, {}, {}
    old = {n: dict(t) for n, t in ten.items()}
    handles = {i: open(out / man["files"][i], "wb") for i in files}
    try:
        for i, off, nb, n, what in pieces:
            t = old[n]
            if n in chosen:
                if n not in new:
                    codes = maps[t["file"]][t["off"]:t["off"] + t["bytes"]].tobytes()
                    scales = maps[t["sfile"]][t["soff"]:t["soff"] + t["sbytes"]].tobytes()
                    if not new:
                        assert pack_codes(unpack8(codes, t["N"], t["K"]), 8).tobytes() == codes, "W8 unpack round trip"
                    new[n] = requant(codes, scales, t)
                    mse[n] = new[n][2]
                    ten[n].update(bits=4, gs=GS, bytes=len(new[n][0]), sbytes=len(new[n][1]))
                    if len(new) % 20 == 0:
                        log(f"  {len(new)}/{len(chosen)} {n} rel_mse {mse[n]:.2e} {time.time() - t0:.0f}s")
                data = new[n][0 if what == "codes" else 1]
            else:
                data = maps[i][off:off + nb].tobytes()
            fh = handles[i]
            fh.write(b"\0" * (-fh.tell() % PAGE))
            ten[n]["off" if what == "codes" else "soff"] = fh.tell()
            fh.write(data)
    finally:
        for fh in handles.values():
            fh.close()
    if isinstance(man.get("precision"), str):
        man["precision"] += f"; dense W4g{GS} requantized from W8: {','.join(names)}"
    man["w4_sweep"] = dict(source=str(src), groups=names, rel_mse_vs_w8=mse)
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    rewritten = {man["files"][i] for i in files} | {"manifest.json"}
    for f in src.iterdir():
        if f.name not in rewritten and not f.name.startswith("."):
            os.symlink(f.resolve(), out / f.name)
    log(f"{out.name}: {len(chosen)} tensors to W4, mean rel_mse {np.mean(list(mse.values())):.2e}, "
        f"{time.time() - t0:.0f}s")
    return mse


def nll(bin_p: str, pack: Path, ids: Path) -> float:
    r = subprocess.run([bin_p, str(pack), "nll", str(ids)], capture_output=True, text=True)
    m = NLL.search(r.stdout)
    if r.returncode or not m:
        raise SystemExit(f"{bin_p} {pack} nll failed (exit {r.returncode}):\n{r.stdout[-2000:]}{r.stderr[-2000:]}")
    return float(m.group(1))


def sweep(a) -> dict:
    src, work = Path(a.pack).resolve(), Path(a.work)
    specs = a.groups or list(SWEEP)
    man = json.loads((src / "manifest.json").read_text())
    plan = [(s, len(dense_w8(man, parse_groups(s)))) for s in specs]
    tag = src.name
    if a.dry_run:
        print(f"baseline: {a.bin} {src} nll <first {a.tokens} ids of {a.ids}>")
        for s, n in plan:
            print(f"{s}: {n} tensors -> {work / f'{tag}-w4-{s.replace(',', '-')}'}")
        return {}
    work.mkdir(parents=True, exist_ok=True)
    ids = work / f"ids{a.tokens}.bin"
    raw = Path(a.ids).read_bytes()[:4 * a.tokens]
    if len(raw) < 8 or len(raw) % 4:
        raise SystemExit(f"{a.ids}: need uint32 token ids")
    ids.write_bytes(raw)
    res = dict(pack=str(src), tokens=len(raw) // 4, base_nll=nll(a.bin, src, ids), groups={})
    print(f"baseline nll {res['base_nll']:.4f} over {res['tokens']} ids", flush=True)
    for s, n in plan:
        if not n:
            print(f"{s}: no dense W8 tensors, skipped", flush=True)
            continue
        out = work / f"{tag}-w4-{s.replace(',', '-')}"
        with pack_install.in_place(out):
            if out.exists():
                raise FileExistsError(out)
            try:
                mse = _build(src, out, parse_groups(s), log=lambda *x: None)
                v = nll(a.bin, out, ids)
            finally:
                if not a.keep and out.exists():
                    shutil.rmtree(out)  # only what this run wrote: rewritten shards, manifest, symlinks
        res["groups"][s] = dict(tensors=n, nll=v, delta_nll=round(v - res["base_nll"], 5),
                                mean_rel_mse=float(np.mean(list(mse.values()))))
        print(f"{s}: {n} tensors, delta nll {v - res['base_nll']:+.4f}", flush=True)
        if a.json:
            Path(a.json).write_text(json.dumps(res, indent=1))
    ids.unlink()
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("groups")
    g.add_argument("pack")
    p = sub.add_parser("pack")
    p.add_argument("pack")
    p.add_argument("out")
    p.add_argument("groups")
    s = sub.add_parser("sweep")
    for k in ("bin", "pack", "ids", "work"):
        s.add_argument(k)
    s.add_argument("groups", nargs="*")
    s.add_argument("--tokens", type=int, default=4096)
    s.add_argument("--json")
    s.add_argument("--keep", action="store_true")
    s.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "groups":
        man = json.loads((Path(a.pack) / "manifest.json").read_text())
        for name in GROUPS:
            print(f"{name:8s} {len(dense_w8(man, [name]))}")
    elif a.cmd == "pack":
        build(Path(a.pack).resolve(), Path(a.out), parse_groups(a.groups))
    else:
        for spec in a.groups:
            parse_groups(spec)
        sweep(a)


if __name__ == "__main__":
    main()
