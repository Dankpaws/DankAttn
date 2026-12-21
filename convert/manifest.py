"""Unified DankAttn pack & sidecar-overlay manifest helpers.

Supports reading all four legacy manifest dialects transparently:
  - opus-pack-v0           (Qwen4 / Qwen3.8-Flash-Next)
  - opus-hy4-pack-v0       (Hy4-flash)
  - dankattn-inkling2-v1   (Inkling-2-Mini)
  - dankattn-ernie55-v1    (ERNIE-5.5-Flash-Preview)
as well as the canonical `dankattn-pack-v2` schema and non-mutating sidecar overlays
under `<pack_dir>/overlays/<name>.manifest.json` (`dankattn-overlay-v1`).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from tools import pack_install

PACK_FORMAT_V2 = "dankattn-pack-v2"
OVERLAY_FORMAT_V1 = "dankattn-overlay-v1"

LEGACY_FORMATS = {
    "opus-pack-v0": "qwen4",
    "opus-hy4-pack-v0": "hy4",
    "dankattn-inkling2-v1": "inkling2",
    "dankattn-ernie55-v1": "ernie55",
}


def detect_arch(raw: dict[str, Any]) -> str:
    """Return canonical architecture name for any DankAttn manifest (v2 or legacy)."""
    if isinstance(raw.get("arch"), str) and raw["arch"]:
        return raw["arch"]
    fmt = raw.get("format", "")
    if fmt in LEGACY_FORMATS:
        return LEGACY_FORMATS[fmt]
    mt = raw.get("model_type")
    if isinstance(mt, str) and mt:
        return mt
    return "unknown"


def normalize_manifest(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize any legacy or v2 manifest into a uniform view without mutating `raw`."""
    arch = detect_arch(raw)
    cfg = raw.get("config") or raw.get("text_config")
    if not isinstance(cfg, dict):
        # ERNIE-5.5 flattens config keys at top level
        cfg = {k: v for k, v in raw.items() if k not in ("format", "files", "tensors", "provenance")}
    tensors = raw.get("tensors") or {}
    norm_tensors = {}
    for name, meta in tensors.items():
        if isinstance(meta, dict) and meta.get("kind") == "r":
            m = dict(meta)
            m["kind"] = "raw"
            norm_tensors[name] = m
        else:
            norm_tensors[name] = meta
    return {
        "format": raw.get("format", PACK_FORMAT_V2),
        "arch": arch,
        "config": cfg,
        "files": list(raw.get("files") or []),
        "tensors": norm_tensors,
        "provenance": raw.get("provenance") or {},
    }


def load_manifest(pack_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Load and normalize `<pack_dir>/manifest.json`."""
    p = Path(pack_dir) / "manifest.json"
    with p.open("r", encoding="utf-8") as f:
        return normalize_manifest(json.load(f))


def discover_overlays(pack_dir: str | os.PathLike[str]) -> dict[str, Path]:
    """Discover both canonical `overlays/*.manifest.json` and legacy sidecar manifests."""
    root = Path(pack_dir)
    found: dict[str, Path] = {}
    ovl_dir = root / "overlays"
    if ovl_dir.is_dir():
        for p in sorted(ovl_dir.glob("*.manifest.json")):
            name = p.name[: -len(".manifest.json")]
            found[name] = p
    legacy_map = {
        "dflash2": root / "dflash2_manifest.json",
        "mtp": root / "mtp_manifest.json",
        "vision": root / "vision" / "manifest.json",
    }
    for name, p in legacy_map.items():
        if name not in found and p.is_file():
            found[name] = p
    return found


def write_overlay_manifest(
    pack_dir: str | os.PathLike[str],
    name: str,
    kind: str,
    files: list[str],
    tensors: dict[str, Any],
    *,
    arch: str = "",
    meta: dict[str, Any] | None = None,
) -> Path:
    """Write a non-mutating sidecar overlay manifest at `<pack_dir>/overlays/<name>.manifest.json`."""
    ovl_dir = Path(pack_dir) / "overlays"
    doc: dict[str, Any] = {
        "format": OVERLAY_FORMAT_V1,
        "name": name,
        "kind": kind,
        "arch": arch,
        "files": list(files),
        "tensors": tensors,
    }
    if meta:
        doc["meta"] = meta
    out = ovl_dir / f"{name}.manifest.json"
    tmp = ovl_dir / f".{name}.manifest.json.tmp"
    with pack_install.in_place(pack_dir):
        ovl_dir.mkdir(parents=True, exist_ok=True)
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
        os.replace(tmp, out)
    return out
