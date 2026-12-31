"""Read-only SSD cache inventory and safe legacy v1 cache pruning.

Stdlib-only. Never invokes the native store's `init()` during read-only scans,
refuses symlinks, verifies DNCP/DNCC magic bytes and v1 format version before
classifying legacy files, and defaults to dry-run preview.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import struct
from typing import Iterable

# Matches engine/nemochonk/checkpoint_store.h (v1: version=1, v2: version=2)
MAGIC_PAGE = b"DNCP"
MAGIC_CKPT = b"DNCC"
V1_VERSION = 1


@dataclass(frozen=True)
class CacheStats:
    root: Path
    exists: bool
    v1_files: tuple[Path, ...]
    v1_bytes: int
    v2_dirs: tuple[Path, ...]
    v2_files: int
    v2_bytes: int
    unknown_files: int
    symlinks_skipped: int
    v2_encrypted_dirs: tuple[Path, ...] = ()
    v2_plaintext_dirs: tuple[Path, ...] = ()


def _is_v1_cache_file(path: Path, expected_magic: bytes) -> bool:
    """Verify DNCP/DNCC magic + little-endian uint32 version == 1."""
    try:
        if path.is_symlink() or not path.is_file():
            return False
        with path.open("rb") as fh:
            hdr = fh.read(8)
        if len(hdr) < 8:
            return False
        magic = hdr[:4]
        (ver,) = struct.unpack("<I", hdr[4:8])
        return magic == expected_magic and ver == V1_VERSION
    except OSError:
        return False


def inspect_nemochonk_cache(cache_root: Path) -> CacheStats:
    """Read-only scan of a NemoChonk SSD cache root for v1 and v2 artifacts."""
    root = cache_root.expanduser()
    if not root.exists() or root.is_symlink():
        return CacheStats(root, False, (), 0, (), 0, 0, 0, 1 if root.is_symlink() else 0)

    v1_files: list[Path] = []
    v1_bytes = 0
    v2_dirs: list[Path] = []
    v2_encrypted_dirs: list[Path] = []
    v2_plaintext_dirs: list[Path] = []
    v2_files = 0
    v2_bytes = 0
    unknown = 0
    symlinks = 0

    # V1 layout: <root>/pages/*.ncp and <root>/ckpts/*.ncc
    for sub, suffix, magic in (("pages", ".ncp", MAGIC_PAGE), ("ckpts", ".ncc", MAGIC_CKPT)):
        d = root / sub
        if d.is_symlink():
            symlinks += 1
            continue
        if d.is_dir():
            for entry in sorted(d.iterdir()):
                if entry.is_symlink():
                    symlinks += 1
                    continue
                if entry.is_file() and entry.suffix == suffix and _is_v1_cache_file(entry, magic):
                    v1_files.append(entry)
                    try:
                        v1_bytes += entry.stat().st_size
                    except OSError:
                        pass
                else:
                    unknown += 1

    # V2 layout: <root>/v2-<decimal-fingerprint>/{pages,ckpts,tmp}/
    for entry in sorted(root.iterdir()):
        if entry.is_symlink():
            symlinks += 1
            continue
        if entry.is_dir() and entry.name.startswith("v2-"):
            v2_dirs.append(entry)
            if "-enc-" in entry.name:
                v2_encrypted_dirs.append(entry)
            else:
                v2_plaintext_dirs.append(entry)
            for dirpath, _dirnames, filenames in os.walk(entry, followlinks=False):
                for fn in filenames:
                    fp = Path(dirpath) / fn
                    if fp.is_symlink():
                        symlinks += 1
                        continue
                    v2_files += 1
                    try:
                        v2_bytes += fp.stat().st_size
                    except OSError:
                        pass

    return CacheStats(
        root=root,
        exists=True,
        v1_files=tuple(v1_files),
        v1_bytes=v1_bytes,
        v2_dirs=tuple(v2_dirs),
        v2_files=v2_files,
        v2_bytes=v2_bytes,
        unknown_files=unknown,
        symlinks_skipped=symlinks,
        v2_encrypted_dirs=tuple(v2_encrypted_dirs),
        v2_plaintext_dirs=tuple(v2_plaintext_dirs),
    )


def _fmt_bytes(num: int) -> str:
    if num >= 1024 ** 3:
        return f"{num / (1024 ** 3):.2f} GiB"
    if num >= 1024 ** 2:
        return f"{num / (1024 ** 2):.1f} MiB"
    if num >= 1024:
        return f"{num / 1024:.1f} KiB"
    return f"{num} B"


def format_cache_status(stats: CacheStats) -> str:
    if not stats.exists:
        return f"Cache root   {stats.root} (not created)"
    enc_note = ""
    if stats.v2_dirs:
        enc_note = f" ({len(stats.v2_encrypted_dirs)} encrypted, {len(stats.v2_plaintext_dirs)} plaintext)"
    lines = [
        f"Cache root   {stats.root}",
        f"V2 active    {len(stats.v2_dirs)} fingerprint dir(s){enc_note}, {stats.v2_files} file(s), {_fmt_bytes(stats.v2_bytes)}",
        f"V1 legacy    {len(stats.v1_files)} file(s), {_fmt_bytes(stats.v1_bytes)} reclaimable",
    ]
    if stats.unknown_files:
        lines.append(f"Other files  {stats.unknown_files} (preserved)")
    if stats.symlinks_skipped:
        lines.append(f"Symlinks     {stats.symlinks_skipped} (skipped)")
    if stats.v1_files:
        lines.append("")
        lines.append("Run `dankattn cache prune nemochonk --legacy --apply` (with NemoChonk stopped) to remove v1 files.")
    if stats.v2_plaintext_dirs:
        lines.append("")
        lines.append("Run `dankattn cache prune nemochonk --plaintext --apply` (with NemoChonk stopped) to remove pre-upgrade plaintext v2 dirs.")
    return "\n".join(lines)


def prune_plaintext_v2(cache_root: Path, *, apply: bool = False) -> tuple[CacheStats, int, int]:
    """Preview or delete pre-upgrade plaintext v2-<fp> directories (never touches -enc- dirs).

    Returns (stats, deleted_files, deleted_bytes). Refuses symlinks and only deletes
    verified .ncp/.ncc/.tmp files inside pages/, ckpts/, and tmp/.
    """
    stats = inspect_nemochonk_cache(cache_root)
    if not apply or not stats.v2_plaintext_dirs:
        return stats, 0, 0

    deleted = 0
    deleted_bytes = 0
    for v2_dir in stats.v2_plaintext_dirs:
        if v2_dir.is_symlink() or not v2_dir.is_dir() or "-enc-" in v2_dir.name:
            continue
        for sub, suffixes in (("pages", (".ncp",)), ("ckpts", (".ncc",)), ("tmp", (".tmp",))):
            d = v2_dir / sub
            if d.is_symlink() or not d.is_dir():
                continue
            for entry in list(d.iterdir()):
                if entry.is_symlink() or not entry.is_file():
                    continue
                if not any(entry.name.endswith(s) for s in suffixes):
                    continue
                try:
                    sz = entry.stat().st_size
                    entry.unlink()
                    deleted += 1
                    deleted_bytes += sz
                except OSError:
                    pass
            try:
                d.rmdir()
            except OSError:
                pass
        try:
            v2_dir.rmdir()
        except OSError:
            pass

    return stats, deleted, deleted_bytes


def prune_legacy_v1(cache_root: Path, *, apply: bool = False) -> tuple[CacheStats, int, int]:
    """Preview or delete verified v1 NemoChonk cache files.

    Returns (stats, deleted_count, deleted_bytes). Revalidates magic/version
    and non-symlink immediately before unlinking each file.
    """
    stats = inspect_nemochonk_cache(cache_root)
    if not apply or not stats.v1_files:
        return stats, 0, 0

    deleted = 0
    deleted_bytes = 0
    for fpath in stats.v1_files:
        expected_magic = MAGIC_PAGE if fpath.suffix == ".ncp" else MAGIC_CKPT
        if not _is_v1_cache_file(fpath, expected_magic):
            continue
        try:
            sz = fpath.stat().st_size
            fpath.unlink()
            deleted += 1
            deleted_bytes += sz
        except OSError:
            pass

    # Remove empty legacy v1 subdirs only
    for sub in ("pages", "ckpts", "tmp"):
        d = stats.root / sub
        if d.is_dir() and not d.is_symlink():
            try:
                d.rmdir()
            except OSError:
                pass

    return stats, deleted, deleted_bytes
