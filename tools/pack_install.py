"""Create a sibling staging directory and atomically publish a checked pack."""

from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile


def guard(dest):
    if not dest.name or dest.name == ".." or dest.resolve() in (Path.cwd(), *Path.cwd().parents):
        raise ValueError(f"Unsafe pack destination: {str(dest)!r}")
    if dest.is_symlink() or (dest.exists() and not dest.is_dir()):
        raise ValueError(f"Refusing to replace file or symlink: {dest}")
    if not dest.exists() or not any(dest.iterdir()):
        return
    manifest = dest / "manifest.json"
    if manifest.is_file() and not manifest.is_symlink():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if isinstance(data, dict) and (data.get("format") or data.get("engine")) in (
            "opus-pack-v0", "opus-hy4-pack-v0", "dankattn-inkling2-v1", "dankattn-ernie55-v1", "nemochonk"
        ):
            return
    raise ValueError(f"Refusing to replace non-pack directory: {dest}")


def exchange(stage, dest):
    # A normal rename cannot replace a populated directory. Never move the
    # installed pack aside first: a crash would leave its path missing.
    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(stage), os.fsencode(dest)
    if sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        result = libc.renamex_np(src, dst, 0x2)  # RENAME_SWAP
    elif sys.platform.startswith("linux") and hasattr(libc, "renameat2"):
        result = libc.renameat2(-100, src, -100, dst, 2)  # AT_FDCWD, RENAME_EXCHANGE
    else:
        raise OSError("Atomic pack exchange unavailable. Choose a new --dir.")
    if result:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(dest))


@contextmanager
def conversion(output, validate):
    """Write only new files, then assemble and check a complete sibling pack."""
    dest = Path(output)
    guard(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    original = dest.stat() if dest.exists() else None
    manifest = dest / "manifest.json"
    before = manifest.read_bytes() if manifest.exists() else None
    stage = Path(tempfile.mkdtemp(prefix=".convert-", dir=dest.parent))
    try:
        yield stage
        if original:
            # Link only after all writers have closed. Opening a linked shard
            # for writing would also truncate the installed copy.
            changed = set(os.listdir(stage))
            shutil.copytree(dest, stage, symlinks=True, copy_function=os.link,
                            dirs_exist_ok=True, ignore=lambda path, names: changed if Path(path) == dest else ())
        validate(stage)
        if original:
            if dest.is_symlink() or not os.path.samestat(original, dest.stat()):
                raise RuntimeError("Pack replaced during conversion")
            if (manifest.read_bytes() if manifest.exists() else None) != before:
                raise RuntimeError("Manifest changed during conversion")
            exchange(stage, dest)
        else:
            os.rename(stage, dest)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def replace_overlay(man, prefix, writer, errors):
    """Replace tensors owned by this shard family, remapping retained weights and scales."""
    files = []
    indices = {}
    for i, name in enumerate(man["files"]):
        if not name.startswith(prefix):
            indices[i] = len(files)
            files.append(name)
    man["files"] = files
    for key, tensor in list(man["tensors"].items()):
        if tensor["file"] not in indices:
            del man["tensors"][key]
            man["rel_mse"].pop(key, None)
            continue
        for field in ("file", "sfile"):
            if field in tensor:
                tensor[field] = indices[tensor[field]]
    base = len(man["files"])
    for k, t in writer.tensors.items():
        t = dict(t)
        t["file"] += base
        if "sfile" in t:
            t["sfile"] += base
        man["tensors"][k] = t
    man["files"] += writer.files
    man["rel_mse"].update(errors)


def main(path, stage=None):
    dest = Path(path)
    guard(dest)  # Check again after a potentially long download.
    if stage is None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(tempfile.mkdtemp(prefix=".pull-", dir=dest.parent.resolve()))
    elif dest.exists():
        exchange(stage, dest)  # The caller now cleans up the old pack at stage.
    else:
        os.rename(stage, dest)


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except (OSError, ValueError) as exc:
        sys.exit(f"[dankattn] ERROR: {exc}")
