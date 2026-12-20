"""Create a sibling staging directory and atomically publish a checked pack."""

from contextlib import contextmanager
import ctypes
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile


@contextmanager
def publication_lock(dest):
    # Lock the stable parent, since exchange replaces the destination inode.
    # Pulls and converters hold this only during inspection or publication.
    fd = os.open(dest.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def guard(dest, managed=False):
    if not dest.name or dest.name == ".." or dest.resolve() in (Path.cwd(), *Path.cwd().parents):
        raise ValueError(f"Unsafe pack destination: {str(dest)!r}")
    if dest.is_symlink() or (dest.exists() and not dest.is_dir()):
        raise ValueError(f"Refusing to replace file or symlink: {dest}")
    if not dest.exists():
        return "absent", False
    info = dest.stat()
    identity = f"{info.st_dev}:{info.st_ino}"
    manifest = dest / "manifest.json"
    if manifest.is_symlink() or (manifest.exists() and not manifest.is_file()):
        raise ValueError(f"Unsafe manifest: {manifest}")
    if manifest.exists():
        raw = manifest.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            data = None
        if isinstance(data, dict) and (data.get("format") or data.get("engine")) in (
            "opus-pack-v0", "opus-hy4-pack-v0", "dankattn-inkling2-v1", "dankattn-ernie55-v1", "nemochonk"
        ):
            return f"{identity}:{digest}", False
    elif not any(dest.iterdir()):
        return f"{identity}:empty", False
    else:
        digest = "missing"
    if managed:
        return f"{identity}:{digest}", True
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
    dest.parent.mkdir(parents=True, exist_ok=True)
    with publication_lock(dest):
        guard(dest)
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
        with publication_lock(dest):
            if original:
                if dest.is_symlink() or not dest.exists() or not os.path.samestat(original, dest.stat()):
                    raise RuntimeError("Pack replaced during conversion")
                if manifest.is_symlink() or (manifest.read_bytes() if manifest.exists() else None) != before:
                    raise RuntimeError("Manifest changed during conversion")
                exchange(stage, dest)
            else:
                if dest.exists() or dest.is_symlink():
                    raise RuntimeError("Pack created during conversion")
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


def main(path, policy="custom", stage=None, expected=None):
    dest = Path(path)
    if stage is None:
        dest.parent.mkdir(parents=True, exist_ok=True)
    with publication_lock(dest):
        current, preserve = guard(dest, managed=policy == "managed")
        if stage is None:
            print(current, tempfile.mkdtemp(prefix=".pull-", dir=dest.parent.resolve()))
        elif current != expected:
            raise ValueError(f"Pack destination changed during download: {dest}. Retry pull.")
        elif current == "absent":
            os.rename(stage, dest)
        elif preserve:
            # Move the verified download out of reach of the shell cleanup trap
            # before swapping. Even an interrupted swap leaves both copies safe.
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            backup = tempfile.mkdtemp(prefix=f"{dest.name}.backup-{stamp}-", dir=dest.parent)
            try:
                os.rename(stage, backup)
                exchange(backup, dest)
            except OSError:
                shutil.rmtree(backup, ignore_errors=True)
                raise
            print(f"[dankattn] Preserved partial pack at {backup}", file=sys.stderr)
        else:
            exchange(stage, dest)  # The caller now cleans up the old pack at stage.


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except (OSError, ValueError) as exc:
        sys.exit(f"[dankattn] ERROR: {exc}")
