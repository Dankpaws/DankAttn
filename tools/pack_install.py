"""Create a sibling staging directory and atomically publish a checked pack."""

from contextlib import ExitStack, contextmanager
import ctypes
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading


_publications = threading.local()


@contextmanager
def publication_lock(dest):
    # Lock the stable parent, since exchange replaces the destination inode.
    # Staged writers lock briefly. Direct writers hold it throughout the update.
    fd = os.open(dest.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        # Separate opens conflict even in one thread. Reuse its outer lock
        # for siblings and aliases, never for another thread or forked child.
        st = os.fstat(fd)
        key = (os.getpid(), st.st_dev, st.st_ino)
        held = vars(_publications).setdefault("held", set())
        if key in held:
            yield
            return
        fcntl.flock(fd, fcntl.LOCK_EX)
        held.add(key)
        try:
            yield
        finally:
            held.remove(key)
    finally:
        os.close(fd)


@contextmanager
def in_place(output, *, vision=False):
    """Serialize a direct writer from its first pack read through its last write."""
    dest = Path(output).resolve()
    with ExitStack() as stack:
        # A nested vision pack can also be replaced with its text pack.
        if vision and dest.name == "vision":
            dest.parent.parent.mkdir(parents=True, exist_ok=True)
            stack.enter_context(publication_lock(dest.parent))
        dest.parent.mkdir(parents=True, exist_ok=True)
        with publication_lock(dest):
            yield


def guard(dest, managed=False):
    if not dest.name or dest.name == ".." or dest.resolve() in (Path.cwd(), *Path.cwd().parents):
        raise ValueError(f"Unsafe pack destination: {str(dest)!r}")
    if dest.is_symlink() or (dest.exists() and not dest.is_dir()):
        raise ValueError(f"Refusing to replace file or symlink: {dest}")
    if not dest.exists():
        return "absent", False
    info = dest.stat()
    identity = f"{info.st_dev}:{info.st_ino}"
    # Linking retained shards changes ctime and link count. Track identity,
    # size and mtime instead, and hash metadata files as well.
    tree = hashlib.sha256()
    for path in sorted(dest.rglob("*")):
        st = path.lstat()
        tree.update(os.fsencode(repr((str(path.relative_to(dest)), st.st_dev, st.st_ino,
                                     st.st_mode, st.st_size, st.st_mtime_ns))))
        if path.suffix in (".json", ".jinja") and not path.is_symlink() and path.is_file():
            tree.update(hashlib.sha256(path.read_bytes()).digest())
    identity += ":" + tree.hexdigest()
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


def retain_missing(src, dst):
    for old in src.iterdir():
        new = dst / old.name
        if new.is_symlink():
            continue
        if old.is_dir() and not old.is_symlink():
            if not new.exists():
                new.mkdir()
            if new.is_dir():
                retain_missing(old, new)
        elif not new.exists():
            if old.is_symlink():
                new.symlink_to(os.readlink(old))
            else:
                os.link(old, new)


@contextmanager
def conversion(output, validate, preserve_existing=True):
    """Stage changes, optionally retaining unrelated assets from the old pack."""
    dest = Path(output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with publication_lock(dest):
        before, _ = guard(dest)
    stage = Path(tempfile.mkdtemp(prefix=".convert-", dir=dest.parent))
    try:
        yield stage
        if preserve_existing and before != "absent":
            retain_missing(dest, stage)
        validate(stage)
        with publication_lock(dest):
            if guard(dest, managed=True)[0] != before:
                raise RuntimeError("Pack changed during conversion")
            if before == "absent":
                os.rename(stage, dest)
            else:
                exchange(stage, dest)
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


def pull(path, policy, repo, revision, family, hf):
    from check_pack import check_launch

    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    key = json.dumps([dest.name, repo, revision]).encode()
    stage = dest.parent.resolve() / (".pull-" + hashlib.sha256(key).hexdigest())
    managed = policy == "managed"
    with publication_lock(dest):
        expected, preserve = guard(dest, managed)
        stage.mkdir(exist_ok=True, mode=0o700)
        fd = os.open(stage, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Download already in progress for {dest}") from None
        if not os.path.samestat(os.fstat(fd), stage.stat()):
            raise ValueError("Download stage changed")
        if hf:
            args = [hf, "download", repo, "--local-dir", str(stage)]
            if revision:
                args.extend(["--revision", revision])
            result = subprocess.run(args)
            if result.returncode:
                sys.exit(result.returncode)
        else:
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=repo, local_dir=str(stage), **({"revision": revision} if revision else {}))
        try:
            check_launch(stage, family, local=False)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Incomplete pack downloaded for {dest} ({exc}). Retry the download.") from exc

        with publication_lock(dest):
            if guard(dest, managed)[0] != expected:
                raise ValueError(f"Pack destination changed during download: {dest}. Retry pull.")
            if expected == "absent":
                os.rename(stage, dest)
                return
            # Never leave the old install at the resumable download path.
            prefix = ".replaced-"
            if preserve:
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                prefix = f".{dest.name}.backup-{stamp}-"
            backup = Path(tempfile.mkdtemp(prefix=prefix, dir=dest.parent))
            os.rename(stage, backup)
            try:
                exchange(backup, dest)
            except OSError:
                os.rename(backup, stage)
                raise
        if preserve:
            print(f"[dankattn] Preserved partial pack at {backup}", file=sys.stderr)
        else:
            shutil.rmtree(backup, ignore_errors=True)
    finally:
        os.close(fd)


if __name__ == "__main__":
    try:
        pull(*sys.argv[1:])
    except (OSError, ValueError) as exc:
        sys.exit(f"[dankattn] ERROR: {exc}")
