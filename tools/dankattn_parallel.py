#!/usr/bin/env python3
"""dankattn-parallel: Write multiple files or infill multiple code holes in parallel via DankAttn.

Talks to DankAttn's 4-lane Split-KV/GDN endpoints (/v1/parallel and /v1/infill) on the
local DankAttn server (default http://127.0.0.1:8344). Both commands require
non-empty text for every requested region and reject symlink paths. Each file
is replaced atomically with rollback on publication errors. Run one writer at
a time. A crash can interrupt a multi-file update.

Examples:
  # 1) Write 4 files simultaneously from CLI flags:
  dankattn-parallel write --dir ./myproj \\
    --prompt "Tiny stdlib Python KV store with TTL, WAL, HTTP API, and unit tests." \\
    --file store.py::"Thread-safe KVStore with get/set/delete and TTL" \\
    --file wal.py::"Append-only JSON-lines WAL with replay()" \\
    --file api.py::"http.server handler backed by KVStore + WAL" \\
    --file test_store.py::"unittest suite for KVStore and WAL"

  # 2) Write files from a JSON spec on stdin (ideal for OpenCode/OpenChamber agents):
  dankattn-parallel write --stdin <<'EOF'
  {
    "dir": "./myproj",
    "prompt": "Shared architecture & interface contract...",
    "files": [
      {"path": "a.py", "spec": "..."},
      {"path": "b.py", "spec": "..."}
    ]
  }
  EOF

  # 3) Fill [[EDIT:id]] holes inside an existing file in parallel:
  dankattn-parallel infill --file ./app.py \\
    --hole parse_args::"Parse --timeout and --json flags" \\
    --hole fetch::"Use timeout and retry once on 5xx"
"""
import hashlib
import unicodedata
import argparse, json, os, re, secrets, stat, sys, time, urllib.error, urllib.request
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path

DEFAULT_URL = os.environ.get("DANKATTN_URL", "http://127.0.0.1:8344")
MAX_LANES = 4


def _safe_join(base_dir: str, rel_path: str) -> str:
    path = Path(rel_path)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"expected a relative file inside target dir: {rel_path!r}")
    return os.path.join(os.path.abspath(base_dir), str(path))


@contextmanager
def _parent(path, create=False):
    # Walk from the filesystem root. Keep the final directory pinned through
    # staging, publication and rollback, even if a pathname changes meanwhile.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    # macOS exposes its system temporary directories through root aliases.
    if sys.platform == "darwin" and path.startswith(("/tmp/", "/var/")):
        path = "/private" + path
    fd = os.open("/", flags)
    try:
        for part in Path(path).parts[1:-1]:
            try:
                child = os.open(part, flags, dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    raise
                os.mkdir(part, dir_fd=fd)
                child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _regular(fd, name):
    try:
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"refusing symlink or non-regular file: {name!r}")
    return info


def _unlink(fd, name):
    with suppress(FileNotFoundError):
        os.unlink(name, dir_fd=fd)


def _case_insensitive(fd, tmp):
    # Probe the actual destination directory using our exclusive staging file.
    try:
        other = os.stat(tmp.upper(), dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return os.path.samestat(os.stat(tmp, dir_fd=fd), other)


def _snapshot(fd, name):
    _regular(fd, name)
    with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd), "rb") as f:
        info = os.fstat(f.fileno())
        data = f.read()
    return data, (info.st_dev, info.st_ino, hashlib.sha256(data).digest())


def _publish(outputs, dry_run, expected=None):
    """Stage all outputs before replacing any file. Keep originals for rollback."""
    retained = set()

    def remove_backup(fd, backup):
        if backup not in retained:
            _unlink(fd, backup)

    with ExitStack() as stack:
        staged = []
        destinations = set()
        originals = {}
        for path, data in outputs:
            try:
                fd = stack.enter_context(_parent(path, create=not dry_run))
            except FileNotFoundError:
                if dry_run:
                    continue
                raise
            name = os.path.basename(path)
            old = _regular(fd, name)
            if old:
                identity = (old.st_dev, old.st_ino)
                if identity in originals and os.path.samefile(originals[identity], path):
                    raise ValueError(f"duplicate output path: {path}")
                originals[identity] = path
            if dry_run:
                continue
            tmp = ".dankattn-" + secrets.token_hex(16)
            raw = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=fd)
            stack.callback(_unlink, fd, tmp)
            with os.fdopen(raw, "wb") as f:
                parent = os.fstat(fd)
                alias = name.casefold() if _case_insensitive(fd, tmp) else name
                if sys.platform == "darwin":
                    alias = unicodedata.normalize("NFD", alias)
                key = (parent.st_dev, parent.st_ino, alias)
                if key in destinations:
                    raise ValueError(f"duplicate output path: {path}")
                destinations.add(key)
                f.write(data)
                if old:
                    os.fchmod(raw, old.st_mode & 0o777)
            backup = None
            if old:
                backup = tmp + ".old"
                os.link(name, backup, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
                stack.callback(remove_backup, fd, backup)
            staged.append((fd, name, tmp, backup, path))

        committed = []
        try:
            for fd, name, tmp, backup, path in staged:
                if expected is not None and (not backup or _snapshot(fd, name)[1] != expected):
                    raise ValueError(f"infill conflict: input changed during generation: {path}")
                os.replace(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)
                committed.append((fd, name, backup, path))
        except BaseException:
            failures = []
            for fd, name, backup, path in reversed(committed):
                try:
                    if backup:
                        os.replace(backup, name, src_dir_fd=fd, dst_dir_fd=fd)
                    else:
                        _unlink(fd, name)
                except OSError as exc:
                    failures.append(f"{path}: {exc}")
                    if backup:
                        retained.add(backup)
                        failures.append(f"original saved at {Path(path).with_name(backup)}")
            if failures:
                raise RuntimeError("rollback incomplete: " + "; ".join(failures))
            raise


def _content(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing or empty generated text for {label!r}")
    return (value if value.endswith("\n") else value + "\n").encode("utf-8")


def _validate(res, expected):
    if not isinstance(res, dict) or "error" in res or res.get("ok") is False:
        raise ValueError("invalid generation response")
    regions = res.get("regions")
    if not isinstance(regions, dict) or set(regions) != expected:
        raise ValueError(f"expected generated regions for {sorted(expected)!r}")
    stats = res.get("stats", {})
    if not isinstance(stats, dict):
        raise ValueError("invalid generation stats")
    return {key: _content(value, key) for key, value in regions.items()}, stats


def _post_json(url: str, payload: dict, timeout: float = 300.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code} from {url}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"cannot reach {url}: {e.reason}") from e


def _parse_pair(raw: str, flag_name: str) -> tuple[str, str]:
    if "::" not in raw:
        raise ValueError(f"{flag_name} expects 'id::spec', got: {raw!r}")
    k, v = raw.split("::", 1)
    k, v = k.strip(), v.strip()
    if not k or not v:
        raise ValueError(f"{flag_name} expects non-empty 'id::spec', got: {raw!r}")
    return k, v


def cmd_write(args) -> int:
    if args.stdin or args.spec_json:
        raw = sys.stdin.read() if args.stdin else open(args.spec_json, "r", encoding="utf-8").read()
        spec = json.loads(raw)
        out_dir = args.dir or spec.get("dir") or "."
        prompt = args.prompt or spec.get("prompt") or ""
        files = spec.get("files") or spec.get("regions") or []
        max_tokens = args.max_tokens or int(spec.get("max_tokens", 1024))
        temp = args.temperature if args.temperature is not None else float(spec.get("temperature", 0.2))
    else:
        out_dir = args.dir or "."
        prompt = args.prompt or ""
        files = []
        for f in (args.file or []):
            path, fspec = _parse_pair(f, "--file")
            files.append({"path": path, "spec": fspec})
        max_tokens = args.max_tokens or 1024
        temp = args.temperature if args.temperature is not None else 0.2

    if not prompt.strip():
        print("error: --prompt (or JSON 'prompt') is required", file=sys.stderr)
        return 2
    if not files:
        print("error: at least one --file path::spec (or JSON 'files') is required", file=sys.stderr)
        return 2

    # Normalize entries and validate target paths before hitting the engine
    norm_files = []
    for item in files:
        path = str(item.get("path") or item.get("id") or "").strip()
        fspec = str(item.get("spec") or path).strip()
        if not path:
            print("error: each file entry must have 'path'", file=sys.stderr)
            return 2
        dest = _safe_join(out_dir, path)
        norm_files.append({"id": path, "spec": fspec, "dest": dest})

    if len({f["dest"] for f in norm_files}) != len(norm_files):
        raise ValueError("duplicate output path")
    outputs = []
    t0 = time.monotonic()
    total_tokens = 0
    written = []

    # Process in batches of up to MAX_LANES (4) parallel lanes
    for i in range(0, len(norm_files), MAX_LANES):
        batch = norm_files[i:i + MAX_LANES]
        payload = {
            "prompt": prompt,
            "regions": [{"id": f["id"], "spec": f["spec"]} for f in batch],
            "max_tokens": max_tokens,
            "temperature": temp,
            "reasoning_effort": args.reasoning_effort,
            "stream": False,
        }
        res = _post_json(f"{args.url.rstrip('/')}/v1/parallel", payload)
        regions, st = _validate(res, {f["id"] for f in batch})
        total_tokens += int(st.get("total_tokens", 0))
        for f in batch:
            data = regions[f["id"]]
            outputs.append((f["dest"], data))
            written.append({
                "path": f["id"],
                "abs_path": f["dest"],
                "bytes": len(data),
                "lines": data.count(b"\n"),
            })

    _publish(outputs, args.dry_run)
    wall_s = max(1e-6, time.monotonic() - t0)
    summary = {
        "ok": True,
        "dry_run": bool(args.dry_run),
        "dir": os.path.abspath(out_dir),
        "files": written,
        "total_tokens": total_tokens,
        "wall_s": round(wall_s, 3),
        "aggregate_tok_s": round(total_tokens / wall_s, 1),
    }
    print(json.dumps(summary, indent=2))
    return 0


def cmd_infill(args) -> int:
    in_path = os.path.abspath(args.file)
    out_path = os.path.abspath(args.out) if args.out else in_path
    with _parent(in_path) as fd:
        name = os.path.basename(in_path)
        data, snapshot = _snapshot(fd, name)
        code = data.decode("utf-8")
    in_place = out_path == in_path or (os.path.exists(out_path) and os.path.samefile(in_path, out_path))

    holes = None
    if args.hole:
        holes = []
        for h in args.hole:
            hid, hspec = _parse_pair(h, "--hole")
            holes.append({"id": hid, "instruction": hspec})

    payload = {
        "code": code,
        "instructions": args.instructions or "",
        "max_tokens": args.max_tokens or 512,
        "temperature": args.temperature if args.temperature is not None else 0.0,
        "reasoning_effort": args.reasoning_effort,
        "stream": False,
    }
    if holes is not None:
        payload["holes"] = holes

    t0 = time.monotonic()
    res = _post_json(f"{args.url.rstrip('/')}/v1/infill", payload)
    wall_s = max(1e-6, time.monotonic() - t0)
    expected = ({h["id"] for h in holes} if holes else
                set(re.findall(r"\[\[(?:EDIT|MASK):([A-Za-z0-9_.\-]+)\]\]", code)))
    regions, st = _validate(res, expected)
    _publish([(out_path, _content(res.get("code"), "code"))], args.dry_run, snapshot if in_place else None)
    summary = {
        "ok": True,
        "dry_run": bool(args.dry_run),
        "file": out_path,
        "holes": list(regions),
        "total_tokens": st.get("total_tokens", 0),
        "wall_s": round(wall_s, 3),
        "aggregate_tok_s": st.get("aggregate_tok_s", 0.0),
    }
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="dankattn-parallel")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pw = sub.add_parser("write", help="Generate 2..4+ files in parallel and write them to disk")
    pw.add_argument("--url", default=DEFAULT_URL)
    pw.add_argument("--dir", default=None, help="Output directory")
    pw.add_argument("--prompt", default=None, help="Shared project/interface contract")
    pw.add_argument("--file", action="append", help="path::spec (repeatable)")
    pw.add_argument("--spec-json", default=None, help="Read JSON spec from file")
    pw.add_argument("--stdin", action="store_true", help="Read JSON spec from stdin")
    pw.add_argument("--max-tokens", type=int, default=None)
    pw.add_argument("--temperature", type=float, default=None)
    pw.add_argument("--reasoning-effort", default="off")
    pw.add_argument("--dry-run", action="store_true")

    pi = sub.add_parser("infill", help="Fill [[EDIT:id]] holes in a file in parallel")
    pi.add_argument("--url", default=DEFAULT_URL)
    pi.add_argument("--file", required=True, help="Target file containing [[EDIT:id]] markers")
    pi.add_argument("--out", default=None, help="Output path (default: overwrite --file)")
    pi.add_argument("--instructions", default="")
    pi.add_argument("--hole", action="append", help="id::instruction (repeatable; optional if markers exist)")
    pi.add_argument("--max-tokens", type=int, default=None)
    pi.add_argument("--temperature", type=float, default=None)
    pi.add_argument("--reasoning-effort", default="off")
    pi.add_argument("--dry-run", action="store_true")

    args = ap.parse_args()
    try:
        return cmd_write(args) if args.cmd == "write" else cmd_infill(args)
    except Exception as e:
        print(f"dankattn-parallel error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
