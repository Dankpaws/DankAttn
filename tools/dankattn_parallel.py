#!/usr/bin/env python3
"""dankattn-parallel: Write multiple files or infill multiple code holes in parallel via DankAttn.

Talks to DankAttn's 4-lane Split-KV/GDN endpoints (/v1/parallel and /v1/infill) on the
the local DankAttn server (default http://127.0.0.1:8344) and writes the results straight to disk.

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
import argparse, json, os, sys, time, urllib.error, urllib.request

DEFAULT_URL = os.environ.get("DANKATTN_URL", "http://127.0.0.1:8344")
MAX_LANES = 4


def _safe_join(base_dir: str, rel_path: str) -> str:
    base = os.path.abspath(base_dir)
    dest = os.path.abspath(os.path.join(base, rel_path))
    if dest != base and not dest.startswith(base + os.sep):
        raise ValueError(f"refusing to write outside target dir: {rel_path!r}")
    return dest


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

    os.makedirs(out_dir, exist_ok=True)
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
        regions = res.get("regions") or {}
        st = res.get("stats") or {}
        total_tokens += int(st.get("total_tokens", 0))

        for f in batch:
            content = regions.get(f["id"], "")
            if content and not content.endswith("\n"):
                content += "\n"
            if not args.dry_run:
                os.makedirs(os.path.dirname(f["dest"]), exist_ok=True)
                with open(f["dest"], "w", encoding="utf-8") as fh:
                    fh.write(content)
            written.append({
                "path": f["id"],
                "abs_path": f["dest"],
                "bytes": len(content.encode("utf-8")),
                "lines": content.count("\n"),
            })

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
    with open(in_path, "r", encoding="utf-8") as f:
        code = f.read()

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
    stitched = res.get("code", "")
    if stitched and not stitched.endswith("\n"):
        stitched += "\n"
    if not args.dry_run:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(stitched)

    st = res.get("stats") or {}
    summary = {
        "ok": True,
        "dry_run": bool(args.dry_run),
        "file": out_path,
        "holes": list((res.get("regions") or {}).keys()),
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
