#!/usr/bin/env python3
"""Live 2D Multi-Cursor Terminal Visualizer for DankAttn (/v1/infill and /v1/parallel).

Renders a live 2x2 split-screen ANSI grid watching up to 4 code regions or edit holes
materialize simultaneously from Qwen4's forked Split-KV/GDN lanes.

Usage:
  python3 tools/watch_2d.py infill                 # built-in 4-hole Python file surgery demo
  python3 tools/watch_2d.py parallel               # built-in 4-module parallel codegen demo
  python3 tools/watch_2d.py parallel --auto "Build a tiny Redis clone in Python"
  python3 tools/watch_2d.py infill --url http://127.0.0.1:8344 --no-tty
"""
import argparse, json, os, shutil, sys, time, urllib.request

DEMO_INFILL_CODE = '''\
import argparse
import json
import time
import urllib.request
from dataclasses import dataclass

@dataclass
class CheckResult:
    url: str
    status: int
    latency_ms: float
    ok: bool
    error: str = ""

def parse_args():
    [[EDIT:parse_args]]

def fetch_once(url: str, timeout: float) -> CheckResult:
    [[EDIT:fetch_once]]

def fetch_with_retry(url: str, timeout: float, retries: int) -> CheckResult:
    [[EDIT:fetch_with_retry]]

def render_report(results: list[CheckResult], as_json: bool) -> str:
    [[EDIT:render_report]]

def main():
    args = parse_args()
    results = [fetch_with_retry(u, args.timeout, args.retries) for u in args.urls]
    print(render_report(results, args.json))

if __name__ == "__main__":
    main()
'''

DEMO_INFILL_HOLES = [
    {"id": "parse_args", "instruction": "Use argparse to parse positional `urls` (nargs='+'), `--timeout` (float, default 5.0), `--retries` (int, default 1), and `--json` (action='store_true'). Indent 4 spaces."},
    {"id": "fetch_once", "instruction": "Perform a GET request using urllib.request.urlopen with timeout, measure latency_ms with time.monotonic(), catch exceptions into error, and return CheckResult. Indent 4 spaces."},
    {"id": "fetch_with_retry", "instruction": "Call fetch_once up to retries+1 times, sleeping 0.25s between retries when not res.ok, returning the first ok result or the last failure. Indent 4 spaces."},
    {"id": "render_report", "instruction": "If as_json is True return pretty JSON of results (using __dict__), else return an aligned plain-text table with status, latency_ms, and url. Indent 4 spaces."},
]

DEMO_PARALLEL_PROMPT = "Build a clean, zero-dependency Python mini key-value store with TTL expiration, WAL persistence, HTTP server, and unit tests."
DEMO_PARALLEL_REGIONS = [
    {"id": "store.py", "spec": "Thread-safe in-memory KVStore class with get/set/delete/keys and optional TTL expiration"},
    {"id": "wal.py", "spec": "Append-only JSON-lines WriteAheadLog class with replay() and compact() methods"},
    {"id": "http_api.py", "spec": "stdlib http.server handler exposing GET/PUT/DELETE /kv/<key> backed by KVStore + WAL"},
    {"id": "test_store.py", "spec": "unittest suite covering set/get/delete, TTL expiry, and WAL crash recovery"},
]


def render_grid(panes, titles, done_flags, tok_counts, t0, is_tty):
    if not is_tty:
        return
    cols, rows = shutil.get_terminal_size((120, 36))
    half_w = max(24, (cols - 3) // 2)
    half_h = max(8, (rows - 5) // 2)
    elapsed = max(1e-6, time.monotonic() - t0)
    tot_tok = sum(tok_counts)
    header = (
        f"\033[H\033[1;36m DankAttn 2D Multi-Cursor Stream \033[0m "
        f"| lanes={len(panes)} | tokens={tot_tok} | {elapsed:.2f}s | "
        f"\033[1;32m{tot_tok/elapsed:6.1f} tok/s agg\033[0m\033[K\n"
    )
    out = [header]
    for grid_row in range(0, len(panes), 2):
        pair = [grid_row, grid_row + 1] if grid_row + 1 < len(panes) else [grid_row]
        # Title bar
        tline = []
        for idx in pair:
            st = "DONE" if done_flags[idx] else "LIVE"
            col = "32" if done_flags[idx] else "33"
            label = f" [{st}] {titles[idx]} ({tok_counts[idx]} tok) "
            tline.append(f"\033[1;{col}m{label[:half_w]:<{half_w}}\033[0m")
        out.append(" | ".join(tline) + "\033[K\n")
        # Body lines (tail of each pane)
        pane_lines = []
        for idx in pair:
            lines = panes[idx].splitlines() or [""]
            tail = lines[-half_h:]
            while len(tail) < half_h:
                tail.append("")
            pane_lines.append([ln.replace("\t", "    ")[:half_w] for ln in tail])
        for r in range(half_h):
            row_cells = [f"{pane_lines[j][r]:<{half_w}}" for j in range(len(pair))]
            out.append(" | ".join(row_cells) + "\033[K\n")
    sys.stdout.write("".join(out))
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["infill", "parallel"])
    ap.add_argument("--url", default=os.environ.get("DANKATTN_URL", "http://127.0.0.1:8344"))
    ap.add_argument("--auto", default=None, help="For parallel mode: auto-skeleton prompt")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--no-tty", action="store_true", help="Plain log output instead of ANSI grid")
    args = ap.parse_args()

    if args.mode == "infill":
        endpoint = f"{args.url}/v1/infill"
        payload = {
            "code": DEMO_INFILL_CODE,
            "instructions": "Clean, idiomatic Python 3.11 stdlib-only code.",
            "holes": DEMO_INFILL_HOLES,
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "stream": True,
        }
    else:
        endpoint = f"{args.url}/v1/parallel"
        if args.auto:
            payload = {"prompt": args.auto, "lanes": 4, "max_tokens": args.max_tokens, "stream": True}
        else:
            payload = {
                "prompt": DEMO_PARALLEL_PROMPT,
                "regions": DEMO_PARALLEL_REGIONS,
                "max_tokens": args.max_tokens,
                "temperature": 0.2,
                "stream": True,
            }

    is_tty = sys.stdout.isatty() and not args.no_tty
    if is_tty:
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.flush()

    req = urllib.request.Request(
        endpoint, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    t0 = time.monotonic()
    panes, titles, done_flags, tok_counts = [], [], [], []
    last_draw = 0.0
    final_data = None
    event_name = None

    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith("event: "):
                event_name = line[7:].strip()
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if event_name == "init":
                    items = data.get("holes") or data.get("regions") or []
                    titles = [x["id"] for x in items]
                    panes = [""] * len(titles)
                    done_flags = [False] * len(titles)
                    tok_counts = [0] * len(titles)
                    t0 = time.monotonic()
                    if not is_tty:
                        print(f"[INIT] {len(titles)} parallel regions: {titles}")
                elif event_name == "region_delta":
                    idx = data["index"]
                    panes[idx] += data["delta"]
                    tok_counts[idx] += 1
                    now = time.monotonic()
                    if is_tty and now - last_draw >= 0.04:
                        render_grid(panes, titles, done_flags, tok_counts, t0, is_tty)
                        last_draw = now
                elif event_name == "region_done":
                    idx = data["index"]
                    done_flags[idx] = True
                    tok_counts[idx] = data.get("tokens", tok_counts[idx])
                    if is_tty:
                        render_grid(panes, titles, done_flags, tok_counts, t0, is_tty)
                    else:
                        print(f"[DONE] {titles[idx]}: {tok_counts[idx]} tokens, {len(data.get('text',''))} chars")
                elif event_name == "done":
                    final_data = data
                    if is_tty:
                        render_grid(panes, titles, done_flags, tok_counts, t0, is_tty)

    if final_data:
        st = final_data.get("stats", {})
        print(f"\n=== 2D COMPLETE: lanes={st.get('lanes')} total_tokens={st.get('total_tokens')} "
              f"per_lane={st.get('per_lane_tokens')} wall={st.get('wall_s')}s "
              f"aggregate={st.get('aggregate_tok_s')} tok/s ===")
        if "code" in final_data:
            print("\n--- STITCHED FILE PREVIEW (first 35 lines) ---")
            for ln in final_data["code"].splitlines()[:35]:
                print(ln)


if __name__ == "__main__":
    main()
