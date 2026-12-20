"""Local stdio MCP adapter. OpenCode owns call identity, history and interruption."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp

TOOLS = {
    "solve": "Explore alternatives once for multi-step reasoning, mathematics or algorithms. Include the full problem and desired answer format. Use simple direct answers for routine tasks. Check the answer and respect the exact output format requested by the user, without extra commentary or markup. Do not retry an unchanged question.",
    "parallel": "Generate independent deliverables concurrently. Put each independent task in jobs, with common context in prompt.",
    "transform": (
        "Transform short inline text using instructions, a schema or examples. "
        "This tool has no filesystem access. For files and project renames use workspace edit instead. "
        "Only use rename on complete inline Python modules. Review all scopes."
    ),
    "verify": "Put complete source strings in candidates. The verifier runs inline code then assertions in one isolated interpreter. Never import from the workspace or redefine the candidate. Use schema for JSON checks. Use workspace tests for repository changes.",
    "repair": "Improve a flawed answer using the original task and feedback.",
    "compare": "Compare supplied candidate answers and select the best one.",
    "plan": "Break a complex task into steps and report a plan.",
}
FIELDS = {
    "prompt": {"type": "string", "description": "Self-contained task including all needed context."},
    "mode": {
        "type": "string",
        "enum": ["auto", "direct", "max"],
        "description": "Use max for more alternatives, direct for minimal work.",
    },
    "candidates": {"type": "array", "items": {"type": "string"}},
    "tests": {"type": "string", "description": "Standalone Python assertions. Candidate symbols are already defined. No local file imports."},
    "schema": {"type": "object"},
    "max_tokens": {"type": "integer", "minimum": 1},
    "budget_ms": {"type": "integer", "minimum": 1, "description": "Up to 30000 ms, or 120000 in max mode."},
}


def fields(name, controlled=False, allow_code=False):
    props = FIELDS.copy()
    if controlled:
        # Turn controls belong to the user. A short final answer can still
        # require substantial intermediate generation and multiple candidates.
        for key in ("mode", "max_tokens", "budget_ms"):
            del props[key]
        # Avoid turning natural language and source code into JSON strings.
        if name not in {"verify", "transform"}:
            del props["schema"]
        if name in {"solve", "parallel", "plan"}:
            del props["candidates"]
    if not allow_code or name not in {"solve", "repair", "verify"}:
        del props["tests"]
    if name == "verify":
        props["candidates"] = dict(FIELDS["candidates"], minItems=1, maxItems=8,
                                    description="One or more complete solutions to check.")
    if name == "parallel":
        props["jobs"] = {"type": "array", "maxItems": 6, "items": {"type": "string"}}
    if name == "transform":
        props["candidates"] = dict(FIELDS["candidates"], maxItems=8,
                                    description="Literal input strings. Never supply filenames or paths.")
        props["rename"] = {
            "description": "Requires complete Python source in candidates. Never pass paths.",
            "type": "object",
            "required": ["old", "new"],
            "additionalProperties": False,
            "properties": {"old": {"type": "string"}, "new": {"type": "string"}},
        }
        props["examples"] = {
            "type": "array",
            "maxItems": 4,
            "items": {
                "type": "object",
                "required": ["before", "after"],
                "properties": {"before": {"type": "string"}, "after": {"type": "string"}},
            },
        }
    return props


def endpoint(url):
    u = urlsplit(url)
    if (
        u.scheme != "http"
        or u.hostname != "127.0.0.1"
        or not u.port
        or u.username is not None
        or u.path.rstrip("/") != "/v1"
        or u.query
        or u.fragment
    ):
        raise ValueError("Expected http://127.0.0.1:<port>/v1")
    return url.rstrip("/")


def send(**message):
    print(json.dumps({"jsonrpc": "2.0", **message}), flush=True)


DIRECTIVE = re.compile(r"\[dankattn(?: mode=(auto|direct|max))?(?: budget_ms=([1-9][0-9]{0,7}))?(?: max_tokens=([1-9][0-9]{0,3}))?\]")


def session_limits(db, session_id, ceiling):
    """Read a single user-turn boundary. Never accept a session ID from tool arguments."""
    if not isinstance(session_id, str) or not re.fullmatch(r"ses_[a-zA-Z0-9_-]+", session_id):
        raise ValueError("OpenCode MCP session metadata required for shared budgets")
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=1)) as conn:
        row = conn.execute(
            """select id,substr(json_extract(data,'$.text'),1,128)
               from session_message where session_id=? and type='user' order by seq desc limit 1""",
            (session_id,),
        ).fetchone()
    if not row:
        raise ValueError("No persisted user turn for this session")
    line = (row[1] or "").partition("\n")[0].strip()
    mode = tokens = None
    if line.startswith("[dankattn "):
        directive = DIRECTIVE.fullmatch(line)
        if not directive:
            raise ValueError("Use [dankattn mode=max budget_ms=15000] on its own first line")
        mode, budget, tokens = directive.groups()
        if tokens and (mode != "max" or int(tokens) > 8192):
            raise ValueError("max_tokens requires mode=max and a value from 1 to 8192")
        if budget:
            ceiling = min(ceiling, int(budget))
    return {
        "turn_budget_ms": min(ceiling, 120000 if mode == "max" else 30000),
        "mode": mode,
        "max_tokens": int(tokens) if tokens else None,
        "message": row[0],
        "key": hashlib.sha256(session_id.encode()).hexdigest(),
    }


def limit_turn(directory, payload, session=None):
    """Driver markers reset before prompts. Shared setups key the deadline by session and user message."""
    marker = directory / (session["key"] if session else Path.cwd().name)
    with marker.open("a+" if session else "r+") as state:
        fcntl.flock(state, fcntl.LOCK_EX)
        state.seek(0)
        data = state.read()
        limit = json.loads(data) if data else {}
        if session:
            if session["mode"]:
                payload["mode"] = session["mode"]
            if session.get("max_tokens"):
                payload["max_tokens"] = session["max_tokens"]
            if limit.get("message") != session["message"]:
                limit = session
        now = time.monotonic()
        if "deadline" not in limit:
            limit["deadline"] = now + limit["turn_budget_ms"] / 1000
            state.seek(0)
            state.truncate()
            json.dump(limit, state)
        left = int((limit["deadline"] - now) * 1000)
    if left <= 0:
        raise TimeoutError("Native turn budget exhausted")
    cap = 120000 if payload["mode"] == "max" else 30000
    requested = payload.get("budget_ms", cap)
    if type(requested) is not int or requested < 1:
        raise ValueError("Invalid budget")
    payload["budget_ms"] = min(left, cap, requested)
    return left


def catalog(controlled=False, allow_code=False):
    return [
        {
            "name": name,
            "description": ("Check complete candidates against a JSON schema. Use workspace tests for code."
                            if name == "verify" and not allow_code else description),
            "inputSchema": {
                "type": "object",
                "properties": fields(name, controlled, allow_code),
                "required": ["prompt", "candidates"] if name == "verify" else ["prompt"],
                "additionalProperties": False,
            },
        }
        for name, description in TOOLS.items()
    ]


def normalized_arguments(arguments):
    # Some clients populate unused optional fields with blank placeholders.
    if not isinstance(arguments, dict):
        return arguments
    result = arguments.copy()
    if isinstance(result.get("tests"), str) and not result["tests"].strip():
        del result["tests"]
    if result.get("schema") == {}:
        del result["schema"]
    return result


async def call(args, client, rid, params):
    tool = params.get("name")
    payload = normalized_arguments(params.get("arguments", {}))
    started = time.monotonic()
    meta = params.get("_meta")
    if meta is None:
        meta = {}
    elif not isinstance(meta, dict):
        send(id=rid, error={"code": -32602, "message": "Invalid params._meta"})
        return
    token = meta.get("progressToken")

    def record(status, **extra):
        elapsed = round((time.monotonic() - started) * 1000)
        if args.log:
            with args.log.open("a") as log:
                print(
                    json.dumps(
                        dict(
                            time=time.time(),
                            tool=tool,
                            pid=os.getpid(),
                            request=rid,
                            status=status,
                            elapsed_ms=elapsed,
                            **extra,
                        )
                    ),
                    file=log,
                )
        if status == "running" and token is not None:
            send(
                method="notifications/progress",
                params={
                    "progressToken": token,
                    "progress": elapsed,
                    "message": f"{tool} · {elapsed / 1000:.1f}s",
                },
            )

    async def ticker():
        while True:
            await asyncio.sleep(2)
            record("running")

    tick = asyncio.create_task(ticker())
    try:
        if tool not in TOOLS or not isinstance(payload, dict) or payload.keys() - fields(tool, bool(args.opencode_db), args.allow_code).keys():
            raise ValueError("Invalid tool or fields")
        if not (
            payload.get("jobs")
            or payload.get("candidates")
            or isinstance(payload.get("prompt"), str)
            and payload["prompt"].strip()
        ):
            raise ValueError("A non-empty prompt is required")
        payload.setdefault("mode", args.mode)
        if args.budget_ms:
            payload.setdefault("budget_ms", args.budget_ms)
        timeout = args.timeout_s
        session = None
        if args.opencode_db:
            sid = meta.get("ai.opencode/sessionID")
            session = await asyncio.to_thread(session_limits, args.opencode_db, sid, args.turn_budget_ms)
        if args.turn_state:
            timeout = min(timeout, limit_turn(args.turn_state, payload, session) / 1000)
        record("running", arguments=payload)
        async with client.post(
            f"{args.endpoint}/native/{tool}",
            json=payload,
            allow_redirects=False,
            timeout=aiohttp.ClientTimeout(total=timeout, ceil_threshold=float("inf")),
        ) as r:
            if r.status != 200:
                raise ValueError(f"Native HTTP {r.status}: {(await r.text())[:300]}")
            result = await r.json()
        if (
            not isinstance(result, dict)
            or result.get("tool") != tool
            or not isinstance(result.get("answer"), str)
        ):
            raise ValueError("Invalid native response")
        if tool == "verify" and payload.get("tests") and not result.get("metadata", {}).get("verified"):
            result["guidance"] = (
                "The check failed. Candidate code and tests share one isolated interpreter. "
                "Imports from workspace files are unavailable. Inspect the assertions and "
                "report any unresolved issue. Repeated workspace reads cannot run tests."
            )
        if session:
            result["handoff"] = (
                "Review evidence before answering. A truncated or unverified suggestion may be wrong. "
                "Preserve the user's requested response format exactly. Do not repeat completed work."
            )
            result["turn"] = {
                "mode": payload["mode"],
                "budget_ms": session["turn_budget_ms"],
                "call_budget_ms": payload["budget_ms"],
            }
        record("completed", result=result)
        send(id=rid, result={"content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]})
    except asyncio.CancelledError:
        record("cancelled")
        raise
    except (aiohttp.ClientError, OSError, sqlite3.Error, ValueError, TypeError) as exc:
        message = f"{type(exc).__name__}: {exc}"
        record("error", error=message)
        send(id=rid, result={"isError": True, "content": [{"type": "text", "text": message}]})
    finally:
        tick.cancel()


async def available(client, endpoint):
    """Hide optional tools when an older build is active after rollback."""
    try:
        async with client.get(endpoint + "/models", timeout=aiohttp.ClientTimeout(total=3),
                              allow_redirects=False) as response:
            if response.status != 200:
                return False
            models = (await response.json()).get("data", [])
            return any(m.get("capabilities", {}).get("native_intelligence") is True for m in models)
    except (aiohttp.ClientError, OSError, ValueError, TypeError, AttributeError):
        return False


async def notify_recovery(client, endpoint):
    """Ask caching clients to list again once a missing native server returns."""
    delay = 2
    while True:
        await asyncio.sleep(delay)
        if await available(client, endpoint):
            send(method="notifications/tools/list_changed")
            return
        delay = min(60, delay * 2)


async def frames(reader):
    # Discard an entire oversized frame, even when it spans several reads.
    dropping = False
    while True:
        try:
            line = await reader.readuntil()
        except asyncio.LimitOverrunError as exc:
            if not dropping:
                send(id=None, error={"code": -32600, "message": "Request line too long"})
            dropping = True
            await reader.readexactly(exc.consumed)
            continue
        except asyncio.IncompleteReadError as exc:
            if exc.partial and not dropping:
                yield exc.partial
            return
        if not dropping:
            yield line
        dropping = False


async def serve(args):
    reader = asyncio.StreamReader(limit=8 << 20)
    await asyncio.get_running_loop().connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(reader), sys.stdin
    )
    tasks = {}

    def call_done(task, key):
        if tasks.get(key) is task:
            tasks.pop(key)
        if not task.cancelled() and task.exception() is not None:
            send(id=key, error={"code": -32603, "message": "Internal error"})

    recovery = None
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=args.timeout_s)) as client:
        try:
            async for line in frames(reader):
                try:
                    request = json.loads(line)
                except (ValueError, RecursionError):
                    send(id=None, error={"code": -32700, "message": "Parse error"})
                    continue
                if not isinstance(request, dict) or not isinstance(request.get("method"), str):
                    send(id=None, error={"code": -32600, "message": "Invalid Request"})
                    continue
                method, rid, params = request.get("method"), request.get("id"), request.get("params", {})
                if not isinstance(params, dict) or not isinstance(rid, (str, int, type(None))):
                    send(id=None, error={"code": -32600, "message": "Invalid Request"})
                    continue
                if method == "notifications/cancelled":
                    key = params.get("requestId")
                    job = tasks.get(key) if isinstance(key, (str, int)) else None
                    if job:
                        job.cancel()
                elif rid is None:
                    continue
                elif rid in tasks and not tasks[rid].done():
                    send(id=None, error={"code": -32600, "message": "Duplicate active request ID"})
                elif method == "initialize":
                    send(
                        id=rid,
                        result={
                            "protocolVersion": "2025-11-25",
                            "capabilities": {"tools": {"listChanged": True} if args.check_capabilities else {}},
                            "serverInfo": {"name": "dankattn", "version": "1.0.0"},
                        },
                    )
                elif method == "tools/list":
                    if recovery is not None:
                        recovery.cancel()
                        await asyncio.gather(recovery, return_exceptions=True)
                        recovery = None
                    enabled = not args.check_capabilities or await available(client, args.endpoint)
                    send(id=rid, result={"tools": catalog(bool(args.opencode_db), args.allow_code) if enabled else []})
                    if not enabled:
                        recovery = asyncio.create_task(notify_recovery(client, args.endpoint))
                elif method == "tools/call":
                    tasks[rid] = asyncio.create_task(call(args, client, rid, params))
                    tasks[rid].add_done_callback(lambda task, key=rid: call_done(task, key))
                elif method == "ping":
                    send(id=rid, result={})
                else:
                    send(id=rid, error={"code": -32601, "message": "Method not found"})
        finally:
            if recovery is not None:
                recovery.cancel()
                await asyncio.gather(recovery, return_exceptions=True)
            for task in tasks.values():
                task.cancel()
            await asyncio.gather(*tasks.values(), return_exceptions=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", required=True, type=endpoint)
    parser.add_argument("--check-capabilities", action="store_true")
    parser.add_argument("--allow-code", action="store_true", help="Expose Python checks on a trusted, opt-in server")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--budget-ms", type=int)
    parser.add_argument("--turn-state", type=Path)
    parser.add_argument("--mode", choices=["direct", "auto", "max"], default="auto")
    parser.add_argument("--timeout-s", type=int, default=300)
    parser.add_argument("--opencode-db", type=Path)
    parser.add_argument("--turn-budget-ms", type=int)
    args = parser.parse_args()
    if args.opencode_db or args.turn_budget_ms is not None:
        if not (
            args.opencode_db
            and args.opencode_db.is_absolute()
            and args.turn_state
            and args.turn_state.is_absolute()
            and args.turn_budget_ms
            and args.turn_budget_ms > 0
        ):
            parser.error(
                "Shared mode needs absolute --opencode-db and --turn-state with positive --turn-budget-ms"
            )
        args.turn_state.mkdir(mode=0o700, parents=True, exist_ok=True)
    asyncio.run(serve(args))
