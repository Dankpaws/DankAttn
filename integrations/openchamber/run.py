"""Paired disposable stock OpenChamber browser sessions. See README.md."""

import argparse
import asyncio
import copy
import difflib
import itertools
import json
import os
import re
import secrets
import shutil
import signal
import socket
import sqlite3
import sys
import tempfile
import time
from contextlib import asynccontextmanager, closing
from pathlib import Path

from playwright.async_api import Error as BrowserError
from playwright.async_api import async_playwright

from adapter import TOOLS, endpoint

HOST = "127.0.0.1"


def save(file, value):
    file.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def port():
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


def configure(root, args, config):
    model = config.get("model", "qwen4-35b-a3b")
    name = f"qwen4-mac/{model}"
    body = {"temperature": 0.7, "reasoning_effort": "off", **config.get("body", {})}
    settings = {
        "model": name,
        "small_model": name,
        "providers": {
            "qwen4-mac": {
                "name": "Local",
                "package": "@opencode/ai/providers/openai-compatible",
                "settings": {
                    "baseURL": args.endpoint,
                    "apiKey": "local-only",
                    "headerTimeout": 900000,
                    "chunkTimeout": 900000,
                },
                "models": {
                    model: {
                        "modelID": model,
                        "name": "Local",
                        "compatibility": {"reasoningField": "reasoning_content"},
                        "limit": {"context": 1048576, "output": 32768},
                        "capabilities": {"tools": True, "input": ["text"], "output": ["text"]},
                        "body": body,
                        "cost": {"input": 0, "output": 0},
                    }
                },
            }
        },
    }
    candidate = copy.deepcopy(settings["providers"]["qwen4-mac"])
    candidate["models"][model]["body"].update({"native": "auto", **config.get("native_body", {})})
    settings["providers"]["qwen4-native"] = candidate
    command = [
        sys.executable,
        str(Path(__file__).with_name("adapter.py").resolve()),
        "--endpoint",
        args.endpoint,
        "--log",
        str(args.out / "adapter.jsonl"),
        "--timeout-s",
        str(config["timeout_s"]),
        "--mode",
        config.get("mode", "auto"),
    ]
    if config.get("check_capabilities"):
        command += ["--check-capabilities"]
    if config.get("budget_ms"):
        command += ["--budget-ms", str(config["budget_ms"])]
    if config.get("turn_budget_ms"):
        (root / "turn-state").mkdir()
        command += ["--turn-state", str(root / "turn-state")]
    if config.get("session_controls"):
        if not config.get("turn_budget_ms"):
            raise ValueError("session_controls requires turn_budget_ms")
        command += [
            "--opencode-db",
            str(root / "data/opencode/opencode.db"),
            "--turn-budget-ms",
            str(config["turn_budget_ms"]),
        ]
    settings["mcp"] = {
        "servers": {
            "dankattn": {
                "type": "local",
                "command": command,
                "codemode": False,
                "timeout": {"execution": 1000 * config["timeout_s"]},
            }
        }
    }
    path = root / "config/opencode"
    path.mkdir(parents=True)
    save(path / "opencode.json", settings)
    return {"providerID": "qwen4-mac", "id": model}


@asynccontextmanager
async def chamber(root, args, config):
    uiport = port()
    origin = f"http://{HOST}:{uiport}"
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(root),
        "TMPDIR": str(root),
        "OPENCHAMBER_UI_PASSWORD": secrets.token_hex(32),
        "OPENCHAMBER_DATA_DIR": str(root / "openchamber"),
        "OPENCHAMBER_OPENCODE_HOSTNAME": HOST,
        "OPENCODE_PORT": str(port()),
        "OPENCODE_BINARY": shutil.which("opencode"),
        "OPENCODE_DISABLE_MODELS_FETCH": "1",
        "OPENCODE_DISABLE_AUTOUPDATE": "1",
        "OPENCODE_DISABLE_DEFAULT_PLUGINS": "1",
        "NO_PROXY": HOST + ",localhost",
        "PYTHONDONTWRITEBYTECODE": "1",
        "NO_COLOR": "1",
    }
    for item in ("data", "cache", "state", "config"):
        env[f"XDG_{item.upper()}_HOME"] = str(root / item)
    model = configure(root, args, config)
    with (args.out / "chamber.log").open("w") as log:
        proc = await asyncio.create_subprocess_exec(
            "openchamber",
            "serve",
            "--foreground",
            "--host",
            HOST,
            "--port",
            str(uiport),
            cwd=root,
            env=env,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            async with async_playwright() as pw:
                cached = sorted(
                    Path.home().glob(".cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell")
                )
                browser = await pw.chromium.launch(executable_path=cached[-1] if cached else None)
                ctx = await browser.new_context(
                    base_url=origin,
                    viewport={"width": 1500, "height": 980},
                    service_workers="block",
                    locale="en-US",
                )
                await ctx.route(
                    "**/*", lambda r: r.continue_() if r.request.url.startswith(origin + "/") else r.abort()
                )

                async def api(route, data=None):
                    response = await ctx.request.fetch(
                        route,
                        method="GET" if data is None else "POST",
                        data=data,
                        headers={"Origin": origin, "Accept": "application/json"},
                        timeout=10000,
                    )
                    raw = await response.text()
                    if not response.ok:
                        raise RuntimeError(f"{route} {response.status} {raw[:300]}")
                    return json.loads(raw) if raw else {}

                for _ in range(180):
                    if proc.returncode is not None:
                        raise RuntimeError("OpenChamber exited")
                    try:
                        health = await api("/health")
                        if health.get("isOpenCodeReady"):
                            break
                    except (BrowserError, RuntimeError, ValueError):
                        health = None
                    await asyncio.sleep(0.25)
                else:
                    raise TimeoutError("OpenChamber startup")
                auth = await api("/auth/session", {"password": env["OPENCHAMBER_UI_PASSWORD"]})
                db = root / "data/opencode/opencode.db"
                if (
                    not auth["authenticated"]
                    or (await api("/api/session/active"))["data"]
                    or not db.is_file()
                ):
                    raise RuntimeError("Isolation check failed")
                save(
                    args.out / "run.json",
                    {
                        "config": config,
                        "fixture": args.fixture,
                        "openchamber": health.get("openchamberVersion"),
                        "model": model,
                    },
                )
                yield ctx, api, db, model, origin
                await browser.close()
        finally:
            if proc.returncode is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    await asyncio.wait_for(proc.wait(), 12)
                except TimeoutError:
                    os.killpg(proc.pid, signal.SIGKILL)
                    await proc.wait()
            logs = root / "data/opencode/log"
            if logs.exists():
                shutil.copytree(logs, args.out / "opencode-logs")


def transcript(db, sid):
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        return [
            {
                "id": mid,
                "role": role,
                "info": json.loads(data),
                "parts": [
                    {"type": k, "created": t, "data": json.loads(d)}
                    for k, d, t in conn.execute(
                        "select type,data,time_created from session_part where message_id=? order by ordinal",
                        (mid,),
                    )
                ],
            }
            for mid, role, data in conn.execute(
                "select id,type,data from session_message where session_id=? order by seq", (sid,)
            )
        ]


@asynccontextmanager
async def generation(api, sid, row=None):
    try:
        yield
    except BaseException as failure:
        try:
            await asyncio.wait_for(api(f"/api/session/{sid}/interrupt", {}), timeout=5)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            failure.add_note(f"Session interrupt failed: {error}")
            if row is not None:
                row["interrupt_error"] = error
        raise


async def run_peers(peers):
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(peer) for peer in peers]
    return [task.result() for task in tasks]


async def session(runtime, args, root, config, index, case, arm):
    ctx, api, db, model, origin = runtime
    label = f"{index:03d}-{arm}"
    out = args.out / label
    out.mkdir()
    directory = root / "work" / label
    if case.get("workspace_dir"):
        source = Path(case["workspace_dir"]).resolve(strict=True)
        if any(p.is_symlink() for p in source.rglob("*")):
            raise ValueError("Fixture has symlinks")
        shutil.copytree(source, directory, ignore=shutil.ignore_patterns(".git", ".opencode", "AGENTS.md"))
    else:
        directory.mkdir(parents=True)
    permissions = [{"action": "*", "resource": "*", "effect": "deny"}]
    if case.get("workspace_dir"):
        if case.get("allow_edits") is True:
            permissions.append({"action": "edit", "resource": "*", "effect": "allow"})
            permissions.extend(
                {"action": "edit", "resource": p, "effect": "deny"}
                for p in ["/*", "../*", ".git*", ".opencode*", "opencode.json*", "*/.opencode*"]
            )
        permissions.extend(
            {"action": t, "resource": "*", "effect": "allow"} for t in ["read", "glob", "grep"]
        )
    if arm == "native":
        permissions.extend({"action": "dankattn_" + t, "resource": "*", "effect": "allow"} for t in TOOLS)
    title = "Synthetic fixture " + label if args.fixture else "Local trial " + label
    if arm == "native":
        model = {**model, "providerID": "qwen4-native"}
    sid = (
        await api(
            "/api/session",
            {
                "title": title,
                "model": model,
                "permissions": permissions,
                "location": {"directory": str(directory)},
            },
        )
    )["data"]["id"]
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        actual, where = conn.execute(
            "select permission,directory from session_v2 where id=?", (sid,)
        ).fetchone()
        if json.loads(actual) != permissions or where != str(directory):
            raise RuntimeError("Session scope mismatch")
    tab = await ctx.browser.new_context(
        base_url=origin, viewport={"width": 1500, "height": 980}, service_workers="block", locale="en-US"
    )
    await tab.add_cookies(await ctx.cookies())
    await tab.route("**/*", lambda r: r.continue_() if r.request.url.startswith(origin + "/") else r.abort())
    page = await tab.new_page()
    debug = (out / "requests.txt").open("w")
    page.on("request", lambda r: print(r.method, r.url.split("?")[0], file=debug))
    page.set_default_timeout(6000)

    async def capture(label):
        (out / f"{label}.txt").write_text(await page.locator("body").inner_text())
        await page.screenshot(path=out / f"{label}.png")

    row = {
        "id": case["id"],
        "arm": arm,
        "title": title,
        "session": sid,
        "fixture": args.fixture,
        "status": "running",
        "result": "",
        "turns": [],
        "evidence": label,
    }
    try:
        await page.goto("/?session=" + sid, wait_until="domcontentloaded")
        await page.get_by_text(title, exact=True).first.wait_for(timeout=20000)
        await page.wait_for_timeout(500)
        await capture("initial")
        for turn, prompt in enumerate([case["prompt"], *case.get("followups", [])]):
            if config.get("turn_budget_ms") and not config.get("session_controls"):
                save(root / "turn-state" / label, {"turn_budget_ms": config["turn_budget_ms"]})
            begin = time.monotonic()
            async with generation(api, sid, row):
                await api(f"/api/session/{sid}/prompt", {"text": prompt})
                cancel = case.get("cancel_after_ms") if turn == 0 else None
                stop = page.get_by_role("button", name="Stop generating")
                inactive = 0
                seen = set()
                interrupted = False
                while inactive < 4:
                    elapsed = round((time.monotonic() - begin) * 1000)
                    if elapsed > config["timeout_s"] * 1000:
                        raise TimeoutError("Trial exceeded timeout")
                    active = sid in (await api("/api/session/active"))["data"]
                    inactive = 0 if active else inactive + 1
                    if active and cancel and elapsed >= cancel and not interrupted:
                        # During startup the UI can offer Stop before OpenCode
                        # persists the turn. Interrupt only observable generation.
                        current = transcript(db, sid)
                        if not any(m["role"] == "assistant" and (
                                m["info"]["time"].get("firstToken") or
                                any(p["type"] == "tool" for p in m["parts"])
                        ) for m in current):
                            await asyncio.sleep(0.1)
                            continue
                        if await stop.is_visible():
                            await stop.click()
                            row["cancel"] = "browser"
                        else:
                            await api(f"/api/session/{sid}/interrupt", {})
                            row["cancel"] = "api"
                        interrupted = True
                    if active:
                        for message in transcript(db, sid):
                            for p in message["parts"]:
                                if p["type"] == "tool" and p["data"].get("state", {}).get("status") == "running":
                                    tool = p["data"].get("name")
                                    if tool not in seen:
                                        seen.add(tool)
                                        await capture(f"turn-{turn}-running-{len(seen)}")
                    await asyncio.sleep(0.2)
            history = transcript(db, sid)
            users = [i for i, m in enumerate(history) if m["role"] == "user"]
            if len(users) <= turn:
                raise RuntimeError("No saved prompt for this turn")
            start = users[-1]
            timings = [m["info"]["time"] for m in history[start + 1 :] if m["role"] == "assistant"]
            t0 = history[start]["info"]["time"]["created"]
            first = next((t["firstToken"] for t in timings if t.get("firstToken")), None)
            end = timings[-1].get("completed") if timings else None
            row["turns"].append(
                {
                    "elapsed_ms": end - t0 if end else None,
                    "first_token_ms": first - t0 if first else None,
                    "wall_ms": round((time.monotonic() - begin) * 1000),
                    "interrupted": interrupted,
                }
            )
            await page.wait_for_timeout(900)
            await capture(f"turn-{turn}-final")
        messages = transcript(db, sid)
        tools = [p["data"] for m in messages for p in m["parts"] if p["type"] == "tool"]
        last = [m for m in messages if m["role"] == "assistant"][-1]
        row["result"] = "".join(p["data"]["text"] for p in last["parts"] if p["type"] == "text")
        row["status"] = "error" if last["info"].get("error") else "completed"
        if interrupted and (last["info"].get("error") or {}).get("type") == "aborted":
            row["status"] = "interrupted"
        row["tools"] = tools
        # Stock OpenChamber collapses consecutive calls under an activity button.
        # Reveal all groups first so repeated tool names keep transcript order.
        if any(t["name"].startswith("dankattn_") for t in tools):
            groups = page.get_by_role("button", name=re.compile(r"\bRan [0-9]+ commands?\b"))
            for group in await groups.all():
                if await group.is_visible() and await group.get_attribute("aria-expanded") != "true":
                    await group.click(timeout=2500)
                    await page.wait_for_timeout(450)
            if await groups.count():
                await capture("groups")
        occurrences = {}
        for i, tool in enumerate(tools):
            if not tool["name"].startswith("dankattn_"):
                continue
            n = occurrences.get(tool["name"], 0)
            occurrences[tool["name"]] = n + 1
            card = page.get_by_role(
                "button", name=tool["name"].replace("_", " ").capitalize(), exact=True
            ).nth(n)
            if await card.is_visible():
                await card.click(timeout=2500)
                await page.wait_for_timeout(600)
                stages = (
                    page.locator("details:not([open]) > summary")
                    .filter(has_text=re.compile(r"^Stages"))
                    .first
                )
                if await stages.is_visible():
                    await stages.click()
                    await page.wait_for_timeout(250)
                await capture(f"expanded-{i}")
                details = (out / f"expanded-{i}.txt").read_text()
                row.setdefault("cards", []).append(
                    {
                        "id": tool["id"],
                        "input": "Prompt:" in details,
                        "verification": "Verified" in details,
                        "alternatives": "Candidates (" in details,
                    }
                )
                await card.click(timeout=2500)
        if tools:
            (out / "buttons.txt").write_text(await page.locator("body").aria_snapshot())
    except (BrowserError, RuntimeError, OSError, sqlite3.Error, ValueError, IndexError) as exc:
        row.update(status="error", error=str(exc))
        await capture("error")
    finally:
        if case.get("workspace_dir"):
            shutil.copytree(directory, out / "workspace")
            changes = []
            for file in sorted(
                {
                    p.relative_to(base)
                    for base in [directory, source]
                    for p in base.rglob("*")
                    if p.is_file() and not set(p.parts) & {".git", ".opencode", "AGENTS.md"}
                }
            ):

                def lines(base, relative=file):
                    path = base / relative
                    return path.read_text(errors="replace").splitlines(True) if path.is_file() else []

                changes.extend(
                    difflib.unified_diff(lines(source), lines(directory), "a/" + str(file), "b/" + str(file))
                )
            (out / "changes.diff").write_text("".join(changes))
        save(out / "messages.json", transcript(db, sid))
        save(out / "session.json", row)
        await tab.close()
        debug.close()
    print(label, row["status"], len(row.get("tools", [])), row.get("error", ""), flush=True)
    return row


async def isolated_peer(args, config, index, case, arm):
    # Browser tabs share the server's active project. Isolate concurrent peers too.
    peer = copy.copy(args)
    peer.out = args.out / f"{index:03d}-{arm}-runtime"
    peer.out.mkdir()
    with tempfile.TemporaryDirectory(prefix="dankattn-peer-") as temp:
        root = Path(temp)
        async with chamber(root, peer, config) as runtime:
            return await session(runtime, args, root, config, index, case, arm)


async def run(args):
    args.out = args.out.resolve()
    args.out.mkdir(mode=0o700, parents=True)
    config = {"timeout_s": 300, **(json.loads(args.config.read_text()) if args.config else {})}
    cases = (
        json.loads(args.cases.read_text()) if args.cases else [{"id": "fixture", "prompt": "fixture-solve"}]
    )
    arms = ["direct", "native"] if args.arm == "both" else [args.arm]
    if any(
        type(config[key]) is not int or config[key] <= 0
        for key in ("timeout_s", "budget_ms", "turn_budget_ms")
        if key in config
    ):
        raise ValueError("Timeout and budgets must be positive integers")
    if args.fixture:
        import fixture

        runner, args.endpoint = await fixture.launch(args.out)
    try:
        with tempfile.TemporaryDirectory(prefix="dankattn-chamber-") as temp:
            root = Path(temp)
            async with chamber(root, args, config) as runtime:
                rows = []
                for _, group in itertools.groupby(
                    enumerate(cases), key=lambda x: x[1].get("overlap") or x[0]
                ):
                    batch = list(group)
                    for arm in arms:
                        if len(batch) == 1:
                            i, c = batch[0]
                            rows.append(await session(runtime, args, root, config, i, c, arm))
                        else:
                            peers = (isolated_peer(args, config, i, c, arm) for i, c in batch)
                            rows.extend(await run_peers(peers))
                        save(args.out / "sessions.json", rows)
    finally:
        if args.fixture:
            await runner.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--endpoint", type=endpoint)
    target.add_argument("--fixture", action="store_true")
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=["direct", "native", "both"], default="both")
    args = parser.parse_args()
    if not args.fixture and not args.cases:
        parser.error("--cases required for real sessions")
    asyncio.run(run(args))
