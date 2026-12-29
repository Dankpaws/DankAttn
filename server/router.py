"""Single-port multi-model router for DankAttn.

Exposes one OpenAI + Anthropic-compatible HTTP port (default :8340) over multiple DankAttn
model servers (`qwen4-35b`, `qwen4-35b-w8`, `qwen4-35b-prime`, `hy4`, `ernie55`, `inkling2`, `nemochonk`). Because 80+ GB packs are RAM-exclusive on a
96 GB Mac Studio, the router keeps at most one backend process resident at a time: when a
request arrives for a different `model`, it drains and stops the active backend, starts the
requested backend (waking fast via MTLBinaryArchive + SSD prefix cache), and proxies the
request transparently (both streaming SSE and non-streaming).

Usage:
  python3 server/router.py --port 8340 --config router.json
  # or auto-discover packs under ~/dankattn/models:
  python3 server/router.py --port 8340 --models-dir ~/dankattn/models
"""
from __future__ import annotations

import argparse
import asyncio
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
import uvicorn

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
sys.path.insert(0, _HERE)

from engine_frontend import OwnedEventStream, add_security_args, install_security_middleware, json_body, payload_too_large, PayloadTooLarge


# All default executor threads may be waiting for backend data.
_interrupts = ThreadPoolExecutor(max_workers=1, thread_name_prefix="router-shutdown")


def _interrupt_read(resp):
    raw = getattr(getattr(resp, "fp", None), "raw", None)
    sock = getattr(raw, "_sock", None)
    if sock is not None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass  # The peer or reader may already have closed the socket.


def _ram_gb() -> int:
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // (1 << 30)
    except (ValueError, OSError):
        return 0


def _qwen4_cap(w8: bool) -> int:
    """Context per RAM tier, as bin/dankattn sizes it (resolve_qwen4_profile)."""
    ram = _ram_gb()
    if ram >= 96:
        return 1048576
    if ram >= 64:
        return 131072 if w8 else 262144
    return 65536 if ram >= 32 or ram == 0 else 32768


DEFAULT_SPECS = [
    {
        "id": "qwen4-35b-a3b",
        "aliases": ["qwen4-35b", "qwen4"],
        "server": os.path.join(_HERE, "dankattn_server.py"),
        "engine": os.path.join(_ROOT, "build", "dankattn"),
        "pack_candidates": ["pack-qwen4-35b-w4g64-cal"],
        "port": 18354,
        "cap": _qwen4_cap(False),
        "env": {"DANKATTN_KV8": "1"},
    },
    {
        "id": "qwen4-35b-a3b-w8",
        "aliases": ["qwen4-35b-w8", "qwen4-w8"],
        "server": os.path.join(_HERE, "dankattn_server.py"),
        "engine": os.path.join(_ROOT, "build", "dankattn"),
        "pack_candidates": ["pack-qwen4-35b-e8m8-dh64"],
        "port": 18355,
        "cap": _qwen4_cap(True),
        "env": {"DANKATTN_KV8": "1"},
    },
    {
        "id": "qwen4-35b-a3b-prime",
        "aliases": ["qwen4-35b-prime", "qwen4-prime", "prime"],
        "server": os.path.join(_HERE, "dankattn_server.py"),
        "engine": os.path.join(_ROOT, "build", "dankattn"),
        "pack_candidates": ["pack-qwen4-35b-prime"],
        "port": 18356,
        "cap": _qwen4_cap(True),
        "env": {"DANKATTN_KV8": "1"},
    },
    {
        "id": "hy4-flash",
        "aliases": ["hy4", "hy4-v4"],
        "server": os.path.join(_HERE, "hy4_server.py"),
        "engine": os.path.join(_ROOT, "build", "dankattn-hy4"),
        "pack_candidates": ["pack-dfly2b6", "pack-v4-h128-w6"],
        "port": 18351,
        "cap": 262144,
    },
    {
        "id": "ernie-5.5-flash",
        "aliases": ["ernie55", "ernie"],
        "server": os.path.join(_HERE, "ernie55_server.py"),
        "engine": os.path.join(_ROOT, "build", "dankattn-ernie55"),
        "pack_candidates": ["pack-ernie55-w2-g32-w8attn"],
        "port": 18352,
        "cap": 262144,
    },
    {
        "id": "inkling-2-mini",
        "aliases": ["inkling2", "inkling"],
        "server": os.path.join(_HERE, "inkling2_server.py"),
        "engine": os.path.join(_ROOT, "build", "dankattn-inkling2"),
        "pack_candidates": ["pack-inkling2-mini-w8"],
        "port": 18353,
        "cap": 131072,
    },
    {
        "id": "nemochonk",
        "aliases": ["nemochonk-nano", "mistral-5-nano"],
        "server": os.path.join(_HERE, "nemochonk_server.py"),
        "engine": os.path.join(_ROOT, "build", "dankattn-nemochonk"),
        "pack_candidates": ["nemochonk-pack"],
        "port": 18357,
        "cap": 1048576,
    },
]


def _is_qwen4_spec(spec: dict) -> bool:
    return os.path.basename(spec.get("server", "")) == "dankattn_server.py"


class ModelRouter:
    def __init__(self, models: list[dict], python_bin: str, idle_unload_s: float = 0.0,
                 mongrel_kv_dir: str = "", mongrel_kv_hmac_key: str = "",
                 mongrel_kv_hmac_key_file: str = ""):
        self.models: dict[str, dict] = {}
        self.alias_map: dict[str, str] = {}
        for m in models:
            self.models[m["id"]] = m
            self.alias_map[m["id"]] = m["id"]
            for a in m.get("aliases", ()):
                self.alias_map[a] = m["id"]
        self.python_bin = python_bin
        self.idle_unload_s = idle_unload_s
        self.mongrel_kv_dir = (mongrel_kv_dir or "").strip()
        self.mongrel_kv_hmac_key = mongrel_kv_hmac_key or ""
        self.mongrel_kv_hmac_key_file = (mongrel_kv_hmac_key_file or "").strip()
        self.active_id: str | None = None
        self.proc: subprocess.Popen | None = None
        self.inflight = 0
        self.switch_lock = asyncio.Lock()
        self._switch_task: asyncio.Task | None = None

    def resolve(self, model_name: str | None) -> dict | None:
        if not model_name:
            if self.active_id:
                return self.models[self.active_id]
            return next(iter(self.models.values()), None)
        # Support Inkling2 :4x-fast / :4x-select suffixes
        base = model_name.split(":", 1)[0]
        mid = self.alias_map.get(model_name) or self.alias_map.get(base)
        return self.models.get(mid) if mid else None

    @staticmethod
    def _stop_active_sync(proc):
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        # Stop any surviving engine if its HTTP parent exited first.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()

    async def _stop_active(self):
        proc = self.proc
        self.active_id = None
        if proc is not None:
            await asyncio.to_thread(self._stop_active_sync, proc)
            self.proc = None

    def _wait_ready_sync(self, port: int, timeout_s: float = 90.0) -> bool:
        deadline = time.monotonic() + timeout_s
        url = f"http://127.0.0.1:{port}/health"
        while time.monotonic() < deadline:
            if self.proc and self.proc.poll() is not None:
                return False
            try:
                with urllib.request.urlopen(url, timeout=2.0) as r:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("state") == "up":
                        return True
            except Exception:
                pass
            time.sleep(0.5)
        return False

    def _switch_done(self, task):
        if self._switch_task is task:
            self._switch_task = None
        if not task.cancelled():
            task.exception()  # Observe failures even if the initiating request left.

    async def ensure_model(self, spec: dict) -> int:
        async with self.switch_lock:
            # A cancelled caller leaves its shielded switch running. Let it finish
            # before checking readiness or starting another teardown.
            if self._switch_task is not None:
                await asyncio.wait({self._switch_task})
            if self.active_id == spec["id"] and self.proc and self.proc.poll() is None:
                return spec["port"]
            while self.inflight > 0:
                await asyncio.sleep(0.2)
            task = asyncio.create_task(self._switch_model(spec))
            self._switch_task = task
            task.add_done_callback(self._switch_done)
            return await asyncio.shield(task)

    async def _switch_model(self, spec: dict) -> int:
        await self._stop_active()
        cmd = [
            self.python_bin, spec["server"],
            "--pack", spec["pack"],
            "--engine", spec["engine"],
            "--port", str(spec["port"]),
            "--cap", str(spec.get("cap", 131072)),
            "--model-id", spec["id"],
        ]
        if self.idle_unload_s > 0:
            cmd += ["--idle-unload", str(self.idle_unload_s)]
        env = {**spec.get("env", {}), **os.environ}
        for key in ("DANKATTN_API_KEY", "OPUS_API_KEY"):
            env.pop(key, None)
        is_qwen4_backend = _is_qwen4_spec(spec)
        if is_qwen4_backend and self.mongrel_kv_dir:
            cmd += ["--enable-mongrel-kv-dir", self.mongrel_kv_dir]
            if self.mongrel_kv_hmac_key_file:
                cmd += ["--mongrel-kv-hmac-key-file", self.mongrel_kv_hmac_key_file]
                env.pop("DANKATTN_MONGREL_KV_HMAC_KEY", None)
            elif self.mongrel_kv_hmac_key:
                # Pass raw HMAC key via child env rather than process-visible argv.
                env["DANKATTN_MONGREL_KV_HMAC_KEY"] = self.mongrel_kv_hmac_key
        else:
            for key in (
                "DANKATTN_MONGREL_KV_DIR",
                "DANKATTN_MONGREL_KV_HMAC_KEY",
                "DANKATTN_MONGREL_KV_HMAC_KEY_FILE",
            ):
                env.pop(key, None)
        self.proc = subprocess.Popen(cmd, env=env, start_new_session=True)
        try:
            if not await asyncio.to_thread(self._wait_ready_sync, spec["port"]):
                raise RuntimeError(f"backend {spec['id']} failed to start")
        except Exception:
            await self._stop_active()
            raise
        self.active_id = spec["id"]
        return spec["port"]


def discover_models(models_dir: str, config_path: str | None) -> list[dict]:
    if config_path:
        with open(config_path) as f:
            return json.load(f)
    out = []
    for s in DEFAULT_SPECS:
        if not os.path.exists(s["engine"]):
            continue
        pack = None
        for cand in s["pack_candidates"]:
            p = os.path.join(models_dir, cand)
            if os.path.isdir(p):
                pack = p
                break
        if pack:
            out.append({**s, "pack": pack})
    return out


class _Backend(http.client.HTTPConnection):
    """Publish the loopback socket before sending the body or waiting for headers."""

    def __init__(self, port):
        super().__init__("127.0.0.1", port, timeout=600)
        self.aborted = threading.Event()
        self.transport = None

    def connect(self):
        super().connect()
        self.transport = self.sock
        if self.aborted.is_set():
            self.close()
            raise ConnectionAbortedError

    def interrupt(self):
        self.aborted.set()
        if self.transport is not None:
            try:
                self.transport.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def post(self, path, raw):
        try:
            self.request("POST", path, raw, {"Content-Type": "application/json", "Connection": "close"})
            return self.getresponse()
        finally:
            # HTTPResponse owns a file reference even if the peer omitted Connection: close.
            if self.sock is not None:
                self.sock.close()
                self.sock = None


def build_app(router: ModelRouter, allow_hosts=(), api_key="", max_body_mb=128) -> FastAPI:
    cleanups = set()

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            async with router.switch_lock:
                if router._switch_task is not None:
                    await asyncio.wait({router._switch_task})
                while cleanups:
                    await asyncio.gather(*tuple(cleanups), return_exceptions=True)
                await router._stop_active()

    app = FastAPI(lifespan=lifespan)
    install_security_middleware(app, allow_hosts=allow_hosts, api_key=api_key, max_body_mb=max_body_mb)

    @app.get("/health")
    def health():
        return {"state": "up", "active_model": router.active_id, "models": list(router.models.keys())}

    @app.get("/props")
    def props():
        active_spec = router.models.get(router.active_id) if router.active_id else None
        is_qwen4 = active_spec is not None and _is_qwen4_spec(active_spec)
        mk_on = bool(router.mongrel_kv_dir) and is_qwen4
        has_local_bfp = bool(
            active_spec
            and active_spec.get("pack")
            and os.path.exists(os.path.join(active_spec["pack"], "mindfall_base_fingerprint.json"))
        )
        return {
            "model_alias": router.active_id or "",
            "supports_mongrel_kv": mk_on,
            "supports_mongrel_kv_hybrid": mk_on,
            "mongrel_kv_format": "mhsp" if mk_on else "",
            "mongrel_kv_page_cache": (
                mk_on
                and not router.mongrel_kv_hmac_key
                and not router.mongrel_kv_hmac_key_file
                and not has_local_bfp
            ),
        }

    @app.get("/v1/models")
    def models():
        return {
            "object": "list",
            "data": [
                {"id": m["id"], "object": "model", "owned_by": "DankAttn", "max_model_len": m.get("cap", 131072)}
                for m in router.models.values()
            ],
        }

    async def _proxy(request: Request, path: str):
        try:
            body, raw = await json_body(request, return_raw=True)
        except PayloadTooLarge as e:
            return payload_too_large(str(e))
        if not isinstance(body, dict):
            return JSONResponse({"error": {"message": "JSON object required", "type": "invalid_request_error"}}, status_code=400)
        spec = router.resolve(body.get("model"))
        if spec is None:
            return JSONResponse(
                {"error": {"message": f"unknown model {body.get('model')!r}; available: {list(router.models.keys())}",
                           "type": "invalid_request_error"}},
                status_code=404,
            )
        try:
            port = await router.ensure_model(spec)
        except Exception as e:
            return JSONResponse({"error": {"message": str(e), "type": "server_error"}}, status_code=503)

        backend = _Backend(port)

        def open_backend():
            resp = backend.post(path, raw)
            if body.get("stream") and resp.status < 400:
                return resp
            with resp:
                return Response(content=resp.read(), status_code=resp.status, media_type="application/json")

        loop = asyncio.get_running_loop()
        reader = None

        async def close_stream(resp):
            try:
                if reader is not None:
                    # A cancelled waiter leaves the actual readline running.
                    if not reader.done():
                        await loop.run_in_executor(_interrupts, _interrupt_read, resp)
                    await asyncio.gather(reader, return_exceptions=True)
                await asyncio.to_thread(resp.close)
            finally:
                router.inflight -= 1

        def start_cleanup(coro):
            # Keep cleanup alive even if the ASGI task is cancelled again.
            task = asyncio.create_task(coro)
            cleanups.add(task)
            task.add_done_callback(cleanups.discard)
            return task

        async def abandon():
            try:
                await loop.run_in_executor(_interrupts, backend.interrupt)
                result = await worker
                if not isinstance(result, Response):
                    await asyncio.to_thread(result.close)
            except Exception:
                pass  # The interrupted socket normally fails the worker.
            finally:
                router.inflight -= 1

        async def disconnected():
            # A nonblocking is_disconnected() poll can miss the middleware's receive task.
            while (await request.receive())["type"] != "http.disconnect":
                await asyncio.sleep(0)

        worker = loop.run_in_executor(None, open_backend)
        router.inflight += 1
        watcher = asyncio.create_task(disconnected())
        try:
            try:
                done, _ = await asyncio.wait({worker, watcher}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
            if watcher in done:
                start_cleanup(abandon())
                return Response(status_code=499)
            resp = worker.result()
        except asyncio.CancelledError:
            start_cleanup(abandon())
            raise
        except Exception as e:
            router.inflight -= 1
            return JSONResponse({"error": {"message": str(e), "type": "server_error"}}, status_code=502)

        if isinstance(resp, Response):
            router.inflight -= 1
            return resp

        async def _stream():
            nonlocal reader
            while True:
                reader = loop.run_in_executor(None, resp.readline)
                line = await asyncio.shield(reader)
                reader = None
                if not line:
                    break
                yield line

        async def release():
            await asyncio.shield(start_cleanup(close_stream(resp)))

        return OwnedEventStream(_stream(), release)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        return await _proxy(request, "/v1/chat/completions")

    @app.post("/v1/completions")
    async def completions(request: Request):
        return await _proxy(request, "/v1/completions")

    @app.post("/v1/responses")
    async def responses(request: Request):
        return await _proxy(request, "/v1/responses")

    @app.post("/v1/messages")
    async def messages(request: Request):
        return await _proxy(request, "/v1/messages")

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request):
        return await _proxy(request, "/v1/messages/count_tokens")

    @app.post("/v1/infill")
    async def infill(request: Request):
        return await _proxy(request, "/v1/infill")

    @app.post("/v1/parallel")
    async def parallel(request: Request):
        return await _proxy(request, "/v1/parallel")

    return app


def main():
    ap = argparse.ArgumentParser(description="Single-port multi-model DankAttn router")
    ap.add_argument("--port", type=int, default=8340)
    ap.add_argument("--models-dir", default=os.path.join(_ROOT, "models"))
    ap.add_argument("--config", default=None, help="optional JSON list of model backend specs")
    ap.add_argument("--idle-unload", type=float, default=0.0)
    add_security_args(ap)
    args = ap.parse_args()

    if args.enable_mongrel_kv_dir or args.mongrel_kv_hmac_key or args.mongrel_kv_hmac_key_file:
        from mongrel_kv_bridge import MongrelKVServerPolicy
        try:
            MongrelKVServerPolicy.from_cli(
                allowed_dir=args.enable_mongrel_kv_dir,
                hmac_key=args.mongrel_kv_hmac_key,
                hmac_key_file=args.mongrel_kv_hmac_key_file,
                supported_arch="qwen4",
            )
        except ValueError as exc:
            ap.error(str(exc))

    models = discover_models(os.path.expanduser(args.models_dir), args.config)
    router = ModelRouter(
        models,
        sys.executable,
        idle_unload_s=args.idle_unload,
        mongrel_kv_dir=args.enable_mongrel_kv_dir,
        mongrel_kv_hmac_key=args.mongrel_kv_hmac_key,
        mongrel_kv_hmac_key_file=args.mongrel_kv_hmac_key_file,
    )
    app = build_app(router, allow_hosts=args.allow_host, api_key=args.api_key, max_body_mb=args.max_body_mb)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
