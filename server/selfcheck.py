"""Install self-check: the OpenAI front end's Python dependencies import and serve real HTTP requests.

No engine, model or GPU is needed. It builds the server's own FastAPI app (security middleware + common routes,
as dankattn_server.py does) around a stub engine and sends GET /health and GET /v1/models through the full ASGI
stack, so a dependency release that breaks request handling (2026-12-04: opentelemetry-api 1.46.0 made every
FastAPI request return 500) fails here, at install or update time, instead of in the first real request.

    python server/selfcheck.py        exit 0 = OK; otherwise prints what failed and exits 1
"""
import asyncio
import os
import sys
import threading
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))


def fail(what, err):
    print(f"selfcheck: FAILED: {what}: {type(err).__name__}: {err}", file=sys.stderr)
    sys.exit(1)


def versions():
    from importlib.metadata import PackageNotFoundError, version
    out = []
    for p in ("fastapi", "starlette", "uvicorn", "opentelemetry-api", "tokenizers", "jinja2", "numpy", "pillow",
              "huggingface-hub", "jsonschema", "msgspec"):
        try:
            out.append(f"{p} {version(p)}")
        except PackageNotFoundError:
            pass
    return ", ".join(out)


class StubEngine:
    def __init__(self):
        self.load_lock = threading.Lock()
        self.state = {"state": "up", "restarts": 0, "pid": 0, "since": time.time(), "idle_unload_s": 0}
        self.load = {"instance": uuid.uuid4().hex, "running": 0, "waiting": 0, "decode": 0, "prefill": 0,
                     "prefill_us": 0}
        self.metrics = {}


async def get(app, path):
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "scheme": "http",
             "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
             "headers": [(b"host", b"127.0.0.1:8344")], "client": ("127.0.0.1", 50000),
             "server": ("127.0.0.1", 8344)}
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg):
        sent.append(msg)

    try:
        await app(scope, receive, send)
    except Exception as e:  # FastAPI re-raises after sending its 500
        return 500, f"{type(e).__name__}: {e}"
    status = next((m["status"] for m in sent if m["type"] == "http.response.start"), 0)
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status, body.decode(errors="replace")[:200]


def main():
    sys.path.insert(0, HERE)
    try:
        import fastapi, uvicorn, tokenizers, jinja2, numpy, PIL, jsonschema, msgspec  # noqa: F401
        from huggingface_hub import snapshot_download  # noqa: F401  (dankattn pull)
    except Exception as e:
        fail("import", e)
    try:
        from engine_frontend import install_security_middleware, json_body, register_common_routes
        import anthropic_compat, responses_compat, json_schema_dfa, config, effective_config, config_import, cache_manage  # noqa: F401
    except Exception as e:
        fail("front-end modules", e)
    try:
        app = fastapi.FastAPI()
        install_security_middleware(app)
        register_common_routes(app, StubEngine(), "selfcheck", 4096, lambda: 1, lambda body: "", None)

        @app.post("/_selfcheck_json")
        async def _sc_json(request: fastapi.Request):
            data = await json_body(request)
            return {"ok": data.get("n") == 1}
    except Exception as e:
        fail("building the app", e)
    for path in ("/health", "/v1/models", "/v1/config"):
        status, detail = asyncio.run(get(app, path))
        if status != 200:
            print(f"selfcheck: FAILED: GET {path} -> HTTP {status}: {detail}", file=sys.stderr)
            print(f"selfcheck: installed: {versions()}", file=sys.stderr)
            sys.exit(1)
    async def post_json():
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
                 "path": "/_selfcheck_json", "raw_path": b"/_selfcheck_json", "query_string": b"", "root_path": "",
                 "headers": [(b"host", b"127.0.0.1:8344"), (b"content-type", b"application/json")],
                 "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8344)}
        sent = []
        done = False

        async def receive():
            nonlocal done
            if done:
                return {"type": "http.request", "body": b"", "more_body": False}
            done = True
            return {"type": "http.request", "body": b'{"n":1}', "more_body": False}

        async def send(msg):
            sent.append(msg)

        await app(scope, receive, send)
        return next((m["status"] for m in sent if m["type"] == "http.response.start"), 0)

    post_status = asyncio.run(post_json())
    if post_status != 200:
        print(f"selfcheck: FAILED: POST /_selfcheck_json -> HTTP {post_status}", file=sys.stderr)
        sys.exit(1)
    print(f"selfcheck: OK ({versions()})")


if __name__ == "__main__":
    main()
