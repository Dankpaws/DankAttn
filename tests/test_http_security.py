#!/usr/bin/env python3
"""Host/Origin, Content-Type and API-key checks of the shared HTTP front end (no GPU, no network)."""
import asyncio
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))

import fastapi  # noqa: E402
from engine_frontend import install_security_middleware  # noqa: E402


def build(**kw):
    app = fastapi.FastAPI()
    install_security_middleware(app, **kw)

    @app.post("/v1/chat/completions")
    async def chat():
        return {"ok": 1}

    @app.get("/v1/models")
    async def models():
        return {"ok": 1}

    return app


def call(app, method="POST", host="127.0.0.1:8344", origin=None, ctype="application/json", auth=None):
    path = "/v1/chat/completions" if method == "POST" else "/v1/models"
    headers = [(b"host", host.encode())]
    if origin is not None:
        headers.append((b"origin", origin.encode()))
    if method == "POST":
        headers.append((b"content-type", ctype.encode()))
    if auth is not None:
        headers.append((b"authorization", auth.encode()))
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method, "scheme": "http",
             "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "", "headers": headers,
             "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8344)}
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"{}" if method == "POST" else b"", "more_body": False}

    async def send(msg):
        sent.append(msg)

    asyncio.run(app(scope, receive, send))
    return next(m["status"] for m in sent if m["type"] == "http.response.start")


class HostOriginTest(unittest.TestCase):
    def setUp(self):
        self._env = os.environ.pop("DANKATTN_ALLOW_HOSTS", None)

    def tearDown(self):
        if self._env is not None:
            os.environ["DANKATTN_ALLOW_HOSTS"] = self._env

    def test_local_clients(self):
        app = build()
        self.assertEqual(call(app), 200)                                    # curl, SDKs: no Origin
        self.assertEqual(call(app, host="localhost:8344"), 200)
        self.assertEqual(call(app, host="[::1]:8344"), 200)
        self.assertEqual(call(app, origin="http://127.0.0.1:8344"), 200)  # page served by this server
        self.assertEqual(call(app, host="localhost:8344", origin="http://127.0.0.1:8344"), 200)
        self.assertEqual(call(app, host="[::1]:8344", origin="http://[::1]:8344"), 200)

    def test_cross_site(self):
        app = build()
        self.assertEqual(call(app, origin="https://evil.example"), 403)
        self.assertEqual(call(app, origin="https://evil.example", ctype="text/plain"), 403)
        self.assertEqual(call(app, origin="null"), 403)
        self.assertEqual(call(app, origin="http://127.0.0.1:notaport"), 403)

    def test_dns_rebinding(self):
        app = build()
        self.assertEqual(call(app, method="GET", host="evil.example:8344"), 403)
        self.assertEqual(call(app, host="rebind.evil.example:8344"), 403)
        self.assertEqual(call(app, method="GET", host="0.0.0.0:8344"), 403)

    def test_other_loopback_port(self):
        app = build()
        self.assertEqual(call(app, origin="http://localhost:3000"), 403)
        self.assertEqual(call(app, origin="http://127.0.0.1:8345"), 403)
        self.assertEqual(call(app, origin="http://127.0.0.1"), 403)        # port 80 is not 8344

    def test_explicit_origin_with_port(self):
        app = build(allow_hosts=["localhost:3000"])
        self.assertEqual(call(app, origin="http://localhost:3000"), 200)
        self.assertEqual(call(app, origin="http://localhost:3001"), 403)
        os.environ["DANKATTN_ALLOW_HOSTS"] = "127.0.0.1:5173"
        app = build()
        self.assertEqual(call(app, origin="http://127.0.0.1:5173"), 200)

    def test_reverse_proxy_hostname(self):
        app = build(allow_hosts=["llm.example.com"])
        self.assertEqual(call(app, host="llm.example.com", origin="https://llm.example.com"), 200)
        self.assertEqual(call(app, host="127.0.0.1:8344", origin="https://llm.example.com"), 200)
        self.assertEqual(call(app, host="llm.example.com", origin="https://other.example.com"), 403)

    def test_wildcard_disables(self):
        app = build(allow_hosts=["*"])
        self.assertEqual(call(app, host="anything.example", origin="http://localhost:3000"), 200)

    def test_content_type_and_key(self):
        self.assertEqual(call(build(), ctype="text/plain"), 415)
        app = build(api_key="k")
        self.assertEqual(call(app), 401)
        self.assertEqual(call(app, auth="Bearer k"), 200)


if __name__ == "__main__":
    unittest.main(verbosity=1)
