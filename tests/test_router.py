"""Exercise router ownership with blocked HTTP workers, without a backend."""
import asyncio
import io
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from starlette.requests import ClientDisconnect
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import router


class Proxy(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.router = router.ModelRouter([dict(id="a", port=1), dict(id="b", port=2)], "unused")
        self.router.active_id = "a"
        self.router.proc = SimpleNamespace(poll=lambda: None)
        self.app = router.build_app(self.router)
        self.endpoint = next(r.endpoint for r in self.app.routes if r.path == "/v1/completions")

    def request(self, stream):
        async def body():
            yield json.dumps(dict(stream=stream)).encode()
        return self.endpoint(SimpleNamespace(app=self.app, stream=body))

    async def cancel_worker(self, stream):
        entered, release = asyncio.Event(), threading.Event()
        loop = asyncio.get_running_loop()
        closes = []

        def block():
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)

        class Response(io.BytesIO):
            status = 200

            def read(self):
                block()
                return b"{}"

            def close(self):
                closes.append(True)
                super().close()

        resp = Response()

        def urlopen(*args, **kwargs):
            if stream:
                block()
            return resp

        with patch("urllib.request.urlopen", urlopen):
            task = asyncio.create_task(self.request(stream))
            try:
                await asyncio.wait_for(entered.wait(), 3)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertEqual(self.router.inflight, 1)
                self.assertFalse(resp.closed)
            finally:
                release.set()

            async def drained():
                while self.router.inflight:
                    await asyncio.sleep(0)

            await asyncio.wait_for(drained(), 2)
            self.assertEqual(closes, [True])

    async def test_cancel_stream_open(self):
        await self.cancel_worker(True)

    async def test_cancel_buffered_read(self):
        await self.cancel_worker(False)

    async def test_disconnect_at_headers(self):
        from completion import complete_text

        async def disconnect(response, version):
            started = asyncio.Event()

            async def receive():
                await started.wait()
                return {"type": "http.disconnect"}

            async def send(message):
                self.assertEqual(message["type"], "http.response.start")
                started.set()
                if version == "2.4":
                    raise OSError("client disconnected")
                await asyncio.Event().wait()

            scope = {"type": "http", "asgi": {"spec_version": version}}
            call = asyncio.wait_for(response(scope, receive, send), 2)
            if version == "2.4":
                with self.assertRaises(ClientDisconnect):
                    await call
            else:
                await call
            await response.body_iterator.aclose()

        for version in ("2.3", "2.4"):
            with self.subTest(version=version):
                backend = io.BytesIO(b"data: hi\n")
                with patch("urllib.request.urlopen", return_value=backend):
                    response = await self.request(True)
                await disconnect(response, version)
                self.assertTrue(backend.closed)
                self.assertEqual(self.router.inflight, 0)

                eng = Mock()
                lanes = [(i, asyncio.Queue()) for i in (11, 12)]
                response = await complete_text(None, {"stream": True}, eng, lanes, Mock(),
                                               "id", 0, "model", 8, [], None, "", "inline")
                await disconnect(response, version)
                self.assertEqual([call.args[0] for call in eng.cancel.call_args_list], [11, 12])

    async def test_stream_handoff(self):
        resp = io.BytesIO(b"data: hi\n")
        with patch("urllib.request.urlopen", return_value=resp):
            response = await self.request(True)
        self.assertEqual(self.router.inflight, 1)
        self.assertEqual([line async for line in response.body_iterator], [b"data: hi\n"])
        self.assertTrue(resp.closed)
        self.assertEqual(self.router.inflight, 0)

    async def test_http_error(self):
        for stream in (False, True):
            body = io.BytesIO(b"busy")
            error = urllib.error.HTTPError("http://localhost", 503, "busy", {}, body)
            with patch("urllib.request.urlopen", side_effect=error):
                response = await self.request(stream)
            self.assertEqual((response.status_code, response.body), (503, b"busy"))
            self.assertTrue(body.closed)
            self.assertEqual(self.router.inflight, 0)


if __name__ == "__main__":
    unittest.main()
