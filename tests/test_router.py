"""Exercise router ownership with blocked HTTP workers, without a backend."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import http.client
import io
import json
import os
from pathlib import Path
import socket
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch
from starlette.requests import ClientDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import router


class Proxy(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # If the sandbox blocks asyncio's socketpair wakeups, poll for
        # thread completions so executor tests can still make progress.
        client, peer = socket.socketpair()
        with client, peer:
            try:
                client.send(b"\0")
            except PermissionError:
                loop = asyncio.get_running_loop()

                def poll():
                    loop.call_later(0.005, poll)

                poll()  # Keep polling through this isolated loop's executor shutdown.

    def setUp(self):
        self.router = router.ModelRouter([dict(id="a", port=1), dict(id="b", port=2)], "unused")
        self.router.active_id = "a"
        self.router.proc = SimpleNamespace(poll=lambda: None)
        self.app = router.build_app(self.router)
        self.endpoint = next(r.endpoint for r in self.app.routes if r.path == "/v1/completions")

    def request(self, stream, receive=None):
        async def body():
            yield json.dumps(dict(stream=stream)).encode()
        return self.endpoint(SimpleNamespace(app=self.app, stream=body, receive=receive or asyncio.Event().wait))

    async def test_deep_request_does_not_activate_backend(self):
        async def body():
            yield b'{"model":"b","prompt":"hi","extra":'
            yield b"[" * 256 + b"]" * 256 + b"}"

        with patch.object(self.router, "ensure_model", new_callable=AsyncMock) as ensure:
            response = await self.endpoint(SimpleNamespace(app=self.app, stream=body))
            self.assertEqual(response.status_code, 400)
            ensure.assert_not_awaited()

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

        with patch.object(router._Backend, "post", urlopen):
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

    async def test_backend_lifespan_and_auth_boundary(self):
        self.router.proc = None
        spec = dict(self.router.models["b"], server="server", engine="engine", pack="pack")
        proc = Mock(pid=1234)
        proc.poll.return_value = None
        with patch.dict(os.environ, DANKATTN_API_KEY="router-only", OPUS_API_KEY="legacy"), \
             patch.object(router.subprocess, "Popen", return_value=proc) as launch, \
             patch.object(router.os, "killpg") as killpg, \
             patch.object(self.router, "_wait_ready_sync", return_value=True):
            async with self.app.router.lifespan_context(self.app):
                await self.router.ensure_model(spec)
                opts = launch.call_args.kwargs
                self.assertTrue(opts["start_new_session"])
                self.assertNotIn("DANKATTN_API_KEY", opts["env"])
                self.assertNotIn("OPUS_API_KEY", opts["env"])
            killpg.assert_any_call(proc.pid, router.signal.SIGTERM)
            proc.wait.assert_called()
            self.assertIsNone(self.router.proc)
            self.assertIsNone(self.router.active_id)

    async def test_disconnect_while_waiting_for_headers_or_buffered_body(self):
        for headers in (False, True):
            with self.subTest(headers=headers):
                entered, interrupted = threading.Event(), threading.Event()

                def block():
                    entered.set()
                    self.assertTrue(interrupted.wait(3))

                class Body(io.BytesIO):
                    status = 200

                    def read(self):
                        block()
                        return b"{}"

                def post(backend, path, raw):
                    backend.transport = Mock()
                    backend.transport.shutdown.side_effect = lambda how: interrupted.set()
                    if not headers:
                        block()
                    return Body()

                async def receive():
                    self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                    return {"type": "http.disconnect"}

                with patch.object(router._Backend, "post", post):
                    response = await asyncio.wait_for(self.request(not headers, receive), 2)
                    self.assertEqual(response.status_code, 499)
                    self.assertTrue(await asyncio.to_thread(interrupted.wait, 1))
                    async with asyncio.timeout(2):
                        while self.router.inflight:
                            await asyncio.sleep(0.005)

    def test_nemochonk_discovery(self):
        with patch.object(os.path, "exists", return_value=True), \
             patch.object(os.path, "isdir", side_effect=lambda p: p.endswith("nemochonk-pack")):
            models = router.discover_models("/packs", None)
        self.assertEqual(router.ModelRouter(models, "python").resolve("mistral-5-nano")["id"], "nemochonk")

    async def test_cancel_during_model_switch(self):
        spec = dict(self.router.models["b"], server="server", engine="engine", pack="pack")
        for phase in ("stop", "ready"):
            with self.subTest(phase=phase):
                old, new = Mock(), Mock()
                new.poll.return_value = None
                self.router.proc = old
                self.router.active_id = "a"
                entered, resume = threading.Event(), threading.Event()

                def block(*args, **kwargs):
                    entered.set()
                    return resume.wait(5)

                if phase == "stop":
                    old.wait.side_effect = block
                ready = block if phase == "ready" else lambda port: True
                with patch.object(router.os, "killpg") as killpg, patch.object(router.subprocess, "Popen", return_value=new) as launch, \
                     patch.object(self.router, "_wait_ready_sync", side_effect=ready) as check:
                    first = asyncio.create_task(self.router.ensure_model(spec))
                    try:
                        self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                        first.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await first
                        second = asyncio.create_task(self.router.ensure_model(spec))
                        await asyncio.sleep(0)
                        self.assertFalse(second.done())
                        self.assertIsNone(self.router.active_id)
                        if phase == "stop":
                            launch.assert_not_called()
                    finally:
                        resume.set()
                    self.assertEqual(await asyncio.wait_for(second, 2), 2)
                    self.assertEqual(self.router.active_id, "b")
                    self.assertIs(self.router.proc, new)
                    killpg.assert_any_call(old.pid, router.signal.SIGTERM)
                    new.send_signal.assert_not_called()
                    launch.assert_called_once()
                    check.assert_called_once_with(2)

    async def test_cancel_stream_open(self):
        await self.cancel_worker(True)

    async def test_cancel_buffered_read(self):
        await self.cancel_worker(False)

    async def test_cancel_blocked_stream_read(self):
        loop = asyncio.get_running_loop()
        # Leave no free default worker to interrupt the blocked read.
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        loop_thread = threading.get_ident()
        reading, woke, closing = asyncio.Event(), asyncio.Event(), asyncio.Event()
        allow_return, allow_close = threading.Event(), threading.Event()
        interrupts = []

        class BackendSocket(socket.socket):
            def recv_into(self, *args):
                if backend.headers is not None:
                    loop.call_soon_threadsafe(reading.set)
                return super().recv_into(*args)

            def shutdown(self, how):
                interrupts.append((how, threading.get_ident()))
                try:
                    super().shutdown(how)
                except PermissionError:
                    # Some sandboxes deny shutdown even on a local socketpair.
                    peer.close()

        class BackendResponse(http.client.HTTPResponse):
            def readline(self):
                line = super().readline()
                loop.call_soon_threadsafe(woke.set)
                allow_return.wait(3)
                return line

            def close(self):
                loop.call_soon_threadsafe(closing.set)
                allow_close.wait(3)
                super().close()

        client, peer = socket.socketpair()
        with peer, BackendSocket(client.family, client.type, client.proto, fileno=client.detach()) as sock:
            os.write(peer.fileno(), b"HTTP/1.1 200 OK\r\n\r\n")
            backend = BackendResponse(sock)
            backend.begin()
            sock.close()  # urllib leaves the response file holding the socket.
            with patch.object(router._Backend, "post", return_value=backend):
                response = await self.request(True)
            task = asyncio.create_task(anext(response.body_iterator))
            # Bound the failure even if a synchronous close freezes the loop.
            watchdog = threading.Timer(3, peer.close)
            watchdog.start()
            try:
                await asyncio.wait_for(reading.wait(), 1)
                start = loop.time()
                task.cancel()
                await asyncio.sleep(0.01)
                self.assertLess(loop.time() - start, 0.5)
                await asyncio.wait_for(woke.wait(), 1)
                self.assertEqual([how for how, _ in interrupts], [socket.SHUT_RDWR])
                self.assertNotEqual(interrupts[0][1], loop_thread)
                self.assertEqual(self.router.inflight, 1)
                self.assertFalse(closing.is_set())
                allow_return.set()
                start = loop.time()
                await asyncio.wait_for(closing.wait(), 1)
                self.assertLess(loop.time() - start, 0.5)
                self.assertEqual(self.router.inflight, 1)
            finally:
                allow_return.set()
                allow_close.set()
                watchdog.cancel()
                peer.close()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)
            self.assertTrue(backend.closed)
            self.assertEqual(self.router.inflight, 0)

    async def disconnect(self, response, version):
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

    async def test_disconnect_at_headers(self):
        from completion import complete_text

        for version in ("2.3", "2.4"):
            with self.subTest(version=version):
                backend = io.BytesIO(b"data: hi\n")
                with patch.object(router._Backend, "post", return_value=backend):
                    backend.status = 200
                    response = await self.request(True)
                await self.disconnect(response, version)
                self.assertTrue(backend.closed)
                self.assertEqual(self.router.inflight, 0)

                eng = Mock()
                lanes = [(i, asyncio.Queue()) for i in (11, 12)]
                response = await complete_text(None, {"stream": True}, eng, lanes, Mock(),
                                               "id", 0, "model", 8, [], None, "", "inline")
                await self.disconnect(response, version)
                self.assertEqual([call.args[0] for call in eng.cancel.call_args_list], [11, 12])

    async def test_translated_stream_cleanup(self):
        from engine_frontend import register_anthropic_routes, register_responses_routes

        app = router.FastAPI()

        async def events():
            started.set()
            yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            self.fail("read past the first chat event")

        @app.post("/v1/chat/completions")
        async def chat(request):
            return router.OwnedEventStream(events(), release)

        body = AsyncMock(return_value={"stream": True, "input": "hi",
                                       "messages": [{"role": "user", "content": "hi"}]})
        register_responses_routes(app, "model", body, None, ValueError)
        register_anthropic_routes(app, "model", None, None, body, None, ValueError)
        for path in ("/v1/responses", "/v1/messages"):
            endpoint = next(r.endpoint for r in app.routes if r.path == path)
            for version in ("2.3", "2.4", None):
                with self.subTest(path=path, version=version):
                    started = asyncio.Event()
                    release = AsyncMock()
                    response = await endpoint(router.Request({"type": "http"}))
                    if version:
                        await self.disconnect(response, version)
                        self.assertFalse(started.is_set())
                    else:
                        while not started.is_set():
                            await anext(response.body_iterator)
                        await response.body_iterator.aclose()
                    release.assert_awaited_once_with()

    async def test_stream_handoff(self):
        resp = io.BytesIO(b"data: hi\n")
        resp.status = 200
        with patch.object(router._Backend, "post", return_value=resp):
            response = await self.request(True)
        self.assertEqual(self.router.inflight, 1)
        self.assertEqual([line async for line in response.body_iterator], [b"data: hi\n"])
        self.assertTrue(resp.closed)
        self.assertEqual(self.router.inflight, 0)

    async def test_http_error(self):
        for stream in (False, True):
            body = io.BytesIO(b"busy")
            body.status = 503
            with patch.object(router._Backend, "post", return_value=body):
                response = await self.request(stream)
            self.assertEqual((response.status_code, response.body), (503, b"busy"))
            self.assertTrue(body.closed)
            self.assertEqual(self.router.inflight, 0)


if __name__ == "__main__":
    unittest.main()
