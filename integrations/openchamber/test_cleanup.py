"""Offline adapter and runner lifecycle checks. No browser or model required."""
import asyncio
import json
from pathlib import Path
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import adapter
import run


class Cleanup(unittest.IsolatedAsyncioTestCase):
    def test_invalid_frames_do_not_lose_the_next_request(self):
        ping = b'{"jsonrpc":"2.0","method":"ping","id":7}\n'
        data = b'null\n' + b' ' * ((8 << 20) + 1) + ping + ping
        p = subprocess.run([sys.executable, Path(__file__).with_name("adapter.py"),
                            "--endpoint", "http://127.0.0.1:1234/v1"],
                           input=data, capture_output=True, timeout=15)
        self.assertEqual(p.returncode, 0, p.stderr)
        invalid, oversized, reply = map(json.loads, p.stdout.splitlines())
        self.assertEqual(invalid["error"]["code"], -32600)
        self.assertIsNone(oversized["id"])
        self.assertIn("error", oversized)
        self.assertEqual(reply["id"], 7)

    def test_deep_frame_followed_by_ping(self):
        nested = b"[" * 10000 + b"]" * 10000 + b"\n"
        # A parser that handles the full depth returns an array. That is
        # valid JSON but not a request. Older parsers fail during decoding.
        try:
            json.loads(nested)
        except (ValueError, RecursionError):
            expected = -32700
        else:
            expected = -32600
        # Exercise both errors on every runtime, regardless of its depth limit.
        cases = [(nested, expected), (b"[[0]]\n", -32600), (b"[[0]\n", -32700)]
        data = b"".join(
            frame + json.dumps({"jsonrpc": "2.0", "method": "ping", "id": rid}).encode() + b"\n"
            for rid, (frame, _) in enumerate(cases, 1)
        )
        p = subprocess.run([sys.executable, Path(__file__).with_name("adapter.py"),
                            "--endpoint", "http://127.0.0.1:1234/v1"],
                           input=data, capture_output=True, timeout=15)
        self.assertEqual(p.returncode, 0, p.stderr)
        replies = list(map(json.loads, p.stdout.splitlines()))
        self.assertEqual(len(replies), 2 * len(cases))
        for i, (_, code) in enumerate(cases):
            with self.subTest(frame=i):
                error, reply = replies[2 * i : 2 * i + 2]
                self.assertIsNone(error["id"])
                self.assertEqual(error["error"]["code"], code)
                self.assertEqual(reply["id"], i + 1)
                self.assertEqual(reply["result"], {})

    async def test_duplicate_id_keeps_original_task_until_eof(self):
        started, stopped = asyncio.Event(), asyncio.Event()

        async def call(*args):
            started.set()
            try:
                await asyncio.Future()
            finally:
                stopped.set()

        async def frames(reader):
            frame = json.dumps({"method": "tools/call", "id": 2})
            yield frame
            await started.wait()
            yield frame

        with patch.object(asyncio.get_running_loop(), "connect_read_pipe", AsyncMock()), \
             patch.object(adapter, "frames", frames), patch.object(adapter, "send") as send, \
             patch.object(adapter, "call", side_effect=call) as job:
            await adapter.serve(SimpleNamespace(timeout_s=1))
            job.assert_awaited_once()
            self.assertTrue(stopped.is_set())
            self.assertEqual(send.call_args.kwargs["error"]["code"], -32600)

    async def test_tool_call_errors_reply_to_request(self):
        replies = asyncio.Queue()

        async def frames(reader):
            for rid, meta in enumerate(([], None), 1):
                yield json.dumps({"method": "tools/call", "id": rid, "params": {"_meta": meta}})
                reply = await asyncio.wait_for(replies.get(), 1)
                self.assertEqual(reply["id"], rid)
                self.assertEqual(reply["error"]["code"], -32602 if rid == 1 else -32603)

        with patch.object(asyncio.get_running_loop(), "connect_read_pipe", AsyncMock()), \
             patch.object(adapter, "frames", frames), \
             patch.object(adapter, "send", lambda **reply: replies.put_nowait(reply)), \
             patch.object(adapter, "normalized_arguments", side_effect=[{}, RuntimeError()]):
            await adapter.serve(SimpleNamespace(timeout_s=1))

    async def test_failed_interrupt_saved_with_turn_failure(self):
        row = {}
        api = AsyncMock(side_effect=RuntimeError("offline"))
        with self.assertRaisesRegex(ValueError, "capture"):
            async with run.generation(api, "err", row):
                raise ValueError("capture")
        self.assertEqual(row["interrupt_error"], "RuntimeError: offline")

    async def test_failed_peer_drains_generation(self):
        api = AsyncMock()
        ready = asyncio.Event()

        async def peer():
            async with run.generation(api, "abc"):
                ready.set()
                await asyncio.Future()

        async def failed():
            await ready.wait()
            raise RuntimeError("peer failed")

        with self.assertRaises(ExceptionGroup) as caught:
            await run.run_peers([peer(), failed()])
        self.assertIsInstance(caught.exception.exceptions[0], RuntimeError)
        api.assert_awaited_once_with("/api/session/abc/interrupt", {})

    async def test_failed_turn_and_normal_end(self):
        api = AsyncMock()
        async with run.generation(api, "ok"):
            pass
        api.assert_not_awaited()
        with self.assertRaisesRegex(ValueError, "capture"):
            async with run.generation(api, "err"):
                raise ValueError("capture")
        api.assert_awaited_once_with("/api/session/err/interrupt", {})
