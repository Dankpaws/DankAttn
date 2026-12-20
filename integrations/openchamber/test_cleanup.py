"""Offline adapter and runner lifecycle checks. No browser or model required."""
import asyncio
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import AsyncMock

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
