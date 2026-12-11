"""Deterministic failure injection for the engine boundary."""
import asyncio
import io
import itertools
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import engine_frontend as ef


def stub():
    p = ef.EngineProc.__new__(ef.EngineProc)
    p.streams_lock, p.load_lock, p.write_lock = (threading.Lock() for _ in range(3))
    p.streams, p.reqs, p.pending = {}, {}, []
    p.load = dict(waiting=0, running=0)
    p.metrics = dict(requests_errors=0)
    p.rids = itertools.count(1)
    p.default_stops = []
    p.engine = SimpleNamespace(stdin=io.BytesIO())
    p.ensure_awake = lambda: None
    p.RESUME_MAX = 1
    return p


class Lifecycle(unittest.IsolatedAsyncioTestCase):
    def test_failed_submission_releases_meter_once(self):
        p = stub()
        cb = p.metered(lambda item: None)
        p.engine.stdin.close()
        with self.assertRaises(ef.Unavailable):
            p.submit([1], 2, True, 1, 1, 10, 1, cb)
        cb({"error": "legacy caller"})
        self.assertEqual(p.load, dict(waiting=0, running=0))
        self.assertEqual(p.metrics["requests_errors"], 1)
        self.assertFalse(p.streams or p.reqs)

    def test_replay_eligibility(self):
        p = stub()
        for opts in [{}, dict(strict=True), dict(penalties=(1,0,1,())), dict(constrained=True)]:
            p.submit([1], 10, True, 1, 1, 10, 1, lambda _: None, **opts)
        self.assertEqual(list(p.reqs), [1])

    def test_dead_grammar_does_not_send_unrestricted_mask(self):
        p = stub()
        replies = []
        p.streams[12] = p.metered(replies.append)
        driver = ef.ConstrainedDriver(p, None, {}, (42,), allow_ff=False,
                                      masker=SimpleNamespace(allowed_ids=lambda *_: []))
        driver._q.append((0, 12))
        driver._drain()
        self.assertEqual(replies, [{"error": "constrained decoding failed"}])
        self.assertEqual(p.engine.stdin.getvalue()[:4], b"OPCX")
        self.assertNotIn(12, p.streams)

    async def test_cancel_during_packet_write(self):
        p = stub()
        entered, release = threading.Event(), threading.Event()
        def block():
            entered.set()
            release.wait(2)
        p.ensure_awake = block
        done = asyncio.Event()
        cancelled = []
        def cancel(rid):
            cancelled.append(rid)
            done.set()
        p.cancel = cancel
        task = asyncio.create_task(p.submit_async([1], 2, True, 1, 1, 10, 1, lambda _: None))
        self.assertTrue(await asyncio.to_thread(entered.wait, 2))
        task.cancel()
        try:
            with self.assertRaises(asyncio.CancelledError):
                await task
        finally:
            release.set()
        await asyncio.wait_for(done.wait(), timeout=2)
        self.assertEqual(cancelled, [1])


if __name__ == "__main__":
    unittest.main()
