"""Deterministic failure injection for the engine boundary."""
import asyncio
import io
import itertools
from pathlib import Path
import struct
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
    def test_timing_packets_and_ready_capacity(self):
        p = stub()
        p.state_cv, p.state, p._sleep_req, p._burst_stats = threading.Condition(), {}, False, {}
        p.engine.pid = 1
        replies = {1: [], 2: []}
        p.streams = {rid: items.append for rid, items in replies.items()}
        def end(rid):
            return struct.pack("<II", rid, 0xFFFFFFFF) + bytes(32)
        p.engine.stdout = io.BytesIO(
            struct.pack("<II", 3, 0xFFFFFFFD)
            + struct.pack("<5If", 2, 0xFFFFFFF3, 11, 5, 9, 12.5)
            + end(1) + end(2))
        p._demux(p.engine)
        self.assertEqual(p.reported_lanes, 3)
        self.assertNotIn("timings", replies[1][0])
        self.assertEqual(replies[2][0]["timings"], dict(
            draft_tokens=11, verify_passes=5, verified_tokens=9, queue_ms=12.5))

    async def test_foreground_lifecycle(self):
        p = stub()

        counts = []

        def submit(**opts):
            return p.submit([1], 2, True, 1, 1, 10, 1,
                            lambda _: counts.append(p.foreground_active()), **opts)

        tree = submit(minds=dict(seeds=[1, 2]))
        background = submit(foreground=False)
        self.assertEqual(p.foreground_active(), 0)
        self.assertTrue(await p.wait_foreground_idle(timeout_s=0))

        ordinary = submit()
        cancelled = submit()
        constrained = submit(constrained=True)
        self.assertEqual(p.foreground_active(), 3)
        self.assertFalse(await p.wait_foreground_idle(timeout_s=0))
        p.cancel(cancelled)
        p.cancel(cancelled)
        self.assertEqual(p.foreground_active(), 2)
        p.fail_constraint(constrained)
        p.fail_constraint(constrained)
        self.assertEqual(p.foreground_active(), 1)

        # A late END for the cancelled request must leave the ordinary one active.
        def end(rid):
            return struct.pack("<II", rid, 0xFFFFFFFF) + bytes(32)

        p.state_cv, p.state, p._sleep_req = threading.Condition(), {}, False
        p._burst_stats = {}
        packets = [cancelled, ordinary, ordinary, tree, background]
        p.engine.stdout = io.BytesIO(b"".join(map(end, packets)))
        counts.clear()
        p._demux(p.engine)
        self.assertEqual(counts, [1, 0, 0, 0])
        self.assertEqual(p.foreground_active(), 0)
        self.assertTrue(await p.wait_foreground_idle(timeout_s=0))

    def test_failed_submission_releases_meter_once(self):
        p = stub()
        cb = p.metered(lambda item: None)
        p.engine.stdin.close()
        with self.assertRaises(ef.Unavailable):
            p.submit([1], 2, True, 1, 1, 10, 1, cb)
        cb({"error": "legacy caller"})
        self.assertEqual(p.foreground_active(), 0)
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
