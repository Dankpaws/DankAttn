"""Deterministic failure injection for the engine boundary."""
import asyncio
import io
import os
import shutil
import signal
import subprocess
import tempfile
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


class BackgroundLaunch(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(prefix="serve test ")
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        for name in ("server", "build", "pack", "other"):
            (self.root / name).mkdir()
        for name in ("pack", "other"):
            (self.root / name / "manifest.json").touch()
        (self.root / "build/dankattn").touch(mode=0o700)
        self.wrapper = self.root / "server/dankattn_serve.sh"
        shutil.copy(Path(__file__).resolve().parents[1] / "server/dankattn_serve.sh", self.wrapper)
        self.server = self.wrapper.with_name("dankattn_server.py")
        # Exercise the real background child and ps with deterministic, offline
        # substitutes for the listener query and the authenticated HTTP server.
        lsof = self.root / "lsof"
        lsof.write_text('#!/bin/sh\ncat "$HOME/pid" 2>/dev/null\n')
        lsof.chmod(0o755)
        (self.root / "http").mkdir()
        (self.root / "http/__init__.py").touch()
        (self.root / "http/client.py").write_text("""from pathlib import Path
HTTPException = OSError
class HTTPConnection:
    def __init__(self, *args, **kwargs): pass
    def request(self, method, path):
        self.status = 200 if path == "/health" else 401
    def getresponse(self):
        if not (Path.home() / "pid").exists():
            raise ConnectionRefusedError
        return self
    def read(self): return b'{"state":"up"}'
    def close(self): pass
""")

    def start(self, pack="pack"):
        return subprocess.run(["sh", self.wrapper, "start"], capture_output=True, text=True, timeout=10,
                              env=dict(PATH=str(self.root) + os.pathsep + os.environ["PATH"], HOME=str(self.root),
                                       PYTHONPATH=str(self.root), PYTHON=sys.executable, DANKATTN_PORT="8344",
                                       DANKATTN_PACK=str(self.root / pack), DANKATTN_API_KEY="test",
                                       DANKATTN_START_WAIT="6"))

    def test_early_exit(self):
        self.server.write_text('print("broken import")\nraise SystemExit(17)\n')
        result = self.start()
        self.assertEqual(result.returncode, 17, result.stderr)
        self.assertIn("broken import", result.stderr)

    def test_authenticated_health_and_port_conflict(self):
        self.server.write_text("""import os, time
from pathlib import Path
assert os.environ["DANKATTN_API_KEY"] == "test"
Path("pid").write_text(str(os.getpid()))
time.sleep(12)
""")
        result = self.start()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.addCleanup(os.kill, int((self.root / "pid").read_text()), signal.SIGTERM)
        self.assertIn("already up", self.start().stdout)
        self.assertNotEqual(self.start("other").returncode, 0)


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

    def held_request(self):
        p = stub()
        replies = []
        rid = p.submit([1], 10, True, 1, 1, 10, 1, replies.append)
        p.pending.append(rid)
        p.metrics["requests_resumed_total"] = 0
        p.engine.stdin = io.BytesIO()
        return p, rid, replies

    def test_cancel_then_eof_then_ready(self):
        p = stub()
        p.state_cv, p.state, p._sleep_req = threading.Condition(), {}, False
        p.metrics["requests_resumed_total"] = 0
        replies = []
        rid = p.submit([1], 10, True, 1, 1, 10, 1, p.metered(replies.append))
        self.assertIn(rid, p.reqs)
        p.cancel(rid)
        self.assertEqual(p.foreground_active(), 0)
        self.assertEqual(p.load["waiting"], 1)
        self.assertFalse(replies)

        # The engine exits before acknowledging OPCX with END.
        p.engine.stdout = io.BytesIO()
        p._demux(p.engine)
        self.assertFalse(p.pending or p.streams or p.reqs)
        self.assertEqual(replies, [{"error": "engine exited"}])

        ready = struct.pack("<II", 1, 0xFFFFFFFD)
        p.engine = SimpleNamespace(pid=2, stdin=io.BytesIO(), stdout=io.BytesIO(ready))
        p._demux(p.engine)
        self.assertEqual(p.reported_lanes, 1)
        self.assertEqual(p.engine.stdin.getvalue(), b"")
        self.assertEqual(p.metrics["requests_resumed_total"], 0)
        self.assertEqual(p.metrics["requests_errors"], 1)
        self.assertEqual(p.foreground_active(), 0)
        self.assertEqual(p.load, dict(waiting=0, running=0))
        self.assertEqual(len(replies), 1)

    def test_resume_rechecks_cancelled_record(self):
        p, rid, replies = self.held_request()
        p.reqs[rid]["cancelled"] = True  # simulate a stale pending entry
        p._resume_pending()
        self.assertFalse(p.pending)
        self.assertEqual(p.engine.stdin.getvalue(), b"")
        self.assertEqual(p.metrics["requests_resumed_total"], 0)
        self.assertFalse(replies)

    def test_cancel_before_resume_takes_writer(self):
        p, rid, replies = self.held_request()
        # Pause the resume thread immediately before acquiring the writer.
        lock = p.write_lock
        entered, release = threading.Event(), threading.Event()

        class Gate:
            def __enter__(self):
                if threading.current_thread() is worker:
                    entered.set()
                    assert release.wait(3)
                lock.acquire()

            def __exit__(self, *exc):
                lock.release()

        p.write_lock = Gate()
        worker = threading.Thread(target=p._resume_pending)
        worker.start()
        try:
            self.assertTrue(entered.wait(2))
            p.cancel(rid)
        finally:
            release.set()
            worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertEqual(p.engine.stdin.getvalue(), b"")
        self.assertFalse(p.pending or p.streams or p.reqs)
        self.assertEqual(len(replies), 1)
        self.assertEqual(p.metrics["requests_resumed_total"], 0)
        self.assertEqual(p.foreground_active(), 0)

    def test_failed_resume_write(self):
        p, rid, replies = self.held_request()
        p.engine.stdin.close()
        p._resume_pending()
        self.assertEqual(replies, [{"error": "engine exited"}])
        self.assertFalse(p.pending or p.streams or p.reqs)
        self.assertEqual(p.metrics["requests_resumed_total"], 0)
        self.assertEqual(p.foreground_active(), 0)

    def test_cancel_during_resume_write(self):
        p, rid, replies = self.held_request()
        cancelling = threading.Event()
        send_cancel = p._send_cancel

        def cancel(rid):
            cancelling.set()
            send_cancel(rid)

        p._send_cancel = cancel
        worker = threading.Thread(target=p.cancel, args=(rid,))

        class Pipe(io.BytesIO):
            def write(self, data):
                if data.startswith(b"OPUS"):
                    worker.start()
                    assert cancelling.wait(2)
                return super().write(data)

        p.engine.stdin = Pipe()
        p._resume_pending()
        worker.join(3)
        self.assertFalse(worker.is_alive())
        packets = p.engine.stdin.getvalue()
        self.assertEqual(packets[:8], struct.pack("<4sI", b"OPUS", rid))
        self.assertEqual(packets[-8:], struct.pack("<4sI", b"OPCX", rid))
        self.assertEqual(p.metrics["requests_resumed_total"], 1)
        self.assertEqual(p.foreground_active(), 0)
        self.assertFalse(replies)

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
