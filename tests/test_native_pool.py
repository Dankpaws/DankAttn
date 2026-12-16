import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"server"))
import native_pool


class Pool(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.pending = {}
        self.cancelled = []
        self.params = dict(max_new=16, temp=0.8, top_p=1, top_k=64, min_p=0)

    def metered(self, callback):
        return callback

    async def submit_async(self, ids, limit, spec, temp, top_p, top_k, seed, cb, **kw):
        self.pending[seed] = cb
        return seed

    def cancel(self, rid):
        self.cancelled.append(rid)

    async def test_admission_and_order(self):
        task = asyncio.create_task(native_pool.sample_pool(self, [1], [11,12,13], self.params, 2))
        await asyncio.sleep(.01)
        self.assertEqual(set(self.pending), {11,12})
        for rid in [12,13,11]:
            self.pending[rid](rid)
            self.pending[rid](dict(generated=1))
            await asyncio.sleep(.01)
        out = await task
        self.assertEqual([a["tokens"] for a in out["leaves"]], [[11],[12],[13]])
        self.assertEqual(out["stats"]["independent_evals"], 3)

    async def test_cancel_one_solve_while_another_waits(self):
        async def admitted(seed):
            while seed not in self.pending:
                await asyncio.sleep(0)

        first = asyncio.create_task(native_pool.sample_pool(self, [1], [1, 2, 3], self.params, 2))
        await asyncio.wait_for(admitted(2), 1)
        second = asyncio.create_task(native_pool.sample_pool(self, [2], [4, 5], self.params, 2))
        await asyncio.sleep(0)
        self.assertEqual(set(self.pending), {1, 2})
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        await asyncio.wait_for(admitted(5), 1)
        self.assertEqual(sorted(self.cancelled), [1, 2])
        self.assertNotIn(3, self.pending)
        for seed in (5, 4):
            self.pending[seed](seed)
            self.pending[seed](dict(generated=1))
        result = await asyncio.wait_for(second, 1)
        self.assertEqual([leaf["tokens"] for leaf in result["leaves"]], [[4], [5]])
        self.assertEqual(sorted(self.cancelled), [1, 2])

    async def test_disconnect_drains_queued_cancel_writes(self):
        # Four active lanes, four waiting seeds. Cancellation of a waiting seed
        # wakes gather while the other cancellation writes are still queued.
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        entered = asyncio.Event()
        release = threading.Event()

        def cancel(rid):
            loop.call_soon_threadsafe(entered.set)
            release.wait(2)
            self.cancelled.append(rid)

        self.cancel = cancel
        task = asyncio.create_task(native_pool.sample_pool(self, [1], range(1, 9), self.params, 4))
        await asyncio.sleep(.01)
        self.assertEqual(set(self.pending), {1, 2, 3, 4})
        task.cancel()
        try:
            await asyncio.wait_for(entered.wait(), 1)
            await asyncio.sleep(.05)
        finally:
            release.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(sorted(self.cancelled), [1, 2, 3, 4])
        self.assertEqual(len(self.pending), 4)

    async def test_disconnect(self):
        task = asyncio.create_task(native_pool.sample_pool(self, [1], [1,2,3], self.params, 2))
        await asyncio.sleep(.01)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(sorted(self.cancelled), [1,2])
