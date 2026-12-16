"""Bounded independent samples on the regular cooperative Qwen scheduler."""
import asyncio
import os
import weakref

from engine_frontend import Unavailable, finish_reason_of, queue_callback

# One scheduler per process. Share admission across concurrent HTTP requests.
_limits = weakref.WeakKeyDictionary()


async def gather_wave(coros):
    """Preserve input order and finish sibling cleanup before propagating a failure."""
    tasks = [asyncio.create_task(coro) for coro in coros]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            # Cancelling gather already cancelled its children. A second
            # cancel can interrupt a verifier reap or a queued OPCX write.
            if not task.cancelling():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def sample_pool(engine, ids, seeds, params, width):
    loop = asyncio.get_running_loop()
    sem = _limits.setdefault(loop, asyncio.Semaphore(width))

    async def submit(index, seed):
        async with sem:
            tokens = []
            queue = asyncio.Queue()
            callback = engine.metered(queue_callback(loop, queue))
            limit = params["max_new"]
            rid = await engine.submit_async(ids, limit, True, params["temp"], params["top_p"],
                                            params["top_k"], seed, callback, min_p=params["min_p"], foreground=False)
            try:
                while True:
                    item = await queue.get()
                    if isinstance(item, dict):
                        rid = None
                        if "error" in item:
                            raise Unavailable(item["error"])
                        reason = finish_reason_of(item, None, limit)
                        return dict(leaf_id=index, tokens=tokens, finish_reason=reason)
                    if isinstance(item, int):
                        tokens.append(item)
            finally:
                if rid is not None:
                    await asyncio.to_thread(engine.cancel, rid)

    leaves = await gather_wave(submit(i, seed) for i, seed in enumerate(seeds))
    total = sum(len(leaf["tokens"]) for leaf in leaves)
    return dict(leaves=leaves, seed_to_leaf=list(range(len(seeds))),
                stats=dict(independent_evals=total, shared_evals=total, scheduler="pool"))


def capacity():
    # Leave at least half of the short lanes for ordinary requests.
    lanes = int(os.getenv("DANKATTN_LANES", "0"))
    if lanes < 2 or os.getenv("DANKATTN_NATIVE_POOL", "1") == "0":
        return 0
    return min(4, lanes // 2)
