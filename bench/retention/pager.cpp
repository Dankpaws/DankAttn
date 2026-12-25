// Single-owner bench bridge. All layers share one page selection, so pack
// their rows together. The Python owner keeps the CPU arena alive until close.
#include "../../engine/core/kv_pager.h"
#include <atomic>
#include <memory>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#else
#include <condition_variable>
#include <system_error>
#include <thread>
#endif

using dankattn::KvPager;

struct PagerIo {
    static constexpr size_t max_workers = 8;
    using Ops = std::vector<KvPager::IoOp>;

#ifndef __APPLE__
    // The caller participates. Keep helpers until close_store and only grow
    // the pool when a resolve needs more parallelism.
    std::thread helpers[max_workers - 1];
    size_t started = 0;
    std::mutex mu;
    std::condition_variable ready, done;
    bool stopping = false;
    const Ops* batch = nullptr;
    size_t next = 0, remaining = 0;
    std::atomic<bool> ok{true};

    void drain(std::unique_lock<std::mutex>& lock) {
        while (batch && next < batch->size()) {
            const auto& op = (*batch)[next++];
            lock.unlock();
            if (!KvPager::run_one(op)) ok.store(false, std::memory_order_relaxed);
            lock.lock();
            if (--remaining == 0) done.notify_one();
        }
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mu);
        for (;;) {
            ready.wait(lock, [&] { return stopping || (batch && next < batch->size()); });
            if (stopping) return;
            drain(lock);
        }
    }

    ~PagerIo() {
        {
            std::lock_guard<std::mutex> lock(mu);
            stopping = true;
        }
        ready.notify_all();
        for (size_t i = 0; i < started; ++i) helpers[i].join();
    }
#endif

    bool operator()(const Ops& ops) {
        if (ops.size() <= 1) return ops.empty() || KvPager::run_one(ops.front());
        const size_t workers = std::min(ops.size(), max_workers);
#ifdef __APPLE__
        struct Batch {
            const Ops& ops;
            std::atomic<size_t> next{0};
            std::atomic<bool> ok{true};
        } batch{ops};
        // Synchronous apply keeps the batch alive until all reads finish.
        dispatch_apply_f(workers, DISPATCH_APPLY_AUTO, &batch, [](void* ctx, size_t) {
            auto& b = *static_cast<Batch*>(ctx);
            for (size_t i; (i = b.next.fetch_add(1, std::memory_order_relaxed)) < b.ops.size();)
                if (!KvPager::run_one(b.ops[i])) b.ok.store(false, std::memory_order_relaxed);
        });
        return batch.ok.load(std::memory_order_relaxed);
#else
        while (started + 1 < workers) {
            try {
                helpers[started] = std::thread(&PagerIo::worker, this);
                ++started;
            } catch (const std::system_error&) {
                break; // The caller can finish even if no helper is available.
            }
        }
        std::unique_lock<std::mutex> lock(mu);
        ok.store(true, std::memory_order_relaxed);
        batch = &ops;
        next = 0;
        remaining = ops.size();
        ready.notify_all();
        drain(lock);
        done.wait(lock, [&] { return remaining == 0; });
        batch = nullptr;
        return ok.load(std::memory_order_relaxed);
#endif
    }
};

struct Store {
    KvPager pager;
    PagerIo io;
    uint32_t written = 0;
};

extern "C" Store* open_store(uint8_t* arena, uint32_t slots, uint32_t blocks,
                             uint32_t row_bytes, const char* dir) {
    auto s = std::make_unique<Store>();
    if (!dir || !*dir || !s->pager.init(1, 4, slots, 0, blocks, row_bytes, arena, dir))
        return nullptr;
    return s.release();
}

extern "C" void close_store(Store* s) { delete s; }

extern "C" bool append_block(Store* s, const void* src, size_t bytes) {
    if (!s || !src || bytes != s->pager.pages_per_block() * s->pager.page_bytes() ||
        s->written >= s->pager.num_cold() / s->pager.pages_per_block()) return false;
    if (!s->pager.write_block_bytes(0, s->written, src, bytes)) return false;
    ++s->written;
    return true;
}

extern "C" bool resolve(Store* s, const uint32_t* pages, uint32_t n, uint32_t* slots,
                        uint64_t* stats) {
    if (!s || !pages || !slots || !stats || !n || n > s->pager.pool_pages()) return false;
    for (uint32_t i = 0; i < n; ++i)
        if (pages[i] >= s->written * s->pager.pages_per_block() ||
            (i && pages[i] <= pages[i-1])) return false;
    auto& p = s->pager;
    p.reset_stats();
    p.begin_resolve();
    bool ok = p.ensure(0, pages, n, false, false, slots, s->io);
    p.unpin_all(); // No subsequent resolve until caller has copied the arena.
    if (!ok || std::find(slots, slots+n, KvPager::INVALID) != slots+n) return false;
    const auto st = p.stats();
    stats[0] = st.hits;
    stats[1] = st.evictions;
    stats[2] = st.pread_bytes;
    return true;
}
