#include "ram_tiered_pager.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstring>
#include <fcntl.h>
#include <list>
#include <numeric>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#include <unordered_map>
#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#include <dispatch/dispatch.h>
#else
#include <system_error>
#include <thread>
#endif

namespace retention {
namespace {
using Clock = std::chrono::steady_clock;

#ifdef __APPLE__
void sha256(const uint8_t* data, size_t len, uint8_t* out) {
    CC_SHA256(data, static_cast<CC_LONG>(len), out);
}
#else
uint32_t rotr(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }

void sha256(const uint8_t* data, size_t len, uint8_t* out) {
    static constexpr uint32_t k[] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    };
    uint32_t s[] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                    0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    auto block = [&](const uint8_t* p) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i, p += 4)
            w[i] = (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
        for (int i = 16; i < 64; ++i) {
            uint32_t x = w[i-15], y = w[i-2];
            w[i] = w[i-16] + (rotr(x,7) ^ rotr(x,18) ^ (x >> 3))
                 + w[i-7] + (rotr(y,17) ^ rotr(y,19) ^ (y >> 10));
        }
        auto [a,b,c,d,e,f,g,h] = s;
        for (int i = 0; i < 64; ++i) {
            uint32_t t = h + (rotr(e,6) ^ rotr(e,11) ^ rotr(e,25))
                       + ((e & f) ^ (~e & g)) + k[i] + w[i];
            uint32_t u = (rotr(a,2) ^ rotr(a,13) ^ rotr(a,22)) + ((a & b) ^ (a & c) ^ (b & c));
            h=g; g=f; f=e; e=d+t; d=c; c=b; b=a; a=t+u;
        }
        s[0]+=a; s[1]+=b; s[2]+=c; s[3]+=d;
        s[4]+=e; s[5]+=f; s[6]+=g; s[7]+=h;
    };
    const uint64_t bits = len * 8;
    while (len >= 64) { block(data); data += 64; len -= 64; }
    uint8_t tail[128]{};
    std::memcpy(tail, data, len);
    tail[len] = 0x80;
    const size_t end = len < 56 ? 64 : 128;
    for (int i = 0; i < 8; ++i) tail[end-1-i] = uint8_t(bits >> (8*i));
    block(tail);
    if (end == 128) block(tail + 64);
    for (int i = 0; i < 32; ++i) out[i] = uint8_t(s[i/4] >> (24 - 8*(i%4)));
}
#endif

struct Read {
    off_t offset;
    size_t first;
    int count;
};

struct Batch {
    int fd;
    std::vector<iovec> buffers;
    std::vector<Read> reads;
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};

    explicit Batch(int file) : fd(file) {}

    bool run_one(Read r) {
        iovec* v = buffers.data() + r.first;
        while (r.count) {
            ssize_t bytes = preadv(fd, v, r.count, r.offset);
            if (bytes < 0 && errno == EINTR) continue;
            if (bytes <= 0) return false;
            r.offset += bytes;
            size_t left = size_t(bytes);
            while (left >= v->iov_len) {
                left -= v->iov_len;
                ++v;
                if (--r.count == 0) return true;
            }
            v->iov_base = static_cast<uint8_t*>(v->iov_base) + left;
            v->iov_len -= left;
        }
        return true;
    }

    void drain() {
        for (;;) {
            size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= reads.size()) break;
            if (!run_one(reads[i])) ok.store(false);
        }
    }

    bool run() {
        const size_t workers = std::min<size_t>(8, reads.size());
        if (workers <= 1) return !workers || run_one(reads.front());
#ifdef __APPLE__
        dispatch_apply_f(workers, DISPATCH_APPLY_AUTO, this, [](void* ctx, size_t) {
            static_cast<Batch*>(ctx)->drain();
        });
#else
        std::thread helpers[7];
        try {
            for (size_t i = 1; i < workers; ++i) helpers[i-1] = std::thread(&Batch::drain, this);
        } catch (const std::system_error&) {
            // The calling thread can finish the batch even with fewer helpers.
        }
        drain();
        for (auto& t : helpers) if (t.joinable()) t.join();
#endif
        return ok.load();
    }
};
} // namespace

struct RamTieredPager::Impl {
    struct Capsule {
        int fd = -1;
        std::vector<uint8_t> hashes;
        ~Capsule() { if (fd >= 0) close(fd); }
    };
    struct Slot {
        uint64_t key;
        std::unique_ptr<uint8_t[]> bytes;
    };
    using Slots = std::list<Slot>;
    size_t capacity, width;
    int next_id = 0;
    std::unordered_map<int, Capsule> capsules;
    Slots lru, free;
    std::unordered_map<uint64_t, Slots::iterator> index;
    std::unique_ptr<uint8_t[]> scratch;
    size_t scratch_pages = 0;
    std::vector<size_t> misses;

    Impl(size_t ram, size_t page) : capacity(page ? ram / page : 0), width(page) {}

    void release(Slots::iterator slot) {
        index.erase(slot->key);
        free.splice(free.end(), lru, slot);
    }

    uint8_t* acquire(uint64_t key, RamPagerStats& stats) {
        if (index.size() == capacity) {
            release(lru.begin());
            ++stats.evictions;
        }
        if (free.empty()) free.push_back({0, std::unique_ptr<uint8_t[]>(new uint8_t[width])});
        auto slot = free.begin();
        slot->key = key;
        index.emplace(key, slot);
        lru.splice(lru.end(), free, slot);
        return slot->bytes.get();
    }
};

RamTieredPager::RamTieredPager(size_t ram, size_t page) : impl_(new Impl(ram, page)) {}
RamTieredPager::~RamTieredPager() = default;
size_t RamTieredPager::ram_capacity_pages() const { return impl_->capacity; }
size_t RamTieredPager::ram_used_pages() const { return impl_->index.size(); }

int RamTieredPager::open_capsule(const std::string& path, uint32_t count,
                                 const std::vector<uint8_t>& hashes) {
    auto& p = *impl_;
    if (!p.width || p.width > INT_MAX || hashes.size() != size_t(count) * 32 ||
        p.next_id == INT_MAX) return -1;
    auto& cap = p.capsules[p.next_id];
    cap.hashes = hashes;
    cap.fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat st{};
    bool valid = cap.fd >= 0 && fstat(cap.fd, &st) == 0 && S_ISREG(st.st_mode)
              && st.st_size >= off_t(count * p.width);
#ifdef __APPLE__
    if (valid) valid = fcntl(cap.fd, F_NOCACHE, 1) == 0;
#endif
    if (!valid) {
        p.capsules.erase(p.next_id);
        return -1;
    }
    return p.next_id++;
}

void RamTieredPager::close_capsule(int id) {
    auto& p = *impl_;
    if (!p.capsules.erase(id)) return;
    for (auto it = p.lru.begin(); it != p.lru.end();) {
        auto slot = it++;
        if ((slot->key >> 32) == uint64_t(id)) p.release(slot);
    }
}

bool RamTieredPager::preload_capsule(int id, bool verify, RamPagerStats* stats) {
    auto it = impl_->capsules.find(id);
    if (it == impl_->capsules.end()) return false;
    size_t count = it->second.hashes.size() / 32;
    if (count > ram_capacity_pages()) return false;
    std::vector<uint32_t> pages(count);
    std::iota(pages.begin(), pages.end(), 0u);
    std::vector<const uint8_t*> ptrs;
    return resolve(id, pages.data(), count, verify ? 2 : 0, ptrs, stats);
}

bool RamTieredPager::resolve(int id, const uint32_t* pages, uint32_t n, int mode,
                             std::vector<const uint8_t*>& out, RamPagerStats* stats) {
    const auto start = Clock::now();
    out.clear();
    auto& p = *impl_;
    auto cap = p.capsules.find(id);
    if (cap == p.capsules.end() || mode < 0 || mode > 2 || (n && !pages)) return false;
    const auto& hashes = cap->second.hashes;
    if (n > hashes.size() / 32) return false;
    for (size_t i = 0; i < n; ++i)
        if (pages[i] >= hashes.size() / 32 || (i && pages[i-1] >= pages[i])) return false;

    RamPagerStats local;
    auto& st = stats ? *stats : local;
    const size_t width = p.width;
    const bool cache = n <= p.capacity;
    if (!cache && n > p.scratch_pages) {
        p.scratch.reset(new uint8_t[n * width]);
        p.scratch_pages = n;
    }
    out.resize(n);
    const uint64_t base = uint64_t(id) << 32;
    p.misses.clear();
    // Moving all hits to the MRU end pins them: when n fits, there are
    // enough free slots and older entries to accommodate every miss.
    for (size_t i = 0; i < n; ++i) {
        auto hit = p.index.find(base | pages[i]);
        if (hit == p.index.end()) {
            p.misses.push_back(i);
            continue;
        }
        auto slot = hit->second;
        p.lru.splice(p.lru.end(), p.lru, slot);
        out[i] = slot->bytes.get();
        if (!cache) {
            auto dst = p.scratch.get() + i * width;
            std::memcpy(dst, out[i], width);
            out[i] = dst;
        }
    }
    st.ram_hits += n - p.misses.size();
    st.ram_misses += p.misses.size();
    Batch batch(cap->second.fd);
    batch.buffers.reserve(p.misses.size());
    const int limit = std::min<size_t>(256, INT_MAX / width);
    for (size_t i : p.misses) {
        auto dst = cache ? p.acquire(base | pages[i], st) : p.scratch.get() + i * width;
        out[i] = dst;
        const off_t offset = off_t(pages[i] * width);
        if (batch.reads.empty() || batch.reads.back().count == limit ||
            batch.reads.back().offset + off_t(batch.reads.back().count * width) != offset)
            batch.reads.push_back({offset, batch.buffers.size(), 0});
        ++batch.reads.back().count;
        batch.buffers.push_back({dst, width});
    }
    st.ssd_ops += batch.reads.size();
    st.ssd_bytes += batch.buffers.size() * width;
    bool ok = batch.run();
    auto elapsed = [](Clock::time_point t) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    };
    st.resolve_ms += elapsed(start);
    if (ok && (mode == 2 || (mode == 1 && !p.misses.empty()))) {
        const auto verify_start = Clock::now();
        const size_t checks = mode == 2 ? n : p.misses.size();
        for (size_t j = 0; j < checks; ++j) {
            size_t i = mode == 2 ? j : p.misses[j];
            uint8_t digest[32];
            sha256(out[i], width, digest);
            if (std::memcmp(digest, hashes.data() + size_t(pages[i]) * 32, 32)) {
                auto bad = p.index.find(base | pages[i]);
                if (bad != p.index.end()) p.release(bad->second);
                ok = false;
                break;
            }
        }
        st.verify_ms += elapsed(verify_start);
    }
    if (!ok) {
        // Never serve a partially read or unchecked batch as hits on retry.
        if (cache) for (size_t i : p.misses) {
            auto it = p.index.find(base | pages[i]);
            if (it != p.index.end()) p.release(it->second);
        }
        out.clear();
    }
    return ok;
}
} // namespace retention
