#include "ram_tiered_pager.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <unistd.h>

namespace {
using namespace retention;
constexpr size_t width = 4096;
constexpr uint32_t count = 512;
using Pointers = std::vector<const uint8_t*>;

// Independent hashlib.sha256(bytes([i]) * 4096) vectors.
constexpr const char* hex[] = {
    "ad7facb2586fc6e966c004d7d1d16b024f5805ff7cb47c7a85dabd8b48892ca7",
    "3431383721510cf1c211de027cf958c183e16db5fabb6b230eb284c85e196aa9",
    "30d6bc164ea54188aa9df0c14f20c4fbc8a155c5644bcc9ef9eb05901cb07d70",
    "4539cc1fbc3c22bb131672c62f20ff87f3f587ba2d3d4c5b161c271c98c07b38",
    "39c080da1146fced48615c5577196a128f716fdb0ff952a615c0707989574eb3",
    "fb7363f1f02c2f244c32aa8076ef7edbc2e621137542836adc1e312143968d75",
    "300149a02cb87df26610b2e874637411f567bba9b586c90f47dc126ff203c0e8",
    "c9ac7b0624824f844f6c7f3d50fab9741a8914e878467e8daaedca143a34d90b"
};

struct Fixture {
    char path[64] = "/tmp/ram_pager_XXXXXX";
    int fd = mkstemp(path);
    std::vector<uint8_t> hashes;
    unsigned seed;

    explicit Fixture(unsigned s) : seed(s) {
        assert(fd >= 0);
        for (size_t i = 0; i < count; ++i) {
            unsigned value = (seed + i) % 8;
            std::vector<uint8_t> bytes(width, value);
            assert(write(fd, bytes.data(), width) == ssize_t(width));
            for (int j = 0; j < 64; j += 2) {
                char byte[] = {hex[value][j], hex[value][j+1], 0};
                hashes.push_back(std::strtoul(byte, nullptr, 16));
            }
        }
    }
    ~Fixture() { close(fd); unlink(path); }

    int open_in(RamTieredPager& p) const {
        int id = p.open_capsule(path, count, hashes);
        assert(id >= 0);
        return id;
    }

    void check(RamTieredPager& p, int id, std::vector<uint32_t> pages, RamPagerStats& st) const {
        Pointers out;
        assert(p.resolve(id, pages.data(), pages.size(), 2, out, &st));
        assert(out.size() == pages.size());
        for (size_t i = 0; i < pages.size(); ++i)
            assert(std::all_of(out[i], out[i] + width, [&](uint8_t x) {
                return x == (seed + pages[i]) % 8;
            }));
    }
};

void cold(const Fixture& f) {
    RamTieredPager p(0, width);
    int id = f.open_in(p);
    RamPagerStats st;
    assert(!p.preload_capsule(id, true, &st));
    for (int i = 0; i < 2; ++i) f.check(p, id, {0,1,3,4,5,7}, st);
    assert(!p.ram_used_pages() && !st.ram_hits && !st.evictions);
    assert(st.ram_misses == 12 && st.ssd_ops == 6 && st.ssd_bytes == 12 * width);
    assert(st.verify_ms > 0 && st.resolve_ms > 0);
}

void lru(const Fixture& f) {
    RamTieredPager p(2 * width + 1, width);
    int id = f.open_in(p);
    assert(p.ram_capacity_pages() == 2 && !p.preload_capsule(id, false, nullptr));
    RamPagerStats st;
    f.check(p, id, {2,3}, st);
    f.check(p, id, {1,2}, st); // Pin 2 before placing 1, evict 3.
    f.check(p, id, {2}, st);
    f.check(p, id, {3}, st); // Evict 1.
    f.check(p, id, {2,3}, st);
    assert(st.ram_hits == 4 && st.ram_misses == 4 && st.evictions == 2 && st.ssd_ops == 3);
    st = {};
    f.check(p, id, {0,1,2,3,4}, st);
    f.check(p, id, {2,3}, st);
    assert(st.ram_hits == 4 && st.ram_misses == 3 && !st.evictions && st.ssd_ops == 2);
    Pointers out;
    uint32_t invalid[] = {1,1,count};
    assert(!p.resolve(id, invalid, 2, 0, out, nullptr));
    assert(!p.resolve(id, invalid + 1, 2, 0, out, nullptr));
    assert(!p.resolve(id, nullptr, 1, 0, out, nullptr));
}

void switching(const Fixture& a) {
    Fixture b(1), c(2);
    const Fixture* files[] = {&a, &b, &c};
    RamTieredPager p(6 * width, width);
    int ids[] = {a.open_in(p), b.open_in(p), c.open_in(p)};
    RamPagerStats st;
    for (int round = 0; round < 5; ++round)
        for (int i = 0; i < 3; ++i) files[i]->check(p, ids[i], {0,1}, st);
    assert(st.ram_hits == 24 && st.ram_misses == 6 && !st.evictions);
    p.close_capsule(ids[1]);
    assert(p.ram_used_pages() == 4 && !p.preload_capsule(ids[1], false, nullptr));
    a.check(p, ids[0], {0,1}, st);
    c.check(p, ids[2], {0,1}, st);
    b.check(p, b.open_in(p), {0,1}, st);
    assert(st.ram_hits == 28 && st.ram_misses == 8 && !st.evictions);
    a.check(p, ids[0], {2,3}, st);
    assert(st.evictions == 2 && p.ram_used_pages() == 6);
}

void corruption() {
    Fixture f(0);
    RamTieredPager p(2 * width, width);
    int id = f.open_in(p);
    uint8_t flipped = 1;
    assert(pwrite(f.fd, &flipped, 1, 17) == 1);
    uint32_t pages[] = {0,1};
    Pointers out;
    assert(!p.resolve(id, pages, 2, 1, out, nullptr));
    assert(out.empty() && p.ram_used_pages() == 0);
    assert(p.resolve(id, pages, 1, 0, out, nullptr));
    assert(p.resolve(id, pages, 1, 1, out, nullptr)); // Hit bypasses verification.
    assert(!p.resolve(id, pages, 1, 2, out, nullptr));
    assert(!p.ram_used_pages());
    assert(ftruncate(f.fd, width) == 0);
    assert(!p.resolve(id, pages, 2, 0, out, nullptr));
    assert(out.empty() && !p.ram_used_pages());
}

void warm(const Fixture& f) {
    RamTieredPager p(count * width, width);
    int id = f.open_in(p);
    RamPagerStats st;
    assert(p.preload_capsule(id, true, &st));
    assert(p.ram_used_pages() == count && st.ssd_ops == 2 && st.ssd_bytes == count * width);
    std::vector<uint32_t> pages(count);
    std::iota(pages.begin(), pages.end(), 0u);
    Pointers out;
    for (uint32_t n : {64u, count}) {
        assert(p.resolve(id, pages.data(), n, 2, out, nullptr));
        auto original = out;
        st = {};
        constexpr int repeats = 20000;
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < repeats; ++i)
            assert(p.resolve(id, pages.data(), n, 1, out, &st));
        double us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - start).count() / repeats;
        assert(out == original && st.ram_hits == repeats * n && !st.ram_misses);
        assert(!st.ssd_ops && !st.ssd_bytes && !st.evictions && st.verify_ms == 0);
        std::printf("Warm RAM (%u x %zu bytes, %d calls): %.3f us/resolve mean\n",
                    n, width, repeats, us);
    }
}
} // namespace

int main() {
    Fixture f(0);
    cold(f);
    lru(f);
    switching(f);
    corruption();
    warm(f);
    std::puts("All RAM pager tests passed");
}
