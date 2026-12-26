#include "nemochonk/suffix_lookup.h"
#include <atomic>
#include <cassert>
#include <cstdlib>
#include <new>
#include <random>
#include <vector>

using namespace nemochonk;

static std::atomic<size_t> g_allocs{0};
static bool g_count_allocs = false;

void* operator new(std::size_t n) {
  if (g_count_allocs) g_allocs.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

static void test_raw_exact_hit() {
  SuffixLookup l;
  std::vector<uint32_t> hist = {1, 2, 3, 4, 5, 6, 7, 18, 19, 1, 2, 3};
  l.sync(hist);
  std::vector<uint32_t> tail = {1, 2, 3};
  auto r = l.find(hist, tail, 8);
  assert(r.prop_len > 0);
  assert(hist[r.p] == 4);
}

static void test_long_context_no_eviction() {
  SuffixLookup l;
  l.init(70000);
  std::vector<uint32_t> hist;
  hist.reserve(66000);
  hist.insert(hist.end(), {20, 21, 22, 18, 19});
  for (uint32_t i = 0; i < 65536; ++i) hist.push_back(100 + (i % 4096));
  l.sync(hist);
  std::vector<uint32_t> tail = {20, 21, 22};
  auto r = l.find(hist, tail, 8);
  assert(r.prop_len >= 2);
  assert(hist[r.p] == 18 && hist[r.p + 1] == 19);
}

static void test_incremental_growth() {
  // Start with a short prompt and grow through every capacity boundary. Old
  // trigrams should be as easy to find as on a fresh resume of the same IDs.
  std::mt19937 rng(40751);
  std::vector<uint32_t> hist(MAX_CTX - 64);
  for (auto& token : hist) token = 1000 + rng() % 120000;
  const std::span<const uint32_t> ids(hist);
  SuffixLookup incremental, resumed;
  for (size_t n = 4096; n < ids.size(); n += 4096) incremental.sync(ids.first(n));
  incremental.sync(ids);
  resumed.sync(ids);
  for (size_t i = 0; i < 65536; i += 16) {
    const auto tail = ids.subspan(i, SuffixLookup::N);
    const auto a = incremental.find(ids, tail, 8);
    const auto b = resumed.find(ids, tail, 8);
    assert(b.p == i + SuffixLookup::N && b.prop_len == 3);
    assert(a.p == b.p && a.prop_len == b.prop_len && a.match_len == b.match_len && a.clipped == b.clipped);
  }
}

static void test_zero_alloc_hot_path() {
  SuffixLookup l;
  l.init(8192);
  std::vector<uint32_t> hist = {1, 2, 3, 4, 5, 6, 7};
  hist.reserve(8192);
  l.sync(hist);
  std::vector<uint32_t> tail = {1, 2, 3};

  g_allocs.store(0);
  g_count_allocs = true;
  for (uint32_t i = 0; i < 4096; ++i) {
    hist.push_back(18 + (i % 5));
    l.sync(hist);
    (void)l.find(hist, tail, 8);
  }
  g_count_allocs = false;
  assert(g_allocs.load() == 0);
}

int main() {
  test_raw_exact_hit();
  test_long_context_no_eviction();
  test_incremental_growth();
  test_zero_alloc_hot_path();
  return 0;
}
