#include "nemochonk/admission.h"
#include <bit>
#include <cassert>

using namespace nemochonk;

// Solo prefill assigns each row to a wide prefill or narrow verification
// operation. A yield may change the number of launches, never that assignment.
static void check_slices(size_t n, size_t width, size_t spill, size_t maximum, bool fold, int peers) {
  const size_t last = (n - 1) % maximum + 1;
  const size_t narrow = last <= MAXM + size_t(!fold) ? last : size_t(!fold);
  size_t done = 0;
  for (size_t i = 0; done < n; ++i) {
    const bool busy = peers == 0 || (peers == 1 ? i < 2 : i % 3 != 1);
    const size_t target = busy ? width : maximum;
    const size_t rem = n - done;
    const size_t limit = prefill_slice(rem, target, spill, maximum, done);
    assert(limit && limit <= rem && limit <= target + spill && limit <= maximum - done % maximum);
    const size_t actual = std::min(limit, rem - size_t(!fold && rem > MAXM));
    assert(actual > MAXM ? done + actual <= n - narrow : done >= n - narrow);
    done += actual;
  }
}

static void check_siblings() {
  constexpr uint32_t prefix = immutable_page_count(512u << 10);
  constexpr uint32_t tail = (32u << 10) / NC_PAGE_SIZE;
  constexpr uint32_t grant = prefix + tail;
  static_assert(prefix == 2048 && tail == 128);
  std::vector<PageRef> refs;
  for (uint32_t i = 0; i < prefix; ++i) refs.push_back({i, (1ull << 40) + i});
  SharedPageBudget<8> b{8192};
  PageBudget<8> conservative{8192};
  AdmissionCap cap{8, 8, true};
  for (size_t i = 0; i < 8; ++i) {
    assert(cap.allow(i, i, b.physical_pages(), b.capacity));
    assert(!cap.tight);
    assert(conservative.reserve(i, grant, grant + tail) == (i < 3));
    assert(b.marginal_pages(i, grant, refs) == (i ? tail : grant));
    assert(b.reserve_shared(i, grant, grant + tail, refs));
    assert(b.refcount(0) == i + 1 && b.refcount(prefix - 1) == i + 1);
    assert(b.safe());
  }
  assert(b.physical_pages() == 3072 && b.logical_pages() == 17408);
  assert(b.shared_saved_pages() == 14336);
  assert(!cap.allow(7, 0, b.logical_pages(), b.capacity) && cap.tight);
  assert(cap.allow(7, 0, b.physical_pages(), b.capacity) && !cap.tight);
  for (size_t i = 0; i < 8; ++i) {
    assert(b.reserve(i, grant + tail, grant + tail));
    assert(b.reserve(i, grant, grant + tail)); // shorter verification span
    assert(b.physical_pages() == 3072 + (i + 1) * tail);
  }
  for (size_t i = 0; i < 8; ++i) {
    b.release(i);
    assert(b.refcount(0) == 7 - i && b.safe());
    assert(b.physical_pages() == (i == 7 ? 0 : prefix + (7 - i) * 2 * tail));
  }
}

// Independent oracle: reconstruct the physical footprint from scratch for
// each remaining subset, then try every possible next finisher. Bits 0 and
// 1 represent two distinct immutable pages, even when held by one reader.
struct Request {
  uint32_t mask, pages, limit;
};

static bool can_finish(std::span<const Request> requests, uint32_t capacity, unsigned live) {
  if (!live) return true;
  uint32_t used = 0, shared = 0;
  for (size_t i = 0; i < requests.size(); ++i) {
    if (!(live & (1u << i))) continue;
    used += requests[i].pages - std::popcount(requests[i].mask);
    shared |= requests[i].mask;
  }
  used += std::popcount(shared);
  for (size_t i = 0; i < requests.size(); ++i) {
    if (!(live & (1u << i))) continue;
    if (used + requests[i].limit - requests[i].pages <= capacity &&
        can_finish(requests, capacity, live ^ (1u << i))) return true;
  }
  return false;
}

template<size_t N>
static void check_order(const std::array<Request,N>& requests, uint32_t capacity) {
  SharedPageBudget<N> b{capacity};
  uint32_t logical = 0, physical = 0, seen = 0;
  for (size_t i = 0; i < N; ++i) {
    const auto [mask, pages, limit] = requests[i];
    std::array<PageRef,2> refs{};
    size_t n = 0;
    for (uint32_t pid = 0; pid < 2; ++pid)
      if (mask & (1u << pid)) refs[n++] = {pid, 7};
    const bool expected = can_finish(requests, capacity, (1u << (i + 1)) - 1);
    const bool ok = b.reserve_shared(i, pages, limit, std::span(refs).first(n));
    assert(ok == expected && b.safe());
    if (ok) {
      logical += pages;
      physical += pages - std::popcount(seen & mask);
      seen |= mask;
    }
    assert(b.logical_pages() == logical && b.physical_pages() == physical);
    if (!ok) {
      // Adding another lane cannot make an unsafe subset feasible.
      assert(!can_finish(requests, capacity, (1u << N) - 1));
      return;
    }
  }
  auto grown = requests;
  grown.back().pages = grown.back().limit;
  const bool expected = can_finish(grown, capacity, (1u << N) - 1);
  assert(b.reserve(N - 1, grown.back().pages, grown.back().limit) == expected);
  const uint32_t delta = expected ? grown.back().pages - requests.back().pages : 0;
  assert(b.logical_pages() == logical + delta && b.physical_pages() == physical + delta);
  assert(b.safe());
}

static void check_shared_orders() {
  std::vector<Request> options;
  for (uint32_t mask = 0; mask < 4; ++mask)
    for (uint32_t pages = std::max(1, std::popcount(mask)); pages <= 3; ++pages)
      for (uint32_t limit = pages; limit <= 5; ++limit)
        options.push_back({mask, pages, limit});
  for (auto a : options)
    for (auto b : options)
      for (auto c : options) check_order(std::array{a, b, c}, 5);

  // Lanes 0..3 share A, lanes 2..5 share B. Enumerate all combinations
  // of 0..2 pages of outstanding growth and vary available headroom.
  for (uint32_t code = 0; code < 729; ++code) {
    std::array<Request,6> requests;
    uint32_t needs = code;
    for (size_t i = 0; i < requests.size(); ++i) {
      const uint32_t mask = i < 2 ? 1 : i < 4 ? 3 : 2;
      const uint32_t pages = 1 + std::popcount(mask);
      requests[i] = {mask, pages, pages + needs % 3};
      needs /= 3;
    }
    for (uint32_t capacity = 8; capacity <= 10; ++capacity) check_order(requests, capacity);
  }
}

static void check_publication() {
  const std::array<PageRef,2> ab{{{0, 7}, {1, 8}}}, ac{{{0, 7}, {2, 9}}};
  SharedPageBudget<3> b{6};
  assert(!b.commit_shared(0, ab));
  assert(b.reserve(0, 3, 5) && b.reserve(1, 2, 2));
  assert(b.commit_shared(0, ab) && b.physical_pages() == 5);
  assert(b.commit_shared(1, ab) && b.physical_pages() == 3);
  assert(b.reserve(1, 3, 5) && b.physical_pages() == 4);
  assert(b.marginal_pages(1, 3, ab) == 0 && b.marginal_pages(1, 3, ac) == 1);
  // The replacement fits now, but neither reader could reach its limit.
  assert(!b.commit_shared(1, ac) && !b.commit_shared(1, {}));
  assert(!b.reserve_shared(1, 4, 6, ac));
  assert(b.physical_pages() == 4 && b.logical_pages() == 6 && b.safe());
  assert(b.refcount(1) == 2 && b.refcount(2) == 0);
  assert(b.reserve(0, 4, 5) && !b.reserve(1, 4, 5));
  assert(b.physical_pages() == 5 && b.safe());
  assert(b.reserve(0, 5, 5));
  b.release(0);
  b.release(0); // cancellation cleanup is idempotent
  assert(b.physical_pages() == 3 && b.refcount(1) == 1);
  assert(b.commit_shared(1, ac) && !b.refcount(1) && b.refcount(2) == 1);
  assert(b.commit_shared(1, {}) && b.shared_saved_pages() == 0);
  assert(b.reserve(1, 5, 5) && b.safe());
  b.release(1);
  assert(!b.physical_pages() && !b.logical_pages() && b.safe());
}

static void check_provenance() {
  constexpr uint32_t boundary = 2 * NC_PAGE_SIZE;
  static_assert(immutable_page_count(0) == 0 && immutable_page_count(boundary) == 2);
  static_assert(immutable_page_count(boundary - 1) == 1); // pending shifted label
  static_assert(immutable_page_count(boundary + 1) == 2);
  struct Pool {
    struct Page { uint32_t pin = 0; uint64_t gen = 7, last_used = 0; };
    std::array<Page,5> phys_pages{};
    uint64_t page_clock = 0;
    uint32_t alloc_page() {
      for (uint32_t pid = 0; pid < phys_pages.size(); ++pid)
        if (!phys_pages[pid].pin) { ++phys_pages[pid].gen; return pid; }
      return UINT32_MAX;
    }
    void copy_page_tokens(uint32_t, uint32_t, uint32_t) { assert(false); }
  } pool;
  std::array<uint32_t,3> src{0, 1, 2};
  std::array<uint64_t,3> gens{7, 7, 7};
  assert(checkpoint_pages_valid(pool, src, gens, 3));
  assert(!checkpoint_pages_valid(pool, src, gens, 4));
  assert(!checkpoint_pages_valid(pool, src, std::span(gens).first(2), 2));
  src[2] = 5;
  assert(!checkpoint_pages_valid(pool, src, gens, 3));
  src[2] = 2;
  pool.phys_pages[2].gen += 1ull << 32;
  assert(checkpoint_pages_valid(pool, src, gens, 2));
  assert(!checkpoint_pages_valid(pool, src, gens, 3)); // stale copy source
  gens[2] = pool.phys_pages[2].gen;

  SharedPageBudget<3> b{5};
  const std::array<PageRef,2> old{{{0, 7}, {3, 7}}}, dup{{{0, 7}, {0, 7}}};
  const std::array<PageRef,1> recycled{{{0, 8}}}, invalid{{{5, 7}}};
  assert(b.reserve_shared(0, 3, 3, old) && b.reserve_shared(1, 3, 3, old));
  pool.phys_pages[0].pin = pool.phys_pages[3].pin = 2;
  assert(!b.reserve_shared(2, 1, 1, recycled));
  assert(!b.commit_shared(0, recycled) && !b.commit_shared(0, dup));
  assert(!b.commit_shared(0, invalid) && !b.reserve_shared(2, 1, 2, old));
  assert(!b.reserve(3, 1, 1) && !b.reserve(2, 2, 1) && !b.reserve(2, 1, 6));
  assert(b.marginal_pages(0, 3, dup) == UINT32_MAX);

  // Stage a remount without dropping old pins. Both writable pages need
  // copies, but only one scratch page is available. Undo the provisional
  // claim synchronously, before any other lane can spend the difference.
  const auto prefix = std::span(old).first(immutable_page_count(boundary - 1));
  assert(checkpoint_pages_valid(pool, src, gens, prefix.size()));
  assert(b.commit_shared(0, prefix) && b.physical_pages() == 5);
  std::vector<uint32_t> staged;
  assert(checkpoint_pages_valid(pool, src, gens, src.size()));
  assert(!mount_checkpoint_pages(pool, staged, src, boundary + 1, boundary - 1));
  assert(staged.empty() && pool.phys_pages[4].gen == 8);
  assert(b.commit_shared(0, old) && b.physical_pages() == 4 && b.safe());
  for (uint32_t i = 0; i < 5; ++i) {
    assert(pool.phys_pages[i].pin == (i == 0 || i == 3 ? 2u : 0u));
    assert(b.refcount(i) == pool.phys_pages[i].pin);
  }
  b.release(0);
  b.release(1);
  pool.phys_pages[0].pin = pool.phys_pages[3].pin = 0;
  assert(pool.alloc_page() == 0);
  assert(!checkpoint_pages_valid(pool, src, gens, 1));
  assert(b.reserve_shared(2, 1, 1, recycled) && b.safe());
}

int main() {
  check_siblings();
  check_shared_orders();
  check_publication();
  check_provenance();

  constexpr uint64_t MiB = 1ull << 20;
  assert(automatic_lanes(0, 42, 20) == 1);
  assert(automatic_lanes(4096*MiB, 3800*MiB, 64*MiB) == 1);
  assert(automatic_lanes(4096*MiB, 3584*MiB, 64*MiB) == 5);
  assert(automatic_lanes(8192*MiB, 3584*MiB, 64*MiB) == 8);

  assert(prefill_slice(1030, 1024, 256, 4096, 0) == 1030);
  assert(prefill_slice(1280, 1024, 256, 4096, 0) == 1280);
  assert(prefill_slice(1281, 1024, 256, 4096, 0) == 1024);
  assert(prefill_slice(1030, 1024, 0, 4096, 0) == 992);
  assert(prefill_slice(1030, 1024, 256, 1024, 0) == 1024);
  assert(prefill_slice(SIZE_MAX, 1024, 256, 4096, 0) == 1024);

  // 8194 tokens with a two-token tail at the solo prefill boundary.
  assert(prefill_slice(1026, 1024, 256, 4096, 7168) == 1024);
  assert(prefill_slice(1026, 1024, 256, 4096, 4096) == 1026);
  // Same prompt, different PFM. Only the 2048 build has a true two-row tail.
  assert(prefill_slice(258, 256, 0, 4096, 1792) == 224);
  assert(prefill_slice(258, 256, MAXM + 1, 4096, 1792) == 258);
  assert(prefill_slice(258, 256, MAXM + 1, 2048, 1792) == 256);
  assert(prefill_slice(3586, 4096, 0, 4096, 512) == 3584);
  assert(prefill_slice(0, 256, 0, 4096, 0) == 0);
  assert(prefill_fork(2048, 2050, 0, 0, 4096) == 2032);
  assert(prefill_fork(2048, 2050, 0, 0, 2048) == 2048);
  assert(prefill_fork(4095, 4098, 0, 0, 4096) == 4078);
  assert(prefill_fork(4097, 4098, 0, 0, 4096) == 4096);
  assert(prefill_fork(8194, 8195, 2049, 6145, 4096) == 8177);
  assert(prefill_fork(8194, 8195, 2049, 6145, 2048) == 8193);
  assert(prefill_fork(2048, 2050, 0, 2030, 4096) == 0);
  assert(prefill_fork(2048, 2048, 0, 0, 4096) == 0);
  for (size_t tile : {2048u, 2064u, 3072u, 4096u, 8192u}) {
    constexpr size_t warm = 257;
    for (size_t common = warm + 128; common < warm + 3 * tile; ++common)
      for (size_t tail : {1u, 2u, 16u, 17u, 18u, 19u, 128u, 8194u}) {
        const size_t end = common + tail;
        const size_t cut = prefill_fork(common, end, warm, warm, tile);
        assert(cut > warm && cut <= common && common - cut < 2 * (MAXM + 2));
        const size_t offset = (cut - warm) % tile;
        if (offset) {
          assert(offset >= MAXM + 2);
          assert(std::min(end - cut, tile - offset) >= MAXM + 2);
        }
      }
  }
  for (size_t maximum : {2048u, 2064u, 4096u, 8192u})
    for (size_t width : {64u, 65u, 127u, 240u, 255u, 256u, 257u, 1024u, 2048u, 4096u}) {
      if (width > maximum) continue;
      for (size_t spill : {0u, MAXM + 1, 256u}) {
        if (spill && width != (spill == 256 ? 1024 : 256)) continue;
        for (bool fold : {true, false})
          for (int peers = 0; peers < 3; ++peers) {
            for (size_t n = 1; n <= 2 * maximum + 32; ++n)
              check_slices(n, width, spill, maximum, fold, peers);
            check_slices(MAX_CTX - 1, width, spill, maximum, fold, peers);
          }
      }
    }

  // Same-tick cold prompts cannot both claim the last pages. Cancellation
  // immediately returns the grant, even if no prefill slice ran.
  PageBudget<3> b{10};
  assert(b.reserve(0, 6, 9));
  assert(!b.reserve(1, 5, 8));
  assert(!b.reserve(1, 4, 7));  // fits now but neither could finish
  b.release(0);
  assert(b.reserve(1, 5, 8));
  assert(b.reserve(2, 2, 10));  // total limits exceed capacity
  assert(!b.reserve(2, 3, 10));
  assert(b.reserve(1, 8, 8));
  b.release(1);
  assert(b.reserve(2, 10, 10));
  assert(!b.reserve(0, 1, 11));

  // Exhaustive small-pool oracle. Every accepted state has a finish order
  // and rejected growth leaves the previous grant intact.
  for (uint32_t a = 1; a <= 6; ++a)
  for (uint32_t x = a; x <= 6; ++x)
  for (uint32_t c = 1; c <= 6; ++c)
  for (uint32_t y = c; y <= 6; ++y)
  for (uint32_t d = 1; d <= 6; ++d)
  for (uint32_t z = d; z <= 6; ++z) {
    PageBudget<3> p{6};
    assert(p.reserve(0, a, x));
    if (!p.reserve(1, c, y)) { assert(x+c > 6 && y+a > 6); continue; }
    auto safe = [&](uint32_t g) {
      return (x+c+g <= 6 && (y+g <= 6 || z+c <= 6))
          || (y+a+g <= 6 && (x+g <= 6 || z+a <= 6))
          || (z+a+c <= 6 && (x+c <= 6 || y+a <= 6));
    };
    assert(p.reserve(2, d, z) == safe(d));
    if (!safe(d)) continue;
    assert(p.reserve(2, z, z) == safe(z));
    assert(p.claims[2].granted == (safe(z) ? z : d));
    assert(p.reserve(0, x, x) || p.reserve(1, y, y) || p.reserve(2, z, z));
  }
}
