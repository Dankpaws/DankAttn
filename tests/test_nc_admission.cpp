#include "nemochonk/admission.h"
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

int main() {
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
