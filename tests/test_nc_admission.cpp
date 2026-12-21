#include "nemochonk/admission.h"
#include <cassert>

using namespace nemochonk;

int main() {
  constexpr uint64_t MiB = 1ull << 20;
  assert(automatic_lanes(0, 42, 20) == 1);
  assert(automatic_lanes(4096*MiB, 3800*MiB, 64*MiB) == 1);
  assert(automatic_lanes(4096*MiB, 3584*MiB, 64*MiB) == 5);
  assert(automatic_lanes(8192*MiB, 3584*MiB, 64*MiB) == 8);

  assert(prefill_slice(1030, 1024, 256, 4096, 0) == 1030);
  assert(prefill_slice(1280, 1024, 256, 4096, 0) == 1280);
  assert(prefill_slice(1281, 1024, 256, 4096, 0) == 1024);
  assert(prefill_slice(1030, 1024, 0, 4096, 0) == 1024);
  assert(prefill_slice(1030, 1024, 256, 1024, 0) == 1024);
  assert(prefill_slice(SIZE_MAX, 1024, 256, 4096, 0) == 1024);

  // 8194 tokens with a two-token tail at the solo prefill boundary.
  assert(prefill_slice(1026, 1024, 256, 4096, 7168) == 1024);
  assert(prefill_slice(1026, 1024, 256, 4096, 4096) == 1026);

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
