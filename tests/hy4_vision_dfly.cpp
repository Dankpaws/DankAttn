#include "hy4/prefill.h"
#include <cassert>
#include <cstdlib>

int main() {
  unsetenv("HY4_VISION_DFLY");
  unsetenv("HY4_VISION_DRAFT");
  unsetenv("HY4_VISION_M4");
  setenv("DANKATTN_TOL", "0", 1);
  setenv("HY4_TOL", "0", 1);
  assert(!hy4::Config{}.allow_dfly21(true, true, true));
  assert(!hy4::Config{}.allow_dfly21(true, false, false));

  // Preserve old launches, and let the new kill switch override them.
  setenv("HY4_VISION_DRAFT", "1", 1);
  assert(!hy4::Config{}.allow_dfly21(true, true, true));
  setenv("HY4_VISION_M4", "1", 1);
  assert(hy4::Config{}.allow_dfly21(true, true, true));
  setenv("HY4_VISION_DFLY", "0", 1);
  assert(!hy4::Config{}.allow_dfly21(true, true, true));
  unsetenv("HY4_VISION_DRAFT");
  unsetenv("HY4_VISION_M4");

  setenv("HY4_VISION_DFLY", "1", 1);
  hy4::Config c;
  assert(c.allow_dfly21(true, true, true));
  assert(!c.allow_dfly21(true, true, false));
  assert(c.allow_dfly21(true, false, false));  // all Metal 3
  setenv("HY4_VISION_M4", "0", 1);
  assert(!hy4::Config{}.allow_dfly21(true, true, true));
  for (bool m4 : {false, true})
    for (bool resident : {false, true})
      for (bool staging : {false, true})
        for (bool opt_in : {false, true}) {
          c.vision_m4 = staging;
          c.vision_dfly = opt_in;
          // The image lane must never disable the neighboring text lane.
          assert(c.allow_dfly21(false, m4, resident));
          const bool prefill_m4 = c.stage_vision_m4(m4, resident);
          assert(c.allow_dfly21(true, m4, resident) == (opt_in && prefill_m4 == m4));
        }
  c.tol = 0.1f;
  assert(!c.allow_dfly21(true, true, true));

  setenv("HY4_CANONICAL", "1", 1);
  setenv("HY4_FRESH_PROMPTS", "1", 1);
  setenv("HY4_PF_TAIL", "1", 1);
  setenv("HY4_PF_SUFFIX", "1", 1);
  assert(hy4::canonical_vision_rows(false));
  assert(hy4::canonical_vision_rows(true));
  assert(hy4::prefill_count(100, 100, 96) == 83);
  assert(hy4::prefill_count(100, 17, 96) == 17);
  assert(hy4::prefill_count(100, 100, 192) == 100);
  for (size_t total = 1024; total <= 1041; ++total) {
    const size_t tail = total <= 1040 ? total - 1024 : 0;
    for (size_t left = total; left;) {
      const auto n = hy4::prefill_count(total, left, 96);
      assert(n && n <= left && n <= 96);
      if (left > tail) assert(n > hy4::MAXM && left - n >= tail);
      else assert(n == tail);
      left -= n;
    }
  }
}
