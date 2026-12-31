#include "hy4/prefill.h"
#include <cassert>
#include <cstdlib>

using hy4::mixed_prefill_chunk;

int main() {
  unsetenv("DANKATTN_PF_DEC_CHUNK");
  unsetenv("HY4_PF_DEC_CHUNK");
  unsetenv("HY4_PF_DEC_ADAPTIVE");
  unsetenv("HY4_PF_DEC_MIN");
  setenv("HY4_PF_TAIL", "1", 1);
  const hy4::Config baseline;
  assert(!baseline.pf_dec_explicit && !baseline.pf_dec_adaptive);
  assert(baseline.pf_dec_chunk == 256 && baseline.pf_dec_min == 256);
  for (unsigned lanes = 0; lanes <= 15; ++lanes)
    for (auto mr : {16u, 96u, 256u, 1024u, 2048u})
      assert(mixed_prefill_chunk(baseline, mr, 4096, lanes) ==
             (!lanes ? mr : std::min(mr, lanes == 1 ? 256u : 128u)));

  for (auto cap : {256u, 512u, 1024u, 2048u}) {
    setenv("HY4_PF_DEC_CHUNK", std::to_string(cap).c_str(), 1);
    hy4::Config c;
    assert(c.pf_dec_explicit && c.pf_dec_chunk == cap);
    for (bool adaptive : {false, true}) {
      c.pf_dec_adaptive = adaptive;
      for (auto lanes : {0u, 1u, 2u, 3u, 4u, 15u}) {
        for (auto left : {0u, 16u, 511u, 512u, 513u, 1024u, 2047u, 2048u, 8192u}) {
          uint32_t want = cap;
          if (adaptive && (lanes >= 4 || left <= 512)) want = 256;
          else if (adaptive && left < 2048) want = std::min(512u, cap);
          for (auto mr : {16u, 32u, 384u, 1024u, 2048u})
            assert(mixed_prefill_chunk(c, mr, left, lanes) == (lanes ? std::min(mr, want) : mr));
        }
        // Recompute after every step, including crossings of both adaptive
        // thresholds, 128-token pages and 1024-token scalar-tail boundaries.
        for (size_t total = 1; total <= 4113; ++total) {
          const size_t tail = hy4::scalar_tail(total);
          for (size_t left = total; left;) {
            const auto budget = mixed_prefill_chunk(c, 2048, left, lanes);
            const auto n = hy4::prefill_count(total, left, budget);
            assert(n && n <= budget && n <= left);
            if (left > tail) assert(n > hy4::MAXM && left - n >= tail);
            else assert(n == tail);
            left -= n;
          }
        }
      }
    }
  }

  setenv("DANKATTN_PF_DEC_CHUNK", "1031", 1);
  setenv("HY4_PF_DEC_ADAPTIVE", "1", 1);
  setenv("HY4_PF_DEC_MIN", "512", 1);
  hy4::Config c;
  assert(c.pf_dec_adaptive && c.pf_dec_min == 512 && c.pf_dec_chunk == 1031);
  assert(mixed_prefill_chunk(c, 2048, 2048, 3) == 1024);
  assert(mixed_prefill_chunk(c, 2048, 2048, 4) == 512);
  assert(mixed_prefill_chunk(c, 2048, 512, 1) == 512);
  c.pf_dec_min = 257;
  assert(mixed_prefill_chunk(c, 2048, 512, 1) == 272);
  c.pf_dec_min = 4096;
  assert(mixed_prefill_chunk(c, 2048, 512, 1) == 1024);
  // A 32-page write pool with 16-token pages, starting at offset 7.
  assert(mixed_prefill_chunk(c, 2048, 4096, 2, 512 - 7) == 496);
  for (auto tiny : {0u, 16u, 17u, 31u}) {
    c.pf_dec_chunk = tiny;
    assert(mixed_prefill_chunk(c, 1024, 4096, 1) == hy4::MAXM + 1);
    assert(mixed_prefill_chunk(c, 16, 4096, 1) == hy4::MAXM);
  }
}
