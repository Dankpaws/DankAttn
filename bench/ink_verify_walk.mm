// Follow DSpark's actual lookup, draft and acceptance decisions. Time a pair
// of verifies at the very same prefix before committing exactly one result.
// build/ink_verify_walk <pack> <ids.bin> <prefix> <tokens>  (greedy KV8)
#include "../engine/inkling2/inkling2.h"
#include "../engine/lookup.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 5) return 2;
  @autoreleasepool {
    const uint32_t n = atoi(argv[3]), count = atoi(argv[4]);
    if (n < 32768 || n > 524288 || count < 2 || count > 4096) return 3;
    std::vector<uint32_t> hist(n);
    std::ifstream f(argv[2], std::ios::binary);
    if (!f.read((char*)hist.data(), n * 4)) return 4;
    ink2::Model m;
    m.load(argv[1], n + count + 128, 0, true);
    if (!m.has_mtp || !m.p_attn_verify_global || m.verify_kv_rows != 2) return 5;
    uint32_t anchor = 0;
    const uint32_t threshold = m.verify_kv_min;
    while (m.pos < n) @autoreleasepool {
      const uint32_t width = std::min(ink2::MP, n - m.pos);
      anchor = m.step({hist.begin() + m.pos, hist.begin() + m.pos + width}).back();
      m.mtp_commit(width);
    }
    dankattn::lookup::Lookup lk;
    uint32_t pending = 0, round = 0;
    using Clock = std::chrono::steady_clock;
    auto ms = [](Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); };
    puts("round,pos,width,accepted,look_only,order,draft_wall_ms,stock_ms,pair_ms,stock_gpu_ms,pair_gpu_ms");
    while (hist.size() - n < count - 1) @autoreleasepool {
      const auto start = Clock::now();
      const uint32_t p = m.pos;
      if (p != hist.size()) return 6;
      const uint32_t cap = ink2::MAXM - 1u;
      auto lp = ink2::lookup_prepare(lk, hist, anchor, cap, true);
      std::vector<uint32_t> raw;
      std::vector<float> probs;
      double dt = 0;
      if (lp.lk_only) { if (pending) m.mtp_commit(pending, &dt); }
      else raw = m.draft(anchor, 7, &probs, &dt, pending);
      auto drafts = ink2::lookup_merge(lk, hist, lp, raw, probs, cap, .50f, m.big_gpu, 1u);
      std::vector<uint32_t> in{anchor}, out[2];
      in.insert(in.end(), drafts.begin(), drafts.end());
      double wall[2], gpu[2];
      const uint32_t width = uint32_t(in.size()), first = round & 1u;
      const double draft = ms(start);
      for (uint32_t j = 0; j < 2; j++) {
        const uint32_t arm = first ^ j;
        m.verify_kv_min = arm ? threshold : UINT32_MAX;
        const auto t = Clock::now();
        out[arm] = m.step(in, &gpu[arm]);
        wall[arm] = ms(t);
        if (j == 0) m.rollback(0, width);
      }
      if (out[0] != out[1] || out[0].size() != width) return 7;
      uint32_t a = 0;
      while (a < drafts.size() && out[0][a] == drafts[a]) a++;
      ink2::lookup_update(lk, lp, a);
      pending = a + 1;
      m.rollback(pending, width);
      hist.insert(hist.end(), in.begin(), in.begin() + pending);
      anchor = out[0][a];
      printf("%u,%u,%u,%u,%d,%u,%.6f,%.6f,%.6f,%.6f,%.6f\n",
             round, p, width, a, lp.lk_only, first, draft, wall[0], wall[1], gpu[0], gpu[1]);
      fflush(stdout);
      round++;
    }
  }
}
