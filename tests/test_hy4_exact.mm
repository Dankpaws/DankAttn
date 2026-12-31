// xcrun clang++ -O2 -std=c++20 -fobjc-arc -framework Metal -framework Foundation tests/test_hy4_exact.mm -o build/test_hy4_exact
#define DANKATTN_MTL4_IMPL 1
#include "../engine/hy4/exact.h"
#include <bit>
#include <cmath>
#include <random>

int main() {
  @autoreleasepool {
    mtl::Ctx c;
    hy4::ExactBatch batch;
    dankattn::GpuSampler scalar;
    constexpr uint32_t M = 16;
    using Ids = hy4::ExactBatch::Ids;
    std::mt19937 rng(1285276);
    std::uniform_real_distribution<float> u(-17.5f, 3.0f);
    unsigned count = 0;
    auto bits = [](float f) { return std::bit_cast<uint32_t>(f); };
    for (uint32_t V : {1, 31, 32, 113, 120832, 120833, 8195, 1024}) {
      constexpr size_t off = 2048;
      auto buf = c.buf(off + size_t(M) * V * 4);
      for (uint32_t j = 0; j < 16; ++j) {
        @autoreleasepool {
          const bool mask = j % 4 != 2;
          const bool lp = j % 5 != 1;
          const uint32_t top = lp ? (j % 3 == 0 ? 20 : j) : 0;
          const float t[] = {0.0f, 0.9f, 1.75f, 0.01f};
          dankattn::GpuSampler::Args a{V, 0, lp, top, t[j % 4],
              j & 1 ? 0.915f : 1.0f, j & 4 ? 64u : 0u, j & 8 ? 0.025f : 0.0f,
              uint32_t(rng()), uint32_t(rng()), uint32_t(rng()), UINT32_MAX};
          Ids first;
          std::vector<Ids> next(M-1);
          for (uint32_t r = 0; r < M; ++r) {
            float* l = (float*)((uint8_t*)buf.contents + off) + size_t(r) * V;
            auto& ids = r ? next[r-1] : first;
            for (uint32_t i = 0; i < V; ++i) {
              l[i] = r == 2 ? -INFINITY : (r == 4 && !i) ? NAN
                    : r == 5 ? 0.0f : r == 6 ? float(i % 11) : u(rng);
              if (r % 4 == 0 || (r % 4 == 2 && (i & 1)) ||
                  (r % 4 == 3 && (i % 191 == 0 || i == V-1))) ids.push_back(i);
            }
            if ((j & 2) && r == 1) ids = first;
            if ((j & 4) && r == 7) ids = next[r-2];
            if ((j & 4) && r == 8) {
              ids = next[r-2];
              if (!ids.empty()) ids.back() = V; // same length, one changed ID
            }
            if (r == 9) ids = {V};
          }
          dankattn::proto::PackedMask packed{&first, {}};
          if (j & 1) {
            packed.words.resize((V+31) / 32);
            for (auto i : first) packed.words[i>>5] |= 1u << (i&31);
          }
          const auto* out = batch.run(c, nullptr, buf, off, M, a, mask ? &first : nullptr, next, &packed);
          const uint64_t seed = uint64_t(a.s1) << 32 | a.s0;
          for (uint32_t r = 0; r < M; ++r) {
            float score = 0;
            std::vector<std::pair<uint32_t,float>> tops;
            const auto* ids = !mask ? nullptr : r ? &next[r-1] : &first;
            const auto want = scalar.sample(c, buf, off + size_t(r) * V * 4, V, ids,
                a.temp, a.top_p, a.top_k, a.min_p, seed, a.pos+r, lp, top, score, tops);
            const auto& got = out[r];
            bool ok = want == got.chosen && tops.size() == got.n_top && bits(score) == bits(got.chosen_lp);
            for (uint32_t k = 0; ok && k < tops.size(); ++k)
              ok = tops[k].first == got.top_ids[k] && bits(tops[k].second) == bits(got.top_lps[k]);
            if (!ok) {
              fprintf(stderr, "V=%u j=%u r=%u tok=%u/%u top=%zu/%u lp=%08x/%08x\n",
                      V,j,r,want,got.chosen,tops.size(),got.n_top,bits(score),bits(got.chosen_lp));
              return 1;
            }
            ++count;
          }
        }
      }
    }
    printf("exact controls comparisons %u passed\n",count);
  }
}
