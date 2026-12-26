// Metal GPU regression test for attn_rows_pf4_tg_mma with block IDs > 65535 (p0 >= 300000).
// Verifies 20-bit ublk_id/ublk_hi pack/unpack, parallel (pf_fast=1) and serial (pf_fast=0)
// 4-way merges, and high-block tail deduplication against both an f64 CPU reference and
// attn_rows_pf2_mma. Aliased mod-65536 low blocks are poisoned with opposite-sign values so
// any 16-bit truncation fails loudly.
//
// Build & run on Apple Silicon from repo root:
//   clang++ -std=c++20 -fobjc-arc -O2 -Wno-deprecated-declarations \
//     bench/test_pf4_ublk.mm -framework Metal -framework Foundation -o build/test_pf4_ublk
//   ./build/test_pf4_ublk
#include "../engine/mtl.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct AttnArgs {
  uint32_t M, split, N, nh, nkv, hd, inh, ihd, rot, p0, ratio, cap, budget, row0, kv8, skeys;
};

static inline uint32_t vperm(uint32_t d) { return (d & ~31u) + (d & 7u) * 4u + ((d >> 3) & 3u); }

static inline uint32_t frag_off(uint32_t m, uint32_t k, uint32_t K) {
  const uint32_t kk = k & 31u, mm = m & 15u;
  const uint32_t l = ((kk >> 2) & 1u) | ((mm & 3u) << 1) | (((kk >> 3) & 1u) << 3) | (((mm >> 2) & 1u) << 4);
  const uint32_t i = (kk & 3u) | ((mm >> 3) << 2) | ((kk >> 4) << 3);
  return ((m >> 4) * (K >> 5) + (k >> 5)) * 512u + l * 16u + i;
}

static inline float bf16_to_f32(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static inline double sigm_f64(double x) { return 1.0 / (1.0 + exp(-x)); }

struct Kv8Host {
  int8_t* k8;
  __fp16* ksc;
  int8_t* v8;
  __fp16* vsc;
  uint32_t nkv, hd;

  void write_token(uint32_t tok, uint32_t kvh, const float* k_in, const float* v_in) {
    const size_t base = (size_t(tok) * nkv + kvh) * hd;
    const size_t sbase = (size_t(tok) * nkv + kvh) * (hd / 32u);
    for (uint32_t g = 0; g < hd / 32u; g++) {
      float km = 0.0f, vm = 0.0f;
      for (uint32_t i = 0; i < 32u; i++) {
        km = std::max(km, fabsf(k_in[g * 32u + i]));
        vm = std::max(vm, fabsf(v_in[g * 32u + i]));
      }
      const __fp16 ks = __fp16(km > 0.0f ? km / 127.0f : 1.0f);
      const __fp16 vs = __fp16(vm > 0.0f ? vm / 127.0f : 1.0f);
      ksc[sbase + g] = ks;
      vsc[sbase + g] = vs;
      const float ksf = float(ks), vsf = float(vs);
      for (uint32_t i = 0; i < 32u; i++) {
        const uint32_t d = g * 32u + i;
        k8[base + d] = int8_t(std::clamp(std::lround(k_in[d] / ksf), -127l, 127l));
        v8[base + vperm(d)] = int8_t(std::clamp(std::lround(v_in[d] / vsf), -127l, 127l));
      }
    }
  }

  float read_k(uint32_t tok, uint32_t kvh, uint32_t d) const {
    const size_t base = (size_t(tok) * nkv + kvh) * hd;
    const size_t sbase = (size_t(tok) * nkv + kvh) * (hd / 32u);
    return float(k8[base + d]) * float(ksc[sbase + (d >> 5)]);
  }

  float read_v(uint32_t tok, uint32_t kvh, uint32_t d) const {
    const size_t base = (size_t(tok) * nkv + kvh) * hd;
    const size_t sbase = (size_t(tok) * nkv + kvh) * (hd / 32u);
    return float(v8[base + vperm(d)]) * float(vsc[sbase + (d >> 5)]);
  }
};

}  // namespace

int main() {
  @autoreleasepool {
    constexpr uint32_t NH = 8, NKV = 1, HD = 256, RATIO = 4, BUDGET = 256, KMAX = BUDGET / RATIO;
    constexpr uint32_t CAP = 300016;  // > 262144 (block IDs up to 75003 > 65535)

    mtl::Ctx C;
    std::string at = mtl::slurp("engine/kernels/attn.metal");
    id<MTLComputePipelineState> p_pf4 = C.pipe(at, "attn_rows_pf4_tg_mma");
    id<MTLComputePipelineState> p_pf2 = C.pipe(at, "attn_rows_pf2_mma");

    const NSUInteger tg_bytes = p_pf4.staticThreadgroupMemoryLength;
    printf("attn_rows_pf4_tg_mma staticThreadgroupMemoryLength = %lu B (limit 32768 B)\n",
           (unsigned long)tg_bytes);
    if (tg_bytes > 32768) {
      fprintf(stderr, "FAIL: TG memory %lu > 32768\n", (unsigned long)tg_bytes);
      return 1;
    }

    const size_t kv_bytes = size_t(CAP) * NKV * HD + size_t(CAP) * NKV * (HD / 32u) * sizeof(__fp16);
    id<MTLBuffer> bK = C.buf(kv_bytes);
    id<MTLBuffer> bV = C.buf(kv_bytes);
    memset(bK.contents, 0, kv_bytes);
    memset(bV.contents, 0, kv_bytes);

    Kv8Host kv{
        (int8_t*)bK.contents,
        (__fp16*)((int8_t*)bK.contents + size_t(CAP) * NKV * HD),
        (int8_t*)bV.contents,
        (__fp16*)((int8_t*)bV.contents + size_t(CAP) * NKV * HD),
        NKV, HD,
    };

    // High blocks (> 65535) and low blocks (< 65536).
    const std::vector<uint32_t> high_blocks = {
        65536u, 65537u, 65540u, 66000u, 70000u, 72345u, 74990u, 74997u, 74998u, 74999u, 75000u, 75001u, 75002u
    };
    const std::vector<uint32_t> low_blocks = {10u, 25u, 100u, 1000u, 65534u, 65535u};

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> tk(HD), tv(HD);

    auto fill_block = [&](uint32_t b, float v_bias) {
      for (uint32_t o = 0; o < 4u; o++) {
        const uint32_t tok = (b << 2) | o;
        if (tok >= CAP) continue;
        for (uint32_t d = 0; d < HD; d++) {
          tk[d] = nd(rng) * 0.5f;
          tv[d] = nd(rng) * 0.5f + v_bias;
        }
        kv.write_token(tok, 0, tk.data(), tv.data());
      }
    };

    // Fill legitimate high blocks with +1.5 V bias, and poison their mod-65536 aliases with -3.0 V bias!
    for (uint32_t b : low_blocks) fill_block(b, 0.25f);
    for (uint32_t b : high_blocks) {
      fill_block(b, 1.5f);
      const uint32_t alias = b & 0xFFFFu;
      bool in_low = std::find(low_blocks.begin(), low_blocks.end(), alias) != low_blocks.end();
      if (!in_low) fill_block(alias, -3.0f);
    }

    int failures = 0;
    for (uint32_t p0 : {300000u, 300001u, 300002u, 300003u}) {
      for (uint32_t M : {8u, 5u}) {
        // Build Q, gate, sel, nsel.
        std::vector<float> q(size_t(M) * NH * HD), gate(size_t(M) * NH * HD);
        for (auto& x : q) x = nd(rng) * 0.5f;
        for (auto& x : gate) x = nd(rng) * 0.5f;

        std::vector<uint32_t> sel(size_t(M) * KMAX, 0u);
        std::vector<uint32_t> nsel(M, 0u);
        for (uint32_t r = 0; r < M; r++) {
          const uint32_t pos = p0 + r;
          const uint32_t n_complete = (pos + 1u) >> 2;
          std::vector<uint32_t> row_blks;
          // Mix low and high blocks, with row-dependent subsets to exercise masks 1..15 and tail overlap.
          for (size_t i = 0; i < low_blocks.size(); i++) {
            if (((i + r) % 3u) != 0u && low_blocks[i] < n_complete) row_blks.push_back(low_blocks[i]);
          }
          for (size_t i = 0; i < high_blocks.size(); i++) {
            if (((i + r) % 2u) == 0u || i >= high_blocks.size() - 3u) {
              if (high_blocks[i] < n_complete) row_blks.push_back(high_blocks[i]);
            }
          }
          // Always include n_complete - 1 to exercise b_start overlap when pos[r] crosses a 4-tok boundary.
          if (n_complete > 0u) row_blks.push_back(n_complete - 1u);
          std::sort(row_blks.begin(), row_blks.end());
          row_blks.erase(std::unique(row_blks.begin(), row_blks.end()), row_blks.end());
          nsel[r] = uint32_t(row_blks.size());
          for (uint32_t i = 0; i < nsel[r]; i++) sel[size_t(r) * KMAX + i] = row_blks[i];
        }

        // Exact f64 CPU reference from dequantized KV8.
        std::vector<double> ref(size_t(M) * NH * HD, 0.0);
        const double inv_sqrt_hd = 1.0 / sqrt(double(HD));
        for (uint32_t r = 0; r < M; r++) {
          const uint32_t pos = p0 + r;
          const uint32_t tail0 = (pos + 1u) & ~3u;
          std::vector<uint32_t> toks;
          for (uint32_t i = 0; i < nsel[r]; i++) {
            const uint32_t b = sel[size_t(r) * KMAX + i];
            for (uint32_t o = 0; o < 4u; o++) toks.push_back((b << 2) | o);
          }
          for (uint32_t t = tail0; t <= pos; t++) toks.push_back(t);

          for (uint32_t h = 0; h < NH; h++) {
            std::vector<double> s(toks.size());
            double mx = -1e300;
            for (size_t j = 0; j < toks.size(); j++) {
              double dot = 0.0;
              for (uint32_t d = 0; d < HD; d++) {
                dot += double(q[(size_t(r) * NH + h) * HD + d]) * double(kv.read_k(toks[j], 0, d));
              }
              s[j] = dot * inv_sqrt_hd;
              mx = std::max(mx, s[j]);
            }
            double L = 0.0;
            for (auto& x : s) { x = exp(x - mx); L += x; }
            for (uint32_t d = 0; d < HD; d++) {
              double o = 0.0;
              for (size_t j = 0; j < toks.size(); j++) o += s[j] * double(kv.read_v(toks[j], 0, d));
              ref[(size_t(r) * NH + h) * HD + d] = (o / L) * sigm_f64(double(gate[(size_t(r) * NH + h) * HD + d]));
            }
          }
        }

        const uint32_t M_pad = ((M + 15u) / 16u) * 16u;
        const size_t of_bytes = size_t(M_pad) * NH * HD * sizeof(uint16_t);
        id<MTLBuffer> bq = C.buf(q.size() * sizeof(float));
        id<MTLBuffer> bg = C.buf(gate.size() * sizeof(float));
        id<MTLBuffer> bsel = C.buf(sel.size() * sizeof(uint32_t));
        id<MTLBuffer> bns = C.buf(nsel.size() * sizeof(uint32_t));
        id<MTLBuffer> bof4 = C.buf(of_bytes);
        id<MTLBuffer> bof2 = C.buf(of_bytes);
        memcpy(bq.contents, q.data(), q.size() * sizeof(float));
        memcpy(bg.contents, gate.data(), gate.size() * sizeof(float));
        memcpy(bsel.contents, sel.data(), sel.size() * sizeof(uint32_t));
        memcpy(bns.contents, nsel.data(), nsel.size() * sizeof(uint32_t));

        AttnArgs a{M, 1, 0, NH, NKV, HD, 4, 128, 64, p0, RATIO, CAP, BUDGET, 0, 1, 0};

        for (uint32_t pf_fast : {0u, 1u}) {
          auto run_kernel = [&](id<MTLComputePipelineState> pipe, id<MTLBuffer> bof, bool is_pf4) {
            memset(bof.contents, 0, of_bytes);
            id<MTLCommandBuffer> cb = [C.q commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pipe];
            [e setBuffer:bq offset:0 atIndex:0];
            [e setBuffer:bg offset:0 atIndex:1];
            [e setBuffer:bK offset:0 atIndex:2];
            [e setBuffer:bV offset:0 atIndex:3];
            [e setBuffer:bsel offset:0 atIndex:4];
            [e setBuffer:bns offset:0 atIndex:5];
            [e setBuffer:bof offset:0 atIndex:6];
            [e setBytes:&a length:sizeof(a) atIndex:7];
            [e setBytes:&pf_fast length:sizeof(pf_fast) atIndex:8];
            [e dispatchThreadgroups:MTLSizeMake(is_pf4 ? ((M + 3u) / 4u) : ((M + 1u) / 2u), NKV, 1)
              threadsPerThreadgroup:MTLSizeMake(is_pf4 ? 256 : 128, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
          };

          run_kernel(p_pf4, bof4, true);
          run_kernel(p_pf2, bof2, false);

          const uint16_t* out4 = (const uint16_t*)bof4.contents;
          const uint16_t* out2 = (const uint16_t*)bof2.contents;
          double max_rel_ref = 0.0, max_abs_pf2 = 0.0;
          for (uint32_t r = 0; r < M; r++) {
            for (uint32_t h = 0; h < NH; h++) {
              double en = 0.0, rn = 0.0;
              for (uint32_t d = 0; d < HD; d++) {
                const uint32_t fo = frag_off(r, h * HD + d, NH * HD);
                const double y4 = double(bf16_to_f32(out4[fo]));
                const double y2 = double(bf16_to_f32(out2[fo]));
                const double yr = ref[(size_t(r) * NH + h) * HD + d];
                en += (y4 - yr) * (y4 - yr);
                rn += yr * yr;
                max_abs_pf2 = std::max(max_abs_pf2, fabs(y4 - y2));
              }
              max_rel_ref = std::max(max_rel_ref, sqrt(en / std::max(rn, 1e-12)));
            }
          }
          const bool ok = (max_rel_ref < 2e-2) && (max_abs_pf2 < 5e-2);
          printf("p0=%u M=%u pf_fast=%u  max_rel_vs_f64=%.4g  max_abs_vs_pf2=%.4g  %s\n",
                 p0, M, pf_fast, max_rel_ref, max_abs_pf2, ok ? "PASS" : "FAIL");
          if (!ok) failures++;
        }
      }
    }

    if (failures > 0) {
      fprintf(stderr, "FAILED (%d cases)\n", failures);
      return 1;
    }
    puts("ALL pf4_tg_mma >65535 block-ID Metal tests PASSED");
    return 0;
  }
}
