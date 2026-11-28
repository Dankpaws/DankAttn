// Head-to-head MoE verify fan-out benchmark on Apple Silicon Metal 4:
//   Baseline: mm2 GROUPED for all active experts (current DankAttn behavior: 16x32 padded matmul2d even for M_e == 1)
//   Hybrid:   Count-binned dispatch -> M_e == 1 experts run batched mm1 SIMD matvec, M_e >= 2 experts run mm2 GROUPED
// Simulates Hy4's 512-expert top-16 W4-g64 MoE (K=1536, N=3072) across M = 1, 4, 6, 8, 16 diverse tokens.
// Build: clang++ -std=c++20 -fobjc-arc -O2 bench/moe_hybrid_bench.mm -framework Metal -framework Foundation -o build/moe_hybrid_bench
#include "../engine/mtl.h"
#include "../engine/mm_args.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

static inline uint32_t frag_off(uint32_t m, uint32_t k, uint32_t K) {
  const uint32_t kk = k & 31, mm = m & 15;
  const uint32_t l = ((kk >> 2) & 1) | ((mm & 3) << 1) | (((kk >> 3) & 1) << 3) | (((mm >> 2) & 1) << 4);
  const uint32_t i = (kk & 3) | ((mm >> 3) << 2) | ((kk >> 4) << 3);
  return ((m >> 4) * (K >> 5) + (k >> 5)) * 512 + l * 16 + i;
}

// Batched mm1 kernel for M_e == 1 experts where each expert z reads row `row_of[z]` of X (shared bf16 frags)
// and writes output to slot z's row `row_of[z]` in Y. Zero 16x32 padding, zero mmpart!
static const char* kMm1M1Src = R"(
#include <metal_stdlib>
using namespace metal;

struct HybArgs {
  uint N, K, wstride, sstride, ystride, sgs;
};

kernel void moe_mm1_single(device const uint4* W [[buffer(0)]],
                           device const half* S [[buffer(1)]],
                           device const bfloat* Xbf [[buffer(2)]],
                           device float* Y [[buffer(3)]],
                           device const uint* experts [[buffer(4)]],
                           device const uint* rows [[buffer(5)]],
                           device const uint* out_slots [[buffer(6)]],
                           constant HybArgs& a [[buffer(7)]],
                           uint3 tg [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort l [[thread_index_in_simdgroup]],
                           ushort sgs_tg [[simdgroups_per_threadgroup]]) {
  threadgroup float sh[32][32];
  const uint nft = sgs_tg / a.sgs;
  const uint fi = sg / a.sgs;
  const uint sl = sg % a.sgs;
  const uint nf = tg.x * nft + fi;
  const uint z = tg.z;
  const uint exp_id = experts[z];
  const uint row = rows[z];
  const uint oslot = out_slots[z];

  W += size_t(exp_id) * a.wstride;
  S += size_t(exp_id) * a.sstride;
  Y += size_t(oslot) * a.ystride + size_t(row) * a.N;

  constexpr uint GS = 64u, KPG = 2u;
  const uint KS = a.K / 32u, G = a.K / GS;
  const uint gper = G / a.sgs;
  const uint g0 = sl * gper;
  const uint ks0 = g0 * KPG;

  const ushort n_base = ((l >> 1) & 3u) + 4u * (l >> 4);
  const ushort l_x = (l & 1u) | ((row & 3u) << 1) | (l & 8u) | (((row >> 2) & 1u) << 4);
  const uint x_row_off = (row >> 3) * 4u;  // +4 inside lane's 16-elem frag if row >= 8

  device const uint4* Wp = W + size_t(nf) * KS * 32u + l;
  device const half* Sp = S + size_t(nf) * G * 32u;

  auto dec4_lo = [](uint w) -> float4 {
    return float4(int(w & 15u) - 8, int((w >> 8) & 15u) - 8, int((w >> 16) & 15u) - 8, int((w >> 24) & 15u) - 8);
  };
  auto dec4_hi = [](uint w) -> float4 {
    return float4(int((w >> 4) & 15u) - 8, int((w >> 12) & 15u) - 8, int((w >> 20) & 15u) - 8, int((w >> 28) & 15u) - 8);
  };

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  if (gper > 0u) {
    uint4 v0 = Wp[size_t(ks0) * 32u];
    const uint ks_end = ks0 + gper * KPG;
    for (uint g = 0; g < gper; g++) {
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      const uint ks_g = ks0 + g * KPG;
      device const half* sp = Sp + (g0 + g) * 32u;
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma clang loop unroll(full)
      for (uint u = 0; u < KPG; u++) {
        const uint ks = ks_g + u;
        uint4 nv0;
        if (ks + 1u < ks_end) nv0 = Wp[size_t(ks + 1u) * 32u];
        if (u == KPG - 1u) {
          s0 = float(sp[n_base + 0u]); s1 = float(sp[n_base + 8u]);
          s2 = float(sp[n_base + 16u]); s3 = float(sp[n_base + 24u]);
        }
        device const bfloat* xp = Xbf + size_t(ks) * 512u + l_x * 16u + x_row_off;
        const float4 x0 = float4(*(device const bfloat4*)(xp));
        const float4 x1 = float4(*(device const bfloat4*)(xp + 8u));
        c0 += dot(dec4_lo(v0.x), x0) + dot(dec4_lo(v0.z), x1);
        c1 += dot(dec4_hi(v0.x), x0) + dot(dec4_hi(v0.z), x1);
        c2 += dot(dec4_lo(v0.y), x0) + dot(dec4_lo(v0.w), x1);
        c3 += dot(dec4_hi(v0.y), x0) + dot(dec4_hi(v0.w), x1);
        if (ks + 1u < ks_end) v0 = nv0;
      }
      acc0 = fma(c0, s0, acc0); acc1 = fma(c1, s1, acc1);
      acc2 = fma(c2, s2, acc2); acc3 = fma(c3, s3, acc3);
    }
  }
  acc0 += simd_shuffle_xor(acc0, 1); acc0 += simd_shuffle_xor(acc0, 8);
  acc1 += simd_shuffle_xor(acc1, 1); acc1 += simd_shuffle_xor(acc1, 8);
  acc2 += simd_shuffle_xor(acc2, 1); acc2 += simd_shuffle_xor(acc2, 8);
  acc3 += simd_shuffle_xor(acc3, 1); acc3 += simd_shuffle_xor(acc3, 8);
  if ((l & 9u) == 0u) {
    sh[sg][n_base + 0u] = acc0;
    sh[sg][n_base + 8u] = acc1;
    sh[sg][n_base + 16u] = acc2;
    sh[sg][n_base + 24u] = acc3;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sl == 0u) {
    float tot = 0.0f;
    for (uint s = 0; s < a.sgs; s++) tot += sh[fi * a.sgs + s][l];
    Y[nf * 32u + l] = tot;
  }
}
)";

int main() {
  mtl::Ctx C;
  // Realistic Hy4 routed expert shape: E=128 experts allocated (fits in ~300 MB alongside live :8341!),
  // K=1536, N=3072, W4-g64 -> 2.40 MB/expert (matches Hy4's exact expert weight size!).
  constexpr uint32_t E = 128, K = 1536, N = 3072, GS = 64, TOPK = 16;
  constexpr uint32_t NF = N / 32, KS = K / 32, G = K / GS;
  const size_t w_per_e = size_t(NF) * KS * 32;  // uint4 count per expert
  const size_t s_per_e = size_t(NF) * G * 32;   // half count per expert

  id<MTLBuffer> W = C.buf(size_t(E) * w_per_e * 16);
  id<MTLBuffer> S = C.buf(size_t(E) * s_per_e * 2);
  id<MTLBuffer> X = C.buf(size_t(16) * K * 2);
  id<MTLBuffer> Y_base = C.buf(size_t(E) * 16 * N * 4);
  id<MTLBuffer> Y_hyb = C.buf(size_t(E) * 16 * N * 4);
  id<MTLBuffer> Y_hyb2 = C.buf(size_t(E) * 16 * N * 4);
  id<MTLBuffer> P = C.buf(size_t(E) * 16 * N * 4);
  id<MTLBuffer> cnt = C.buf(E * NF * 4);
  id<MTLBuffer> dum = C.buf(256);

  // Fill non-zero deterministic weights & activations
  uint32_t* wp = (uint32_t*)W.contents;
  for (size_t i = 0; i < (size_t(E) * w_per_e * 4); i++) wp[i] = uint32_t(i * 2654435761u + 0x12345678u);
  __fp16* sp = (__fp16*)S.contents;
  for (size_t i = 0; i < size_t(E) * s_per_e; i++) sp[i] = __fp16(0.015625f * float(1 + (i & 7)));
  uint16_t* xp = (uint16_t*)X.contents;
  for (uint32_t m = 0; m < 16; m++)
    for (uint32_t k = 0; k < K; k++) {
      float v = float(int((m * 997 + k * 31) % 15) - 7) * 0.125f;
      uint32_t u; memcpy(&u, &v, 4);
      xp[frag_off(m, k, K)] = uint16_t(u >> 16);
    }

  const std::string mm2_src = mtl::slurp(mtl::tree_root() + "/engine/kernels/mm2.metal");
  id<MTLComputePipelineState> p_mm2 = C.pipe(mm2_src, "mm2", {
      {"WBITS", "4"}, {"GS", "64"}, {"GROUPED", "1"}, {"TILES", "1"}, {"EPI", "0"}, {"XMODE", "0"}, {"PF", "1"}
  });
  id<MTLComputePipelineState> p_mm1 = C.pipe(kMm1M1Src, "moe_mm1_single");

  id<MTLBuffer> slots_all = C.buf(E * 4);
  id<MTLBuffer> nslots_all = C.buf(16);
  id<MTLBuffer> rmask_all = C.buf(E * 16);

  id<MTLBuffer> slots_m1 = C.buf(E * 4);
  id<MTLBuffer> rows_m1 = C.buf(E * 4);
  id<MTLBuffer> oslots_m1 = C.buf(E * 4);

  id<MTLBuffer> slots_m2 = C.buf(E * 4);
  id<MTLBuffer> nslots_m2 = C.buf(16);
  id<MTLBuffer> rmask_m2 = C.buf(E * 16);

  printf("MoE Verify Fan-Out Benchmark (W4-g64, K=%u, N=%u, topk=%u, 2.40 MB/expert):\n", K, N, TOPK);
  for (uint32_t M : {1u, 4u, 6u, 8u, 12u, 16u}) {
    // Generate realistic Zipfian-like diverse-token routing across E experts
    std::vector<uint32_t> mask(E, 0);
    for (uint32_t m = 0; m < M; m++) {
      uint32_t picked = 0;
      for (uint32_t k = 0; picked < TOPK; k++) {
        // Mix of hot (first 16) + spread across all 128 experts
        uint32_t e = (k < 4) ? ((m * 3 + k * 5) % 16) : ((m * 37 + k * 17 + k * k) % E);
        if (!((mask[e] >> m) & 1u)) { mask[e] |= (1u << m); picked++; }
      }
    }
    std::vector<uint32_t> all_e, all_rm, m1_e, m1_r, m1_os, m2_e, m2_rm;
    for (uint32_t e = 0; e < E; e++) {
      if (!mask[e]) continue;
      uint32_t oslot = uint32_t(all_e.size());
      all_e.push_back(e);
      all_rm.push_back(mask[e]);
      if (__builtin_popcount(mask[e]) == 1) {
        m1_e.push_back(e);
        m1_r.push_back(uint32_t(__builtin_ctz(mask[e])));
        m1_os.push_back(oslot);
      } else {
        m2_e.push_back(e);
        m2_rm.push_back(mask[e]);
      }
    }
    const uint32_t n_all = uint32_t(all_e.size()), n_m1 = uint32_t(m1_e.size()), n_m2 = uint32_t(m2_e.size());
    memcpy(slots_all.contents, all_e.data(), n_all * 4);
    *(uint32_t*)nslots_all.contents = n_all;
    for (uint32_t i = 0; i < n_all; i++) ((uint32_t*)rmask_all.contents)[i * 4] = all_rm[i];

    if (n_m1) {
      memcpy(slots_m1.contents, m1_e.data(), n_m1 * 4);
      memcpy(rows_m1.contents, m1_r.data(), n_m1 * 4);
      memcpy(oslots_m1.contents, m1_os.data(), n_m1 * 4);
    }
    if (n_m2) {
      memcpy(slots_m2.contents, m2_e.data(), n_m2 * 4);
      *(uint32_t*)nslots_m2.contents = n_m2;
      for (uint32_t i = 0; i < n_m2; i++) ((uint32_t*)rmask_m2.contents)[i * 4] = m2_rm[i];
    }

    auto bench_base = [&](bool check) {
      if (check) memset(Y_base.contents, 0, size_t(n_all) * 16 * N * 4);
      MmArgs a{};
      a.N = N; a.K = K; a.M = M; a.ksplit = 1; a.sgs = 1;
      a.wstride = uint32_t(w_per_e); a.sstride = uint32_t(s_per_e);
      a.xstride = 0; a.ystride = 16 * N; a.psplit = 16 * N; a.rm = 1;
      id<MTLCommandBuffer> cb = [C.q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:p_mm2];
      [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:S offset:0 atIndex:1];
      [e setBuffer:X offset:0 atIndex:2]; [e setBuffer:P offset:0 atIndex:3];
      [e setBuffer:Y_base offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
      [e setBuffer:slots_all offset:0 atIndex:6]; [e setBuffer:nslots_all offset:0 atIndex:7];
      [e setBuffer:cnt offset:0 atIndex:8];
      for (int i = 9; i <= 14; i++) [e setBuffer:dum offset:0 atIndex:i];
      [e setBuffer:rmask_all offset:0 atIndex:15];
      [e setThreadgroupMemoryLength:16 * 32 * 4 atIndex:0];
      [e dispatchThreadgroups:MTLSizeMake(NF, 1, n_all) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
    };

    auto bench_hyb = [&](bool check) {
      if (check) memset(Y_hyb.contents, 0, size_t(n_all) * 16 * N * 4);
      id<MTLCommandBuffer> cb = [C.q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
      if (n_m1) {
        struct HybArgs { uint32_t N, K, wstride, sstride, ystride, sgs; } ha{N, K, uint32_t(w_per_e), uint32_t(s_per_e), 16 * N, 4};
        [e setComputePipelineState:p_mm1];
        [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:S offset:0 atIndex:1];
        [e setBuffer:X offset:0 atIndex:2]; [e setBuffer:Y_hyb offset:0 atIndex:3];
        [e setBuffer:slots_m1 offset:0 atIndex:4]; [e setBuffer:rows_m1 offset:0 atIndex:5];
        [e setBuffer:oslots_m1 offset:0 atIndex:6]; [e setBytes:&ha length:sizeof(ha) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(NF, 1, n_m1) threadsPerThreadgroup:MTLSizeMake(4 * 32, 1, 1)];
      }
      if (n_m2) {
        MmArgs a{};
        a.N = N; a.K = K; a.M = M; a.ksplit = 1; a.sgs = 1;
        a.wstride = uint32_t(w_per_e); a.sstride = uint32_t(s_per_e);
        a.xstride = 0; a.ystride = 16 * N; a.psplit = 16 * N; a.rm = 1;
        [e setComputePipelineState:p_mm2];
        [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:S offset:0 atIndex:1];
        [e setBuffer:X offset:0 atIndex:2]; [e setBuffer:P offset:0 atIndex:3];
        [e setBuffer:Y_hyb2 offset:0 atIndex:4]; [e setBytes:&a length:sizeof(a) atIndex:5];
        [e setBuffer:slots_m2 offset:0 atIndex:6]; [e setBuffer:nslots_m2 offset:0 atIndex:7];
        [e setBuffer:cnt offset:0 atIndex:8];
        for (int i = 9; i <= 14; i++) [e setBuffer:dum offset:0 atIndex:i];
        [e setBuffer:rmask_m2 offset:0 atIndex:15];
        [e setThreadgroupMemoryLength:16 * 32 * 4 atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake(NF, 1, n_m2) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      }
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
    };

    // Correctness check on M_e == 1 experts
    bench_base(true);
    bench_hyb(true);
    float max_diff = 0.0f;
    const float* yb = (const float*)Y_base.contents;
    const float* yh = (const float*)Y_hyb.contents;
    for (uint32_t i = 0; i < n_m1; i++) {
      const size_t base_off = size_t(m1_os[i]) * 16 * N + size_t(m1_r[i]) * N;
      for (uint32_t n = 0; n < N; n++) max_diff = std::max(max_diff, std::fabs(yb[base_off + n] - yh[base_off + n]));
    }

    // Interleaved ABBA timing
    constexpr int WUP = 3, REP = 20;
    for (int i = 0; i < WUP; i++) { bench_base(false); bench_hyb(false); }
    double tb = 0, th = 0;
    for (int i = 0; i < REP; i++) {
      if (i & 1) { th += bench_hyb(false); tb += bench_base(false); }
      else { tb += bench_base(false); th += bench_hyb(false); }
    }
    tb /= REP; th /= REP;
    const double bytes = double(n_all) * (w_per_e * 16 + s_per_e * 2);
    printf("M=%2u active=%3u (M1=%2u M2+=%2u): mm2=%.3f ms (%.0f GB/s)  hybrid=%.3f ms (%.0f GB/s)  delta=%+.1f%%  m1_diff=%.2e\n",
           M, n_all, n_m1, n_m2, tb, bytes / (tb * 1e6), th, bytes / (th * 1e6), (tb - th) / tb * 100.0, max_diff);
  }
  return 0;
}
