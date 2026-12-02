// Inkling prefill attention: ink_attn_pf_mma (16 rows x hd split over 4 simdgroups) vs ink_attn_pf_mma2
// (64 rows, each simdgroup 16 rows over the full head) on synthetic data.
//   clang++ -std=c++20 -fobjc-arc -O2 bench/inkpf_bench.mm -framework Metal -framework Foundation -o build/inkpf_bench
//   build/inkpf_bench [T=8192] [iters=8] [kernel_dir=engine/kernels/]
// 1. Accuracy: M=100 rows at pos0=37 (local window 1024, global; bf16 and kv8 K/V) against an f64 CPU reference
//    of the same math (bf16 Q/K/V, kv8 per-key scales, relative band, sink, sigmoid gate).
// 2. Speed: one M=512 chunk at the end of a T-token context, GPU time per dispatch, interleaved A/B.
// Memory: ~0.1 GB at T=8192 (safe beside a live server); T=131072 needs ~0.6 GB.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../engine/mtl.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

struct AttnPfArgs { uint32_t M, nh, nkv, hd, rel_extent, pos0, cap, window, fork_pos; };
static const uint32_t NH = 24, NKV = 8, HD = 128, REL = 1024, WIN = 1024;

static float bf(float x) { uint32_t u; memcpy(&u, &x, 4); u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000u; memcpy(&x, &u, 4); return x; }
static uint16_t bfbits(float x) { uint32_t u; x = bf(x); memcpy(&u, &x, 4); return uint16_t(u >> 16); }
static float bf_from(uint16_t b) { uint32_t u = uint32_t(b) << 16; float x; memcpy(&x, &u, 4); return x; }
static uint32_t frag_off(uint32_t m, uint32_t k, uint32_t K) {
  const uint32_t kk = k & 31, mm = m & 15;
  const uint32_t l = ((kk >> 2) & 1) | ((mm & 3) << 1) | (((kk >> 3) & 1) << 3) | (((mm >> 2) & 1) << 4);
  const uint32_t i = (kk & 3) | ((mm >> 3) << 2) | ((kk >> 4) << 3);
  return ((m >> 4) * (K >> 5) + (k >> 5)) * 512 + l * 16 + i;
}

struct Case {
  uint32_t M, T, pos0;
  bool local, kv8;
  std::vector<float> q, rel, gate, sinks;   // q bf16-rounded floats
  std::vector<uint16_t> Kb, Vb;              // bf16 caches [T, NKV, HD]
  std::vector<int8_t> K8, V8;                // kv8 caches
  std::vector<uint16_t> Ksc, Vsc;            // half bits
  id<MTLBuffer> bq, bK, bV, brel, bgate, bsink, bout, bK8, bKs, bV8, bVs, bdummy;
};

static uint16_t halfbits(float x) { __fp16 h = __fp16(x); uint16_t b; memcpy(&b, &h, 2); return b; }
static float half_from(uint16_t b) { __fp16 h; memcpy(&h, &b, 2); return float(h); }

static void make(mtl::Ctx& C, Case& c, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd;
  std::uniform_real_distribution<float> ud(0.0f, 1.0f);
  const uint32_t M = c.M, T = c.T;
  c.q.resize(size_t(M) * NH * HD);
  for (auto& x : c.q) x = bf(nd(rng) * 1.2f);
  c.rel.assign(size_t(M) * NH * REL, 0.0f);
  for (auto& x : c.rel) x = nd(rng) * 0.5f;
  c.gate.resize(size_t(M) * NH * HD);
  for (auto& x : c.gate) x = ud(rng);
  c.sinks.resize(size_t(M) * NH);
  for (auto& x : c.sinks) x = nd(rng);
  if (c.kv8) {
    c.K8.resize(size_t(T) * NKV * HD); c.V8.resize(c.K8.size());
    c.Ksc.resize(size_t(T) * NKV); c.Vsc.resize(c.Ksc.size());
    for (auto& x : c.K8) x = int8_t(std::clamp(int(nd(rng) * 40.0f), -127, 127));
    for (auto& x : c.V8) x = int8_t(std::clamp(int(nd(rng) * 40.0f), -127, 127));
    for (auto& x : c.Ksc) x = halfbits(0.02f + 0.01f * ud(rng));
    for (auto& x : c.Vsc) x = halfbits(0.02f + 0.01f * ud(rng));
  } else {
    c.Kb.resize(size_t(T) * NKV * HD); c.Vb.resize(c.Kb.size());
    for (auto& x : c.Kb) x = bfbits(nd(rng) * 1.0f);
    for (auto& x : c.Vb) x = bfbits(nd(rng));
  }
  auto buf = [&](const void* p, size_t n) {
    return [C.dev newBufferWithBytes:p length:std::max<size_t>(n, 16) options:MTLResourceStorageModeShared];
  };
  c.bq = buf(c.q.data(), c.q.size() * 4);
  c.brel = buf(c.rel.data(), c.rel.size() * 4);
  c.bgate = buf(c.gate.data(), c.gate.size() * 4);
  c.bsink = buf(c.sinks.data(), c.sinks.size() * 4);
  c.bdummy = [C.dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
  c.bK = c.kv8 ? c.bdummy : buf(c.Kb.data(), c.Kb.size() * 2);
  c.bV = c.kv8 ? c.bdummy : buf(c.Vb.data(), c.Vb.size() * 2);
  c.bK8 = c.kv8 ? buf(c.K8.data(), c.K8.size()) : c.bdummy;
  c.bV8 = c.kv8 ? buf(c.V8.data(), c.V8.size()) : c.bdummy;
  c.bKs = c.kv8 ? buf(c.Ksc.data(), c.Ksc.size() * 2) : c.bdummy;
  c.bVs = c.kv8 ? buf(c.Vsc.data(), c.Vsc.size() * 2) : c.bdummy;
  c.bout = [C.dev newBufferWithLength:size_t((M + 15) / 16 * 16) * NH * HD * 2 options:MTLResourceStorageModeShared];
}

static double run(mtl::Ctx& C, id<MTLComputePipelineState> p, Case& c, uint32_t rows_per_tg) {
  AttnPfArgs a{c.M, NH, NKV, HD, REL, c.pos0, c.T, WIN, 0u};
  id<MTLCommandBuffer> cb = [C.q commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:p];
  [e setBuffer:c.bq offset:0 atIndex:0];
  [e setBuffer:c.bK offset:0 atIndex:1];
  [e setBuffer:c.bV offset:0 atIndex:2];
  [e setBuffer:c.brel offset:0 atIndex:3];
  [e setBuffer:c.bgate offset:0 atIndex:4];
  [e setBuffer:c.bsink offset:0 atIndex:5];
  [e setBuffer:c.bout offset:0 atIndex:6];
  [e setBuffer:c.bK8 offset:0 atIndex:7];
  [e setBuffer:c.bKs offset:0 atIndex:8];
  [e setBuffer:c.bV8 offset:0 atIndex:9];
  [e setBuffer:c.bVs offset:0 atIndex:10];
  [e setBytes:&a length:sizeof(a) atIndex:11];
  [e dispatchThreadgroups:MTLSizeMake((c.M + rows_per_tg - 1) / rows_per_tg, NH, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [e endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.error) { fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String); exit(2); }
  return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
}

static std::vector<float> read_out(const Case& c) {
  std::vector<float> o(size_t(c.M) * NH * HD);
  const uint16_t* p = (const uint16_t*)[c.bout contents];
  for (uint32_t m = 0; m < c.M; m++)
    for (uint32_t k = 0; k < NH * HD; k++) o[size_t(m) * NH * HD + k] = bf_from(p[frag_off(m, k, NH * HD)]);
  return o;
}

static std::vector<double> cpu_ref(const Case& c) {
  std::vector<double> o(size_t(c.M) * NH * HD, 0.0);
  const double scale = 1.0 / std::sqrt(double(HD));
  for (uint32_t m = 0; m < c.M; m++) {
    const uint32_t qpos = c.pos0 + m;
    const uint32_t t0 = c.local ? (qpos + 1 > WIN ? qpos + 1 - WIN : 0) : 0;
    for (uint32_t h = 0; h < NH; h++) {
      const uint32_t kvh = h / (NH / NKV);
      std::vector<double> s(qpos + 1 - t0);
      double mx = c.sinks[size_t(m) * NH + h];
      for (uint32_t t = t0; t <= qpos; t++) {
        double d = 0.0;
        for (uint32_t i = 0; i < HD; i++) {
          const double kv = c.kv8 ? double(c.K8[(size_t(t) * NKV + kvh) * HD + i])
                                  : double(bf_from(c.Kb[(size_t(t) * NKV + kvh) * HD + i]));
          d += double(c.q[(size_t(m) * NH + h) * HD + i]) * kv;
        }
        d *= scale;
        if (c.kv8) d *= half_from(c.Ksc[size_t(t) * NKV + kvh]);
        const uint32_t dist = qpos - t;
        if (dist < REL) d += c.rel[(size_t(m) * NH + h) * REL + dist];
        s[t - t0] = d;
        mx = std::max(mx, d);
      }
      double l = std::exp(double(c.sinks[size_t(m) * NH + h]) - mx);
      std::vector<double> acc(HD, 0.0);
      for (uint32_t t = t0; t <= qpos; t++) {
        const double p = std::exp(s[t - t0] - mx);
        l += p;
        const double vs = c.kv8 ? double(half_from(c.Vsc[size_t(t) * NKV + kvh])) : 1.0;
        for (uint32_t i = 0; i < HD; i++) {
          const double vv = c.kv8 ? double(c.V8[(size_t(t) * NKV + kvh) * HD + i])
                                  : double(bf_from(c.Vb[(size_t(t) * NKV + kvh) * HD + i]));
          acc[i] += p * vs * vv;
        }
      }
      for (uint32_t i = 0; i < HD; i++)
        o[(size_t(m) * NH + h) * HD + i] = acc[i] / l * c.gate[(size_t(m) * NH + h) * HD + i];
    }
  }
  return o;
}

int main(int argc, char** argv) {
  @autoreleasepool {
    const uint32_t T = argc > 1 ? uint32_t(atoi(argv[1])) : 8192u;
    const int iters = argc > 2 ? atoi(argv[2]) : 8;
    const std::string kdir = argc > 3 ? argv[3] : "engine/kernels/";
    mtl::Ctx C;
    const std::string src = mtl::slurp(kdir + "inkling2_attn.metal");
    const char* variant_names[3] = {"mma2", "mma2+qreg", "mma2+qreg+kstage"};
    auto pipes = [&](bool local, bool kv8, int v) {
      std::map<std::string, std::string> d{{"ATT_LOCAL", local ? "1" : "0"}, {"ATT_KV8", kv8 ? "1" : "0"}, {"ATT_FAST", "1"}};
      auto p1 = C.pipe(src, "ink_attn_pf_mma", d);
      d["PF2_QREG"] = v >= 1 ? "1" : "0";
      d["PF2_KSTAGE"] = v >= 2 ? "1" : "0";
      return std::make_pair(p1, C.pipe(src, "ink_attn_pf_mma2", d));
    };
    int fails = 0;

    // 1. Accuracy vs f64.
    for (int v = 0; v < 3; v++)
    for (auto [local, kv8] : {std::pair{true, false}, {false, true}, {false, false}}) {
      Case c{100, 137, 37, local, kv8};
      make(C, c, 7 + local * 2 + kv8);
      auto [p1, p2] = pipes(local, kv8, v);
      const auto ref = cpu_ref(c);
      double e1 = 0, e2 = 0, d12 = 0, mref = 0;
      run(C, p1, c, 16);
      const auto o1 = read_out(c);
      run(C, p2, c, 64);
      const auto o2 = read_out(c);
      for (size_t i = 0; i < ref.size(); i++) {
        mref = std::max(mref, std::fabs(ref[i]));
        e1 = std::max(e1, std::fabs(o1[i] - ref[i]));
        e2 = std::max(e2, std::fabs(o2[i] - ref[i]));
        d12 = std::max(d12, double(std::fabs(o1[i] - o2[i])));
      }
      const bool ok = e2 <= std::max(2.0 * e1, 1e-2 * mref);
      if (!ok) fails++;
      printf("[%s] accuracy %-6s %-4s M=100 pos0=37: max|out-f64| mma %.3e, mma2 %.3e (|ref| %.2f), max|mma-mma2| %.3e %s\n",
             variant_names[v], local ? "local" : "global", kv8 ? "kv8" : "bf16", e1, e2, mref, d12, ok ? "OK" : "FAIL");
    }

    // 2. Speed: M=512 chunk ending at context T.
    for (int v = 0; v < 3; v++)
    for (auto [local, kv8] : {std::pair{true, false}, {false, true}}) {
      Case c{512, T, T - 512, local, kv8};
      make(C, c, 99);
      auto [p1, p2] = pipes(local, kv8, v);
      run(C, p1, c, 16); run(C, p2, c, 64);  // warm
      std::vector<double> t1, t2;
      for (int i = 0; i < iters; i++) { t1.push_back(run(C, p1, c, 16)); t2.push_back(run(C, p2, c, 64)); }
      std::sort(t1.begin(), t1.end()); std::sort(t2.begin(), t2.end());
      const double a = t1[t1.size() / 2], b = t2[t2.size() / 2];
      // useful FLOPs: QK^T + PV over the attended keys
      double keys = 0;
      for (uint32_t m = 0; m < 512; m++) {
        const uint32_t qpos = c.pos0 + m;
        keys += local ? std::min<double>(qpos + 1, WIN) : double(qpos + 1);
      }
      const double tflop = 4.0 * keys * NH * HD / 1e12;
      printf("[%s] speed %-6s %-4s M=512 ctx=%u: mma %.3f ms (%.1f TFLOP/s), new %.3f ms (%.1f TFLOP/s), %.2fx\n",
             variant_names[v], local ? "local" : "global", kv8 ? "kv8" : "bf16", T, a, tflop / (a / 1e3), b, tflop / (b / 1e3), a / b);
    }
    printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
  }
}
