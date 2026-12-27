#define DANKATTN_MTL4_IMPL
#include "model.h"
#include "core/df2_width.h"
#include "prompt_window.h"
#include "core/runtime.h"
#include "mm_args.h"
#include "ngram.h"
#include "core/qsa_plan.h"
#include "core/qwen_plan.h"
#include "core/qwen_prefill.h"
#include "core/prefill_rope.h"
#include "core/spec_coord.h"
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <chrono>
#include <arm_acle.h>

namespace qwen {

using dankattn::jload;
using dankattn::new_sample_buffer;

struct Args4 { uint32_t N, K, M, ksplit, wstride, sstride, xstride, ystride, yfstride; };
struct HcArgs { uint32_t M, H, HC, inject, Nd, R, topk; };
// Decode attention split sizing (attn.metal nsplits): 0 = adaptive (default), 128 = v2026.12.10 (DANKATTN_ATTN_SPLIT=0).
static uint32_t attn_skeys() {
  static const uint32_t v = (getenv("DANKATTN_ATTN_SPLIT") && atoi(getenv("DANKATTN_ATTN_SPLIT")) == 0) ? 128u : 0u;
  return v;
}

struct MidArgs { uint32_t M, split, N, R, HC, combine; };
struct MixArgs { uint32_t M, split, H, HC; };
struct EmbArgs { uint32_t M, H, HC; };
struct ArgArgs { uint32_t M, split, N; };
struct RouteArgs { uint32_t M, split, N, E, I, topk; };
struct PlanArgs { uint32_t M, topk, E; };
struct ActArgs { uint32_t M, split, N, I; };
struct CombArgs { uint32_t M, split, H, topk, ssplit; };
struct AttnArgs { uint32_t M, split, N, nh, nkv, hd, inh, ihd, rot, p0, ratio, cap, budget, row0 = 0, kv8 = 0,
                  skeys = attn_skeys(); };
struct PleArgs { uint32_t M, split, N, H, HC, par, hist, dil, ksz, mode; };

constexpr size_t PROF_OPS = dankattn::Rec::PROF_OPS;

struct Rec : dankattn::Rec {
  DensePath replay = DensePath::Auto;  // a repaired MTP pair keeps its original tile's math
  bool branch_logits = false;  // forward_branches only, scoped to this joint decode
  bool logits_only = false;    // exact verify (!observe): skip native argmax/sample since hook resamples from logits
  bool skip_df2_taps = false;  // prefill/plain steps that will never consume DFlash2 taps

  Rec() {
    conc = false;
    static const std::string skip = getenv("DANKATTN_SKIP") ? "," + std::string(getenv("DANKATTN_SKIP")) + "," : "";
    skip_csv = &skip;
  }
};

// Slices per output fragment (simdgroups splitting K) for >= ~1024 simdgroups in flight,
// as threadgroup simdgroups x threadgroup splits. Fixed per tensor, never by M.
// Slices per output fragment (simdgroups splitting K) for >= ~1024 simdgroups in flight,
// as threadgroup simdgroups (<= 8, reduced in threadgroup memory) x threadgroup splits
// (reduced through atomics). Fixed per tensor, never by M.
// Measured splits for the dense decode shapes (bench/mmchain SWEEP, 2026-11-14, M5 Ultra, cold weights,
// scored M1 + 2 M4 + M8): fewer simdgroups per threadgroup and more threadgroup splits beat the
// generic pick, because the threadgroup-level reduce (a barrier on the slowest simdgroup) costs more
// than the atomic last-arrival join. {N, K, gs, sgs, ksplit, grouped}; DANKATTN_SPLIT_TAB=0 restores the generic pick.
static const uint32_t split_tab[][6] = {
    {352, 10240, 128, 4, 10, 0},   // hc down: 13.4/15.2/17.6 -> 11.9/13.7/16.1 us at 1/4/8 rows
    {10240, 320, 64, 1, 1, 0},     // hc up: 9.8/9.9/10.0 -> 9.2/9.2/9.3
    {1824, 2560, 128, 1, 10, 0},   // moe.in: 12.0/13.3/15.0 -> 9.4/11.2/14.1
    {2560, 6144, 128, 1, 8, 0},    // attention / GDN out: 27.2/28.4/29.8 -> 19.9/21.5/23.7
    {16480, 2560, 128, 1, 5, 0},   // GDN in: 54.8/55.1/55.4 -> 45.8/47.4/49.8
    {13952, 2560, 128, 2, 1, 0},   // attention in: 41.1/41.4/41.7 -> 38.3/38.5/38.9
    {248320, 2560, 128, 5, 1, 0},  // lm_head: 586/587/595 -> 566/569/576
    {2560, 2560, 128, 1, 10, 0},   // MTP fc: 13.9/15.3/13.4 -> 10.9/12.7/11.9
    {320, 10240, 128, 4, 10, 0},   // mixer down: 13.2/14.9/11.9 -> 11.9/13.6/10.6
    {2560, 640, 64, 1, 1, 1},      // routed expert down (10 / 36 / 65 experts): 15.4/49.4/79.0 -> 16.1/44.1/75.0
    // Qwen4-35B-A3B (H=2048, R=256, I=512; swept M1 + 2*M4 + M8 on M5 Ultra, cold weights)
    {288, 8192, 128, 4, 16, 0},    // hc down: 10.2/12.4/15.1 us
    {8192, 256, 64, 2, 1, 0},      // hc up: 6.7/6.7/6.8 us
    {12352, 2048, 128, 2, 1, 0},   // GDN in: 28.3/28.2/28.5 us
    {9856, 2048, 128, 2, 1, 0},    // attention in: 24.6/24.6/24.8 us
    {2048, 4096, 128, 8, 1, 0},    // attention / GDN out: zero-atomic ksplit=1 (-16% M8, -32% M16)
    {1312, 2048, 128, 8, 1, 0},    // moe.in: zero-atomic ksplit=1 (-46% M8, -54% M16 vs mm_sm)
    {2048, 512, 128, 4, 1, 0},     // moe.sdown: 7.6/7.5/7.6 us
    {256, 8192, 128, 4, 16, 0},    // mixer down: 10.2/12.6/15.5 us
    {2048, 2048, 128, 8, 1, 0},    // MTP fc: zero-atomic ksplit=1
    {248320, 2048, 128, 4, 1, 0},  // lm_head: 457/462/468 us
    {2048, 512, 64, 1, 1, 1},      // routed expert down: M4 1.076->0.898ms, M8 1.515->1.249ms
    // Qwen4-35B-A3B FP16 dense (WBITS=16; packs record gs=32, so the gs=128/64 rows above never matched and
    // every dense shape took the generic pick). Swept in-chain on pack-fp16d-w8g64, M5 Ultra, 2026-12-09:
    // step deltas vs the generic pick at 1/4 rows. The W8 optima don't carry over (GDN in, moe.in).
    // Attention in (9856x2048) and lm_head were flat across splits and keep the generic pick (4:1, 1:1).
    {288, 8192, 32, 4, 16, 0},     // hc down: -0.10/-0.07 ms (generic 8:16)
    {256, 8192, 32, 4, 16, 0},     // mixer down: same shape class as hc down
    {8192, 256, 32, 2, 1, 0},      // hc up: -0.04/-0.02 (generic 4:1)
    {12352, 2048, 32, 1, 1, 0},    // GDN in: -0.05/-0.05 (generic 4:1; the W8 2:1 is +0.08 here)
    {2048, 4096, 32, 8, 1, 0},     // attention / GDN out, zero-atomic: -0.06/-0.09 (generic 8:2)
    {1312, 2048, 32, 4, 4, 0},     // moe.in: -0.05/-0.04 (generic 8:4)
    {2048, 512, 32, 8, 1, 0},      // moe.sdown, zero-atomic: -0.05/-0.07 (generic 8:2)
};

// Base / Pro Apple Silicon (!big_gpu, 10-20 GPU cores): prefer sgs=1/ksplit=1 (zero threadgroup
// barriers & zero atomics) once N/32 >= ~128, and modest ksplit=4 on narrow N shapes.
static const uint32_t split_tab_small[][6] = {
    {288, 8192, 128, 4, 4, 0},     // hc down
    {8192, 256, 64, 1, 1, 0},      // hc up
    {12352, 2048, 128, 1, 1, 0},   // GDN in
    {9856, 2048, 128, 1, 1, 0},    // attention in
    {2048, 4096, 128, 1, 4, 0},    // attention / GDN out
    {1312, 2048, 128, 1, 4, 0},    // moe.in
    {2048, 512, 128, 2, 1, 0},     // moe.sdown
    {256, 8192, 128, 4, 4, 0},     // mixer down
    {2048, 2048, 128, 1, 4, 0},    // MTP fc
    {248320, 2048, 128, 1, 1, 0},  // lm_head
    {1024, 2048, 64, 1, 1, 1},     // routed expert gate|up
    {2048, 512, 64, 1, 1, 1},      // routed expert down
};

static void pick_split(uint32_t N, uint32_t K, uint32_t gs, uint32_t slots, bool big_gpu, uint32_t& sgs, uint32_t& ksplit);

// Exact lm_head pruning: from the 16-bit head (register-direct fragments, element i of lane l of k-step ks of
// fragment f is row 32 f + RN(l, i), column 32 ks + RK(l, i); convert/layout.py), build in the same element order
// a symmetric W8 g128 shadow (code = rint(w / s), s = absmax / 127 in fp16, scales [N/32][G][32]) and per row
// c_n = ||w_n - wq_n||_2 + 2^-10 ||w_n||_2 (rounding margin of both fp32-accumulated dot products, far above
// 2 K 2^-24), rounded up. Lanes share the driver's.
void Model::lp_build(const Model* share, bool big_gpu) {
  const uint32_t N = lm_head.N, K = lm_head.K, KS = K / 32, G = K / 128, NF = N / 32;
  if (share) {
    lmq = share->lmq;
    lp_c = share->lp_c;
  } else {
    const auto t0 = std::chrono::steady_clock::now();
    lmq = lm_head;
    lmq.bits = 8;
    lmq.gs = 128;
    lmq.w = C.buf(size_t(N) * K);
    lmq.s = C.buf(size_t(N) * G * 2);
    lmq.woff = lmq.soff = 0;
    pick_split(N, K, 128, 1, big_gpu, lmq.sgs, lmq.ksplit);
    lp_c = C.buf(size_t(N) * 4);
    const __fp16* src = (const __fp16*)((const uint8_t*)lm_head.w.contents + lm_head.woff);
    int8_t* q = (int8_t*)lmq.w.contents;
    __fp16* sc = (__fp16*)lmq.s.contents;
    float* cs = (float*)lp_c.contents;
    auto rn = [](uint32_t l, uint32_t i) { return ((l >> 1) & 3u) + 4u * (l >> 4) + 8u * ((i >> 2) & 3u); };
    dispatch_apply(NF, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t f) {
      const __fp16* fs = src + f * size_t(KS) * 1024;
      int8_t* fq = q + f * size_t(KS) * 1024;
      float amax[32][16] = {};
      for (uint32_t ks = 0; ks < KS; ks++)
        for (uint32_t l = 0; l < 32; l++)
          for (uint32_t i = 0; i < 32; i++) {
            const float v = std::fabs(float(fs[(ks * 32 + l) * 32 + i]));
            float& a = amax[rn(l, i)][ks / 4];
            if (v > a) a = v;
          }
      float s[32][16];
      for (uint32_t c = 0; c < 32; c++)
        for (uint32_t g = 0; g < G; g++) {
          __fp16 h = __fp16(amax[c][g] / 127.0f);
          if (float(h) <= 0.0f) h = __fp16(1.0f);
          sc[(f * G + g) * 32 + c] = h;
          s[c][g] = float(h);
        }
      double d2[32] = {}, w2[32] = {};
      for (uint32_t ks = 0; ks < KS; ks++)
        for (uint32_t l = 0; l < 32; l++)
          for (uint32_t i = 0; i < 32; i++) {
            const size_t o = (ks * 32 + l) * 32 + i;
            const uint32_t c = rn(l, i);
            const float w = float(fs[o]), sg = s[c][ks / 4];
            const float code = std::fmin(127.0f, std::fmax(-127.0f, std::rint(w / sg)));
            fq[o] = int8_t(code);
            const double d = double(w) - double(code) * double(sg);
            d2[c] += d * d;
            w2[c] += double(w) * double(w);
          }
      for (uint32_t c = 0; c < 32; c++)
        cs[f * 32 + c] = std::nextafter(float(std::sqrt(d2[c]) + std::sqrt(w2[c]) / 1024.0), INFINITY);
    });
    lp_report_owner = true;
    fprintf(stderr, "dankattn: lm_head pruning: W8 shadow %.0f MB built in %.0f ms (sgs %u, ksplit %u)\n",
            (lmq.w.length + lmq.s.length + lp_c.length) / 1048576.0,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), lmq.sgs, lmq.ksplit);
  }
  lpw = lm_head;
  lpw.N = LP_CAP * 32;
  lpw.woff = lpw.soff = 0;
  const uint32_t nch = (N + 8191) / 8192;
  if (share && share->lp_yh) {  // lanes share the driver's scratch, as they share logits (steps never overlap)
    lpw.w = lpw.s = share->lpw.w;
    lp_yh = share->lp_yh;
    lp_tk = share->lp_tk;
    lp_bits = share->lp_bits;
    lp_slot = share->lp_slot;
    lp_ctl = share->lp_ctl;
    lp_y = share->lp_y;
    lp_xn = share->lp_xn;
    lp_ref = share->lp_ref;
    lp_refi = share->lp_refi;
    lp_st = share->lp_st;
    return;
  }
  lpw.w = lpw.s = C.buf(size_t(lpw.N) * K * 2);
  lp_yh = C.buf(size_t(MAXM) * N * 4);
  lp_tk = C.buf(size_t(MAXM) * nch * 64 * 4);  // per row: 32 segments per chunk x {lo, hi} keys
  lp_bits = C.buf(size_t((N + 31) / 32) * 4);
  memset(lp_bits.contents, 0, lp_bits.length);
  lp_slot = C.buf(size_t(LP_CAP) * 32 * 4);
  lp_ctl = C.buf(64 * 4);
  memset(lp_ctl.contents, 0, lp_ctl.length);
  lp_y = C.buf(size_t(MAXM) * lpw.N * 4);
  lp_xn = C.buf(size_t(MAXM) * 4);
  if (lp_mode == 2) {
    lp_ref = C.buf(size_t(MAXM) * N * 4);
    lp_refi = C.buf(size_t(MAXM) * 3 * 4);
    lp_st = C.buf(16 * 4);
    memset(lp_st.contents, 0, lp_st.length);
  }
}

Model::~Model() {
  detach_kv();
  if (lp_report_owner) lp_report();
}

void Model::lp_report() const {
  if (!lp_mode || !lp_ctl) return;
  const uint32_t* c = (const uint32_t*)lp_ctl.contents;
  fprintf(stderr, "lm_prune: %u pruned heads, candidates mean %.1f max %u, largest bucket %u, overflow %u\n", c[8],
          c[8] ? double(c[9]) / c[8] : 0.0, c[10], c[12], c[11]);
  if (lp_mode == 2 && lp_st) {
    const uint32_t* s = (const uint32_t*)lp_st.contents;
    fprintf(stderr, "lm_prune check: rows %u, bound violations %u (max |y-yh|/bound %.4f), candidate logits differ %u, "
            "token differs %u, amax_m differs %u, amax_v differs %u -> %s\n", s[4], s[0], s[6] / 1e6, s[1], s[2], s[3], s[5],
            (s[0] | s[1] | s[2] | s[3] | s[5]) ? "FAIL" : "exact");
  }
}

static void pick_split(uint32_t N, uint32_t K, uint32_t gs, uint32_t slots, bool big_gpu, uint32_t& sgs, uint32_t& ksplit) {
  const uint32_t G = K / gs, nf = N / 32 * slots;
  static const bool tab = !(getenv("DANKATTN_SPLIT_TAB") && atoi(getenv("DANKATTN_SPLIT_TAB")) == 0);
  // sweep aid: DANKATTN_SPLIT_OVR="N:K:sgs:ksplit[:grouped][,...]" (grouped defaults to 0)
  if (const char* o = getenv("DANKATTN_SPLIT_OVR")) {
    for (const char* p = o; p && *p;) {
      unsigned n, k, s, x, g = 0;
      const int got = sscanf(p, "%u:%u:%u:%u:%u", &n, &k, &s, &x, &g);
      if (got >= 4 && n == N && k == K && (g != 0) == (slots > 1) && G % (s * x) == 0) { sgs = s; ksplit = x; return; }
      p = strchr(p, ',');
      if (p) p++;
    }
  }
  if (tab && !big_gpu)
    for (auto& r : split_tab_small)
      if (r[0] == N && r[1] == K && r[2] == gs && (r[5] != 0) == (slots > 1) && G % (r[3] * r[4]) == 0) { sgs = r[3]; ksplit = r[4]; return; }
  if (tab)
    for (auto& r : split_tab)
      if (r[0] == N && r[1] == K && r[2] == gs && (r[5] != 0) == (slots > 1) && G % (r[3] * r[4]) == 0) { sgs = r[3]; ksplit = r[4]; return; }
  uint32_t s_tot = G;
  for (uint32_t s = 1; s <= G; s++)
    if (G % s == 0 && nf * s >= 1024) { s_tot = s; break; }
  for (;;) {
    sgs = 1;
    for (uint32_t c = 8; c >= 2; c--)
      if (s_tot % c == 0) { sgs = c; break; }
    ksplit = s_tot / sgs;
    if (ksplit <= 16) break;
    uint32_t nx = 1;  // the cross-threadgroup reduce holds <= 16 partials
    for (uint32_t s = s_tot - 1; s >= 1; s--)
      if (G % s == 0) { nx = s; break; }
    s_tot = nx;
  }
}

// Packs and the register-direct kernels use the same fixed cooperative tensor layout.
static void require_fragment_layout(mtl::Ctx& C) {
  const auto source = mtl::slurp(mtl::tree_root() + "/engine/kernels/fragment_layout.metal");
  const auto pipeline = C.pipe(source, "check_fragment_layout");
  auto result = C.buf(32 * sizeof(uint32_t));
  auto cb = [C.q commandBuffer];
  auto enc = [cb computeCommandEncoder];
  [enc setComputePipelineState:pipeline];
  [enc setBuffer:result offset:0 atIndex:0];
  [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  [enc endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.error) mtl::die("Qwen4 fragment layout probe", cb.error);
  const auto* valid = static_cast<const uint32_t*>(result.contents);
  for (uint32_t lane = 0; lane < 32; ++lane)
    if (!valid[lane])
      mtl::die("Qwen4: incompatible Metal cooperative tensor layout; this GPU needs a layout-aware kernel");
}

static id<MTLResidencySet> make_kv_set(id<MTLDevice> dev) {
  MTLResidencySetDescriptor* desc = [MTLResidencySetDescriptor new];
  desc.label = @"dankattn-kv";
  NSError* error = nil;
  auto rs = [dev newResidencySetWithDescriptor:desc error:&error];
  if (!rs) mtl::die("KV residency set", error);
  return rs;
}

void Model::attach_kv(id<MTLResidencySet> rs) {
  [rs commit];
  [rs requestResidency];
  [C.q addResidencySet:rs];
  if (mtl4) mtl4->add_residency_set(rs);
  kv_rs = rs;
  const char* interval = getenv("DANKATTN_RESIDENCY_MS");
  kv_residency.start({rs}, interval ? atoll(interval) : 1000);
}

void Model::detach_kv() {
  if (!kv_rs) return;
  kv_residency.stop();
  [C.q removeResidencySet:kv_rs];
  if (mtl4) mtl4->remove_residency_set(kv_rs);
  [kv_rs endResidency];
  // A cancelled timer can still retain the set until its handler returns.
  [kv_rs removeAllAllocations];
  [kv_rs commit];
  kv_rs = nil;
}

#ifdef DANKATTN_RETENTION_BENCH
void Model::allocate_kv(Layer& l, uint32_t rows, id<MTLResidencySet> rs, size_t live, bool omit_index) {
#else
void Model::allocate_kv(Layer& l, uint32_t rows, id<MTLResidencySet> rs, size_t live) {
#endif
  auto buffer = [&](size_t bytes) -> id<MTLBuffer> {
    const auto options = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked;
    if (heap_kv) {
      auto heap = C.heap(bytes);
      auto b = [heap newBufferWithLength:bytes options:options offset:0];
      if (!b) mtl::die("pool cache placement");
      mtl4->add_heap(heap);
      return b;
    }
    if (!rs) return C.buf(bytes);  // fixed-size shared lanes
    // C.buf would also register these buffers permanently in MTL4 own_rs.
    auto b = [C.dev newBufferWithLength:bytes options:options];
    if (!b) mtl::die("KV buffer allocation");
    C.allocated += bytes;
    [rs addAllocation:b];
    return b;
  };
  auto Kc = buffer(kv_bytes(rows));
  auto Vc = buffer(kv_bytes(rows));
#ifdef DANKATTN_RETENTION_BENCH
  if (omit_index) {
    // Replacement starts empty. The pager restores only the two KV planes.
    C.allocated -= l.Kc.length + l.Vc.length + l.rawk.length + l.bk.length;
    l.Kc = Kc;
    l.Vc = Vc;
    l.rawk = nil;
    l.bk = nil;
    return;
  }
#endif
  auto rawk = buffer(size_t(rows) * ihd * 2);
  auto bk = buffer(size_t(rows / ratio + 128) * ihd * 4);  // score tiles read whole groups
  if (live) {
    auto copy_plane = [&](id<MTLBuffer> src, id<MTLBuffer> dst) {
      auto* from = static_cast<const uint8_t*>(src.contents);
      auto* to = static_cast<uint8_t*>(dst.contents);
      if (!kv8) {
        memcpy(to, from, kv_bytes(live));
        return;
      }
      memcpy(to, from, kv_data(live));
      memcpy(to + kv_data(rows), from + kv_data(kv_cap), kv_bytes(live) - kv_data(live));
    };
    copy_plane(l.Kc, Kc);
    copy_plane(l.Vc, Vc);
    memcpy(rawk.contents, l.rawk.contents, live * ihd * 2);
    memcpy(bk.contents, l.bk.contents, std::min<size_t>(l.bk.length, ((live + ratio - 1) / ratio) * ihd * 4));
  }
  C.allocated -= l.Kc.length + l.Vc.length + l.rawk.length + l.bk.length;
  l.Kc = Kc;
  l.Vc = Vc;
  l.rawk = rawk;
  l.bk = bk;
}

#ifdef DANKATTN_RETENTION_BENCH
bool Model::replace_retained_kv(uint32_t new_kv_cap) {
  if (heap_kv || !kv_rs || !new_kv_cap || new_kv_cap > cap || !ratio || new_kv_cap % ratio || new_kv_cap % 4)
    return false;
  if (mtl4 && mtl4->enabled) mtl4->wait_pending();
  wait_state_copies();
  auto fence = [C.q commandBuffer];
  if (!fence) return false;
  [fence commit];
  [fence waitUntilCompleted];
  if (fence.error) return false;

  // The caller restores the prefix from the pager. pos remains logical.
  detach_kv();
  auto rs = make_kv_set(C.dev);
  auto replace = [&](Layer& l) {
    if (l.attn) {
      // pack.py concatenates Q/gate, K, V, indexer. Codes and scales both
      // start with N/32 in layout.py. Preserve mm's up-to-four-tile groups.
      l.dense_in = l.in;
      const uint32_t n = 2 * (nh + nkv) * hd;
      const auto idx = l.in.rows.find("idx");
      if (n >= 2048 && n % 128 == 0 && l.in.N % 128 == 0 && l.in.experts == 1 &&
          l.in.N == n + (inh + 1) * ihd && idx != l.in.rows.end() &&
          idx->second.first == n && idx->second.second == l.in.N)
        l.dense_in.N = n;
      @autoreleasepool { allocate_kv(l, new_kv_cap, rs, 0, retention.dense_no_idx); }
    }
  };
  for (auto& l : L) replace(l);
  replace(mtp);
  attach_kv(rs);
  kv_cap = new_kv_cap;
  if (mtl4) mtl4->clear_baked_tables();
  return true;
}

size_t Model::kv_allocated_bytes() const {
  auto bytes = [](const Layer& l) -> size_t {
    // KV8 scale planes are part of Kc and Vc.
    return l.attn ? l.Kc.length + l.Vc.length + l.rawk.length + l.bk.length : 0;
  };
  size_t total = bytes(mtp);
  for (const auto& l : L) total += bytes(l);
  return total;
}
#endif
void Model::ensure_kv_cap(size_t needed_end, size_t live_hint) {
  if (needed_end <= kv_cap) return;
  if (needed_end > cap) mtl::die("kv_cap exceeds logical cap");
  uint32_t new_cap = kv_cap;
  while (new_cap < needed_end && new_cap < cap)
    new_cap = std::min<size_t>(cap, size_t(new_cap) * 2);
  resize_kv(new_cap, live_hint);
}

void Model::resize_kv(uint32_t new_cap, size_t live_hint) {
  if (new_cap == kv_cap) return;
  if (heap_kv || !kv_rs || new_cap > cap || pos > new_cap || mtp_pos > new_cap || live_hint > new_cap)
    mtl::die("invalid KV resize");
  const uint32_t old_cap = kv_cap;
  if (mtl4 && mtl4->enabled) {
    mtl4->wait_pending();
    mtl4->wait_copies();
  }
  auto fence = [C.q commandBuffer];
  if (!fence) mtl::die("KV queue fence");
  [fence commit];
  [fence waitUntilCompleted];
  if (fence.error) mtl::die("KV queue fence", fence.error);
  const size_t live_trunk = std::min<size_t>(kv_cap, std::max<size_t>(pos, live_hint));
  const size_t live_mtp = std::min<size_t>(kv_cap, std::max<size_t>(mtp_pos, live_hint));
  detach_kv();
  auto new_rs = make_kv_set(C.dev);
  for (auto& l : L) {
    if (!l.attn) continue;
    @autoreleasepool { allocate_kv(l, new_cap, new_rs, live_trunk); }
  }
  if (mtp.attn) {
    @autoreleasepool { allocate_kv(mtp, new_cap, new_rs, live_mtp); }
  }
  attach_kv(new_rs);
  kv_cap = new_cap;
  if (mtl4) mtl4->clear_baked_tables();
  fprintf(stderr, "dankattn: lazy KV %s %u -> %u (live=%zu)\n", kv_cap > old_cap ? "grew" : "shrank", old_cap, kv_cap, live_trunk);
}

Model::Model(const std::string& pack_dir, uint32_t capacity, const Model* share, bool pool_storage) : dir(pack_dir), cap(capacity) {
  if (share) C = share->C;
  else require_fragment_layout(C);
  C.made.clear();
  const bool want_mtl4 = dankattn::env_b("DANKATTN_MTL4", true);
  if (!share && want_mtl4) {
    mtl4 = new dankattn::Mtl4Runtime();
    mtl4->init(C.dev);
  } else if (share && share->mtl4 && share->mtl4->enabled) {
    mtl4 = share->mtl4;
  }
  const bool want_state_rs = getenv("DANKATTN_RESIDENCY_STATE") &&
                             (!getenv("DANKATTN_RESIDENCY_MS") || atoll(getenv("DANKATTN_RESIDENCY_MS")) > 0);
  C.track = want_state_rs || (mtl4 && mtl4->enabled);
  NSDictionary* man = jload(dir + "/manifest.json", &pack_identity);
  NSDictionary* cfg = man[@"config"];
  H = [cfg[@"hidden_size"] unsignedIntValue];
  HC = [cfg[@"hc_count"] unsignedIntValue];
  R = [cfg[@"hc_lowrank"] unsignedIntValue];
  nL = [cfg[@"num_hidden_layers"] unsignedIntValue];
  vocab = [cfg[@"vocab_size"] unsignedIntValue];
  E = [cfg[@"num_experts"] unsignedIntValue];
  topk = [cfg[@"num_experts_per_tok"] unsignedIntValue];
  I = [cfg[@"moe_intermediate_size"] unsignedIntValue];
  id eosv = cfg[@"eos_token_id"];
  eos = [eosv isKindOfClass:[NSArray class]] ? [eosv[0] unsignedIntValue] : [eosv unsignedIntValue];
  nh = [cfg[@"num_attention_heads"] unsignedIntValue];
  nkv = [cfg[@"num_key_value_heads"] unsignedIntValue];
  hd = [cfg[@"head_dim"] unsignedIntValue];
  inh = [cfg[@"indexer_n_heads"] unsignedIntValue];
  ihd = [cfg[@"indexer_head_dim"] unsignedIntValue];
  ratio = [cfg[@"indexer_compress_ratio"] unsignedIntValue];
  budget = [cfg[@"indexer_budget"] unsignedIntValue];
  nk = [cfg[@"linear_num_key_heads"] unsignedIntValue];
  nv = [cfg[@"linear_num_value_heads"] unsignedIntValue];
  dk = [cfg[@"linear_key_head_dim"] unsignedIntValue];
  dv = [cfg[@"linear_value_head_dim"] unsignedIntValue];
  NSDictionary* rp = cfg[@"rope_parameters"];
  rope_theta = [rp[@"rope_theta"] doubleValue];
  rot = uint32_t(hd * [rp[@"partial_rotary_factor"] doubleValue]);
  for (NSNumber* n in cfg[@"ple_layer_ids"]) ple_layers.push_back([n intValue] - 1);
  // dense Qwen4 (model_type qwen4): a SwiGLU per layer, no experts, no PLE
  dense = cfg[@"num_experts"] == nil;
  if (dense) {
    E = topk = I = 0;
    If = [cfg[@"intermediate_size"] unsignedIntValue];
    if (!If || If % 32) mtl::die("dense pack: intermediate_size missing or not a multiple of 32");
    if (!ple_layers.empty()) mtl::die("dense pack with PLE layers: not a known layout");
  }
  if (!inh || 16 % inh || ihd % 8) mtl::die("indexer: qsa_scores needs indexer_n_heads dividing 16 and indexer_head_dim a multiple of 8");
  {  // GDN output gate: transformers' output_gate_type, else hidden_act (pack.py writes it out)
    id og = cfg[@"output_gate_type"];
    if (!og || og == [NSNull null]) og = cfg[@"hidden_act"];
    gdn_silu = [og isEqualToString:@"silu"];
    if (!gdn_silu && ![og isEqualToString:@"sigmoid"]) mtl::die("unsupported GDN output gate (want sigmoid or silu)");
  }

  // map pack files without copying; keep them resident
  auto t0 = std::chrono::steady_clock::now();
  size_t total = 0;
  if (share) {
    files = share->files;
  } else {
  id<MTLResidencySet> rs;
  {
    MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
    d.label = @"dankattn-weights";
    NSError* e = nil;
    rs = [C.dev newResidencySetWithDescriptor:d error:&e];
    if (!rs) mtl::die("residency set", e);
  }
  for (NSString* f in man[@"files"]) {
    std::string fn = [f UTF8String];
    mtl::check_pack_filename(fn);
    std::string p = dir + "/" + fn;
    id<MTLBuffer> b = dankattn::mmap_file(C.dev, p, total, MAP_SHARED, &pack_identity);
    [rs addAllocation:b];
    files.push_back(b);
  }
  [rs commit];
  [rs requestResidency];
  [C.q addResidencySet:rs];
  if (mtl4 && mtl4->enabled) mtl4->add_residency_set(rs);
  // macOS drops the wiring a few seconds after the GPU goes idle, so the first step of the next
  // request pays for wiring the pack again. DANKATTN_RESIDENCY_MS > 0 asks again on a timer (0 = off).
  residency.start({rs}, getenv("DANKATTN_RESIDENCY_MS") ? atoll(getenv("DANKATTN_RESIDENCY_MS")) : 1000);
  }

  NSDictionary* T = man[@"tensors"];
  fused_layout = man[@"layout"] != nil;
  // Pack features this engine implements; a pack that declares anything else is refused at load.
  for (NSString* r in man[@"requires"]) {
    static NSSet* known = [NSSet setWithArray:@[@"w16", @"act_fp16"]];
    if (![known containsObject:r]) mtl::die(("pack requires '" + std::string([r UTF8String]) + "', which this engine lacks (update DankAttn)").c_str());
  }
  if (man[@"act_dtype"] && ![man[@"act_dtype"] isEqual:@"fp16"] && ![man[@"act_dtype"] isEqual:@"bf16"])
    mtl::die(("pack act_dtype '" + std::string([man[@"act_dtype"] UTF8String]) + "' unsupported").c_str());
  act_fp16 = [man[@"act_dtype"] isEqual:@"fp16"];
  if (act_fp16) fprintf(stderr, "dankattn: ACT_FP16=1 (fp16 matmul2d activations)\n");
  if (dense && ![man[@"layout"][@"ffn_gu"] isEqual:@"gate_then_up"]) mtl::die("dense pack: ffn.gu layout is not gate_then_up (repack)");
  NSString* dname = C.dev.name;
  big_gpu = dname && ([dname containsString:@"Ultra"] || [dname containsString:@"Max"]);
  auto lin = [&](const std::string& name, uint32_t slots = 1) {
    NSDictionary* t = T[@(name.c_str())];
    if (!t) mtl::die(("missing tensor " + name).c_str());
    Lin l;
    l.woff = [t[@"off"] unsignedLongLongValue];
    l.w = mtl::checked_file(files, [t[@"file"] unsignedIntValue], l.woff, 0, name);
    l.N = [t[@"N"] unsignedIntValue];
    l.K = [t[@"K"] unsignedIntValue];
    l.bits = [t[@"bits"] unsignedIntValue];
    l.gs = [t[@"gs"] unsignedIntValue];
    l.experts = [t[@"experts"] unsignedIntValue];
    if (l.bits == 16) {
      l.s = l.w;
      l.soff = 0;
      if (l.gs == 0) l.gs = 32;
      has_w16 = true;
    } else {
      l.soff = [t[@"soff"] unsignedLongLongValue];
      l.s = mtl::checked_file(files, [t[@"sfile"] unsignedIntValue], l.soff, 0, name + ".scales");
    }
    NSDictionary* rows = t[@"rows"];
    for (NSString* k in rows) l.rows[[k UTF8String]] = {[rows[k][0] unsignedIntValue], [rows[k][1] unsignedIntValue]};
    pick_split(l.N, l.K, l.gs, slots, big_gpu, l.sgs, l.ksplit);
    return l;
  };
  auto raw = [&](const std::string& name) {
    NSDictionary* t = T[@(name.c_str())];
    if (!t) mtl::die(("missing tensor " + name).c_str());
    Raw r;
    r.off = [t[@"off"] unsignedLongLongValue];
    r.bytes = [t[@"bytes"] unsignedLongLongValue];
    r.b = mtl::checked_file(files, [t[@"file"] unsignedIntValue], r.off, r.bytes, name);
    return r;
  };
  const bool ultra = [dname isEqualToString:@"Apple M5 Ultra"];
  const bool qsa_shape = ratio == 4 && budget == 2048 && inh == 4 && ihd == 128;
  const bool prime_layout = ultra && qsa_shape && act_fp16 && H == 2048 && HC == 4 && VMAX == 16;
  // Explicit lazy/eager settings retain their original lending semantics.
  const bool can_lend = pool_storage && !share && mtl4 && mtl4->enabled && !want_state_rs &&
                        kv8 && fused_layout && prime_layout && nkv == 2 && hd == 256;
  elastic = share ? pool_storage && share->elastic :
      can_lend && !getenv("DANKATTN_LAZY_KV") && !getenv("DANKATTN_KV_INIT_CAP") &&
      dankattn::plan::elastic_pool(cap, MAXM);
  kv_cap = cap;
  if (!share && dankattn::env_b("DANKATTN_LAZY_KV", cap > 262144 && (!can_lend || elastic))) {
    uint32_t init_cap = dankattn::plan::pool_rows;
    if (const char* value = getenv("DANKATTN_KV_INIT_CAP")) {
      const char* end = value + strlen(value);
      const auto result = std::from_chars(value, end, init_cap);
      if (result.ec != std::errc{} || result.ptr != end)
        mtl::die("invalid DANKATTN_KV_INIT_CAP");
    }
    if (!std::has_single_bit(init_cap) || !ratio || init_cap % ratio || init_cap % 4)
      mtl::die("DANKATTN_KV_INIT_CAP must be a positive power of two divisible by ratio and 4");
    kv_cap = std::min(cap, init_cap);
    lazy_kv = kv_cap < cap;
    if (lazy_kv)
      fprintf(stderr, "dankattn: lazy KV enabled: kv_cap=%u (logical cap=%u)\n", kv_cap, cap);
  }
  heap_kv = can_lend && !lazy_kv;
  id<MTLResidencySet> cache_rs = (!share || elastic) && !heap_kv ? make_kv_set(C.dev) : nil;
  NSArray* lt = cfg[@"layer_types"];
  L.resize(nL);
  for (uint32_t i = 0; i < nL; i++) {
    Layer& l = L[i];
    std::string d = "L" + std::to_string(i);
    l.attn = ![lt[i] isEqualToString:@"linear_attention"];
    l.ahc_dn = lin(d + ".ahc.dn");
    l.ahc_up = lin(d + ".ahc.up");
    l.ahc_norm = raw(d + ".ahc.norm");
    l.mhc_dn = lin(d + ".mhc.dn");
    l.mhc_up = lin(d + ".mhc.up");
    l.mhc_norm = raw(d + ".mhc.norm");
    if (l.attn) {
      l.in = lin(d + ".attn.in");
      l.out = lin(d + ".attn.o");
      l.q_norm = raw(d + ".attn.q_norm");
      l.k_norm = raw(d + ".attn.k_norm");
      l.iq_norm = raw(d + ".attn.indexer.q_layernorm");
      l.ik_norm = raw(d + ".attn.indexer.k_layernorm");
      @autoreleasepool { allocate_kv(l, kv_cap, cache_rs); }
    } else {
      l.in = lin(d + ".gdn.in");
      l.out = lin(d + ".gdn.out");
      l.conv = raw(d + ".gdn.conv");
      l.A_log = raw(d + ".gdn.A_log");
      l.dt_bias = raw(d + ".gdn.dt_bias");
      l.gnorm = raw(d + ".gdn.norm");
      l.S = C.buf(size_t(nv) * dk * dv * 4);
      // decode/verify rows only (prefill reads yin). Joint speculation would need MP rows here,
      // 4.6 GiB per slot, so it stays off until it is correct (generate_spec_lanes refuses).
      // only one step is in flight and lanes commit from the driver's, so share-mode slots use the driver's
      l.gin = share ? share->L[i].gin : C.buf(size_t(MAXM) * l.in.N * 4);
      l.convh = C.buf(size_t(2) * 3 * (2 * nk * dk + nv * dv) * 4);
    }
    if (dense) {
      l.ffn_gu = lin(d + ".ffn.gu");
      l.ffn_dn = lin(d + ".ffn.dn");
      if (l.ffn_gu.N != 2 * If || l.ffn_dn.K != If) mtl::die(("dense pack: " + d + ".ffn shapes do not match intermediate_size").c_str());
    } else {
    l.moe_in = lin(d + ".moe.in");
    l.moe_sdown = lin(d + ".moe.sdown");
    // split sized for one row (topk experts); fixed for every M so row bits never change
    l.moe_gu = lin(d + ".moe.gu", topk);
    l.moe_dn = lin(d + ".moe.dn", topk);
    }
    for (int pl : ple_layers)
      if (pl == int(i)) {
        l.ple = true;
        l.ple_kv = lin(d + ".ple.kv");
        l.ple_nk = raw(d + ".ple.norm_key");
        l.ple_nq = raw(d + ".ple.norm_query");
        l.ple_nc = raw(d + ".ple.norm_conv");
        l.ple_conv = raw(d + ".ple.conv");
        l.plehist = C.buf(size_t(2) * 9 * H * HC * 4);
      }
  }
  if (T[@"MTP.attn.in"] && dense) mtl::die("dense pack with an MTP head: no dense MTP layout yet (MoE-shaped only)");
  if (T[@"MTP.attn.in"]) {
    has_mtp = true;
    Layer& l = mtp;
    l.attn = true;
    l.ahc_dn = lin("MTP.ahc.dn");
    l.ahc_up = lin("MTP.ahc.up");
    l.ahc_norm = raw("MTP.ahc.norm");
    l.mhc_dn = lin("MTP.mhc.dn");
    l.mhc_up = lin("MTP.mhc.up");
    l.mhc_norm = raw("MTP.mhc.norm");
    l.in = lin("MTP.attn.in");
    l.out = lin("MTP.attn.o");
    l.q_norm = raw("MTP.attn.q_norm");
    l.k_norm = raw("MTP.attn.k_norm");
    l.iq_norm = raw("MTP.attn.indexer.q_layernorm");
    l.ik_norm = raw("MTP.attn.indexer.k_layernorm");
    @autoreleasepool { allocate_kv(l, kv_cap, cache_rs); }
    l.moe_in = lin("MTP.moe.in");
    l.moe_sdown = lin("MTP.moe.sdown");
    l.moe_gu = lin("MTP.moe.gu", topk);
    l.moe_dn = lin("MTP.moe.dn", topk);
    mtp_mix_dn = lin("MTP.mix.dn");
    mtp_mix_up = lin("MTP.mix.up");
    mtp_mix_norm = raw("MTP.mix.norm");
    mtp_fc_emb = lin("MTP.fc_emb");
    mtp_fc_hid = lin("MTP.fc_hid");
    mtp_norm_emb = raw("MTP.norm_emb");
    mtp_norm_hid = raw("MTP.norm_hid");
    if (T[@"MTP.lm_head_sub"] && !(getenv("DANKATTN_FULL_DRAFT_HEAD") && atoi(getenv("DANKATTN_FULL_DRAFT_HEAD")) != 0)) {
      mtp_head = lin("MTP.lm_head_sub");
      sub_ids = raw("MTP.lm_head_sub_ids");
      has_draft_head = has_sub_head = true;
    } else if (T[@"MTP.lm_head_w4"]) {
      mtp_head = lin("MTP.lm_head_w4");
      has_draft_head = true;
    }
  }
  mix_dn = lin("mix.dn");
  mix_up = lin("mix.up");
  mix_norm = raw("mix.norm");
  lm_head = lin("lm_head");
  embed = raw("embed");
  if (share) {
    vision = share->vision;
  } else if (!(getenv("DANKATTN_VISION") && atoi(getenv("DANKATTN_VISION")) == 0)) {
    auto v = std::make_shared<QVision>();
    if (v->load(C, dir + "/vision")) {
      if (v->out_H != H) mtl::die("vision sub-pack: out_hidden_size != hidden_size");
      if (!v->mrope_interleaved || v->mrope_section[0] + v->mrope_section[1] + v->mrope_section[2] != rot / 2)
        mtl::die("vision sub-pack: only interleaved MRoPE with sections summing to rot / 2 is supported");
      vision = v;
      fprintf(stderr, "dankattn: vision tower %u blocks, %.0f MB\n", v->nL, v->mapped_bytes / 1e6);
    }
  }

  // kernels
  const std::string kdir = mtl::tree_root() + "/engine/kernels/";
  std::string mm = mtl::slurp(kdir + "mm2.metal");
  std::string ops = mtl::slurp(kdir + "ops.metal");
  if (dankattn::env_b("DANKATTN_LP_TOP2", true)) ops = "#define LP_TOP2 1\n" + ops;
  std::string at = mtl::slurp(kdir + "attn.metal");
  if (act_fp16) {
    mm = "#define ACT_FP16 1\n" + mm;
    ops = "#define ACT_FP16 1\n" + ops;
    at = "#define ACT_FP16 1\n" + at;
  }
  std::map<std::string, std::string> b16 = {{"XMASK", "1"}};
  if (getenv("DANKATTN_PF")) b16["PF"] = getenv("DANKATTN_PF");
  if (getenv("DANKATTN_XMASK") && atoi(getenv("DANKATTN_XMASK")) == 0) b16.erase("XMASK");
  if (getenv("DANKATTN_XFIRST") && atoi(getenv("DANKATTN_XFIRST")) != 0) b16["XFIRST"] = "1";
  auto with = [&](std::map<std::string, std::string> m, std::map<std::string, std::string> extra) {
    for (auto& [k, v] : extra) m[k] = v;
    return m;
  };
  // an mm2 pipeline, plus its TILES 2 / 4 twins when steps can exceed 16 rows (not for gathered tiles)
  auto mm2pipe = [&](std::map<std::string, std::string> d) {
    id<MTLComputePipelineState> p = C.pipe(mm, "mm2", d);
    if (false && !d.count("GATHER"))  // TILES 2 / 4 twins: unused (wide steps run TILES 1 blocks)
      mm2_tiled[(__bridge void*)p] = {C.pipe(mm, "mm2", with(d, {{"TILES", "2"}})), C.pipe(mm, "mm2", with(d, {{"TILES", "4"}}))};
    return p;
  };
  k_mm_w8g128 = mm2pipe(with(b16, {{"WBITS", "8"}, {"GS", "128"}}));
  k_mm_w8g64 = mm2pipe(with(b16, {{"WBITS", "8"}, {"GS", "64"}}));
  k_mm_w4g128 = mm2pipe(with(b16, {{"WBITS", "4"}, {"GS", "128"}}));
  k_mm_w4g128_grp = mm2pipe(with(b16, {{"WBITS", "4"}, {"GS", "128"}, {"GROUPED", "1"}}));
  k_mm_w4g64_grp = mm2pipe(with(b16, {{"WBITS", "4"}, {"GS", "64"}, {"GROUPED", "1"}}));
  for (auto& ly : L) has_e8 = has_e8 || ly.moe_gu.bits == 8 || ly.moe_dn.bits == 8;
  if (has_draft_head || mtp.moe_gu.N) has_e8 = has_e8 || mtp.moe_gu.bits == 8 || mtp.moe_dn.bits == 8;
  if (has_e8) {
    k_mm_w8g128_grp = mm2pipe(with(b16, {{"WBITS", "8"}, {"GS", "128"}, {"GROUPED", "1"}}));
    k_mm_w8g64_grp = mm2pipe(with(b16, {{"WBITS", "8"}, {"GS", "64"}, {"GROUPED", "1"}}));
  }
  k_mm_w4g64 = mm2pipe(with(b16, {{"WBITS", "4"}, {"GS", "64"}}));
  for (int b4 = 0; b4 < 2; b4++)
    for (int gi = 0; gi < 2; gi++) {
      std::map<std::string, std::string> d = with(b16, {{"WBITS", b4 ? "4" : "8"}, {"GS", gi ? "64" : "128"}});
      k_epi1[b4][gi] = mm2pipe(with(d, {{"EPI", "1"}}));
      k_epi2[b4][gi] = mm2pipe(with(d, {{"EPI", "2"}}));
    }
  use_mmp = !getenv("DANKATTN_NO_MMP");
  pf_mm = getenv("DANKATTN_PF_MM") != nullptr;
  red2 = getenv("DANKATTN_RED2") ? atoi(getenv("DANKATTN_RED2")) != 0 : red2;
  rmask_ok = !(getenv("DANKATTN_RMASK") && !atoi(getenv("DANKATTN_RMASK")));
  {
    auto mbv = [](const char* k, double d) { return size_t((getenv(k) ? atof(getenv(k)) : d) * 1048576) & ~size_t(4095); };
    const bool ride = getenv("DANKATTN_RIDE") ? (atoi(getenv("DANKATTN_RIDE")) != 0) : big_gpu;
    if (ride) {
      pf_hc = mbv("DANKATTN_PF_HC", 2);
      pf_gdn = mbv("DANKATTN_PF_GDN", 2);
      pf_route = mbv("DANKATTN_PF_ROUTE", 2);
      pf_comb = mbv("DANKATTN_PF_COMB", 2);
    } else {
      pf_hc = pf_gdn = pf_route = pf_comb = 0;
    }
  }
  if (getenv("DANKATTN_PF_MB")) pf_mb = size_t(atof(getenv("DANKATTN_PF_MB")) * 1048576) & ~size_t(4095);
  if (getenv("DANKATTN_MMP_MIN")) mmp_min = uint32_t(atoi(getenv("DANKATTN_MMP_MIN")));
  if (getenv("DANKATTN_MMP_CH")) mmp_ch = uint32_t(atoi(getenv("DANKATTN_MMP_CH")));
  attn_mma = !getenv("DANKATTN_ATTN_SCALAR") && hd == 256 && nh / nkv <= 16;
  for (int gi = 0; gi < 2; gi++)
    k_frag_q8[gi] = C.pipe(mm, "frag_q8", with(b16, {{"GS", gi ? "64" : "128"}}));
  for (int gi = 0; gi < 2; gi++)
    for (int ep = 0; ep < 3; ep++)
      k_mm_sm[gi][ep] = C.pipe(mm, "mm_sm", with(b16, {{"WBITS", "8"}, {"GS", gi ? "64" : "128"}}), {{0u, ep}});
  const bool pf_fast_cfg = !(getenv("DANKATTN_PF_FAST") && atoi(getenv("DANKATTN_PF_FAST")) == 0);
  const bool hc_q8_on = !act_fp16 && !(getenv("DANKATTN_HC_Q8") && atoi(getenv("DANKATTN_HC_Q8")) == 0);
  const bool hn_bf16 = !act_fp16 && pf_fast_cfg && hc_q8_on &&
                       !(getenv("DANKATTN_HN_BF16") && atoi(getenv("DANKATTN_HN_BF16")) == 0) &&
                       attn_mma && (H % 128u) == 0u && fused_layout && !L.empty() && L[0].ahc_dn.gs == 128 &&
                       mix_dn.gs == 128;
  const bool yd_bf16 = !act_fp16 && !(getenv("DANKATTN_YD_BF16") && atoi(getenv("DANKATTN_YD_BF16")) == 0);
  for (int b4 = 0; b4 < 2; b4++)
    for (int gi = 0; gi < 2; gi++)
      for (int ep = 0; ep < 3; ep++) {
        k_mmp[b4][gi][ep] = C.pipe(mm, "mmp", with(b16, {{"WBITS", b4 ? "4" : "8"}, {"GS", gi ? "64" : "128"}, {"EPI", std::to_string(ep)}, {"MMP_CH", std::to_string(mmp_ch)}}));
        k_mmp_nf2[b4][gi][ep] = C.pipe(mm, "mmp", with(b16, {{"WBITS", b4 ? "4" : "8"}, {"GS", gi ? "64" : "128"}, {"EPI", std::to_string(ep)}, {"MMP_CH", "8"}, {"MMP_NF", "2"}, {"MMP_FAST", "1"}}));
        k_mmp_nf1f[b4][gi][ep] = C.pipe(mm, "mmp", with(b16, {{"WBITS", b4 ? "4" : "8"}, {"GS", gi ? "64" : "128"}, {"EPI", std::to_string(ep)}, {"MMP_CH", std::to_string(mmp_ch)}, {"MMP_NF", "1"}, {"MMP_FAST", "1"}}));
        if (attn_mma) {
          static const int mmp_kc = getenv("DANKATTN_MMP_KC") ? atoi(getenv("DANKATTN_MMP_KC")) : 16;
          auto d_i8 = with(b16, {{"WBITS", b4 ? "4" : "8"}, {"GS", gi ? "64" : "128"}, {"EPI", std::to_string(ep)}, {"MMP_CH", "8"}, {"MMP_NF", "2"}, {"MMP_FAST", "1"}, {"MMP_I8", "1"}, {"MMP_KC", std::to_string(mmp_kc)}});
          if (ep == 2 && hn_bf16) d_i8["HN_BF16"] = "1";
          k_mmp_i8[b4][gi][ep] = C.pipe(mm, "mmp", d_i8);
        }
      }
  if (has_w16) {
    const auto d16 = with(b16, {{"WBITS", "16"}, {"GS", "32"}});
    k_mm_w16 = mm2pipe(d16);
    k_epi1_w16 = mm2pipe(with(d16, {{"EPI", "1"}}));
    k_epi2_w16 = mm2pipe(with(d16, {{"EPI", "2"}}));
    for (int ep = 0; ep < 3; ep++) {
      k_mmp_w16[ep] = C.pipe(mm, "mmp", with(d16, {{"EPI", std::to_string(ep)}, {"MMP_CH", std::to_string(mmp_ch)}}));
      k_mmp_w16_nf2[ep] = C.pipe(mm, "mmp", with(d16, {{"EPI", std::to_string(ep)}, {"MMP_CH", "8"}, {"MMP_NF", "2"}, {"MMP_FAST", "1"}}));
      k_mmp_w16_nf1f[ep] = C.pipe(mm, "mmp", with(d16, {{"EPI", std::to_string(ep)}, {"MMP_CH", std::to_string(mmp_ch)}, {"MMP_NF", "1"}, {"MMP_FAST", "1"}}));
    }
  }

  for (int b8 = 0; b8 < (has_e8 ? 2 : 1); b8++) {
    const char* wb = b8 ? "8" : "4";
    for (int gi = 0; gi < 2; gi++)
      k_epi3[b8][gi] = mm2pipe(with(with(b16, {{"WBITS", wb}, {"GS", gi ? "64" : "128"}, {"GROUPED", "1"}}), {{"EPI", "3"}}));
    for (int gi = 0; gi < 2; gi++) {
      const auto d = with(b16, {{"WBITS", wb}, {"GS", gi ? "64" : "128"}, {"GROUPED", "1"}, {"GATHER", "1"}});
      k_epi3_ga[b8][gi] = mm2pipe(with(d, {{"EPI", "3"}}));
      k_grp_ga[b8][gi] = mm2pipe(d);
    }
  }
  // Fixed K loops for routed decode. Both row widths use the same MMA,
  // group scales and ordered slice join, independent of expert occupancy.
  if (big_gpu && H == 2048 && I == 512 && topk == 8 && !pf_mm && !red2 &&
      b16.count("XMASK") && dankattn::env_b("DANKATTN_MM_EXPERT", true)) {
    auto add = [&](const Lin& w, bool gu) {
      if ((w.bits != 4 && w.bits != 8) || (w.gs != 64 && w.gs != 128) ||
          w.ksplit != 1 || (w.sgs != 1 && w.sgs != 4)) return;
      auto original = gu ? k_epi3[w.bits == 8][w.gs == 64]
                    : w.bits == 8 ? (w.gs == 64 ? k_mm_w8g64_grp : k_mm_w8g128_grp)
                                  : (w.gs == 64 ? k_mm_w4g64_grp : k_mm_w4g128_grp);
      for (const auto& r : expert_kernels[0])
        if (r.original == original && r.k == w.K && r.slices == w.sgs) return;
      for (int wide_tile = 0; wide_tile < 2; wide_tile++) {
        auto d = with(b16, {{"WBITS", std::to_string(w.bits)}, {"GS", std::to_string(w.gs)},
                            {"GROUPED", "1"}, {"EPI", gu ? "3" : "0"}, {"ONE_K", std::to_string(w.K)},
                            {"ONE_SG", std::to_string(w.sgs)}, {"ONE_SP", "1"},
                            {"EXPERT_ROWS", wide_tile ? "16" : "8"}});
        if (!d.count("PF")) d["PF"] = std::to_string(w.gs / 32);
        expert_kernels[wide_tile].push_back({original, mm2pipe(d), w.K, w.sgs, 1});
      }
    };
    for (const auto& l : L) {
      add(l.moe_gu, true);
      add(l.moe_dn, false);
    }
  }
  // Prime on large GPUs. Only specialize the measured decode shapes, leaving
  // different split tables, activation formats and diagnostic paths alone.
  if (big_gpu && act_fp16 && has_w16 && has_e8 && H == 2048 && HC == 4 && topk == 8 &&
      !pf_mm && !red2 && dankattn::env_b("DANKATTN_MM_ONE", true)) {
    auto add = [&](id<MTLComputePipelineState> original, int bits, int gs, int ep,
                   uint32_t k, uint32_t slices, uint32_t splits, bool grouped = false) {
      auto d = with(b16, {{"WBITS", std::to_string(bits)}, {"GS", std::to_string(gs)},
                          {"EPI", std::to_string(ep)}, {"ONE_K", std::to_string(k)},
                          {"ONE_SG", std::to_string(slices)}, {"ONE_SP", std::to_string(splits)}});
      if (grouped) d["GROUPED"] = "1";
      if (bits == 8 && slices <= 2 && !d.count("PF")) d["PF"] = "2";
      row_kernels.push_back({original, mm2pipe(d), k, slices, splits});
    };
    add(k_epi1_w16, 16, 32, 1, 8192, 4, 16);
    add(k_epi2_w16, 16, 32, 2, 256, 2, 1);
    add(k_mm_w16, 16, 32, 0, 4096, 8, 1);
    add(k_mm_w16, 16, 32, 0, 2048, 4, 4);
    add(k_mm_w16, 16, 32, 0, 512, 8, 1);
    add(k_mm_w8g128, 8, 128, 0, 2048, 2, 1);
    add(k_epi3[1][1], 8, 64, 3, 2048, 1, 1, true);
    add(k_mm_w8g64_grp, 8, 64, 0, 512, 1, 1, true);
    add(k_mm_w8g128, 8, 128, 0, 2048, 4, 1);
  }
  // Same K partition as plain decode. A single tile with M shared rows per slice.
  if (big_gpu && act_fp16 && has_w16 && H == 2048 && HC == 4 && !pf_mm && !red2 &&
      dankattn::env_b("DANKATTN_MM_VERIFY", true)) {
    auto add = [&](id<MTLComputePipelineState> original, int ep, uint32_t k, uint32_t slices, uint32_t splits) {
      auto d = with(b16, {{"WBITS", "16"}, {"GS", "32"}, {"EPI", std::to_string(ep)},
                          {"ONE_K", std::to_string(k)}, {"ONE_SG", std::to_string(slices)},
                          {"ONE_SP", std::to_string(splits)}, {"VERIFY_ROWS", "1"}});
      verify_kernels.push_back({original, mm2pipe(d), k, slices, splits});
    };
    add(k_epi1_w16, 1, 8192, 4, 16);
    add(k_epi2_w16, 2, 256, 2, 1);
    add(k_mm_w16, 0, 4096, 8, 1);
    add(k_mm_w16, 0, 2048, 4, 4);
    add(k_mm_w16, 0, 512, 8, 1);
  }
  k_mm_w4g128_grp_x2 = mm2pipe(with(b16, {{"WBITS", "4"}, {"GS", "128"}, {"GROUPED", "1"}, {"XMODE", "2"}}));
  k_mm_w8g64_x1 = mm2pipe(with(b16, {{"WBITS", "8"}, {"GS", "64"}, {"XMODE", "1"}}));
  hct = getenv("DANKATTN_HCT") ? atoi(getenv("DANKATTN_HCT")) : 1024;
  if (getenv("DANKATTN_PIPEINFO")) {
    for (auto [n, pp] : std::vector<std::pair<const char*, id<MTLComputePipelineState>>>{{"w8g128", k_mm_w8g128}, {"w4g64grp", k_mm_w4g64_grp}, {"epi1w8", k_epi1[0][0]}, {"epi2w8g64", k_epi2[0][1]}, {"epi3g64", k_epi3[0][1]}})
      fprintf(stderr, "pipe %-10s maxThreads %lu simdWidth %lu\n", n, (unsigned long)pp.maxTotalThreadsPerThreadgroup, (unsigned long)pp.threadExecutionWidth);
  }
  {  // hc_pre keeps a (row, stream)'s H values in registers sized at compile time (2560 = Flash-Next)
    std::map<std::string, std::string> hd_ = {{"HCT", std::to_string(hct)}};
    if (getenv("DANKATTN_HC_SORT1")) hd_["HC_SORT1"] = "1";  // the old single-thread routing sort in hc_pre (A/B)
    if (H > 2560) hd_["HC_HMAX"] = std::to_string(H);
    // These dimensions are fixed for the lifetime of the pipeline.
    hd_["HC_WIDTH"] = std::to_string(H);
    if (topk) hd_["HC_EXPERTS"] = std::to_string(topk);
    if (H == 2048 && hct == 1024 && dankattn::env_b("DANKATTN_HC_DEC_PAIR", true))
      hd_["HC_DEC_PAIR"] = "1";
    k_hc_pre = C.pipe(ops, "hc_pre", hd_);
    if (!row_kernels.empty())
      k_hc_pre_residual = C.pipe(ops, "hc_pre", with(hd_, {{"HC_RESIDUAL", "1"}}));
    std::map<std::string, std::string> hd_pf = {{"HCT", "256"}};
    if (H > 2560) hd_pf["HC_HMAX"] = std::to_string(H);
    k_hc_pre_pf = C.pipe(ops, "hc_pre_pf", hd_pf);
    if (attn_mma && (H % 128u) == 0u) {
      auto hd_q8 = hd_pf;
      if (hn_bf16) hd_q8["HN_BF16"] = "1";
      k_hc_pre_pf_q8 = C.pipe(ops, "hc_pre_pf_q8", hd_q8);
    }
  }
  k_hc_mid = C.pipe(ops, "hc_mid");
  k_hc_mix = C.pipe(ops, "hc_mix");
  // GDN pipelines: silu-gated models compile ops.metal with GDN_GATE_SILU; sigmoid models build
  // exactly the library they did before (same source, no extra define)
  const std::map<std::string, std::string> gdn_defs =
      gdn_silu ? std::map<std::string, std::string>{{"GDN_GATE_SILU", "1"}} : std::map<std::string, std::string>{};
  auto step_defs = gdn_defs;
  if (dankattn::env_b("DANKATTN_GDN_OVERLAP", true)) step_defs["GDN_OVERLAP"] = "1";
  k_gdn = C.pipe(ops, "gdn_step", step_defs);
  if (dankattn::env_b("DANKATTN_GDN_VERIFY_FAST", true))
    k_gdn_verify = C.pipe(ops, "gdn_step", with(step_defs, {{"GDN_VERIFY_FAST", "1"}}));
  k_gdn_acc = C.pipe(ops, "gdn_step_acc", step_defs);
  if (dense) k_ffn_act = C.pipe(ops, "ffn_act");
  k_embed = C.pipe(ops, "embed");
  if (vision) k_embed_vis = C.pipe(ops, "embed_vis");
  k_argmax = C.pipe(ops, "argmax_rows");
  k_route = C.pipe(ops, "moe_route");
  k_route1 = C.pipe(ops, "moe_route1");
  if (E == 256 && I == 512 && topk == 8 && dankattn::env_b("DANKATTN_ROUTE16", true))
    k_route16 = C.pipe(ops, "moe_route16");
  k_plan = C.pipe(ops, "moe_plan");
  if (!dense) {
    k_plan_lists = C.pipe(ops, "moe_plan_lists");
    for (int b8 = 0; b8 < (has_e8 ? 2 : 1); b8++)
    for (int gi = 0; gi < 2; gi++) {
      const std::string gs = gi ? "64" : "128", wb = b8 ? "8" : "4";
      k_mmpg_gu[b8][gi][0] = C.pipe(mm, "mmpg", with(b16, {{"WBITS", wb}, {"GS", gs}, {"GROUPED", "1"}, {"EPI", "3"}, {"MMP_CH", "4"}, {"MMP_NF", "1"}, {"MMP_FAST", "0"}}));
      k_mmpg_gu[b8][gi][1] = C.pipe(mm, "mmpg", with(b16, {{"WBITS", wb}, {"GS", gs}, {"GROUPED", "1"}, {"EPI", "3"}, {"MMP_CH", "4"}, {"MMP_NF", "2"}, {"MMP_FAST", "1"}}));
      k_mmpg_dn[b8][gi][0] = C.pipe(mm, "mmpg", with(b16, {{"WBITS", wb}, {"GS", gs}, {"GROUPED", "1"}, {"MMP_CH", "4"}, {"MMP_NF", "1"}, {"MMP_FAST", "0"}}));
      k_mmpg_dn[b8][gi][1] = C.pipe(mm, "mmpg", with(b16, {{"WBITS", wb}, {"GS", gs}, {"GROUPED", "1"}, {"MMP_CH", "4"}, {"MMP_NF", "2"}, {"MMP_FAST", "1"}}));
      if (attn_mma) {
        static const int mmpg_kc = getenv("DANKATTN_MMPG_KC") ? atoi(getenv("DANKATTN_MMPG_KC")) : 8;
        const std::string mkc = std::to_string(mmpg_kc);
        k_mmpg_gu_i8[b8][gi] = C.pipe(mm, "mmpg", with(b16, {{"WBITS", wb}, {"GS", gs}, {"GROUPED", "1"}, {"EPI", "3"}, {"MMP_CH", "4"}, {"MMP_NF", "2"}, {"MMP_FAST", "1"}, {"MMP_I8", "1"}, {"MMPG_KC", mkc}}));
        auto d_dn = with(b16, {{"WBITS", wb}, {"GS", gs}, {"GROUPED", "1"}, {"MMP_CH", "4"}, {"MMP_NF", "2"}, {"MMP_FAST", "1"}, {"MMP_I8", "1"}, {"MMPG_KC", mkc}});
        if (yd_bf16) d_dn["YD_BF16"] = "1";
        k_mmpg_dn_i8[b8][gi] = C.pipe(mm, "mmpg", d_dn);
      }
    }
  }
  k_act = C.pipe(ops, "moe_act");
  k_comb = C.pipe(ops, "moe_combine");
  k_ple_gate = C.pipe(ops, "ple_gate");
  k_ple_conv = C.pipe(ops, "ple_conv");
  k_ple_conv_acc = C.pipe(ops, "ple_conv_acc");
  k_attn_prep = C.pipe(at, "attn_prep");
#ifdef DANKATTN_RETENTION_BENCH
  k_attn_prep_dense = C.pipe(at, "attn_prep_dense", {{"DANKATTN_RETENTION_BENCH", "1"}});
#endif
  k_attn_blocks = C.pipe(at, "attn_blocks");
  k_qsa = C.pipe(at, "qsa_select");
  k_qsa_scores = C.pipe(at, "qsa_scores");
  // Only default on for measured devices. All policy is fixed at load time.
  if (qsa_shape) {
    const int threshold = (ultra || [dname isEqualToString:@"Apple M5"]) ? dankattn::qsa::min_blocks : 0;
    qsa_compact_nb = uint32_t(std::max(0, dankattn::env_i("DANKATTN_QSA_COMPACT_NB", threshold)));
    if (qsa_compact_nb && cap / ratio >= qsa_compact_nb) {
      auto compact = C.pipe(at, "qsa_compact");
      if (compact.threadExecutionWidth == 32 && compact.maxTotalThreadsPerThreadgroup >= 1024)
        k_qsa_compact = compact;
    }
  }
  if (kv8 && !attn_mma) mtl::die("DANKATTN_KV8 needs the matrix-unit attention (hd 256, no DANKATTN_ATTN_SCALAR)");
  // Keep the partial layout paired for both ordinary and lane-batched attention.
  if (big_gpu && attn_mma && dankattn::env_b("DANKATTN_ATTN_PLANAR", true))
    at = "#define ATTN_PLANAR 1\n" + at;
  attn_tile_splits = dankattn::env_b("DANKATTN_ATTN_TILE_SPLITS", false);
  if (attn_tile_splits)
    at = "#define ATTN_TILE_SPLITS 1\n" + at;
  k_attn_rows = C.pipe(at, attn_mma ? "attn_rows_mma" : "attn_rows");
  k_attn_merge = C.pipe(at, "attn_merge");
  if (attn_mma) {
    k_attn_prefill = C.pipe(at, "attn_prefill_mma");
    k_attn_rows_pf = C.pipe(at, "attn_rows_pf_mma");
    k_attn_rows_pf2 = C.pipe(at, "attn_rows_pf2_mma");
    k_attn_rows_pf4_tg = C.pipe(at, "attn_rows_pf4_tg_mma");
  }
  lane_batch = !(getenv("DANKATTN_LANE_BATCH") && atoi(getenv("DANKATTN_LANE_BATCH")) == 0) && attn_mma;
  if (lane_batch) {
    k_gdn_lanes = C.pipe(ops, "gdn_lanes", step_defs);
    const std::map<std::string, std::string> ld = {{"LANES", "1"}};
    k_attn_prep_l = C.pipe(at, "attn_prep", ld);
    k_attn_blocks_l = C.pipe(at, "attn_blocks", ld);
    if (dankattn::env_b("DANKATTN_LANE_QSA", ultra && qsa_shape)) {
      k_qsa_scores_l = C.pipe(at, "qsa_scores", ld);
      k_qsa_l = C.pipe(at, "qsa_select", ld);
    }
    k_attn_rows_l = C.pipe(at, "attn_rows_mma", ld);
    k_attn_merge_l = C.pipe(at, "attn_merge", ld);
    lane_attn_tab = C.buf(size_t(nL + 1) * NSLOT * 48);  // per attention layer (the MTP layer last), per lane
    lane_gdn_tab = C.buf(size_t(nL) * NSLOT * 32);
    rowlane = C.buf(MAXM);
    rope_lanes = C.buf(size_t(2) * MAXM * rot * 4);
    rope_blk_lanes = C.buf(size_t(2) * MAXM * rot * 4);
  }
  k_copy = C.pipe(ops, "copy_rows");
  k_rms_frag = C.pipe(ops, "rms_frag");
  k_mtp_fuse = C.pipe(ops, "mtp_fuse");
  k_gdn_pre = C.pipe(ops, "gdn_pre", gdn_defs);
  k_gdn_scan = C.pipe(ops, "gdn_scan", gdn_defs);
  k_gdn_post = C.pipe(ops, "gdn_post", gdn_defs);
  if (attn_mma && dk == 128 && dv == 128 && MP >= 1024) {
    std::string gc = mtl::slurp(kdir + "gdn_chunk.metal");
    k_gdn_chunk_wy = C.pipe(gc, "gdn_chunk_wy");
    k_gdn_chunk_recur = C.pipe(gc, "gdn_chunk_recur");
  }
  // Per-step scratch (nothing in it outlives one step) is the driver's in a slot built with `share`:
  // steps of different slots are encoded one at a time on the serving thread, never interleaved.
  // Per-conversation state (caches, recurrent state, h_last_row, MTP seed/drafts, gin) stays per slot.
  g_qn = share ? share->g_qn : C.buf(size_t(MP) * nv * dv * 4);
  g_kn = share ? share->g_kn : C.buf(size_t(MP) * nv * dv * 4);
  g_vv = share ? share->g_vv : C.buf(size_t(MP) * nv * dv * 4);
  g_o = share ? share->g_o : C.buf(size_t(MP) * nv * dv * 4);
  g_bd = share ? share->g_bd : C.buf(size_t(MP) * nv * 2 * 4);
  if (k_gdn_chunk_wy) {
    const size_t nch = (size_t(MP) + 31) / 32;
    g_w  = share ? share->g_w  : C.buf(size_t(nv) * nch * 32 * dv * 2);
    g_u  = share ? share->g_u  : C.buf(size_t(nv) * nch * 32 * dv * 2);
    g_ks = share ? share->g_ks : C.buf(size_t(nv) * nch * 32 * dv * 2);
    g_qs = share ? share->g_qs : C.buf(size_t(nv) * nch * 32 * dv * 2);
    g_p  = share ? share->g_p  : C.buf(size_t(nv) * nch * 32 * 32 * 2);
    g_gc = share ? share->g_gc : C.buf(size_t(nv) * nch * 4);
  }
  if (attn_mma) {
    const size_t maxK = std::max<size_t>({size_t(H) * HC, size_t(nv) * dv, size_t(nh) * hd, size_t(If)});
    const size_t max_i8 = std::max<size_t>(size_t(MP) * maxK, size_t(MP) * topk * I);
    const size_t max_sc = std::max<size_t>(size_t(MP) * ((maxK + 63) / 64), size_t(MP) * topk * ((I + 63) / 64));
    x_i8 = share ? share->x_i8 : C.buf(max_i8);
    x_sc = share ? share->x_sc : C.buf(max_sc * 4);
  }
  k_route_rows = C.pipe(ops, "moe_route_rows");
  k_plan_tiles = C.pipe(ops, "moe_plan_tiles");
  k_plan_count = C.pipe(ops, "plan_count");
  k_plan_prefix = C.pipe(ops, "plan_prefix");
  k_plan_scatter = C.pipe(ops, "plan_scatter");
  k_zero = C.pipe(ops, "zero_u32");
  k_copy_u32 = C.pipe(ops, "copy_u32");
  plan_cnt = C.buf(512 * 4);
  memset(plan_cnt.contents, 0, 512 * 4);
  plan_first = C.buf(513 * 4);
  k_gather = C.pipe(ops, "moe_gather");
  k_comb_tiles = C.pipe(ops, "moe_combine_tiles");
  k_sample = C.pipe(ops, "sample_rows");
  if (!(getenv("DANKATTN_SAMPLE2") && atoi(getenv("DANKATTN_SAMPLE2")) == 0)) {
    k_sample_chunk = C.pipe(ops, "sample_chunk");
    k_sample_merge = C.pipe(ops, "sample_merge");
  }
  k_map_ids = C.pipe(ops, "map_ids");

  // scratch
  const uint32_t W = H * HC, M = MP, SL = VMAX * topk;  // grouped decode steps: <= VMAX rows (wide steps gather tiles)
  maxtiles = MP * topk / 16 + E;
  auto maxsplitN = [&](std::initializer_list<const Lin*> ls) {
    size_t m = 0;
    for (auto* l : ls) m = std::max(m, size_t(l->ksplit) * l->N);
    return m;
  };
  auto maxN = [&](std::initializer_list<const Lin*> ls) {
    size_t m = 0;
    for (auto* l : ls) m = std::max(m, size_t(l->N));
    return m;
  };
  size_t yin_n = 0, ydn_n = 0, ymw_n = 0, yo_n = 0, part_n = 0, gpart = 0;
  for (auto& l : L) {
    yin_n = std::max(yin_n, maxN({&l.in, &l.moe_in}));
    if (l.ple) yin_n = std::max(yin_n, maxN({&l.ple_kv}));
    ydn_n = std::max(ydn_n, maxN({&l.ahc_dn, &l.mhc_dn}));
    ymw_n = std::max(ymw_n, maxN({&l.ahc_up, &l.mhc_up}));
    yo_n = std::max(yo_n, maxN({&l.out, &l.moe_sdown}));
    part_n = std::max(part_n, maxsplitN({&l.in, &l.moe_in, &l.ahc_dn, &l.mhc_dn, &l.ahc_up, &l.mhc_up, &l.out, &l.moe_sdown}));
    if (dense) part_n = std::max(part_n, maxsplitN({&l.ffn_gu, &l.ffn_dn}));
    // grouped partials hold one decode step: at most min(SL, E) expert slots of MAXM rows each
    gpart = std::max({gpart, std::min<size_t>(SL, E) * VMAX * l.moe_gu.ksplit * l.moe_gu.N,
                      std::min<size_t>(SL, E) * VMAX * l.moe_dn.ksplit * l.moe_dn.N});
    if (l.ple) part_n = std::max(part_n, maxsplitN({&l.ple_kv}));
  }
  ydn_n = std::max(ydn_n, maxN({&mix_dn}));
  ymw_n = std::max(ymw_n, maxN({&mix_up}));
  part_n = std::max(part_n, maxsplitN({&mix_dn, &mix_up}));
  // lm_head only runs on <= max(MAXM, SROWS) rows and only uses `part` when ksplit > 1;
  // with use_mmp enabled, M >= mmp_min uses mmp (no split-K partials in `part`).
  const size_t lm_part = lm_head.ksplit > 1 ? size_t(std::max(MAXM, SROWS)) * lm_head.ksplit * lm_head.N : 0;
  const size_t dense_part = (use_mmp ? size_t(std::max(MAXM, mmp_min)) : size_t(M)) * part_n;
  part = share ? share->part : C.buf(std::max({dense_part, lm_part, gpart}) * 4 + size_t(maxtiles) * 16 * H * 4 * 5);
  counters = C.buf(size_t(64) << 12);
  memset(counters.contents, 0, counters.length);
  ids = C.buf(M * 4);
  h = share ? share->h : C.buf(size_t(M) * W * 4);
  hn = share ? share->hn : C.buf(size_t(M) * W * 4);
  hnf = share ? share->hnf : C.buf(size_t(M) * W * 2);
  ydn = share ? share->ydn : C.buf(M * ydn_n * 4);
  df = share ? share->df : C.buf(size_t(M) * R * 2);
  inj = share ? share->inj : C.buf(M * HC * 4);
  ymw = share ? share->ymw : C.buf(M * ymw_n * 4);
  x = share ? share->x : C.buf(size_t(M) * H * 4);
  xf = share ? share->xf : C.buf(size_t(M) * H * 2);
  yin = share ? share->yin : C.buf(M * yin_n * 4);
  of = share ? share->of : C.buf(size_t(M) * nv * dv * 2 > size_t(M) * nh * hd * 2 ? size_t(M) * nv * dv * 2 : size_t(M) * nh * hd * 2);
  yo = share ? share->yo : C.buf(M * yo_n * 4);
  topi = C.buf(size_t(MP) * topk * 4);
  topw = C.buf(size_t(MP) * topk * 4);
  sgate = C.buf(M * 4);
  shf = share ? share->shf : C.buf(size_t(M) * I * 2);
  slots = C.buf(std::max<size_t>(SL, E) * 4);
  nslots = C.buf(16);
  slot_of = C.buf(size_t(MP) * topk * 4);
  rmask = C.buf(size_t(E) * 4 * 4);
  roff = C.buf(std::max<size_t>(E, 1) * 4);
  rcnt = C.buf(std::max<size_t>(E, 1) * 4);
  rlist = C.buf(std::max<size_t>(size_t(MP) * topk, 1) * 4);
  wtile = C.buf(std::max<size_t>(maxtiles, 1) * 4);
  mmpg_ind = C.buf(64);
  // a step's expert slots are distinct experts: at most min(MAXM * topk, E), each MAXM rows
  const size_t ex_rows = std::max<size_t>(std::min<size_t>(SL, E) * VMAX, size_t(maxtiles) * 16);
  // dense: one gate|up output row per step row (prefill MP rows), af its silu(gate) * up fragment
  ygu = share ? share->ygu : C.buf(dense ? size_t(M) * L[0].ffn_gu.N * 4 : ex_rows * L[0].moe_gu.N * 4);
  af = share ? share->af : C.buf(dense ? size_t(M) * If * 2 : ex_rows * I * 2);
  yd = share ? share->yd : C.buf(ex_rows * L[0].moe_dn.N * 4);
  tile_exp = C.buf(size_t(maxtiles) * 4);
  ntiles = C.buf(16);
  tile_rows = C.buf(size_t(maxtiles) * 16 * 4);
  assign_pos = C.buf(size_t(MP) * topk * 4);
  ysh = share ? share->ysh : C.buf(M * yo_n * 4);
  moe_o = share ? share->moe_o : C.buf(size_t(M) * H * 4);
  logits = share ? share->logits : C.buf(size_t(std::max(MAXM, SROWS)) * lm_head.N * 4);
  pf_sink = C.buf(16384);
  amax_i = C.buf(M * 4);
  amax_v = C.buf(M * 4);
  amax_m = C.buf(M * 4);
  draft_m = C.buf(64 * 4);
  rope = C.buf(size_t(2) * M * rot * 4);
  rope_blk = C.buf(size_t(2) * M * rot * 4);
  rope_slot[0] = rope;
  rope_blk_slot[0] = rope_blk;
  for (int i = 1; i < NSLOT; i++) {
    rope_slot[i] = C.buf(size_t(2) * MAXM * rot * 4);
    rope_blk_slot[i] = C.buf(size_t(2) * MAXM * rot * 4);
  }
  draft_out = C.buf(64);
  if (vision) {
    vis_step = C.buf(size_t(MP) * H * 2);
    vis_rowmap = C.buf(size_t(MP) * 4);
  }
  h_last_row = C.buf(size_t(W) * 4);
  for (int i = 0; i < NSLOT; i++) mtp_ids[i] = C.buf(MP * 4);
  q = share ? share->q : C.buf(size_t(M) * nh * hd * 4);
  // Dedicated prefill attention (attn_pf / attn_rows_pf*) never binds attn_part;
  // only decode/verify (M <= MAXM) uses split-attention partials when attn_mma && attn_pf are active.
  const bool attn_pf_on = !(getenv("DANKATTN_ATTN_PF") && atoi(getenv("DANKATTN_ATTN_PF")) == 0);
  const size_t attn_part_rows = (attn_mma && attn_pf_on) ? size_t(std::max<uint32_t>(MAXM, 64u)) : size_t(M);
  attn_part = share ? share->attn_part : C.buf(attn_part_rows * nh * ASPLIT * (hd + 2) * 4);
  gate = share ? share->gate : C.buf(size_t(M) * nh * hd * 4);
  iq = share ? share->iq : C.buf(size_t(M) * inh * ihd * 4);
  // Preserve a full-width row for each possible decode/verify row. Prefill
  // reuses the same storage with a stride based on the last live block.
  // Default to a 512 MiB ceiling (512 rows at 1M context, full tile <= 128K);
  // DANKATTN_QSA_SLAB_ROWS=0 restores uncapped full-tile storage.
  const char* slab_env = getenv("DANKATTN_QSA_SLAB_ROWS");
  const size_t words = dankattn::qsa::score_words(M, MAXM, cap / ratio, slab_env ? std::max(0, atoi(slab_env)) : -1);
  scores = share ? share->scores : C.buf(words * sizeof(float));
  if (scores.length / sizeof(float) < size_t(std::min(M, std::max(MAXM, 16u))) * (cap / ratio))
    mtl::die("QSA score buffer too small for shared decode");
  if (scores.length / sizeof(float) < size_t(M) * (cap / ratio))
    qsa_slab_words = scores.length / sizeof(float);
  sel = C.buf(size_t(M) * (budget / ratio) * 4);
  {
    const char* e = getenv("DANKATTN_QSA_MT_NB");
    qmt_nb = e ? uint32_t(atoi(e)) : 16384u;
    if (qmt_nb && cap / ratio >= qmt_nb && !share) {
      qmt_cmax = (cap / ratio + QMT_CH - 1) / QMT_CH;
      qmt_h = C.buf(size_t(MAXM) * 1024 * 4);
      qmt_c = C.buf(size_t(MAXM) * (2 * qmt_cmax + 2) * 4);
      memset(qmt_h.contents, 0, qmt_h.length);
      k_qsa_mt = C.pipe(at, "qsa_mt");
    } else {
      qmt_nb = 0;
    }
  }
  if (k_sample_chunk) {
    samp_rows = std::max<uint32_t>(MAXM, 32);
    samp_cand = share ? share->samp_cand : C.buf(size_t(samp_rows) * ((std::max<uint32_t>(vocab, lm_head.N) + 8191) / 8192) * 64 * 4);
  }
  {
    const char* lpe = getenv("DANKATTN_LM_PRUNE");  // default on (16-bit heads); 0 = off, 2 = also check every head
    lp_mode = lpe ? atoi(lpe) : 1;
    // TOL acceptance and the DLOG_TGT dump read whole verify rows: no pruning in such a process
    const bool full_env = (getenv("DANKATTN_TOL") && atof(getenv("DANKATTN_TOL")) > 0) || getenv("DANKATTN_DLOG_TGT");
    if (lp_mode && (lm_head.bits != 16 || lm_head.N % 32 || lm_head.K % 128 || VMAX > 16 || !k_sample_merge || full_env))
      lp_mode = 0;
    if (lp_mode) {
      k_lp_chunk = C.pipe(ops, "lp_chunk");
      k_lp_mark = C.pipe(ops, "lp_mark");
      k_lp_bucket = C.pipe(ops, "lp_bucket");
      k_lp_gather = C.pipe(ops, "lp_gather");
      k_lp_scatter = C.pipe(ops, "lp_scatter");
      if (dankattn::env_b("DANKATTN_LP_SCATTER_MAX", true))
        k_lp_scatter_max = C.pipe(ops, "lp_scatter_max");
      k_lp_check = C.pipe(ops, "lp_check");
      lp_build(share, big_gpu);
    }
  }
  nsel_trunk = C.buf(M * 4);
  nsel_mtp = C.buf(M * 4);
  nsel = nsel_trunk;
  ple_event = [C.dev newSharedEvent];
  ple_e = C.buf(size_t(M) * H * 2);
  // A retired lane keeps up to two pending MTP pairs above the VMAX
  // rows that joint decode can touch before the lane's next prefill.
  h_tgt = C.buf(size_t(std::max(M, VMAX + 2)) * W * 4);
  // Only a joint verify writes this buffer. Pending accept rows survive
  // prefill or ordinary decode on the driver before the next round.
  lane_h_tgt = C.buf(size_t(VMAX) * W * 4);
  // encode_mtp() chunks prefill at MP / HC rows and decode/lanes at <= VMAX rows.
  const size_t mtp_h_rows = std::max<size_t>(size_t(VMAX), (size_t(M) + HC - 1u) / HC);
  mtp_h = C.buf(mtp_h_rows * W * 4);
  seed_h = C.buf(size_t(W) * 4);
  for (int i = 0; i < NSLOT; i++) seed_h_lane[i] = C.buf(size_t(W) * 4);
  erows = share ? share->erows : C.buf(size_t(M) * H * 4);
  pe = share ? share->pe : C.buf(size_t(M) * H * 4);
  ph = share ? share->ph : C.buf(size_t(M) * H * 4);
  ple_gv = share ? share->ple_gv : C.buf(size_t(M) * W * 4);
  ple_gvn = share ? share->ple_gvn : C.buf(size_t(M) * W * 4);
  // the PLE n-gram table only when some layer has PLE (dense Qwen4 has none, and no ngram.json)
  ngram = share ? share->ngram : ple_layers.empty() ? nullptr : new NgramTable(dir + "/ngram.json", H);
  if (ngram) { ngram->fp16 = act_fp16; pack_identity.mix(ngram->pack_identity.value); }
  // Optional DFlash2 overlay drafter (dflash2_manifest.json + pack-df2-*.bin)
  {
    const char* dp_env = getenv("DANKATTN_DRAFTER");
    std::string dpref = dp_env ? dp_env : "auto";
    NSData* df2jd = (dpref == "auto" || dpref == "dflash2")
                        ? [NSData dataWithContentsOfFile:@((dir + "/dflash2_manifest.json").c_str())]
                        : nil;
    if (df2jd) {
      pack_identity.manifest(df2jd.bytes, df2jd.length);
      NSDictionary* dman = [NSJSONSerialization JSONObjectWithData:df2jd options:0 error:nil];
      if (!dman || !dman[@"dflash2_config"]) mtl::die("dflash2_manifest.json: invalid JSON");
      NSDictionary* dc = dman[@"dflash2_config"];
      has_df2 = true;
      df2_nL = [dc[@"num_hidden_layers"] unsignedIntValue];
      df2_nh = [dc[@"num_attention_heads"] unsignedIntValue];
      df2_nkv = [dc[@"num_key_value_heads"] unsignedIntValue];
      df2_hd = [dc[@"head_dim"] unsignedIntValue];
      df2_I = [dc[@"intermediate_size"] unsignedIntValue];
      df2_block = [dc[@"block_size"] unsignedIntValue];
      df2_mask_id = [dc[@"mask_token_id"] unsignedIntValue];
      df2_window = [dc[@"sliding_window"] unsignedIntValue];
      df2_conv_gs = [dc[@"conv_group_size"] unsignedIntValue];
      df2_cap = df2_window;
      df2_eps = [dc[@"rms_norm_eps"] floatValue];
      df2_rope_theta = [dc[@"rope_theta"] floatValue];
      if (dc[@"final_logit_softcapping"] && dc[@"final_logit_softcapping"] != [NSNull null])
        df2_softcap = [dc[@"final_logit_softcapping"] floatValue];
      df2_has_sel = dc[@"has_selector"] && [dc[@"has_selector"] boolValue] &&
                    !(getenv("DANKATTN_DF2_NO_SEL") && atoi(getenv("DANKATTN_DF2_NO_SEL")) != 0);
      const bool lane_defaults = prime_layout && df2_has_sel && df2_block == 8 && df2_nL == 5;
      lane_df2_batch = dankattn::env_b("DANKATTN_LANE_DF2_BATCH", lane_defaults);
      lane_mtp_cold = dankattn::env_b("DANKATTN_LANE_MTP_COLD", lane_defaults);
      lane_df2_keep = uint32_t(std::max(0, dankattn::env_i("DANKATTN_LANE_DF2_KEEP", lane_defaults ? 64 : 0)));
      df2_target_layers.clear();
      for (NSNumber* tl in dc[@"target_layer_ids"]) df2_target_layers.push_back([tl unsignedIntValue]);
      const int tap_off = getenv("DANKATTN_DF2_TAP_OFF") ? atoi(getenv("DANKATTN_DF2_TAP_OFF")) : 0;
      df2_tap_at_layer.assign(nL + 1, -1);
      for (size_t ti = 0; ti < df2_target_layers.size(); ti++) {
        const int cap_li = int(df2_target_layers[ti]) + 1 + tap_off;
        if (cap_li >= 0 && cap_li <= int(nL)) df2_tap_at_layer[cap_li] = int(ti);
      }
      if (share) {
        df2_files = share->df2_files;
      } else {
        MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
        d.label = @"dankattn-df2-weights";
        NSError* e = nil;
        id<MTLResidencySet> rs = [C.dev newResidencySetWithDescriptor:d error:&e];
        if (!rs) mtl::die("df2 residency set", e);
        for (NSString* f in dman[@"files"]) {
          std::string fn = [f UTF8String];
          mtl::check_pack_filename(fn);
          id<MTLBuffer> b = dankattn::mmap_file(C.dev, dir + "/" + fn, total, MAP_SHARED, &pack_identity);
          [rs addAllocation:b];
          df2_files.push_back(b);
        }
        [rs commit];
        [rs requestResidency];
        [C.q addResidencySet:rs];
        if (mtl4 && mtl4->enabled) mtl4->add_residency_set(rs);
        residency.start({rs}, getenv("DANKATTN_RESIDENCY_MS") ? atoll(getenv("DANKATTN_RESIDENCY_MS")) : 1000);
      }
      NSDictionary* DT = dman[@"tensors"];
      auto dlin = [&](const std::string& name) {
        NSDictionary* t = DT[@(name.c_str())];
        if (!t) mtl::die(("df2 missing tensor " + name).c_str());
        Lin l;
        l.woff = [t[@"off"] unsignedLongLongValue];
        l.w = mtl::checked_file(df2_files, [t[@"file"] unsignedIntValue], l.woff, 0, name);
        l.soff = [t[@"soff"] unsignedLongLongValue];
        l.s = mtl::checked_file(df2_files, [t[@"sfile"] unsignedIntValue], l.soff, 0, name + ".scales");
        l.N = [t[@"N"] unsignedIntValue];
        l.K = [t[@"K"] unsignedIntValue];
        l.bits = [t[@"bits"] unsignedIntValue];
        l.gs = [t[@"gs"] unsignedIntValue];
        l.experts = 1;
        pick_split(l.N, l.K, l.gs, 1, big_gpu, l.sgs, l.ksplit);
        // Small DFlash2 projections (N <= 4096) avoid split-K atomic join overhead with ksplit=1, sgs=8.
        if (big_gpu && l.N <= 4096u && (l.K / l.gs) >= 8u && (l.K / l.gs) % 8u == 0u) {
          l.ksplit = 1u;
          l.sgs = 8u;
        }
        return l;
      };
      auto draw = [&](const std::string& name) {
        NSDictionary* t = DT[@(name.c_str())];
        if (!t) mtl::die(("df2 missing tensor " + name).c_str());
        Raw r;
        r.off = [t[@"off"] unsignedLongLongValue];
        r.bytes = [t[@"bytes"] unsignedLongLongValue];
        r.b = mtl::checked_file(df2_files, [t[@"file"] unsignedIntValue], r.off, r.bytes, name);
        return r;
      };
      df2_fc = dlin("df2.fc");
      df2_hidden_norm = draw("df2.hidden_norm");
      df2_norm = draw("df2.norm");
      if (df2_has_sel && DT[@"df2.sel.hproj"]) {
        df2_sel_hproj = dlin("df2.sel.hproj");
        df2_sel_pred_cb = draw("df2.sel.pred_cb");
        df2_sel_succ_cb = draw("df2.sel.succ_cb");
      } else {
        df2_has_sel = false;
      }
      df2_L.resize(df2_nL);
      for (uint32_t i = 0; i < df2_nL; i++) {
        auto& dl = df2_L[i];
        std::string dp = "df2.L" + std::to_string(i);
        dl.attn_norm = draw(dp + ".attn_norm");
        dl.mlp_norm = draw(dp + ".mlp_norm");
        dl.q_norm = draw(dp + ".q_norm");
        dl.k_norm = draw(dp + ".k_norm");
        dl.attn_conv_base = draw(dp + ".attn_conv.base");
        dl.mlp_conv_base = draw(dp + ".mlp_conv.base");
        dl.qkv = dlin(dp + ".attn.qkv");
        dl.kv = dlin(dp + ".attn.kv");
        dl.o = dlin(dp + ".attn.o");
        dl.attn_conv_kproj = dlin(dp + ".attn_conv.kproj");
        dl.mlp_gu = dlin(dp + ".mlp.gu");
        dl.mlp_dn = dlin(dp + ".mlp.dn");
        dl.mlp_conv_kproj = dlin(dp + ".mlp_conv.kproj");
        dl.k_cache = C.buf(size_t(df2_cap) * df2_nkv * df2_hd * 2);
        dl.v_cache = C.buf(size_t(df2_cap) * df2_nkv * df2_hd * 2);
      }
      // Specialize only DF2's dense, single-tile projections. VERIFY_ROWS
      // writes plain floats, so the fused gate/up keeps its EPI=3 pipeline.
      if (big_gpu && !pf_mm && !red2 && b16.count("XMASK") && dankattn::env_b("DANKATTN_DF2_MM", true)) {
        auto add = [&](const Lin& w) {
          // VERIFY_ROWS needs shared reduction storage and one fragment per
          // threadgroup for split K (no fragment packing at >= 4 slices).
          if ((w.bits != 4 && w.bits != 8) || (w.gs != 64 && w.gs != 128) ||
              w.sgs < 2 || w.sgs > 8 || !w.ksplit || w.ksplit > 16 || (w.ksplit > 1 && w.sgs < 4) ||
              w.K % (w.gs * w.sgs * w.ksplit)) return;
          auto original = w.bits == 8 ? (w.gs == 64 ? k_mm_w8g64 : k_mm_w8g128)
                                      : (w.gs == 64 ? k_mm_w4g64 : k_mm_w4g128);
          for (const auto& r : df2_kernels)
            if (r.original == original && r.k == w.K && r.slices == w.sgs && r.splits == w.ksplit) return;
          auto d = with(b16, {{"WBITS", std::to_string(w.bits)}, {"GS", std::to_string(w.gs)},
                              {"ONE_K", std::to_string(w.K)}, {"ONE_SG", std::to_string(w.sgs)},
                              {"ONE_SP", std::to_string(w.ksplit)}, {"VERIFY_ROWS", "1"}});
          if (!d.count("PF")) d["PF"] = std::to_string(w.gs / 32);
          df2_kernels.push_back({original, mm2pipe(d), w.K, w.sgs, w.ksplit});
        };
        add(df2_fc);
        if (df2_has_sel) add(df2_sel_hproj);
        if (has_draft_head) add(mtp_head);
        for (const auto& dl : df2_L) {
          add(dl.kv);
          add(dl.attn_conv_kproj);
          add(dl.qkv);
          add(dl.o);
          add(dl.mlp_conv_kproj);
          add(dl.mlp_dn);
        }
      }
      std::string df2s = mtl::slurp(kdir + "df2.metal");
      if (act_fp16) df2s = "#define ACT_FP16 1\n" + df2s;
      if (dankattn::env_i("DANKATTN_DF2_SIMD_TOPK", 1)) {
        df2s = "#define DF2_SIMD_TOPK 1\n" + df2s;
        df2_sub_merge = df2_has_sel && has_sub_head && mtp_head.N >= 16 && mtp_head.N <= 32768 &&
                        df2_block <= 16 && dankattn::env_b("DANKATTN_DF2_SUB_MERGE", true);
        if (df2_sub_merge) df2s = "#define DF2_SUB_MERGE 1\n" + df2s;
      }
      if (df2_block <= 16u && dankattn::env_i("DANKATTN_DF2_SIMD_SEL", 1)) df2s = "#define DF2_SIMD_SEL 1\n" + df2s;
      k_df2_gpu_accept = C.pipe(df2s, "df2_gpu_accept");
      k_df2_tap_mean = C.pipe(df2s, "df2_tap_mean");
      k_df2_cat_taps = C.pipe(df2s, "df2_cat_taps");
      k_df2_embed = C.pipe(df2s, "df2_embed");
      k_df2_embed_rms = C.pipe(df2s, "df2_embed_rms");
      k_df2_rms = C.pipe(df2s, "df2_rms");
      k_df2_conv = C.pipe(df2s, "df2_conv");
      if (big_gpu && H == 2048 && df2_conv_gs && df2_conv_gs % 4 == 0 && 64 % df2_conv_gs == 0 &&
          dankattn::env_b("DANKATTN_DF2_PROJECT_CONV", true) && dankattn::env_i("DANKATTN_MM_SM", 1) < 2)
        k_df2_project_conv = C.pipe(df2s, "df2_project_conv", {{"DF2_PROJECT_CONV", "1"}});
      if (H == 2048 && df2_conv_gs && H % df2_conv_gs == 0 && dankattn::env_b("DANKATTN_DF2_FUSE_MLP", true))
        k_df2_conv1_rms = C.pipe(df2s, "df2_conv1_rms", {{"DF2_RMS_GS", std::to_string(df2_conv_gs)}});
      else
        k_df2_conv1_rms = C.pipe(df2s, "df2_conv1_rms");
      k_df2_kv_ctx = C.pipe(df2s, "df2_kv_ctx");
      if (dankattn::env_b("DANKATTN_LANE_DF2_KV4", true))
        k_df2_kv_ctx4 = C.pipe(df2s, "df2_kv_ctx4", {{"DF2_KV4", "1"}});
      k_df2_qkv_rope = C.pipe(df2s, "df2_qkv_rope");
      k_df2_attn = C.pipe(df2s, "df2_attn");
      k_df2_attn_split = C.pipe(df2s, "df2_attn_split");
      k_df2_attn_reduce = C.pipe(df2s, "df2_attn_reduce");
      if (df2_has_sel) {
        k_df2_topk16_p1 = C.pipe(df2s, "df2_topk16_p1");
        k_df2_topk16_p2 = C.pipe(df2s, "df2_topk16_p2");
        k_df2_select = C.pipe(df2s, "df2_select");
      }
      k_mm_w4g64_epi3 = mm2pipe(with(b16, {{"WBITS", "4"}, {"GS", "64"}, {"EPI", "3"}}));
      k_mm_w4g128_epi3 = mm2pipe(with(b16, {{"WBITS", "4"}, {"GS", "128"}, {"EPI", "3"}}));
      k_mm_w8g64_epi3 = mm2pipe(with(b16, {{"WBITS", "8"}, {"GS", "64"}, {"EPI", "3"}}));
      k_mm_w8g128_epi3 = mm2pipe(with(b16, {{"WBITS", "8"}, {"GS", "128"}, {"EPI", "3"}}));
      const size_t n_taps = df2_target_layers.size();
      // DANKATTN_DF2_WIDTH bits: 1 trims sustained short drafts, 2 tries
      // both blocks in one causal pass. Keep the manifest and lane width intact.
      if (df2_has_sel && df2_block == 8 && df2_nL == 5 && VMAX == 16)
        df2_width_mode = unsigned(dankattn::env_i("DANKATTN_DF2_WIDTH", 3)) & 3u;
      const size_t B = (df2_width_mode & Df2Width::LONG) ? VMAX : df2_block;
      df2_gpu_acc = C.buf(std::max<size_t>(128, size_t(4u + MAXM) * 4u));
      df2_acc_ev = [C.dev newSharedEvent];
      df2_taps = C.buf(n_taps * size_t(MP) * H * 4);
      df2_taps_frag = C.buf(size_t((MP + 15) / 16 * 16) * n_taps * H * 2);
      df2_ctx_h = C.buf(size_t(MP) * H * 4);
      df2_frag = C.buf(size_t((MP + 15) / 16 * 16) * H * 2);
      df2_kv_ctx = C.buf(size_t(MP) * 2u * df2_nkv * df2_hd * 4);
      for (uint32_t l = 0; l < df2_nL; l++) df2_kv_ctx_l.push_back(C.buf(size_t(MAXM) * 2u * df2_nkv * df2_hd * 4));  // per layer, for overlapped commits
      // A group of causal draft prefixes, anchors included, fits one verify tile.
      // Q/K/V, split partials and per-lane selector outputs still hold one block.
      const size_t rows = lane_df2_batch && df2_has_sel ? std::max<size_t>(B, VMAX) : B;
      df2_ids = C.buf(rows * 4);
      df2_h = C.buf(rows * H * 4);
      df2_h_norm = C.buf(rows * H * 4);
      df2_dyn = C.buf(rows * (4u * (H / df2_conv_gs)) * 4);
      df2_qkv = C.buf(rows * (df2_nh + 2u * df2_nkv) * df2_hd * 4);
      df2_Q = C.buf(B * df2_nh * df2_hd * 4);
      df2_K_blk = C.buf(B * df2_nkv * df2_hd * 2);
      df2_V_blk = C.buf(B * df2_nkv * df2_hd * 2);
      df2_o_frag = C.buf(16u * df2_nh * df2_hd * 2);
      df2_o_out = C.buf(rows * H * 4);
      df2_gu_frag = C.buf(16u * df2_I * 2);
      df2_dn_out = C.buf(rows * H * 4);
      df2_apart = C.buf(B * df2_nh * 8u * 130u * 4);
      df2_tmp = C.buf(rows * 2u * df2_I * 4);
      if (df2_has_sel) {
        df2_hsel = C.buf(rows * 256u * 4);
        df2_pv = C.buf(rows * 64u * 16u * 4);
        df2_pi = C.buf(rows * 64u * 16u * 4);
        df2_tv = C.buf(rows * 16u * 4);
        df2_ti = C.buf(rows * 16u * 4);
        df2_sel_dbg = C.buf(B * 17u * 4);
      }
      fprintf(stderr, "dankattn: DFlash2 overlay loaded (%uL, B=%u, W=%u, %zu taps, sel=%d, draft_head=%s)\n",
              df2_nL, df2_block, df2_window, n_taps, int(df2_has_sel), has_sub_head ? "sub" : (has_draft_head ? "w4" : "lm_head"));
    }
  }
  // Quantized dense decode retains the pack's K partition and specializes only the single-tile, no-atomic join.
  if (big_gpu && H == 2048 && VMAX == 16 && !pf_mm && !red2 && b16.count("XMASK") &&
      dankattn::env_b("DANKATTN_MM_DENSE", true)) {
    auto add = [&](const Lin& w) {
      if ((w.bits != 4 && w.bits != 8) || (w.gs != 64 && w.gs != 128) ||
          w.ksplit != 1 || (w.sgs != 2 && w.sgs != 4 && w.sgs != 8) || w.K % (w.gs * w.sgs)) return;
      auto base = w.bits == 8 ? (w.gs == 64 ? k_mm_w8g64 : k_mm_w8g128)
                              : (w.gs == 64 ? k_mm_w4g64 : k_mm_w4g128);
      for (const auto& r : dense_kernels[0])
        if (r.original == base && r.k == w.K && r.slices == w.sgs) return;
      for (unsigned i = 0; i < 2; ++i) {
        auto d = with(b16, {{"WBITS", std::to_string(w.bits)}, {"GS", std::to_string(w.gs)},
                            {"ONE_K", std::to_string(w.K)}, {"ONE_SG", std::to_string(w.sgs)},
                            {"ONE_SP", "1"}, {"VERIFY_ROWS", i ? "16" : "8"}});
        if (!d.count("PF")) d["PF"] = "2";
        dense_kernels[i].push_back({base, mm2pipe(d), w.K, w.sgs, 1});
      }
    };
    for (const Layer& l : L) {
      add(l.in);
      add(l.out);
      add(l.moe_in);
      add(l.moe_sdown);
    }
    add(lmq);
  }
  if (cache_rs) attach_kv(cache_rs);
  if (C.track) {
    if (mtl4 && mtl4->enabled) {
      mtl4->add_buffers(C.made);
      if (!share && mtl4->own_rs) {
        residency.start({mtl4->own_rs}, getenv("DANKATTN_RESIDENCY_MS") ? atoll(getenv("DANKATTN_RESIDENCY_MS")) : 1000);
      }
    }
    if (want_state_rs) {
      // this conversation's state and scratch: kept wired the same way as the weights
      MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
      d.label = @"dankattn-state";
      NSError* e = nil;
      id<MTLResidencySet> ss = [C.dev newResidencySetWithDescriptor:d error:&e];
      if (!ss) mtl::die("residency set", e);
      for (id<MTLBuffer> b : C.made) [ss addAllocation:b];
      [ss commit];
      [ss requestResidency];
      [C.q addResidencySet:ss];
      residency.start({ss}, getenv("DANKATTN_RESIDENCY_MS") ? atoll(getenv("DANKATTN_RESIDENCY_MS")) : 1000);
    }
    C.track = false;
    C.made.clear();
  }
  if (dankattn::env_b("DANKATTN_LANE_TRACE", false))
    fprintf(stderr, "lane_plan cap=%u df2_batch=%d cold=%d keep=%u grouped=%d compact_nb=%u score_bytes=%zu\n",
            cap, int(lane_df2_batch), int(lane_mtp_cold), lane_df2_keep, int(k_qsa_scores_l != nil),
            k_qsa_compact ? qsa_compact_nb : 0u, size_t(scores.length));
  reset();
  double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  fprintf(stderr, "dankattn: mapped %.1f GB in %zu files, %u layers, cap %u tokens, ready in %.1fs (kernels: %s)\n", total / 1e9,
          files.size(), nL, cap, secs, kdir.c_str());
  mtl::check_wired_limit(total + C.allocated, C.dev);
  if (share) pack_identity = share->pack_identity;
}

// Each view lies entirely between the owner's live prefix and its scales.
// No blit, repacking, or allocation of another model's worth of KV storage.
bool Model::prepare_loan(const Model& owner, uint32_t width, uint32_t index) {
  if ((!owner.heap_kv && !elastic) || !kv8 || !has_df2 || !owner.has_df2 ||
      !df2_has_sel || df2_block != 8 || df2_nL != 5) return false;
  if (elastic) {
    alternate_cap = width;
    return true;
  }
  auto view = [&](id<MTLBuffer> b, size_t start, size_t end, size_t bytes) -> id<MTLBuffer> {
    if (!b || !b.heap || end > b.length || start > end || bytes > (end - start) / (index + 1)) return nil;
    const size_t off = end - (index + 1) * bytes;
    const auto options = MTLResourceStorageModeShared | MTLResourceHazardTrackingModeTracked;
    const auto req = [C.dev heapBufferSizeAndAlignWithLength:bytes options:options];
    if (off % req.align || req.size > bytes) return nil;
    return [b.heap newBufferWithLength:bytes options:options offset:off];
  };
  const size_t guard = size_t(width) + MAXM;
  alternate.resize(L.size() + 1);
  for (size_t i = 0; i <= L.size(); ++i) {
    const Layer& src = i == L.size() ? owner.mtp : owner.L[i];
    if (!src.attn) continue;
    auto& v = alternate[i];
    const size_t row = size_t(nkv) * hd;
    v.Kc = view(src.Kc, guard * row, owner.kv_cap * row, kv_bytes(width));
    v.Vc = view(src.Vc, guard * row, owner.kv_cap * row, kv_bytes(width));
    v.rawk = view(src.rawk, guard * ihd * 2, src.rawk.length, size_t(width) * ihd * 2);
    v.bk = view(src.bk, (guard / ratio + 128) * ihd * 4, src.bk.length, size_t(width / ratio + 128) * ihd * 4);
    if (!v.Kc || !v.Vc || !v.rawk || !v.bk) return false;
  }
  alternate_cap = width;
  return true;
}

void Model::swap_cache() {
  reset();
  branch_pts.clear();
  // Elastic loans change the admission limit. Reclaim grown storage
  // after reset, before the scheduler allows the main slot to grow.
  if (elastic && kv_cap > alternate_cap) resize_kv(alternate_cap);
  for (size_t i = 0; i < alternate.size(); ++i) {
    Layer& dst = i == L.size() ? mtp : L[i];
    if (!dst.attn) continue;
    auto& v = alternate[i];
    std::swap(dst.Kc, v.Kc);
    std::swap(dst.Vc, v.Vc);
    std::swap(dst.rawk, v.rawk);
    std::swap(dst.bk, v.bk);
  }
  std::swap(cap, alternate_cap);
  if (!elastic) kv_cap = cap;
  const size_t words = scores.length / sizeof(float);
  qsa_slab_words = words < size_t(MP) * (cap / ratio) ? words : 0;
}

void Model::reset() {
  sync_copies();
  reset_synced();
  drain_df2_ckpt_drop();
}

void Model::reset_synced() {
  for (auto& c : ckpts) recycle_ckpt(c);
  ckpts.clear();
  pos = 0;
  mtp_pos = 0;
  mtp_lane_origin = 0;
  mtp_synced = false;
  mtp_boundary = {};
  df2_ctx_pos = 0;
  df2_valid_len = 0;
  df2_lane_pos = UINT32_MAX;
  df2_synced = false;
  conv_par = ple_par = 0;
  history.clear();
  lk.clear_all();  // vspans stay: they describe the current request's prompt (set_vision), not the cache
  for (auto& l : L) {
    if (l.S) memset(l.S.contents, 0, l.S.length);
    if (l.convh) memset(l.convh.contents, 0, l.convh.length);
    if (l.plehist) memset(l.plehist.contents, 0, l.plehist.length);
  }
}

// MmArgs is shared with engine/hy4/hy4.mm via engine/mm_args.h (matches engine/kernels/mm2.metal).

void Model::mm(Rec& rc, const char* tag, const Lin& w, id<MTLBuffer> X, id<MTLBuffer> Y, uint32_t M,
               uint32_t slots_max, uint32_t xstride, uint32_t ystride, id<MTLComputePipelineState> pipe,
               uint32_t ldx, float xdiv, bool barrier, int epi, id<MTLBuffer> e0, id<MTLBuffer> e1, id<MTLBuffer> e2,
               uint32_t epiR, bool input_q8) {
  if (dankattn::audit::on()) {
    dankattn::audit::cur_bytes() = w.bits == 16 ? double(w.N) * w.K * 2
                                                : (double(w.N) * w.K * w.bits / 8 + double(w.N) * (w.K / w.gs) * 2);
    dankattn::audit::cur_grouped() = slots_max;
  }
  if (count_bytes && !slots_max) {
    const double b = w.bits == 16 ? double(w.N) * w.K * 2 : (double(w.N) * w.K * w.bits / 8 + double(w.N) * (w.K / w.gs) * 2);
    dense_bytes += b;
    bytes_by_tag[tag] += b;
  }
  const auto path = dense_path(M, rc.replay);
  if (path == DensePath::Mmp && !slots_max && (!pipe || epi) && epi <= 2) {
    // prefill: weights unpacked once per mmp_ch * 16 rows; MMP_FAST=1 skips split-K replay
    static const bool pf_fast = !(getenv("DANKATTN_PF_FAST") && atoi(getenv("DANKATTN_PF_FAST")) == 0);
    static const bool pf_i8 = !(getenv("DANKATTN_PF_I8") && atoi(getenv("DANKATTN_PF_I8")) == 0);
    const bool fast_ok = pf_fast || (w.sgs == 1 && w.ksplit == 1);
    const bool nf2 = fast_ok && (w.N / 32) % 2 == 0;
    const bool use_i8 = !act_fp16 && pf_i8 && fast_ok && attn_mma && (w.bits == 8 || w.bits == 4) && (w.gs == 64 || w.gs == 128);
    const bool skip_q8 = use_i8 && input_q8;
    xf_q8_gs = (use_i8 && X == xf) ? w.gs : 0u;
    if (use_i8 && !skip_q8) {
      struct { uint32_t M, K; } qa{M, w.K};
      id<MTLComputeCommandEncoder> qe = rc.op("frag_q8", barrier);
      [qe setComputePipelineState:k_frag_q8[w.gs == 64]];
      [qe setBuffer:X offset:0 atIndex:0];
      [qe setBuffer:x_i8 offset:0 atIndex:1];
      [qe setBuffer:x_sc offset:0 atIndex:2];
      [qe setBytes:&qa length:sizeof qa atIndex:3];
      [qe dispatchThreadgroups:MTLSizeMake(w.K / w.gs, (M + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    id<MTLComputeCommandEncoder> e = rc.op(tag, (use_i8 && !skip_q8) ? true : barrier);
    MmArgs a{w.N, w.K, M, w.ksplit, 0, 0, xstride, 0, ystride, w.sgs, ldx, xdiv, 0, epiR, H, HC};
    id<MTLComputePipelineState> mp = (w.bits == 16)
        ? (nf2 ? k_mmp_w16_nf2[epi] : fast_ok ? k_mmp_w16_nf1f[epi] : k_mmp_w16[epi])
        : (use_i8 ? k_mmp_i8 : nf2 ? k_mmp_nf2 : fast_ok ? k_mmp_nf1f : k_mmp)[w.bits == 4][w.gs == 64][epi];
    [e setComputePipelineState:mp];
    [e setBuffer:w.w offset:w.woff atIndex:0];
    [e setBuffer:w.s offset:w.soff atIndex:1];
    [e setBuffer:(use_i8 ? x_i8 : X) offset:0 atIndex:2];
    [e setBuffer:(use_i8 ? x_sc : part) offset:0 atIndex:3];
    [e setBuffer:Y offset:0 atIndex:4];
    [e setBytes:&a length:sizeof a atIndex:5];
    [e setBuffer:slots offset:0 atIndex:6];
    [e setBuffer:nslots offset:0 atIndex:7];
    [e setBuffer:counters offset:0 atIndex:8];
    [e setBuffer:(e0 ? e0 : part) offset:0 atIndex:9];
    [e setBuffer:(e1 ? e1 : part) offset:0 atIndex:10];
    [e setBuffer:(e2 ? e2 : part) offset:0 atIndex:11];
    const uint32_t ch = (use_i8 || nf2) ? 8u : mmp_ch;
    [e dispatchThreadgroups:MTLSizeMake((use_i8 || nf2) ? ((w.N / 32 + 1) / 2) : (w.N / 32), (M + 16 * ch - 1) / (16 * ch), 1) threadsPerThreadgroup:MTLSizeMake(32 * ch, 1, 1)];
    return;
  }
  static const int sm_mode = getenv("DANKATTN_MM_SM") ? atoi(getenv("DANKATTN_MM_SM")) : 1;
  // Shapes routed to mm_sm when DANKATTN_SM_TAB=1. Both hc.dn (288x8192, via parallel-sgs ksplit join)
  // and moe.in (1312x2048, via zero-atomic 8:1) now beat mm_sm on mm2 at M>=4..16.
  static const bool sm_tab_on = !(getenv("DANKATTN_SM_TAB") && atoi(getenv("DANKATTN_SM_TAB")) == 0);
  const uint32_t* sm_row = nullptr;
  (void)sm_tab_on;
  const bool sm_shape = (sm_mode >= 1 && (epi == 2 || (w.N < 2048 && w.K <= 512))) ||
                        (sm_mode >= 2 && (epi == 1 || w.N <= 1536)) || (sm_mode >= 1 && sm_row);
  const bool do_pf_chk = pf_mm && pf.bytes && pf_mb && !slots_max;
  if (sm_mode > 0 && sm_shape && !slots_max && path == DensePath::Decode && w.bits == 8 && (w.gs == 64 || w.gs == 128) &&
      !pipe && epi <= 2 && (epi != 2 || HC == 4) && !do_pf_chk) {
    uint32_t s_sgs = w.sgs, s_ks = w.ksplit;
    const uint32_t G = w.K / w.gs;
    if (sm_row && G % (sm_row[3] * sm_row[4]) == 0) {
      s_ks = sm_row[3];
      s_sgs = sm_row[4];
    } else if (epi == 1 && G % 4u == 0) {
      s_ks = 4u;
      s_sgs = std::min(16u, G / s_ks);
      while (s_sgs > 1 && (G / s_ks) % s_sgs != 0) s_sgs--;
    } else if (epi == 0 && w.N <= 1536) {
      s_ks = 1u;
      s_sgs = std::min(16u, G);
      while (s_sgs > 1 && G % s_sgs != 0) s_sgs--;
    }
    if (s_sgs <= 16) {
      id<MTLComputePipelineState> sp = k_mm_sm[w.gs == 64][epi];
      uint32_t nft = 1;
      while (s_sgs * nft < 4 && (w.N / 32) % (nft * 2) == 0 && s_sgs * nft * 2 <= 16) nft *= 2;
      MmArgs a{w.N, w.K, M, s_ks, 0, 0, xstride, 0, ystride, s_sgs, ldx, xdiv, 0, epiR, H, HC};
      id<MTLComputeCommandEncoder> e = rc.op(tag, barrier);
      const bool use_baked = mtl4 && mtl4->enabled && e == (id<MTLComputeCommandEncoder>)mtl4->proxy;
      if (use_baked) {
        [e setComputePipelineState:sp];
        const id<MTLBuffer> bufs[16] = {
          w.w, w.s, X, part, Y, nil, slots, nslots, counters,
          (e0 ? e0 : part), (e1 ? e1 : part), (e2 ? e2 : part),
          tile_rows, pf_sink, pf_sink, rmask
        };
        const NSUInteger offs[16] = {
          w.woff, w.soff, 0, 0, 0, 0, 0, 0, 0,
          0, 0, 0, 0, 0, 0, 0
        };
        mtl4->bind_baked(bufs, offs, 16u, 5u, &a, sizeof(a));
      } else {
        [e setComputePipelineState:sp];
        [e setBuffer:w.w offset:w.woff atIndex:0];
        [e setBuffer:w.s offset:w.soff atIndex:1];
        [e setBuffer:X offset:0 atIndex:2];
        [e setBuffer:part offset:0 atIndex:3];
        [e setBuffer:Y offset:0 atIndex:4];
        [e setBytes:&a length:sizeof a atIndex:5];
        [e setBuffer:counters offset:0 atIndex:8];
        [e setBuffer:(e0 ? e0 : part) offset:0 atIndex:9];
        [e setBuffer:(e1 ? e1 : part) offset:0 atIndex:10];
        [e setBuffer:(e2 ? e2 : part) offset:0 atIndex:11];
      }
      [e dispatchThreadgroups:MTLSizeMake(w.N / 32 / nft, s_ks, M)
         threadsPerThreadgroup:MTLSizeMake(32 * s_sgs * nft, 1, 1)];
      return;
    }
  }
  id<MTLComputeCommandEncoder> e = rc.op(tag, barrier);
  if (epi) {
    const int gi = w.gs == 64 ? 1 : 0;
    pipe = (w.bits == 16) ? (epi == 1 ? k_epi1_w16 : k_epi2_w16)
         : epi == 1 ? k_epi1[w.bits == 4][gi] : epi == 2 ? k_epi2[w.bits == 4][gi] : gather_mode ? k_epi3_ga[w.bits == 8][gi] : k_epi3[w.bits == 8][gi];
  } else if (gather_mode && slots_max && !pipe) {
    pipe = k_grp_ga[w.bits == 8][w.gs == 64];
  }
  id<MTLComputePipelineState> p =
      pipe ? pipe
      : slots_max ? (w.bits == 8 ? (w.gs == 64 ? k_mm_w8g64_grp : k_mm_w8g128_grp) : (w.gs == 64 ? k_mm_w4g64_grp : k_mm_w4g128_grp))
      : w.bits == 16 ? k_mm_w16
      : w.bits == 4 ? (w.gs == 64 ? k_mm_w4g64 : k_mm_w4g128)
                    : (w.gs == 64 ? k_mm_w8g64 : k_mm_w8g128);
  const uint32_t RB = slots_max ? 1 : (M + 15) / 16;
  // a decode/verify step past 16 rows: tiles of 16 rows share each weight read (TILES variants)
  // wide steps (17..MAXM rows) run as parallel 16-row blocks of the <= 16-row kernel (TILES 1): the same per-row
  // arithmetic, and measured faster than the TILES 2 / 4 variants (M5 Ultra, 2026-12-10: 64 rows of GDN in 70.6 vs
  // 153.7 us). Grouped wide steps gather each expert's rows into 16-row tiles (encode_layer).
  const uint32_t T = 1;
  if (T > 1) {
    auto it = mm2_tiled.find((__bridge void*)p);
    if (it == mm2_tiled.end()) mtl::die("mm: no TILES variant of this mm2 pipeline");
    p = it->second[T == 2 ? 0 : 1];
  }
  const uint32_t NZ = slots_max ? slots_max : (RB + T - 1) / T;  // threadgroups along z
  MmArgs a{w.N, w.K, M, w.ksplit, 0, 0, xstride, w.ksplit * M * w.N, ystride, w.sgs, ldx, xdiv,
           slots_max ? M * w.N : RB * 16 * w.N, epiR, H, HC};
  if (slots_max) {
    a.wstride = uint32_t(size_t(w.N) * w.K * w.bits / 8 / 16);
    a.sstride = uint32_t(size_t(w.N) * (w.K / w.gs));
  }
  const bool two = red2 && w.ksplit > 1 && !slots_max;  // split partials joined by a second dispatch
  if (two) a.red = 1;
  if (slots_max && rmask_on && !gather_mode && !pipe_is_gather(p)) a.rm = 1;
  auto bind = [&](id<MTLComputeCommandEncoder> e) {
    [e setComputePipelineState:p];
    [e setBuffer:w.w offset:w.woff atIndex:0];
    [e setBuffer:w.s offset:w.soff atIndex:1];
    [e setBuffer:X offset:0 atIndex:2];
    [e setBuffer:part offset:0 atIndex:3];
    [e setBuffer:Y offset:0 atIndex:4];
    [e setBytes:&a length:sizeof a atIndex:5];
    [e setBuffer:slots offset:0 atIndex:6];
    [e setBuffer:nslots offset:0 atIndex:7];
    [e setBuffer:counters offset:0 atIndex:8];
    [e setBuffer:(e0 ? e0 : part) offset:0 atIndex:9];
    [e setBuffer:(e1 ? e1 : part) offset:0 atIndex:10];
    [e setBuffer:(e2 ? e2 : part) offset:0 atIndex:11];
    [e setBuffer:tile_rows offset:0 atIndex:12];
    [e setBuffer:pf_sink offset:0 atIndex:13];
    [e setBuffer:pf_sink offset:0 atIndex:14];
    [e setBuffer:rmask offset:0 atIndex:15];
  };
  uint32_t nft = 1;
  while (w.sgs * nft < 4 && (w.N / 32) % (nft * 2) == 0) nft *= 2;
  size_t red_rows = (T == 1 && M <= 8) ? 8u : 16u;
  bool split_row = false;
  if (M <= VMAX && a.rm && !mm_ind && !expert_kernels[M > 8].empty()) {
    for (const auto& row : expert_kernels[M > 8]) {
      if (p == row.original && w.K == row.k && w.sgs == row.slices && w.ksplit == row.splits) {
        p = row.specialized;
        red_rows = M;
        break;
      }
    }
  } else if (M <= VMAX && path == DensePath::Decode && (M == 1 || !slots_max) && !gather_mode && !two && !pf_mm && !mm_ind) {
    const bool df2_mm = !df2_kernels.empty() && !pipe && !std::strncmp(tag, "df2.", 4);
    const bool dense_mm = !slots_max && !pipe && !epi && !dense_kernels[0].empty() &&
                          (w.bits == 4 || w.bits == 8) && w.ksplit == 1 && w.sgs > 1 &&
                          (!std::strcmp(tag, "mm.in") || !std::strcmp(tag, "mm.out") ||
                           !std::strcmp(tag, "mm.moe.in") || !std::strcmp(tag, "mm.moe.sdown") ||
                           !std::strcmp(tag, "mm.lm.shadow"));
    const auto& kernels = df2_mm ? df2_kernels : dense_mm ? dense_kernels[M > 8]
                               : M == 1 ? row_kernels : verify_kernels;
    for (const auto& row : kernels) {
      if (p == row.original && w.K == row.k && w.sgs == row.slices && w.ksplit == row.splits) {
        p = row.specialized;
        red_rows = M;
        split_row = w.ksplit > 1;
        break;
      }
    }
  }
  [e setThreadgroupMemoryLength:(w.sgs > 1 ? size_t(T) * w.sgs * nft * 32 * red_rows * 4 : 16) atIndex:0];
  uint32_t pz = 0;
  const bool do_pf = pf_mm && pf.bytes && pf_mb && !slots_max;
  if (do_pf) {
    // ride-along prefetch: extra z layers of this dispatch read the next op's weights
    const size_t take = std::min(pf.bytes, pf_take ? pf_take : pf_mb), tl = size_t(w.N) * w.ksplit * w.sgs;
    a.pf_z0 = NZ;
    a.pf_gx = w.N / 32 / nft;
    a.pf_gy = w.ksplit;
    a.pf_tpt = 32 * w.sgs * nft;
    a.pf_n = uint32_t(take / 16);
    pz = uint32_t((take / 256 + tl - 1) / tl);
  }
  const bool use_baked = mtl4 && mtl4->enabled && e == (id<MTLComputeCommandEncoder>)mtl4->proxy && !do_pf;
  if (use_baked) {
    [e setComputePipelineState:p];
    const id<MTLBuffer> bufs[16] = {
      w.w, w.s, X, part, Y, nil, slots, nslots, counters,
      (e0 ? e0 : part), (e1 ? e1 : part), (e2 ? e2 : part),
      tile_rows, pf_sink, pf_sink, rmask
    };
    const NSUInteger offs[16] = {
      w.woff, w.soff, 0, 0, 0, 0, 0, 0, 0,
      0, 0, 0, 0, 0, 0, 0
    };
    mtl4->bind_baked(bufs, offs, 16u, 5u, &a, sizeof(a));
  } else {
    bind(e);
    if (do_pf) {
      const size_t take = std::min(pf.bytes, pf_take ? pf_take : pf_mb);
      [e setBuffer:pf.b offset:pf.off atIndex:13];
      [e setBytes:&a length:sizeof a atIndex:5];
      pf.off += take;
      pf.bytes -= take;
    } else {
      [e setBuffer:pf_sink offset:0 atIndex:13];
    }
  }
  if (mm_ind) {  // grid (w.N / 32 / nft, w.ksplit, NZ) or empty, written on the GPU (lm_head pruning fallback)
    if (two || pz) mtl::die("mm: indirect dispatch needs a one-dispatch, prefetch-free matmul");
    [e dispatchThreadgroupsWithIndirectBuffer:mm_ind indirectBufferOffset:mm_ind_off
                        threadsPerThreadgroup:MTLSizeMake(32 * w.sgs * nft, 1, 1)];
    return;
  }
  // Consecutive groups work on adjacent K ranges of one fragment.
  const auto grid = split_row ? MTLSizeMake(w.ksplit, w.N / 32 / nft, NZ)
                              : MTLSizeMake(w.N / 32 / nft, w.ksplit, NZ + pz);
  [e dispatchThreadgroups:grid
     threadsPerThreadgroup:MTLSizeMake(32 * w.sgs * nft, 1, 1)];
  if (two) {
    a.red = 2;
    a.pf_z0 = ~0u;
    e = rc.op(tag, true);
    bind(e);
    [e setThreadgroupMemoryLength:16 atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake((w.N / 32 + 7) / 8, 1, RB) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
}

bool Model::encode_hc_pre(Rec& rc, const Raw& norm, uint32_t M, uint32_t inject, id<MTLBuffer> o,
                          size_t pf_bytes, const Lin* down) {
  static const bool hc_q8_on = !(getenv("DANKATTN_HC_Q8") && atoi(getenv("DANKATTN_HC_Q8")) == 0);
  static const bool pf_fast = !(getenv("DANKATTN_PF_FAST") && atoi(getenv("DANKATTN_PF_FAST")) == 0);
  static const bool pf_i8 = !(getenv("DANKATTN_PF_I8") && atoi(getenv("DANKATTN_PF_I8")) == 0);
  const auto path = dense_path(M, rc.replay);
  const bool pf_hct = path != DensePath::Decode;
  const bool fuse_q8 = !act_fp16 && path == DensePath::Mmp && hc_q8_on && k_hc_pre_pf_q8 && pf_fast && pf_i8 &&
                       fused_layout && x_i8 && x_sc && !L.empty() && L[0].ahc_dn.gs == 128 &&
                       mix_dn.gs == 128 && (!down || (down->gs == 128 && (down->bits == 4 || down->bits == 8)));
  const uint32_t nt = pf_hct ? 256u : hct;
  HcArgs ha{M, H, HC, inject, prev_dn_N, R, topk};
  id<MTLComputeCommandEncoder> e = rc.op("hc_pre");
  auto pipeline = fuse_q8 ? k_hc_pre_pf_q8 : pf_hct ? k_hc_pre_pf : k_hc_pre;
  if (M == 1 && inject == 1 && k_hc_pre_residual) pipeline = k_hc_pre_residual;
  [e setComputePipelineState:pipeline];
  [e setBuffer:h offset:0 atIndex:0];
  [e setBuffer:(o ? o : h) offset:0 atIndex:1];
  [e setBuffer:ydn offset:0 atIndex:2];
  [e setBuffer:norm.b offset:norm.off atIndex:3];
  [e setBuffer:hn offset:0 atIndex:4];
  [e setBuffer:(fuse_q8 ? x_i8 : hnf) offset:0 atIndex:5];
  [e setBytes:&ha length:sizeof ha atIndex:6];
  [e setBuffer:yd offset:0 atIndex:7];
  [e setBuffer:ysh offset:0 atIndex:8];
  [e setBuffer:topi offset:0 atIndex:9];
  [e setBuffer:topw offset:0 atIndex:10];
  [e setBuffer:(inject >= 3 ? assign_pos : slot_of) offset:0 atIndex:11];
  [e setBuffer:sgate offset:0 atIndex:12];
  if (fuse_q8) [e setBuffer:x_sc offset:0 atIndex:13];
  if (fuse_q8) xf_q8_gs = 0u;
  if (pf_hct) {
    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
  } else {
    [e dispatchThreadgroups:MTLSizeMake(M, HC, 1 + pf_ride(e, M, HC, nt, pf_bytes)) threadsPerThreadgroup:MTLSizeMake(nt, 1, 1)];
  }
  return fuse_q8;
}

// Hyper-connection read-in: (inject the pending block output into h) -> norm -> down/inject
// -> up (silu fused into its input load) -> mix -> x. inject: 0 none, 1 rows of o, 2 MoE decode, 3 MoE prefill tiles.
void Model::hc_block(Rec& rc, const Lin& dn, const Lin& up, const Raw& norm, uint32_t M, uint32_t inject,
                     id<MTLBuffer> o) {
  // Timing probe (DANKATTN_HC_DUP=pre,dn,up): encode a second, output-identical copy of an HC stage in the chain;
  // the step-time delta is that stage's in-situ cost. hc_pre's copy runs without inject (h is already
  // injected, so it rewrites the same hn/hnf); mm.dn/mm.up are pure functions of their inputs.
  static const std::string dup = getenv("DANKATTN_HC_DUP") ? "," + std::string(getenv("DANKATTN_HC_DUP")) + "," : "";
  // Only the immediately coupled down projection can use this quantization.
  // Standalone residual injection can be followed by rms_frag rewriting hnf.
  const bool input_q8 = encode_hc_pre(rc, norm, M, inject, o, pf_take, &dn);
  if (!dup.empty() && dup.find(",pre,") != std::string::npos) encode_hc_pre(rc, norm, M, 0, nil, 0, &dn);
  if (fused_layout) {
    // down: silu(y / HC) frag in the epilogue; up (streams interleaved): the mix in the epilogue
    mm(rc, "mm.dn", dn, hnf, ydn, M, 0, 0, 0, nil, 0, float(HC), true, 1, df, nil, nil, R, input_q8);
    if (!dup.empty() && dup.find(",dn,") != std::string::npos) mm(rc, "mm.dn", dn, hnf, ydn, M, 0, 0, 0, nil, 0, float(HC), true, 1, df, nil, nil, R, input_q8);
    prev_dn_N = dn.N;
    mm(rc, "mm.up", up, df, ymw, M, 0, 0, 0, nil, 0, 1.0f, true, 2, xf, hn, x, 0);
    if (!dup.empty() && dup.find(",up,") != std::string::npos) mm(rc, "mm.up", up, df, ymw, M, 0, 0, 0, nil, 0, 1.0f, true, 2, xf, hn, x, 0);
    return;
  }
  mm(rc, "mm.dn", dn, hnf, ydn, M);
  prev_dn_N = dn.N;
  MidArgs ma{M, 1, dn.N, R, HC, 0};
  id<MTLComputeCommandEncoder> e = rc.op("hc_mid");
  [e setComputePipelineState:k_hc_mid];
  [e setBuffer:ydn offset:0 atIndex:0];
  [e setBuffer:df offset:0 atIndex:1];
  [e setBuffer:inj offset:0 atIndex:2];
  [e setBytes:&ma length:sizeof ma atIndex:3];
  [e dispatchThreads:MTLSizeMake(R, M, 1) threadsPerThreadgroup:MTLSizeMake(R, 1, 1)];
  mm(rc, "mm.up", up, df, ymw, M);
  MixArgs xa{M, 1, H, HC};
  e = rc.op("hc_mix");
  [e setComputePipelineState:k_hc_mix];
  [e setBuffer:ymw offset:0 atIndex:0];
  [e setBuffer:hn offset:0 atIndex:1];
  [e setBuffer:x offset:0 atIndex:2];
  [e setBuffer:xf offset:0 atIndex:3];
  [e setBytes:&xa length:sizeof xa atIndex:4];
  [e dispatchThreads:MTLSizeMake(H, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void rope_rows(double theta, uint32_t rot, const std::vector<uint32_t>& positions, float* out) {
  // out: [M][rot] cos then [M][rot] sin; angles from exact integer positions in f64
  const size_t M = positions.size();
  for (size_t r = 0; r < M; r++) {
    // Sibling branches often share a position, as do rows of a block key.
    if (r && positions[r] == positions[r - 1] && rot) {
      memcpy(out + r * rot, out + (r - 1) * rot, rot * sizeof(float));
      memcpy(out + (M + r) * rot, out + (M + r - 1) * rot, rot * sizeof(float));
      continue;
    }
    for (uint32_t i = 0; i < rot; i++) {
      const double inv = 1.0 / std::pow(theta, double(2 * (i % (rot / 2))) / double(rot));
      const double ang = double(positions[r]) * inv;
      out[r * rot + i] = float(std::cos(ang));
      out[(M + r) * rot + i] = float(std::sin(ang));
    }
  }
}

// Interleaved MRoPE (HF Qwen4 recomposition_frequencies): frequency j of the rot / 2 takes the H position
// when j % 3 == 1 and j < 3 * sec[1], W when j % 3 == 2 and j < 3 * sec[2], else T. With t = h = w this is
// rope_rows exactly, so text rows of an image conversation get the same bits as without images.
static void rope_rows3(double theta, uint32_t rot, const uint32_t sec[3], const std::vector<std::array<uint32_t, 3>>& p,
                       float* out) {
  const size_t M = p.size();
  const uint32_t half = rot / 2;
  for (size_t r = 0; r < M; r++)
    for (uint32_t i = 0; i < rot; i++) {
      const uint32_t j = i % half;
      const int d = (j % 3 == 1 && j < 3 * sec[1]) ? 1 : (j % 3 == 2 && j < 3 * sec[2]) ? 2 : 0;
      const double inv = 1.0 / std::pow(theta, double(2 * j) / double(rot));
      const double ang = double(p[r][d]) * inv;
      out[r * rot + i] = float(std::cos(ang));
      out[(M + r) * rot + i] = float(std::sin(ang));
    }
}

#include "step.inc"
#include "vision.inc"

