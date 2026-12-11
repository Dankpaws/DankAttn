// hwprobe: first-principles microbenchmarks of the Apple GPU/memory system behind a decode step (see docs/hardware.md).
// Every test prints "R <test> key=value ..." lines. GPU time from command-buffer GPUStart/End timestamps.
// Build: sh build.sh bench (-> build/hwprobe). Run from the tree root.
// Usage: build/hwprobe <test>   tests: chase tlb class bw size stage atom tgbar pingpong gridbar ovl join tgred ovl2 pattern cpuint cpucopy all
#include "../engine/mtl.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>
#include <atomic>
#include <thread>
#include <pthread.h>
#include <arm_neon.h>

static const char* kSrc = R"(
#include <metal_stdlib>
using namespace metal;

// One thread follows a chain of indices (uint units). a = {start, hops}.
kernel void chase(device const uint* nx [[buffer(0)]], device uint* out [[buffer(1)]], constant uint2& a [[buffer(2)]]) {
  uint i = a.x;
  for (uint k = 0; k < a.y; k++) i = nx[i];
  out[0] = i;
}

// Streaming read, grid-stride, U independent accumulators. a = {n uint4, base uint4, iters per thread, 0}.
#define BWK(NAME, U) \
kernel void NAME(device const uint4* W [[buffer(0)]], device uint* out [[buffer(1)]], constant uint4& a [[buffer(2)]], \
                 uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) { \
  uint4 s[U]; for (int u = 0; u < U; u++) s[u] = uint4(0); \
  device const uint4* p = W + a.y; \
  for (uint j = gid; j < a.x; j += gsz * U) { \
    for (int u = 0; u < U; u++) { uint k = j + u * gsz; if (k < a.x) s[u] += p[k]; } \
  } \
  uint4 t = uint4(0); for (int u = 0; u < U; u++) t += s[u]; \
  out[gid] = t.x + t.y + t.z + t.w; \
}
BWK(bw1, 1)
BWK(bw4, 4)
BWK(bw8, 8)

// Dependent stage: read the previous stage's word, then stream this stage's slice (grid-stride, 4 accumulators),
// write one word per thread. a = {n uint4 in slice, slice base uint4, prev slot, this slot}.
kernel void link(device const uint4* W [[buffer(0)]], device uint* out [[buffer(1)]], constant uint4& a [[buffer(2)]],
                 uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
  const uint dep = out[a.z * 262144] & 1u;
  uint4 s0 = uint4(dep), s1 = uint4(0), s2 = uint4(0), s3 = uint4(0);
  device const uint4* p = W + a.y;
  uint j = gid;
  for (; j + 3 * gsz < a.x; j += 4 * gsz) { s0 += p[j]; s1 += p[j + gsz]; s2 += p[j + 2 * gsz]; s3 += p[j + 3 * gsz]; }
  for (; j < a.x; j += gsz) s0 += p[j];
  uint4 t = s0 + s1 + s2 + s3;
  out[a.w * 262144 + (gid & 262143u)] = t.x + t.y + t.z + t.w;
}

// Dependent near-empty stage: read prev word, write own word, plus `wb` uint4 stores per thread to scratch.
// a = {prev slot, this slot, wb, 0}.
kernel void stage(device uint* out [[buffer(0)]], device uint4* scr [[buffer(1)]], constant uint4& a [[buffer(2)]],
                  uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
  const uint v = out[a.x * 262144] + 1u;
  for (uint k = 0; k < a.z; k++) scr[k * gsz + gid] = uint4(v, k, gid, 0);
  out[a.y * 262144 + (gid & 262143u)] = v;
}

// Dependent chain of device atomics by one thread; the returned value picks the next address. a = {hops, mask}.
kernel void atomchain(device atomic_uint* A [[buffer(0)]], device uint* out [[buffer(1)]], constant uint2& a [[buffer(2)]]) {
  uint i = 0;
  for (uint k = 0; k < a.x; k++) {
    uint v = atomic_fetch_add_explicit(&A[i], 1u, memory_order_relaxed);
    i = (v * 2654435761u + k * 40503u) & a.y;
  }
  out[0] = i;
}

// Threadgroup barrier chain: 1024 threads, iters rounds of neighbour exchange through threadgroup memory.
kernel void tgbar(device uint* out [[buffer(0)]], constant uint& iters [[buffer(1)]],
                  uint t [[thread_index_in_threadgroup]], uint tpg [[threads_per_threadgroup]]) {
  threadgroup uint sh[1024];
  sh[t] = t;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint v = 0;
  for (uint k = 0; k < iters; k++) {
    v = sh[(t + 1) % tpg] + 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[t] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  out[t] = v;
}

// SIMD shuffle-reduce chain: iters dependent simd_sum rounds in one simdgroup.
kernel void simdred(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]], uint t [[thread_index_in_simdgroup]]) {
  float v = float(t);
  for (uint k = 0; k < iters; k++) v = simd_sum(v) * 1e-6f + float(t);
  out[t] = v;
}

// Ping-pong between threadgroup 0 and threadgroup G-1 (thread 0 of each), others exit. a = {rounds, spin cap}.
// flag[0] counts; TG0 advances even values, the partner odd values. err[0] set if a spin hits the cap.
kernel void pingpong(device atomic_uint* flag [[buffer(0)]], device uint* err [[buffer(1)]], constant uint2& a [[buffer(2)]],
                     uint g [[threadgroup_position_in_grid]], uint ng [[threadgroups_per_grid]], uint t [[thread_index_in_threadgroup]]) {
  if (t != 0) return;
  const bool lead = g == 0, part = g == ng - 1;
  if (!lead && !part) return;
  const uint mine = lead ? 0u : 1u;
  for (uint r = 0; r < a.x; r++) {
    const uint want = 2u * r + mine;
    uint spins = 0;
    while (atomic_load_explicit(flag, memory_order_relaxed) != want) {
      if (++spins > a.y) { err[0] = 1u; return; }
    }
    atomic_store_explicit(flag, want + 1u, memory_order_relaxed);
  }
}

// Grid-wide barrier through one atomic counter: one thread per TG arrives and spins until all have. a = {rounds, spin cap}.
kernel void gridbar(device atomic_uint* cnt [[buffer(0)]], device uint* err [[buffer(1)]], constant uint2& a [[buffer(2)]],
                    uint ng [[threadgroups_per_grid]], uint t [[thread_index_in_threadgroup]]) {
  if (t != 0) return;
  for (uint r = 0; r < a.x; r++) {
    atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed);
    const uint target = (r + 1u) * ng;
    uint spins = 0;
    while (atomic_load_explicit(cnt, memory_order_relaxed) < target) {
      if (++spins > a.y) { err[0] = 1u; return; }
    }
  }
}

// Split-K join as mm2 does it: grid (NF fragments, F splits), 128 threads. Each TG stores 128 partials with atomics,
// thread 0 fences and bumps the fragment's counter; the last arriver re-reads all F partials (16 at a time) and writes.
// F == 1: write the value directly (no join). a = {F, counter stride in uints, prev slot, this slot}.
kernel void join(device atomic_uint* part [[buffer(0)]], device atomic_uint* cnt [[buffer(1)]], device uint* out [[buffer(2)]],
                 constant uint4& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  const uint F = a.x, frag = tg.x, split = tg.y;
  const uint v = out[a.z * 262144 + ((frag * 128u + t) & 262143u)] + split + 1u;
  if (F == 1u) { out[a.w * 262144 + ((frag * 128u + t) & 262143u)] = v; return; }
  atomic_store_explicit(&part[(frag * F + split) * 128u + t], v, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_device);
  threadgroup bool last;
  if (t == 0) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const uint done = atomic_fetch_add_explicit(&cnt[frag * a.y], 1u, memory_order_relaxed);
    last = done + 1u == F;
    if (last) {
      atomic_store_explicit(&cnt[frag * a.y], 0u, memory_order_relaxed);
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!last) return;
  uint s = 0;
  for (uint c = 0; c < F; c += 16) {
    uint w[16];
    for (uint q = 0; q < 16; q++) w[q] = c + q < F ? atomic_load_explicit(&part[(frag * F + c + q) * 128u + t], memory_order_relaxed) : 0u;
    for (uint q = 0; q < 16; q++) s += w[q];
  }
  out[a.w * 262144 + ((frag * 128u + t) & 262143u)] = s;
}

// Threadgroup-memory reduce across SG simdgroups (32 lanes x 8 rows each), like mm2's level-1 reduce.
// a = {prev slot, this slot, 0, 0}.
kernel void tgred(device uint* out [[buffer(0)]], constant uint4& a [[buffer(1)]], uint g [[threadgroup_position_in_grid]],
                  uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint nsg [[simdgroups_per_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
  threadgroup float red[16 * 8 * 32];
  const float x = float(out[a.x * 262144 + ((g * 32u + l) & 262143u)] & 7u);
  float acc[8];
  for (uint r = 0; r < 8; r++) acc[r] = x * float(r + 1u + sg);
  if (nsg == 1u) { uint s = 0; for (uint r = 0; r < 8; r++) s += uint(acc[r]); out[a.y * 262144 + ((g * 32u + l) & 262143u)] = s; return; }
  for (uint r = 0; r < 8; r++) red[(sg * 8u + r) * 32u + l] = acc[r];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  float s = 0.0f;
  for (uint r = 0; r < 8; r++) for (uint k = 0; k < nsg; k++) s += red[(k * 8u + r) * 32u + l];
  out[a.y * 262144 + ((g * 32u + l) & 262143u)] = uint(s);
}

// Many sub-streams vs one interleaved stream, at mm2's granularity. S simdgroups (grid G x 128 threads); each takes
// nsteps chunks of C bytes (lane l reads C/32 bytes per chunk, as mm2's lanes do). layout 0: simdgroup s owns one
// contiguous region (mm2's weight layout); layout 1: chunk j of every simdgroup lies next to the others' chunk j.
// a = {chunk uint4, nsteps, layout, base uint4}; dependency on the previous stage through out (slot a.w unused).
kernel void sgstream(device const uint4* W [[buffer(0)]], device uint* out [[buffer(1)]], constant uint4& a [[buffer(2)]],
                     uint tgi [[threadgroup_position_in_grid]], uint sgi [[simdgroup_index_in_threadgroup]],
                     uint nsg [[simdgroups_per_threadgroup]], uint ng [[threadgroups_per_grid]], uint l [[thread_index_in_simdgroup]]) {
  const uint S = ng * nsg, s = tgi * nsg + sgi, cu = a.x, per = cu / 32u;
  const uint dep = out[0] & 1u;
  uint4 acc = uint4(dep);
  device const uint4* base = W + a.w;
  for (uint j = 0; j < a.y; j++) {
    const size_t off = a.z == 0u ? (size_t(s) * a.y + j) * cu : (size_t(j) * S + s) * cu;
    for (uint q = 0; q < per; q++) acc += base[off + l * per + q];
  }
  out[1 + ((s * 32u + l) & 262143u)] = acc.x + acc.y + acc.z + acc.w;
}
)";

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Env {
  mtl::Ctx C;
  std::map<std::string, id<MTLComputePipelineState>> P;
  id<MTLBuffer> out, ev;  // out: small result slots; ev: eviction stream source
  id<MTLComputePipelineState> p(const char* n) {
    auto it = P.find(n);
    if (it != P.end()) return it->second;
    return P[n] = C.pipe(kSrc, n);
  }
  Env() {
    out = C.buf(size_t(64) * 262144 * 4 + 4096);
    memset(out.contents, 0, out.length);
  }
};

static std::vector<double> stats(std::vector<double> v) {  // median, p10, p90, min
  std::sort(v.begin(), v.end());
  auto q = [&](double f) { return v[size_t(std::min<double>(v.size() - 1, std::floor(f * (v.size() - 1) + 0.5)))]; };
  return {q(0.5), q(0.1), q(0.9), v.front()};
}

// Evict caches: stream a 3 GB buffer through bw4 (allocated once).
static void evict(Env& E) {
  static id<MTLBuffer> ev = nil;
  const size_t EV = size_t(3) << 30;
  if (!ev) { ev = E.C.buf(EV); memset(ev.contents, 1, EV); }
  id<MTLCommandBuffer> cb = [E.C.q commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:E.p("bw4")];
  uint32_t a[4] = {uint32_t(EV / 16), 0, 0, 0};
  [e setBuffer:ev offset:0 atIndex:0];
  [e setBuffer:E.out offset:0 atIndex:1];
  [e setBytes:a length:16 atIndex:2];
  [e dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  [e endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
}

// Hold the GPU at its top P-state: stream for `sec` seconds (H1: ramp from idle takes ~150 ms).
static void warm(Env& E, double sec = 0.3) {
  const double t0 = now_s();
  while (now_s() - t0 < sec) evict(E);
}

// ---- chase helpers
// Build a random cycle over `lines` (indices of 128-byte lines in buf) and return the start uint index.
static uint32_t build_cycle(id<MTLBuffer> buf, std::vector<uint32_t> lines, uint32_t off_uint, std::mt19937_64& rng) {
  // Sattolo: a single cycle
  for (size_t i = lines.size() - 1; i > 0; i--) {
    std::uniform_int_distribution<size_t> d(0, i - 1);
    std::swap(lines[i], lines[d(rng)]);
  }
  uint32_t* w = (uint32_t*)buf.contents;
  for (size_t i = 0; i < lines.size(); i++) {
    const uint32_t a = lines[i] * 32u + off_uint, b = lines[(i + 1) % lines.size()] * 32u + off_uint;
    w[a] = b;
  }
  return lines[0] * 32u + off_uint;
}

static double run_chase(Env& E, id<MTLBuffer> buf, uint32_t start, uint32_t hops) {
  id<MTLCommandBuffer> cb = [E.C.q commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:E.p("chase")];
  uint32_t a[2] = {start, hops};
  [e setBuffer:buf offset:0 atIndex:0];
  [e setBuffer:E.out offset:0 atIndex:1];
  [e setBytes:a length:8 atIndex:2];
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  [e endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  return mtl::gpu_seconds(cb);
}

// Latency per hop, one run per sample (H large, dispatch overhead < 0.1%). Each run may land on another core/die,
// so the whole distribution is returned as a string too.
static std::string g_dist;
static std::vector<double> hop_ns(Env& E, id<MTLBuffer> buf, uint32_t start, uint32_t H, int reps) {
  run_chase(E, buf, start, H / 4);  // warm (TLB / caches as the footprint allows)
  std::vector<double> v;
  for (int r = 0; r < reps; r++) v.push_back(run_chase(E, buf, start, H) / H * 1e9);
  std::vector<double> sv = v;
  std::sort(sv.begin(), sv.end());
  g_dist.clear();
  for (double x : sv) { char b[16]; snprintf(b, sizeof b, "%.0f,", x); g_dist += b; }
  return stats(v);
}

static void t_chase(Env& E) {
  const size_t MAXB = size_t(4) << 30;
  id<MTLBuffer> buf = E.C.buf(MAXB);
  memset(buf.contents, 0, MAXB);
  std::mt19937_64 rng(12345);
  for (size_t fp = size_t(16) << 10; fp <= MAXB; fp *= 2) {
    const uint32_t nl = uint32_t(fp / 128);
    std::vector<uint32_t> lines(nl);
    for (uint32_t i = 0; i < nl; i++) lines[i] = i;
    const uint32_t st = build_cycle(buf, lines, 0, rng);
    const uint32_t H = fp <= (size_t(1) << 20) ? 200000u : 50000u;
    warm(E);
    auto s = hop_ns(E, buf, st, H, 20);
    printf("R chase footprint_kb=%zu lines=%u ns_med=%.1f ns_p10=%.1f ns_p90=%.1f dist=%s\n", fp >> 10, nl, s[0], s[1], s[2], g_dist.c_str());
    fflush(stdout);
  }
}

// TLB reach: one line per 16 KB page, N pages, random cycle. Data N*128 B stays cache-resident for small N,
// so latency growth with N while data fits the cache is address-translation cost.
static void t_tlb(Env& E) {
  const size_t MAXB = size_t(4) << 30, PG = 16384;
  id<MTLBuffer> buf = E.C.buf(MAXB);
  memset(buf.contents, 0, MAXB);
  std::mt19937_64 rng(777);
  const uint32_t npg_all = uint32_t(MAXB / PG);
  for (uint32_t n = 16; n <= npg_all; n *= 2) {
    std::vector<uint32_t> pages(npg_all);
    for (uint32_t i = 0; i < npg_all; i++) pages[i] = i;
    std::shuffle(pages.begin(), pages.end(), rng);
    std::vector<uint32_t> lines(n);
    std::uniform_int_distribution<uint32_t> ld(0, PG / 128 - 1);
    for (uint32_t i = 0; i < n; i++) lines[i] = pages[i] * uint32_t(PG / 128) + ld(rng);
    const uint32_t st = build_cycle(buf, lines, 0, rng);
    warm(E);
    auto s = hop_ns(E, buf, st, 100000u, 12);
    printf("R tlb pages=%u span_mb=%u data_kb=%u ns_med=%.1f ns_p10=%.1f ns_p90=%.1f dist=%s\n", n, uint32_t(size_t(n) * PG >> 20),
           uint32_t(size_t(n) * 128 >> 10), s[0], s[1], s[2], g_dist.c_str());
    fflush(stdout);
  }
}

// Address classes: in a 2 GB buffer, lines whose (addr / g) % 8 == c, random cycle over them (256 MB of lines).
// Interleave across dies at granularity g would show as latency differing by class.
static void t_class(Env& E) {
  const size_t B = size_t(2) << 30;
  id<MTLBuffer> buf = E.C.buf(B);
  memset(buf.contents, 0, B);
  std::mt19937_64 rng(99);
  const uint32_t nl = uint32_t(B / 128);
  for (size_t g : {size_t(256), size_t(1024), size_t(4096), size_t(16384), size_t(65536), size_t(1) << 20}) {
    for (uint32_t c = 0; c < 8; c++) {
      std::vector<uint32_t> lines;
      lines.reserve(nl / 8 + 1);
      for (uint32_t i = 0; i < nl; i++)
        if (((size_t(i) * 128) / g) % 8 == c) lines.push_back(i);
      // subsample to 1M lines (128 MB) to keep the cycle build fast
      if (lines.size() > (1u << 20)) { std::shuffle(lines.begin(), lines.end(), rng); lines.resize(1u << 20); }
      const uint32_t st = build_cycle(buf, lines, 0, rng);
      warm(E);
      auto s = hop_ns(E, buf, st, 40000u, 12);
      printf("R class gran=%zu class=%u ns_med=%.1f ns_p10=%.1f ns_p90=%.1f dist=%s\n", g, c, s[0], s[1], s[2], g_dist.c_str());
      fflush(stdout);
    }
  }
}

// Bandwidth vs bytes in flight: 2 GB cold stream, grid G x 256 threads (or 1024), U accumulators.
static void t_bw(Env& E) {
  const size_t B = size_t(2) << 30;
  id<MTLBuffer> buf = E.C.buf(B);
  memset(buf.contents, 1, B);
  for (const char* k : {"bw1", "bw4", "bw8"})
    for (uint32_t tpg : {256u, 1024u})
      for (uint32_t G : {8u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u}) {
        std::vector<double> v;
        for (int r = 0; r < 5; r++) {
          evict(E);
          id<MTLCommandBuffer> cb = [E.C.q commandBuffer];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setComputePipelineState:E.p(k)];
          uint32_t a[4] = {uint32_t(B / 16), 0, 0, 0};
          [e setBuffer:buf offset:0 atIndex:0];
          [e setBuffer:E.out offset:0 atIndex:1];
          [e setBytes:a length:16 atIndex:2];
          [e dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
          [e endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          v.push_back(B / mtl::gpu_seconds(cb) / 1e9);
        }
        auto s = stats(v);
        printf("R bw kernel=%s tpg=%u G=%u threads=%u gbs_med=%.0f gbs_p10=%.0f gbs_p90=%.0f\n", k, tpg, G, G * tpg, s[0], s[1], s[2]);
        fflush(stdout);
      }
}

// Per-stage cost vs transfer size W and grid G: NS dependent stages in one serial encoder, each reading its own
// cold slice (slices laid out consecutively, total <= 3 GB, evicted before), time / NS.
static void t_size(Env& E) {
  const size_t B = size_t(3) << 30;
  id<MTLBuffer> buf = E.C.buf(B);
  memset(buf.contents, 1, B);
  for (size_t W : {size_t(0), size_t(64) << 10, size_t(256) << 10, size_t(1) << 20, size_t(2) << 20, size_t(4) << 20,
                   size_t(8) << 20, size_t(16) << 20, size_t(32) << 20, size_t(64) << 20})
    for (uint32_t G : {16u, 64u, 128u, 256u, 512u, 1024u}) {
      warm(E, 0.1);
      const uint32_t NS = W == 0 ? 400u : uint32_t(std::min<size_t>(400, std::max<size_t>(8, (size_t(2) << 30) / std::max<size_t>(W, 1))));
      std::vector<double> vc, vh;
      for (int hot = 0; hot < 2; hot++)
        for (int r = 0; r < 5; r++) {
          if (!hot) evict(E);
          id<MTLCommandBuffer> cb = [E.C.q commandBuffer];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setComputePipelineState:E.p("link")];
          [e setBuffer:buf offset:0 atIndex:0];
          [e setBuffer:E.out offset:0 atIndex:1];
          for (uint32_t i = 0; i < NS; i++) {
            // hot: every stage re-reads slice 0 (cache-resident when W fits); cold: own slice
            const uint32_t base = hot ? 0u : uint32_t(size_t(i) * W / 16);
            uint32_t a[4] = {uint32_t(W / 16), base, i % 63u, (i + 1) % 63u};
            [e setBytes:a length:16 atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          }
          [e endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          (hot ? vh : vc).push_back(mtl::gpu_seconds(cb) / NS * 1e6);
        }
      auto c = stats(vc), h = stats(vh);
      printf("R size W_kb=%zu G=%u NS=%u cold_us_med=%.2f cold_us_p90=%.2f hot_us_med=%.2f cold_gbs=%.0f\n", W >> 10, G, NS,
             c[0], c[2], h[0], W ? W / (c[0] * 1e-6) / 1e9 : 0.0);
      fflush(stdout);
    }
}

// Dependent near-empty stages: cost vs grid G, threads per TG, and bytes written per stage.
static void t_stage(Env& E) {
  id<MTLBuffer> scr = E.C.buf(size_t(64) << 20);
  for (uint32_t tpg : {32u, 256u, 1024u})
    for (uint32_t G : {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 1024u, 4096u})
      for (uint32_t wb : {0u, 1u, 16u}) {
        if (size_t(G) * tpg * wb * 16 > (size_t(64) << 20)) continue;
        const uint32_t NS = 1000;
        warm(E, 0.1);
        std::vector<double> v;
        for (int r = 0; r < 5; r++) {
          id<MTLCommandBuffer> cb = [E.C.q commandBuffer];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          [e setComputePipelineState:E.p("stage")];
          [e setBuffer:E.out offset:0 atIndex:0];
          [e setBuffer:scr offset:0 atIndex:1];
          for (uint32_t i = 0; i < NS; i++) {
            uint32_t a[4] = {i % 63u, (i + 1) % 63u, wb, 0};
            [e setBytes:a length:16 atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpg, 1, 1)];
          }
          [e endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          v.push_back(mtl::gpu_seconds(cb) / NS * 1e6);
        }
        auto s = stats(v);
        printf("R stage tpg=%u G=%u write_b_per_stage=%zu us_med=%.3f us_p10=%.3f us_p90=%.3f\n", tpg, G,
               size_t(G) * tpg * wb * 16, s[0], s[1], s[2]);
        fflush(stdout);
      }
  // concurrent encoder without barriers: pure issue rate for independent dispatches
  for (uint32_t G : {1u, 16u, 128u}) {
    warm(E, 0.1);
    const uint32_t NS = 1000;
    std::vector<double> v;
    for (int r = 0; r < 5; r++) {
      id<MTLCommandBuffer> cb = [E.C.q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
      [e setComputePipelineState:E.p("stage")];
      [e setBuffer:E.out offset:0 atIndex:0];
      [e setBuffer:scr offset:0 atIndex:1];
      for (uint32_t i = 0; i < NS; i++) {
        uint32_t a[4] = {0u, 1u + (i % 62u), 0u, 0};
        [e setBytes:a length:16 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      v.push_back(mtl::gpu_seconds(cb) / NS * 1e6);
    }
    auto s = stats(v);
    printf("R issue concurrent_no_barrier G=%u us_med=%.3f us_p10=%.3f\n", G, s[0], s[1]);
    fflush(stdout);
  }
}

static double run1(Env& E, const char* k, std::function<void(id<MTLComputeCommandEncoder>)> bind, MTLSize g, MTLSize t) {
  id<MTLCommandBuffer> cb = [E.C.q commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:E.p(k)];
  bind(e);
  [e dispatchThreadgroups:g threadsPerThreadgroup:t];
  [e endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  return mtl::gpu_seconds(cb);
}

static void t_atom(Env& E) {
  for (uint32_t span_kb : {4u, 64u, 1024u, 65536u}) {
    const uint32_t n = span_kb * 256u;  // uints
    id<MTLBuffer> A = E.C.buf(size_t(n) * 4);
    memset(A.contents, 0, A.length);
    warm(E);
    std::vector<double> v;
    for (int r = 0; r < 20; r++) {
      uint32_t a[2] = {40000u, n - 1};
      const double t = run1(E, "atomchain", [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:A offset:0 atIndex:0]; [e setBuffer:E.out offset:0 atIndex:1]; [e setBytes:a length:8 atIndex:2]; },
        MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
      v.push_back(t / 40000 * 1e9);
    }
    std::vector<double> sv = v; std::sort(sv.begin(), sv.end());
    std::string all; for (double x : sv) { char b[16]; snprintf(b, sizeof b, "%.0f,", x); all += b; }
    auto s = stats(v);
    printf("R atom dependent_fetch_add span_kb=%u ns_med=%.1f ns_p10=%.1f ns_p90=%.1f dist=%s\n", span_kb, s[0], s[1], s[2], all.c_str());
    fflush(stdout);
  }
}

static void t_tgbar(Env& E) {
  for (uint32_t tpg : {32u, 256u, 1024u}) {
    warm(E);
    std::vector<double> v;
    for (int r = 0; r < 5; r++) {
      double t[2];
      for (int h = 0; h < 2; h++) {
        uint32_t it = 20000u * (h + 1);
        t[h] = run1(E, "tgbar", [&](id<MTLComputeCommandEncoder> e) { [e setBuffer:E.out offset:0 atIndex:0]; [e setBytes:&it length:4 atIndex:1]; },
                    MTLSizeMake(1, 1, 1), MTLSizeMake(tpg, 1, 1));
      }
      v.push_back((t[1] - t[0]) / 20000 * 1e9 / 2);  // two barriers per round
    }
    auto s = stats(v);
    printf("R tgbar tpg=%u ns_per_barrier_med=%.1f p10=%.1f p90=%.1f\n", tpg, s[0], s[1], s[2]);
  }
  std::vector<double> v;
  for (int r = 0; r < 5; r++) {
    double t[2];
    for (int h = 0; h < 2; h++) {
      uint32_t it = 100000u * (h + 1);
      t[h] = run1(E, "simdred", [&](id<MTLComputeCommandEncoder> e) { [e setBuffer:E.out offset:0 atIndex:0]; [e setBytes:&it length:4 atIndex:1]; },
                  MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
    }
    v.push_back((t[1] - t[0]) / 100000 * 1e9);
  }
  auto s = stats(v);
  printf("R simdred ns_per_simd_sum_med=%.2f p10=%.2f p90=%.2f\n", s[0], s[1], s[2]);
  fflush(stdout);
}

static void t_pingpong(Env& E) {
  id<MTLBuffer> flag = E.C.buf(4096), err = E.C.buf(4096);
  const uint32_t RT = 4000;
  for (uint32_t G : {2u, 8u, 32u, 64u, 128u, 1024u}) {
    warm(E);
    std::vector<double> v;
    int bad = 0;
    for (int r = 0; r < 40; r++) {
      memset(flag.contents, 0, 4096);
      memset(err.contents, 0, 4096);
      uint32_t a[2] = {RT, 4000000u};
      const double t = run1(E, "pingpong", [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:flag offset:0 atIndex:0]; [e setBuffer:err offset:0 atIndex:1]; [e setBytes:a length:8 atIndex:2]; },
        MTLSizeMake(G, 1, 1), MTLSizeMake(32, 1, 1));
      if (((uint32_t*)err.contents)[0]) { bad++; continue; }
      v.push_back(t / RT * 1e9);  // ns per round trip (two one-way handoffs)
    }
    if (v.empty()) { printf("R pingpong G=%u all_runs_hit_spin_cap=%d\n", G, bad); continue; }
    std::vector<double> sv = v; std::sort(sv.begin(), sv.end());
    std::string all;
    for (double x : sv) { char b[16]; snprintf(b, sizeof b, "%.0f,", x); all += b; }
    auto s = stats(v);
    printf("R pingpong G=%u rt_ns_med=%.0f p10=%.0f p90=%.0f min=%.0f capped=%d dist=%s\n", G, s[0], s[1], s[2], s[3], bad, all.c_str());
    fflush(stdout);
  }
}

static void t_gridbar(Env& E) {
  id<MTLBuffer> cnt = E.C.buf(4096), err = E.C.buf(4096);
  const uint32_t RN = 2000;
  for (uint32_t G : {2u, 4u, 8u, 16u, 32u, 64u, 128u}) {
    warm(E);
    std::vector<double> v;
    int bad = 0;
    for (int r = 0; r < 20; r++) {
      memset(cnt.contents, 0, 4096);
      memset(err.contents, 0, 4096);
      uint32_t a[2] = {RN, 4000000u};
      const double t = run1(E, "gridbar", [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:cnt offset:0 atIndex:0]; [e setBuffer:err offset:0 atIndex:1]; [e setBytes:a length:8 atIndex:2]; },
        MTLSizeMake(G, 1, 1), MTLSizeMake(32, 1, 1));
      if (((uint32_t*)err.contents)[0]) { bad++; continue; }
      v.push_back(t / RN * 1e9);
    }
    if (v.empty()) { printf("R gridbar G=%u all_runs_hit_spin_cap=%d\n", G, bad); continue; }
    auto s = stats(v);
    printf("R gridbar G=%u ns_per_barrier_med=%.0f p10=%.0f p90=%.0f capped=%d\n", G, s[0], s[1], s[2], bad);
    fflush(stdout);
  }
}

// Two-queue overlap. A: NA dependent stages (link kernel, W_A bytes each, G=64x256) on queue 1.
// B: NB dependent 16 MB stages (G=1024x256, a prefill-like bandwidth stream) on queue 2.
static void t_ovl(Env& E) {
  id<MTLCommandQueue> q2 = [E.C.dev newCommandQueueWithMaxCommandBufferCount:64];
  const size_t BB = size_t(1) << 30, AB = size_t(1) << 30;
  id<MTLBuffer> bufA = E.C.buf(AB), bufB = E.C.buf(BB), outB = E.C.buf(size_t(64) * 262144 * 4 + 4096);
  memset(bufA.contents, 1, AB); memset(bufB.contents, 1, BB);
  auto chain = [&](id<MTLCommandQueue> q, id<MTLBuffer> buf, id<MTLBuffer> o, uint32_t N, size_t W, uint32_t G) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:E.p("link")];
    [e setBuffer:buf offset:0 atIndex:0];
    [e setBuffer:o offset:0 atIndex:1];
    for (uint32_t i = 0; i < N; i++) {
      uint32_t a[4] = {uint32_t(W / 16), uint32_t((size_t(i) * W % (size_t(1) << 30)) / 16), i % 63u, (i + 1) % 63u};
      [e setBytes:a length:16 atIndex:2];
      [e dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [e endEncoding];
    [cb commit];
    return cb;
  };
  struct Cfg { const char* name; uint32_t NA; size_t WA; };
  for (Cfg c : {Cfg{"latency_chain_W0", 500, 0}, Cfg{"decode_like_W1MB", 300, size_t(1) << 20},
                Cfg{"decode_like_W4MB", 150, size_t(4) << 20}}) {
    const uint32_t NB = 64;  // 64 x 16 MB = 1 GB
    std::vector<double> ta, tb, tp2, tp1, aslow2, aslow1;
    for (int r = 0; r < 6; r++) {
      warm(E, 0.1);
      evict(E);
      id<MTLCommandBuffer> a = chain(E.C.q, bufA, E.out, c.NA, c.WA, 64); [a waitUntilCompleted];
      ta.push_back(mtl::gpu_seconds(a) * 1e6);
      evict(E);
      id<MTLCommandBuffer> b = chain(q2, bufB, outB, NB, size_t(16) << 20, 1024); [b waitUntilCompleted];
      tb.push_back(mtl::gpu_seconds(b) * 1e6);
      for (int two = 1; two >= 0; two--) {
        evict(E);
        id<MTLCommandBuffer> bb = chain(two ? q2 : E.C.q, bufB, outB, NB, size_t(16) << 20, 1024);
        id<MTLCommandBuffer> aa = chain(E.C.q, bufA, E.out, c.NA, c.WA, 64);
        [bb waitUntilCompleted]; [aa waitUntilCompleted];
        const double span = (std::max(aa.GPUEndTime, bb.GPUEndTime) - std::min(aa.GPUStartTime, bb.GPUStartTime)) * 1e6;
        (two ? tp2 : tp1).push_back(span);
        (two ? aslow2 : aslow1).push_back(mtl::gpu_seconds(aa) * 1e6);
      }
    }
    auto A = stats(ta), B = stats(tb), P2 = stats(tp2), P1 = stats(tp1), S2 = stats(aslow2), S1 = stats(aslow1);
    const double eta2 = (A[0] + B[0] - P2[0]) / std::min(A[0], B[0]), eta1 = (A[0] + B[0] - P1[0]) / std::min(A[0], B[0]);
    printf("R ovl cfg=%s A_us=%.0f B_us=%.0f two_queues_span_us=%.0f eta2=%.2f A_span_in_pair2=%.0f one_queue_span_us=%.0f eta1=%.2f A_span_in_pair1=%.0f\n",
           c.name, A[0], B[0], P2[0], eta2, S2[0], P1[0], eta1, S1[0]);
    fflush(stdout);
  }
}

static double chain_us(Env& E, const char* k, uint32_t NS, std::function<void(id<MTLComputeCommandEncoder>, uint32_t)> step, MTLSize g, MTLSize t) {
  id<MTLCommandBuffer> cb = [E.C.q commandBuffer];
  id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
  [e setComputePipelineState:E.p(k)];
  for (uint32_t i = 0; i < NS; i++) { step(e, i); [e dispatchThreadgroups:g threadsPerThreadgroup:t]; }
  [e endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  return mtl::gpu_seconds(cb) / NS * 1e6;
}

static void t_join(Env& E) {
  id<MTLBuffer> part = E.C.buf(size_t(64) << 20), cnt = E.C.buf(size_t(4) << 20);
  memset(cnt.contents, 0, cnt.length);
  for (uint32_t total : {144u, 576u})
    for (uint32_t stride : {1u, 32u})  // counters packed (4 B apart) or one per 128 B line
      for (uint32_t F : {1u, 2u, 4u, 8u, 16u, 32u}) {
        const uint32_t NF = std::max(1u, total / F);
        warm(E, 0.1);
        std::vector<double> v;
        for (int r = 0; r < 7; r++)
          v.push_back(chain_us(E, "join", 400, [&](id<MTLComputeCommandEncoder> e, uint32_t i) {
            uint32_t a[4] = {F, stride, i % 63u, (i + 1) % 63u};
            [e setBuffer:part offset:0 atIndex:0]; [e setBuffer:cnt offset:0 atIndex:1]; [e setBuffer:E.out offset:0 atIndex:2];
            [e setBytes:a length:16 atIndex:3]; }, MTLSizeMake(NF, F, 1), MTLSizeMake(128, 1, 1)));
        auto s = stats(v);
        printf("R join tgs=%u F=%u NF=%u counter_stride_b=%u us_med=%.3f p10=%.3f p90=%.3f\n", NF * F, F, NF, stride * 4, s[0], s[1], s[2]);
        fflush(stdout);
      }
}

static void t_tgred(Env& E) {
  for (uint32_t G : {64u, 144u, 512u})
    for (uint32_t sgs : {1u, 2u, 4u, 8u, 16u}) {
      warm(E, 0.1);
      std::vector<double> v;
      for (int r = 0; r < 7; r++)
        v.push_back(chain_us(E, "tgred", 400, [&](id<MTLComputeCommandEncoder> e, uint32_t i) {
          uint32_t a[4] = {i % 63u, (i + 1) % 63u, 0, 0};
          [e setBuffer:E.out offset:0 atIndex:0]; [e setBytes:a length:16 atIndex:1]; }, MTLSizeMake(G, 1, 1), MTLSizeMake(32 * sgs, 1, 1)));
      auto s = stats(v);
      printf("R tgred G=%u sgs=%u us_med=%.3f p10=%.3f p90=%.3f\n", G, sgs, s[0], s[1], s[2]);
      fflush(stdout);
    }
}

// Why two streams overlap ~25%: A = 500 dependent near-empty stages (latency chain) on queue 1, beside B on queue 2:
//  B1 the same latency chain; B2 one barrier-free 1 GB stream (single dispatch); B3 64 dependent 16 MB stages.
static void t_ovl2(Env& E) {
  id<MTLCommandQueue> q2 = [E.C.dev newCommandQueueWithMaxCommandBufferCount:64];
  const size_t BB = size_t(1) << 30;
  id<MTLBuffer> bufB = E.C.buf(BB), outB = E.C.buf(size_t(64) * 262144 * 4 + 4096), scr = E.C.buf(size_t(1) << 20);
  memset(bufB.contents, 1, BB);
  auto lat = [&](id<MTLCommandQueue> q, id<MTLBuffer> o, uint32_t N) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:E.p("stage")];
    [e setBuffer:o offset:0 atIndex:0];
    [e setBuffer:scr offset:0 atIndex:1];
    for (uint32_t i = 0; i < N; i++) {
      uint32_t a[4] = {i % 63u, (i + 1) % 63u, 0, 0};
      [e setBytes:a length:16 atIndex:2];
      [e dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [e endEncoding]; [cb commit]; return cb;
  };
  auto strm = [&](id<MTLCommandQueue> q, uint32_t N, size_t W) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:E.p("link")];
    [e setBuffer:bufB offset:0 atIndex:0];
    [e setBuffer:outB offset:0 atIndex:1];
    for (uint32_t i = 0; i < N; i++) {
      uint32_t a[4] = {uint32_t(W / 16), uint32_t((size_t(i) * W % BB) / 16), i % 63u, (i + 1) % 63u};
      [e setBytes:a length:16 atIndex:2];
      [e dispatchThreadgroups:MTLSizeMake(1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [e endEncoding]; [cb commit]; return cb;
  };
  struct C { const char* n; int kind; };
  for (C c : {C{"B1_latency_chain", 1}, C{"B2_one_stream_dispatch", 2}, C{"B3_64x16MB_stages", 3}}) {
    std::vector<double> ta, tb, tp, as;
    for (int r = 0; r < 6; r++) {
      warm(E, 0.1);
      auto mkB = [&](id<MTLCommandQueue> q) {
        return c.kind == 1 ? lat(q, outB, 500) : c.kind == 2 ? strm(q, 1, BB) : strm(q, 64, size_t(16) << 20);
      };
      id<MTLCommandBuffer> a = lat(E.C.q, E.out, 500); [a waitUntilCompleted]; ta.push_back(mtl::gpu_seconds(a) * 1e6);
      evict(E);
      id<MTLCommandBuffer> b = mkB(q2); [b waitUntilCompleted]; tb.push_back(mtl::gpu_seconds(b) * 1e6);
      evict(E);
      id<MTLCommandBuffer> bb = mkB(q2), aa = lat(E.C.q, E.out, 500);
      [bb waitUntilCompleted]; [aa waitUntilCompleted];
      tp.push_back((std::max(aa.GPUEndTime, bb.GPUEndTime) - std::min(aa.GPUStartTime, bb.GPUStartTime)) * 1e6);
      as.push_back(mtl::gpu_seconds(aa) * 1e6);
    }
    auto A = stats(ta), B = stats(tb), P = stats(tp), S = stats(as);
    printf("R ovl2 B=%s A_us=%.0f B_us=%.0f pair_us=%.0f eta=%.2f A_in_pair_us=%.0f\n", c.n, A[0], B[0], P[0],
           (A[0] + B[0] - P[0]) / std::min(A[0], B[0]), S[0]);
    fflush(stdout);
  }
}

static void t_pattern(Env& E) {
  const size_t B = size_t(1536) << 20, WCALL = size_t(24) << 20;  // 24 MB per dispatch (the mm.in call), 64 cold slices
  id<MTLBuffer> buf = E.C.buf(B);
  memset(buf.contents, 1, B);
  for (uint32_t C : {512u, 1024u, 2048u, 4096u})
    for (uint32_t S : {388u, 772u, 1544u, 3088u})
      for (uint32_t layout : {0u, 1u}) {
        const uint32_t Sg = (S / 4) * 4, G = Sg / 4;
        const uint32_t nsteps = uint32_t(WCALL / (size_t(Sg) * C));
        if (nsteps < 1) continue;
        const size_t used = size_t(nsteps) * Sg * C;
        const uint32_t NS = uint32_t(B / used);
        warm(E, 0.2);
        std::vector<double> v;
        for (int r = 0; r < 5; r++) {
          evict(E);
          v.push_back(chain_us(E, "sgstream", NS, [&](id<MTLComputeCommandEncoder> e, uint32_t i) {
            uint32_t a[4] = {C / 16, nsteps, layout, uint32_t(size_t(i) * used / 16)};
            [e setBuffer:buf offset:0 atIndex:0]; [e setBuffer:E.out offset:0 atIndex:1]; [e setBytes:a length:16 atIndex:2]; },
            MTLSizeMake(G, 1, 1), MTLSizeMake(128, 1, 1)));
        }
        auto st = stats(v);
        printf("R pattern chunk_b=%u simdgroups=%u steps=%u layout=%s mb=%.1f us_med=%.2f gbs=%.0f\n", C, Sg, nsteps,
               layout ? "interleaved" : "sg_contiguous", used / 1048576.0, st[0], used / (st[0] * 1e-6) / 1e9);
        fflush(stdout);
      }
}

// CPU <-> GPU memory interference. N CPU threads (user-interactive QoS) each stream-read their own 256 MB region
// (NEON, 8 independent 16 B loads per iteration) while the GPU runs: (a) decode-like chain, 200 dependent 4 MB stages
// (G=64x256); (b) latency chain, 500 dependent near-empty stages; (c) prefill-like stream, 64 dependent 16 MB stages
// (G=1024x256). Reports GPU us/stage vs N and the CPU GB/s achieved during each GPU run. Variant `copy` uses memcpy.
static void t_cpuint(Env& E, bool copy) {
  const size_t AB = size_t(1) << 30;
  id<MTLBuffer> bufA = E.C.buf(AB), outB = E.C.buf(size_t(64) * 262144 * 4 + 4096), scr = E.C.buf(size_t(1) << 20);
  memset(bufA.contents, 1, AB);
  const size_t REG = size_t(256) << 20;
  const int NMAX = 30;
  std::vector<uint8_t*> reg(NMAX), dst(NMAX);
  for (int i = 0; i < NMAX; i++) {
    reg[i] = (uint8_t*)aligned_alloc(16384, REG); memset(reg[i], i + 1, REG);
    dst[i] = copy ? (uint8_t*)aligned_alloc(16384, size_t(16) << 20) : nullptr;
    if (dst[i]) memset(dst[i], 0, size_t(16) << 20);
  }
  std::atomic<bool> stop{false}, go{false};
  std::vector<std::atomic<uint64_t>> bytes(NMAX);
  auto worker = [&](int i) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    while (!go.load()) {}
    uint64x2_t acc[8];
    for (int k = 0; k < 8; k++) acc[k] = vdupq_n_u64(0);
    const uint8_t* p = reg[i];
    while (!stop.load(std::memory_order_relaxed)) {
      if (copy) {
        for (size_t off = 0; off + (size_t(16) << 20) <= REG && !stop.load(std::memory_order_relaxed); off += size_t(16) << 20) {
          memcpy(dst[i], p + off, size_t(16) << 20);
          bytes[i].fetch_add(size_t(32) << 20, std::memory_order_relaxed);  // read + write
        }
      } else {
        for (size_t off = 0; off < REG; off += 128 * 64) {
          for (size_t c = off; c < off + 128 * 64; c += 128)
            for (int k = 0; k < 8; k++) acc[k] = vaddq_u64(acc[k], vreinterpretq_u64_u8(vld1q_u8(p + c + 16 * k)));
          if (stop.load(std::memory_order_relaxed)) break;
          bytes[i].fetch_add(128 * 64, std::memory_order_relaxed);
        }
      }
    }
    uint64_t s = 0;
    for (int k = 0; k < 8; k++) s += vgetq_lane_u64(acc[k], 0);
    if (s == 0x1234567) printf(" ");
  };
  auto gchain = [&](const char* k, uint32_t N, size_t W, uint32_t G) {
    id<MTLCommandBuffer> cb = [E.C.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:E.p(k)];
    if (W) { [e setBuffer:bufA offset:0 atIndex:0]; [e setBuffer:outB offset:0 atIndex:1]; }
    else { [e setBuffer:outB offset:0 atIndex:0]; [e setBuffer:scr offset:0 atIndex:1]; }
    for (uint32_t i = 0; i < N; i++) {
      uint32_t a[4];
      if (W) { a[0] = uint32_t(W / 16); a[1] = uint32_t((size_t(i) * W % AB) / 16); a[2] = i % 63u; a[3] = (i + 1) % 63u; }
      else { a[0] = i % 63u; a[1] = (i + 1) % 63u; a[2] = 0; a[3] = 0; }
      [e setBytes:a length:16 atIndex:2];
      [e dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    return mtl::gpu_seconds(cb) * 1e6 / N;
  };
  struct W { const char* nm; const char* k; uint32_t N; size_t W; uint32_t G; };
  const std::vector<W> work = {{"decode_4MB", "link", 200, size_t(4) << 20, 64}, {"latency", "stage", 500, 0, 64},
                               {"prefill_16MB", "link", 64, size_t(16) << 20, 1024}};
  for (int n : {0, 1, 2, 4, 8, 10, 16, 20, 30}) {
    stop = false; go = false;
    for (auto& b : bytes) b = 0;
    std::vector<std::thread> th;
    for (int i = 0; i < n; i++) th.emplace_back(worker, i);
    go = true;
    usleep(150000);  // let the CPU streams reach steady state
    for (const auto& w : work) {
      std::vector<double> v, cg;
      for (int r = 0; r < 7; r++) {
        warm(E, 0.05);
        uint64_t b0 = 0; for (int i = 0; i < n; i++) b0 += bytes[i].load();
        const double t0 = now_s();
        v.push_back(gchain(w.k, w.N, w.W, w.G));
        const double dt = now_s() - t0;
        uint64_t b1 = 0; for (int i = 0; i < n; i++) b1 += bytes[i].load();
        cg.push_back((b1 - b0) / dt / 1e9);
      }
      auto s = stats(v), c = stats(cg);
      printf("R cpuint mode=%s cpu_threads=%d gpu=%s us_per_stage=%.2f p10=%.2f p90=%.2f gpu_gbs=%.0f cpu_gbs=%.1f\n", copy ? "memcpy" : "read",
             n, w.nm, s[0], s[1], s[2], w.W ? w.W / (s[0] * 1e-6) / 1e9 : 0.0, c[0]);
      fflush(stdout);
    }
    stop = true;
    for (auto& t : th) t.join();
  }
  // CPU alone: aggregate stream bandwidth with the GPU idle
  for (int n : {1, 4, 10, 20, 30}) {
    stop = false; go = false;
    for (auto& b : bytes) b = 0;
    std::vector<std::thread> th;
    for (int i = 0; i < n; i++) th.emplace_back(worker, i);
    go = true;
    usleep(100000);
    uint64_t b0 = 0; for (int i = 0; i < n; i++) b0 += bytes[i].load();
    const double t0 = now_s();
    usleep(400000);
    uint64_t b1 = 0; for (int i = 0; i < n; i++) b1 += bytes[i].load();
    const double dt = now_s() - t0;
    stop = true;
    for (auto& t : th) t.join();
    printf("R cpualone mode=%s cpu_threads=%d cpu_gbs=%.1f\n", copy ? "memcpy" : "read", n, (b1 - b0) / dt / 1e9);
    fflush(stdout);
  }
  for (int i = 0; i < NMAX; i++) { free(reg[i]); if (dst[i]) free(dst[i]); }
}

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc < 2) { fprintf(stderr, "usage: hwprobe chase|tlb|class|bw|size|stage|atom|tgbar|pingpong|all\n"); return 1; }
    const std::string t = argv[1];
    Env E;
    printf("R env device=%s maxThreadsPerTG=%lu recommendedMaxWorkingSet_gb=%.1f maxBufferLength_gb=%.1f\n",
           [E.C.dev.name UTF8String], (unsigned long)E.C.dev.maxThreadsPerThreadgroup.width,
           E.C.dev.recommendedMaxWorkingSetSize / 1e9, E.C.dev.maxBufferLength / 1e9);
    warm(E, 0.5);  // clocks up
    const double t0 = now_s();
    if (t == "chase" || t == "all") t_chase(E);
    if (t == "tlb" || t == "all") t_tlb(E);
    if (t == "class" || t == "all") t_class(E);
    if (t == "bw" || t == "all") t_bw(E);
    if (t == "size" || t == "all") t_size(E);
    if (t == "stage" || t == "all") t_stage(E);
    if (t == "atom" || t == "all") t_atom(E);
    if (t == "tgbar" || t == "all") t_tgbar(E);
    if (t == "pingpong" || t == "all") t_pingpong(E);
    if (t == "gridbar" || t == "all") t_gridbar(E);
    if (t == "ovl" || t == "all") t_ovl(E);
    if (t == "join" || t == "all") t_join(E);
    if (t == "tgred" || t == "all") t_tgred(E);
    if (t == "ovl2" || t == "all") t_ovl2(E);
    if (t == "pattern" || t == "all") t_pattern(E);
    if (t == "cpuint" || t == "all") t_cpuint(E, false);
    if (t == "cpucopy" || t == "all") t_cpuint(E, true);
    printf("R done test=%s wall_s=%.1f\n", t.c_str(), now_s() - t0);
  }
}
