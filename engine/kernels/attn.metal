#include <metal_simdgroup_matrix>
// QSA (indexed) attention for qwen4_exp decode/verify rows.
// attn_prep: q/k norms + partial RoPE, KV and indexer-key cache append, block keys.
// qsa_select: per row, the top `budget/ratio` complete blocks by indexer score (only when
//   more blocks exist than the budget); ties go to the lower block index.
// attn_rows: one threadgroup per (row, query head); tokens in fixed chunks, online softmax
//   in f32, partials merged in simdgroup order.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constant float EPS = 1e-6f;

#include "common.metal"
// V cache stores each 32-dim chunk of a head as [d % 8][d / 8], so a lane's right-operand
// elements for O += P V (dims d0, d0+8, d0+16, d0+24) are one 8-byte load.
static inline uint vperm(uint d) { return (d & ~31u) + (d & 7u) * 4 + ((d >> 3) & 3u); }
static inline float psum(device const float* y, uint split, uint M, uint N, uint m, uint n) {
  float s = 0.0f;
  for (uint p = 0; p < split; p++) s += y[(size_t(p) * M + m) * N + n];
  return s;
}

struct AttnArgs {
  uint M, split, N;      // proj partials [split][M][N]: q+gate (nh*2hd) | k | v | indexer q (inh*ihd) | indexer k (ihd)
  uint nh, nkv, hd;      // 24, 2, 256
  uint inh, ihd;         // 4, 128
  uint rot;              // rotary dims (64)
  uint p0;               // position of row 0
  uint ratio;            // indexer compress ratio (4)
  uint cap;              // cache capacity (tokens)
  uint budget;           // indexer token budget (2048)
  uint row0;             // lanes: output-frag row of this dispatch's row 0 (attn_merge only)
  uint kv8;              // K/V caches hold int8 + a half scale per 32 dims (Q8_0); see kv8_scales
  uint skeys;            // decode attention split sizing: 0 = 32 splits of >= 32 keys, 128 = the v2026.12.10 sizing
};

// kv8 layout: Kc/Vc are [cap][nkv][hd] int8, then [cap][nkv][hd/32] half scales (absmax / 127).
// A 32-dim group is one simdgroup in attn_prep and one k-step / n-chunk in attn_rows_mma.
static inline device half* kv8_scales(device void* c, constant AttnArgs& a) {
  return (device half*)((device char*)c + size_t(a.cap) * a.nkv * a.hd);
}
static inline device const half* kv8_scales(device const void* c, constant AttnArgs& a) {
  return (device const half*)((device const char*)c + size_t(a.cap) * a.nkv * a.hd);
}

// LANES: one dispatch covers the rows of every lane in a joint step. Rows are global (the step's
// scratch is laid out by row); each row finds its lane's cache and position in the lane table. The
// rope tables hold every row (M = the step's rows). Per row, the arithmetic is the per-lane dispatch's.
#ifdef LANES
struct LaneAttn { device bfloat* Kc; device bfloat* Vc; device bfloat* rawk; device float* bk; uint p0, row0, rows, pad; };
#define LANE_PARAMS , device const LaneAttn* lt [[buffer(20)]], device const uchar* rowlane [[buffer(21)]]
#define ROW_POS(row) (lt[rowlane[row]].p0 + (row) - lt[rowlane[row]].row0)
#else
#define LANE_PARAMS
#define ROW_POS(row) (a.p0 + (row))
#endif

// Threadgroup per row, 256 threads. rope: [M][rot] cos then [M][rot] sin (host f64 -> f32).
kernel void attn_prep(device const float* y [[buffer(0)]], device const float* rope [[buffer(1)]],
                      device const float* qn_w [[buffer(2)]], device const float* kn_w [[buffer(3)]],
                      device const float* iqn_w [[buffer(4)]], device const float* ikn_w [[buffer(5)]],
                      device float* q [[buffer(6)]],          // [M][nh][hd]
                      device float* gate [[buffer(7)]],       // [M][nh*hd]
                      device bfloat* Kc [[buffer(8)]], device bfloat* Vc [[buffer(9)]],  // [cap][nkv][hd]
                      device float* iq [[buffer(10)]],        // [M][inh][ihd]
                      device bfloat* rawk [[buffer(11)]],     // [cap][ihd]
                      device float* bk [[buffer(12)]],        // [cap/ratio][ihd]
                      device const float* rope_blk [[buffer(13)]],  // [M][2][rot] cos/sin at block start (pos-ratio+1)
                      constant AttnArgs& a [[buffer(14)]],
                      uint2 gp [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]] LANE_PARAMS) {
  threadgroup float buf[256];
  threadgroup float tmp[8];
  // one threadgroup per (row, unit): units are q heads, then kv heads, then indexer heads
  const uint row = gp.x, unit = gp.y;
  const uint pos = ROW_POS(row);
#ifdef LANES
  Kc = lt[rowlane[row]].Kc; Vc = lt[rowlane[row]].Vc; rawk = lt[rowlane[row]].rawk;
#endif
  device const float* cs = rope + row * a.rot;
  device const float* sn = rope + (a.M + row) * a.rot;
  const uint half_r = a.rot / 2;
  // one vector (len D <= 256) normalised + roped; result in buf
  auto norm_rope = [&](float v, uint D, device const float* w) {
    float ss = simd_sum(t < D ? v * v : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) tmp[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; i++) tot += tmp[i];
    float nv = t < D ? v * rsqrt(tot / float(D) + EPS) * (1.0f + w[t]) : 0.0f;
    if (t < D) buf[t] = nv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = nv;
    if (t < a.rot) {
      const float other = t < half_r ? -buf[t + half_r] : buf[t - half_r];
      r = nv * cs[t] + other * sn[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
  };
  const uint ko = a.nh * 2 * a.hd, vo = ko + a.nkv * a.hd, iqo = vo + a.nkv * a.hd, iko = iqo + a.inh * a.ihd;
  if (unit < a.nh) {
    const uint h = unit, base = h * 2 * a.hd;
    float v = psum(y, a.split, a.M, a.N, row, base + t);
    float r = norm_rope(v, a.hd, qn_w);
    q[(row * a.nh + h) * a.hd + t] = r;
    gate[row * a.nh * a.hd + h * a.hd + t] = psum(y, a.split, a.M, a.N, row, base + a.hd + t);
  } else if (unit < a.nh + a.nkv) {
    const uint h = unit - a.nh;
    float v = psum(y, a.split, a.M, a.N, row, ko + h * a.hd + t);
    float r = norm_rope(v, a.hd, kn_w);
    const float vv = psum(y, a.split, a.M, a.N, row, vo + h * a.hd + t);
    if (a.kv8) {  // simdgroup sg = dims sg*32..+32 = one group (vperm stays inside its 32-dim chunk)
      const half ks = half(min(simd_max(fabs(r)) / 127.0f, 65504.0f)), vs = half(min(simd_max(fabs(vv)) / 127.0f, 65504.0f));
      const float kd = float(ks), vd = float(vs);
      const size_t base = (size_t(pos) * a.nkv + h) * a.hd;
      ((device char*)Kc)[base + t] = char(kd > 0.0f ? clamp(rint(r / kd), -127.0f, 127.0f) : 0.0f);
      ((device char*)Vc)[base + vperm(t)] = char(vd > 0.0f ? clamp(rint(vv / vd), -127.0f, 127.0f) : 0.0f);
      if (lane == 0) {
        kv8_scales(Kc, a)[(size_t(pos) * a.nkv + h) * (a.hd / 32) + sg] = ks;
        kv8_scales(Vc, a)[(size_t(pos) * a.nkv + h) * (a.hd / 32) + sg] = vs;
      }
    } else {
      Kc[(size_t(pos) * a.nkv + h) * a.hd + t] = bfloat(r);
      Vc[(size_t(pos) * a.nkv + h) * a.hd + vperm(t)] = bfloat(vv);
    }
    if (h == 0 && t < a.ihd) rawk[size_t(pos) * a.ihd + t] = bfloat(psum(y, a.split, a.M, a.N, row, iko + t));
  } else {
    const uint h = unit - a.nh - a.nkv;
    float v = t < a.ihd ? psum(y, a.split, a.M, a.N, row, iqo + h * a.ihd + t) : 0.0f;
    float r = norm_rope(v, a.ihd, iqn_w);
    if (t < a.ihd) iq[(row * a.inh + h) * a.ihd + t] = r;
  }
}

#ifdef DANKATTN_RETENTION_BENCH
// Single-lane retained KV. RoPE rows are logical, a.p0 is the compact write offset.
kernel void attn_prep_dense(device const float* y [[buffer(0)]], device const float* rope [[buffer(1)]],
                            device const float* qn_w [[buffer(2)]], device const float* kn_w [[buffer(3)]],
                            device float* q [[buffer(4)]], device float* gate [[buffer(5)]],
                            device bfloat* Kc [[buffer(6)]], device bfloat* Vc [[buffer(7)]],
                            constant AttnArgs& a [[buffer(8)]],
                            uint2 gp [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float buf[256];
  threadgroup float tmp[8];
  const uint row = gp.x, unit = gp.y;
  const uint pos = a.p0 + row;
  device const float* cs = rope + row * a.rot;
  device const float* sn = rope + (a.M + row) * a.rot;
  const uint half_r = a.rot / 2;
  // one vector (len D <= 256) normalised + roped; result in buf
  auto norm_rope = [&](float v, uint D, device const float* w) {
    float ss = simd_sum(t < D ? v * v : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) tmp[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; i++) tot += tmp[i];
    float nv = t < D ? v * rsqrt(tot / float(D) + EPS) * (1.0f + w[t]) : 0.0f;
    if (t < D) buf[t] = nv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = nv;
    if (t < a.rot) {
      const float other = t < half_r ? -buf[t + half_r] : buf[t - half_r];
      r = nv * cs[t] + other * sn[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
  };
  const uint ko = a.nh * 2 * a.hd, vo = ko + a.nkv * a.hd;
  if (unit < a.nh) {
    const uint h = unit, base = h * 2 * a.hd;
    float v = psum(y, a.split, a.M, a.N, row, base + t);
    float r = norm_rope(v, a.hd, qn_w);
    q[(row * a.nh + h) * a.hd + t] = r;
    gate[row * a.nh * a.hd + h * a.hd + t] = psum(y, a.split, a.M, a.N, row, base + a.hd + t);
  } else if (unit < a.nh + a.nkv) {
    const uint h = unit - a.nh;
    float v = psum(y, a.split, a.M, a.N, row, ko + h * a.hd + t);
    float r = norm_rope(v, a.hd, kn_w);
    const float vv = psum(y, a.split, a.M, a.N, row, vo + h * a.hd + t);
    if (a.kv8) {  // simdgroup sg = dims sg*32..+32 = one group (vperm stays inside its 32-dim chunk)
      const half ks = half(min(simd_max(fabs(r)) / 127.0f, 65504.0f)), vs = half(min(simd_max(fabs(vv)) / 127.0f, 65504.0f));
      const float kd = float(ks), vd = float(vs);
      const size_t base = (size_t(pos) * a.nkv + h) * a.hd;
      ((device char*)Kc)[base + t] = char(kd > 0.0f ? clamp(rint(r / kd), -127.0f, 127.0f) : 0.0f);
      ((device char*)Vc)[base + vperm(t)] = char(vd > 0.0f ? clamp(rint(vv / vd), -127.0f, 127.0f) : 0.0f);
      if (lane == 0) {
        kv8_scales(Kc, a)[(size_t(pos) * a.nkv + h) * (a.hd / 32) + sg] = ks;
        kv8_scales(Vc, a)[(size_t(pos) * a.nkv + h) * (a.hd / 32) + sg] = vs;
      }
    } else {
      Kc[(size_t(pos) * a.nkv + h) * a.hd + t] = bfloat(r);
      Vc[(size_t(pos) * a.nkv + h) * a.hd + vperm(t)] = bfloat(vv);
    }
  }
}
#endif
// Block keys for blocks completed by this step's rows. Separate dispatch so every row's
// raw key is in the cache first. Threadgroup per row, 128 threads.
kernel void attn_blocks(device const bfloat* rawk [[buffer(0)]], device const float* ikn_w [[buffer(1)]],
                        device float* bk [[buffer(2)]], device const float* rope_blk [[buffer(3)]],
                        constant AttnArgs& a [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                        ushort t [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]] LANE_PARAMS) {
  threadgroup float buf[128];
  threadgroup float tmp[4];
  const uint pos = ROW_POS(row);
  if ((pos + 1) % a.ratio != 0) return;
#ifdef LANES
  rawk = lt[rowlane[row]].rawk; bk = lt[rowlane[row]].bk;
#endif
  const uint b = pos / a.ratio, s0 = b * a.ratio;
  float m = 0.0f;
  for (uint j = 0; j < a.ratio; j++) m += float(rawk[size_t(s0 + j) * a.ihd + t]);
  m = float(bfloat(m / float(a.ratio)));  // HF: mean in f32, cast back to the cache dtype
  float ss = simd_sum(m * m);
  if (lane == 0) tmp[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = tmp[0] + tmp[1] + tmp[2] + tmp[3];
  float nv = m * rsqrt(tot / float(a.ihd) + EPS) * (1.0f + ikn_w[t]);
  buf[t] = nv;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint half_r = a.rot / 2;
  device const float* cs = rope_blk + row * 2 * a.rot;
  device const float* sn = cs + a.rot;
  float r = nv;
  if (t < a.rot) r = nv * cs[t] + (t < half_r ? -buf[t + half_r] : buf[t - half_r]) * sn[t];
  bk[size_t(b) * a.ihd + t] = r;
}

// Block scores for rows with more complete blocks than the budget, on the matrix units:
// C[row*inh + h][b] = q[row][h] . bk[b] (8x8 fp32 tiles, k in fixed 8-chunks), then
// score = sum over h (in order) of relu(C). Every (row, block) result depends only on its own
// operands, so it is the same for any M and any chunking. Threadgroup: 4 simdgroups, each
// 16/inh query rows (16 flattened row*inh + h rows) x 32 blocks; inh must divide 16
// (Flash-Next 4, dense Qwen4 16: one query row per tile), ihd a multiple of 8.
kernel void qsa_scores(device const float* iq [[buffer(0)]], device const float* bk [[buffer(1)]],
                       device float* scores [[buffer(2)]], constant AttnArgs& a [[buffer(3)]],
                       uint3 g [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]] LANE_PARAMS) {
  threadgroup float ct[4][16][32];
  const uint rpt = 16 / a.inh;                 // query rows per tile
  const uint r0 = g.y * rpt, b0 = (g.x * 4 + sg) * 32;
  const uint k = a.budget / a.ratio;
#ifdef LANES
  // A tile shares one block-key matrix. Never form a tile across two lanes.
  const uint rows = lt[g.z].rows, p0 = lt[g.z].p0, base = lt[g.z].row0;
  if (r0 >= rows) return;
  bk = lt[g.z].bk;
#else
  const uint rows = a.M, p0 = a.p0, base = 0;
#endif
  const uint maxnb = (p0 + min(rows, r0 + rpt)) / a.ratio;
  if (b0 >= maxnb || maxnb <= k) return;
  simdgroup_float8x8 acc[2][4];
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 4; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  device const float* A = iq + size_t(base + r0) * a.inh * a.ihd;
  device const float* B = bk + size_t(b0) * a.ihd;
  for (uint kk = 0; kk < a.ihd; kk += 8) {
    simdgroup_float8x8 xa[2], xb[4];
    for (int i = 0; i < 2; i++) simdgroup_load(xa[i], A + size_t(i * 8) * a.ihd + kk, a.ihd);
    for (int j = 0; j < 4; j++) simdgroup_load(xb[j], B + size_t(j * 8) * a.ihd + kk, a.ihd, ulong2(0, 0), true);
    for (int i = 0; i < 2; i++)
      for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], xa[i], xb[j], acc[i][j]);
  }
  for (int i = 0; i < 2; i++)
    for (int j = 0; j < 4; j++) simdgroup_store(acc[i][j], &ct[sg][i * 8][j * 8], 32);
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const uint b = b0 + lane;
  for (uint rr = 0; rr < rpt; rr++) {
    const uint row = r0 + rr;
    if (row >= rows) break;
    const uint nb = (p0 + row + 1) / a.ratio;
    if (nb <= k || b >= nb) continue;
    float s = 0.0f;
    for (uint h = 0; h < a.inh; h++) s += max(ct[sg][rr * a.inh + h][lane], 0.0f);
    scores[size_t(base + row) * (a.cap / a.ratio) + b] = s / sqrt(float(a.ihd));
  }
}

// Exact top budget/ratio per row, one 1024-thread group. Output indices are
// ascending and nsel = 0xFFFFFFFF means all complete blocks fit the budget.
//
// Find the digit containing the remaining rank. The count also bounds the
// number of candidates in the cutoff bucket for the prefill fast path.
static inline void qsa_digit(threadgroup atomic_uint* hist, threadgroup uint* pick,
                             uint need, ushort sg, ushort lane) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    uint cnt[8], owned = 0;
    for (uint j = 0; j < 8; j++) {
      cnt[j] = atomic_load_explicit(&hist[8 * lane + j], memory_order_relaxed);
      owned += cnt[j];
    }
    uint above = simd_sum(owned) - simd_prefix_inclusive_sum(owned);
    if (above < need && need <= above + owned) {
      for (int j = 7; j >= 0; j--) {
        if (above + cnt[j] >= need) {
          pick[0] = 8 * lane + uint(j);
          pick[1] = need - above;
          pick[2] = cnt[j];
          break;
        }
        above += cnt[j];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Both paths use the same exact radix finish. The packed list is in original
// index order. Its entries include every score above or equal to the cutoff.
template<bool Packed>
static inline void qsa_finish(device const float* sc, device uint* dst, threadgroup const uint2* pairs,
                              threadgroup atomic_uint* hist, threadgroup uint* pick, threadgroup uint* sgc,
                              ushort t, ushort sg, ushort lane, uint nb, uint k,
                              int shift, uint prefix, uint mask, uint need) {
  for (; shift >= 0; shift -= 8) {
    if (t < 256) atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = t; b < nb; b += 1024) {
      const uint v = Packed ? pairs[b].x : as_type<uint>(sc[b]);
      if ((v & mask) == prefix) atomic_fetch_add_explicit(&hist[(v >> shift) & 255u], 1u, memory_order_relaxed);
    }
    qsa_digit(hist, pick, need, sg, lane);
    prefix |= pick[0] << shift;
    mask |= 255u << shift;
    need = pick[1];
  }
  const uint thr = prefix;
  // Ascending compaction, with ties at the threshold taken lowest index first.
  const uint tt = uint(sg) * 32 + lane;
  const uint R = (nb + 1023) / 1024, b0 = tt * R, b1 = min(nb, b0 + R);
  uint na = 0, nt = 0;
  for (uint b = b0; b < b1; b++) {
    const uint v = Packed ? pairs[b].x : as_type<uint>(sc[b]);
    na += v > thr ? 1u : 0u;
    nt += v == thr ? 1u : 0u;
  }
  const uint sga = simd_sum(na), sgt = simd_sum(nt);
  if (lane == 0) { sgc[sg] = sga; sgc[32 + sg] = sgt; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint va = sgc[lane], vt = sgc[32 + lane];
  const uint above_before = simd_shuffle(simd_prefix_exclusive_sum(va), sg) + simd_prefix_exclusive_sum(na);
  uint tie_before = simd_shuffle(simd_prefix_exclusive_sum(vt), sg) + simd_prefix_exclusive_sum(nt);
  const uint ties_needed = k - simd_sum(va);
  uint out = above_before + min(tie_before, ties_needed);
  for (uint b = b0; b < b1; b++) {
    const uint v = Packed ? pairs[b].x : as_type<uint>(sc[b]);
    if (v > thr || (v == thr && tie_before < ties_needed)) {
      if (v == thr) tie_before++;
      dst[out++] = Packed ? pairs[b].y : b;
    }
  }
}

// Short rows keep their own PSO, without the large histogram and candidate list.
kernel void qsa_select(device const float* iq [[buffer(0)]], device const float* bk [[buffer(1)]],
                       device float* scores [[buffer(2)]], device uint* sel [[buffer(3)]],
                       device uint* nsel [[buffer(4)]], constant AttnArgs& a [[buffer(5)]],
                       uint row [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]] LANE_PARAMS) {
  threadgroup atomic_uint hist[256];
  threadgroup uint pick[3], sgc[64];
  const uint pos = ROW_POS(row);
  const uint nb = (pos + 1) / a.ratio, k = a.budget / a.ratio;
  if (t == 0) nsel[row] = nb <= k ? 0xFFFFFFFFu : k;
  if (nb <= k) return;
  device const float* sc = scores + size_t(row) * (a.cap / a.ratio);
  qsa_finish<false>(sc, sel + size_t(row) * k, nullptr, hist, pick, sgc, t, sg, lane, nb, k, 24, 0, 0, k);
}

// Distance below the maximum of a crowded bucket, measured on the
// positive float bit pattern. The first eight distances have exact bins.
// Beyond those, each doubling is represented by four contiguous bins.
static inline uint qsa_bucket(uint v, uint vmax) {
  const uint dist = max(vmax, v) - v;
  const uint sh = 29u - min(29u, clz(dist));
  return 127u - ((sh << 2) + (dist >> sh));
}

template<bool Adaptive>
static inline void qsa_coarse(device const float* sc, threadgroup atomic_uint* bins, threadgroup atomic_uint* hist,
                              threadgroup uint* pick, ushort t, ushort sg, ushort lane, uint lo, uint hi,
                              uint k, uint base, uint vmax) {
  const uint half_shift = 16u * (sg & 1u);
  for (uint i = t; i < 2048; i += 1024)
    atomic_store_explicit(&bins[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint b = lo + lane; b < hi; b += 32) {
    const uint d = Adaptive ? qsa_bucket(as_type<uint>(sc[b]), vmax)
                            : clamp(as_type<uint>(sc[b]) >> 18, base, base + 127u) - base;
    if (d) atomic_fetch_add_explicit(&bins[(sg >> 1) * 128u + d], 1u << half_shift, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 256) {
    // Only the count *above* bin zero affects the kth rank. Give the
    // lowest bin a sentinel count of k instead of contending on its counter.
    // A zero-bin cutoff always goes through the refinement path below.
    // The distance histogram never maps a uint to bucket zero.
    uint value = t == 0 ? k : 0;
    if (t && t < 128) {
      for (uint g = 0; g < 16; g++) {
        const uint w = atomic_load_explicit(&bins[g * 128u + t], memory_order_relaxed);
        value += (w & 65535u) + (w >> 16);
      }
    }
    atomic_store_explicit(&hist[t], value, memory_order_relaxed);
  }
  qsa_digit(hist, pick, k, sg, lane);
}

// Long prefill. Nonnegative FP32 scores sort as unsigned integers. Count
// 128 contiguous bins in the high bits, 32 per power of two. Only a
// clipped or crowded cutoff needs a second histogram. No score is rounded.
kernel void qsa_compact(device const float* iq [[buffer(0)]], device const float* bk [[buffer(1)]],
                        device float* scores [[buffer(2)]], device uint* sel [[buffer(3)]],
                        device uint* nsel [[buffer(4)]], constant AttnArgs& a [[buffer(5)]],
                        uint row [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint hist[256], bins[2048];
  threadgroup uint pick[3], sgc[64];
  threadgroup uint2 pairs[1024];
  const uint pos = a.p0 + row;
  const uint nb = (pos + 1) / a.ratio, k = a.budget / a.ratio;
  if (t == 0) nsel[row] = nb <= k ? 0xFFFFFFFFu : k;
  if (nb <= k) return;
  device const float* sc = scores + size_t(row) * (a.cap / a.ratio);
  device uint* dst = sel + size_t(row) * k;

  // One contiguous range per SIMD group. Neighboring groups share the low
  // and high 16-bit halves of an atomic counter. Bound even an all-tied row.
  const uint per = ((nb + 1023u) / 1024u) * 32u;
  const uint lo = uint(sg) * per, hi = min(nb, lo + per);
  const uint half_shift = 16u * (sg & 1u);
  const uint base = 4096u;
  if (per > 65535u) {
    qsa_finish<false>(sc, dst, nullptr, hist, pick, sgc, t, sg, lane, nb, k, 24, 0, 0, k);
    return;
  }
  qsa_coarse<false>(sc, bins, hist, pick, t, sg, lane, lo, hi, k, base, 0u);
  uint digit = pick[0], need = pick[1], n = k - need + pick[2];
  uint prefix = (base + digit) << 18, mask = 0xfffc0000u, lower = prefix;
  const bool clipped = digit == 0 || digit == 127;
  if (clipped || n > 1024) {
    // If a wide cutoff bin is a single tied value (possibly with zero),
    // determine the exact threshold without any more histogram passes.
    // Count positives separately so an all-zero bucket is also a cheap case.
    uint mn = 0xffffffffu, mx = 0u, nz = 0u;
    for (uint i = t; i < nb; i += 1024) {
      const uint v = as_type<uint>(sc[i]);
      const bool take = v && (clamp(v >> 18, base, base + 127u) - base == digit);
      mn = min(mn, take ? v : 0xffffffffu);
      mx = max(mx, take ? v : 0u);
      nz += uint(take);
    }
    mn = simd_min(mn); mx = simd_max(mx); nz = simd_sum(nz);
    if (lane == 0) {
      sgc[sg] = mn;
      sgc[sg + 32] = mx;
      atomic_store_explicit(hist + sg, nz, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint npos = simd_sum(atomic_load_explicit(hist + lane, memory_order_relaxed));
    const uint vmin = simd_min(sgc[lane]), vmax = simd_max(sgc[lane + 32]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (npos < need || vmin == vmax) {
      qsa_finish<false>(sc, dst, nullptr, hist, pick, sgc, t, sg, lane, nb, k,
                        -1, npos < need ? 0u : vmax, 0, 0);
      return;
    }
    // A clipped or crowded histogram can still be compacted. Recenter
    // a single count pass on the maximum of the chosen bucket. Every
    // score above this maximum goes into the top bin, so rank is k.
    qsa_coarse<true>(sc, bins, hist, pick, t, sg, lane, lo, hi, k, base, vmax);
    const uint code = 127u - pick[0], sh = (max(code, 4u) >> 2) - 1u;
    const uint dist_lo = (code - 4u * sh) << sh;
    if (!sh) {
      qsa_finish<false>(sc, dst, nullptr, hist, pick, sgc, t, sg, lane, nb, k,
                        -1, vmax - dist_lo, 0, 0);
      return;
    }
    n = k - pick[1] + pick[2];
    if (n > 1024u) {
      // Fall back to a radix finish. The candidate array stays untouched.
      qsa_finish<false>(sc, dst, nullptr, hist, pick, sgc, t, sg, lane, nb, k,
                        clipped ? 24 : 16, clipped ? 0 : prefix, clipped ? 0 : mask, clipped ? k : need);
      return;
    }
    const uint dist_hi = dist_lo + (1u << sh) - 1u;
    lower = vmax - min(vmax, dist_hi);
    digit = pick[0];
    prefix = 0; mask = 0; need = k;
  }
  // Reuse per-group counts instead of reading every score just to count
  // candidates again. Append consecutive 32-wide stripes in stable order.
  uint count = 0;
  for (uint i = digit + lane; i < 128; i += 32) {
    const uint w = atomic_load_explicit(&bins[(sg >> 1) * 128u + i], memory_order_relaxed);
    count += (w >> half_shift) & 65535u;
  }
  const uint total = simd_sum(count);
  if (lane == 0) sgc[sg] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint offset = simd_shuffle(simd_prefix_exclusive_sum(sgc[lane]), sg);
  for (uint start = lo; start < hi; start += 32) {
    const uint i = start + lane;
    const uint v = i < hi ? as_type<uint>(sc[i]) : 0u;
    const uint take = uint(i < hi && v >= lower);
    if (!simd_any(take != 0)) continue;
    const uint index = offset + simd_prefix_exclusive_sum(take);
    if (take) pairs[index] = uint2(v, i);
    offset += simd_sum(take);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  qsa_finish<true>(sc, dst, pairs, hist, pick, sgc, t, sg, lane, n, k, mask ? 16 : 24, prefix, mask, need);
}

// Long-context qsa_select (decode / verify rows, many blocks): the same exact selection -- k-th largest
// key by 4 x 8-bit radix, everything above it plus ties lowest index first, written ascending -- spread
// over (chunk of QMT_CH blocks, row) threadgroups in six dependent dispatches (q.pass 0..5):
//   0-3  histogram of digit `pass` over the chunk's keys that match the digits picked so far, merged
//        into hst[row][pass][256] by device atomics; every threadgroup re-picks earlier digits itself
//   4    thr / ties to take (chunk 0 stores them), per-chunk counts of keys above thr and equal to it
//   5    ordered write: chunk offsets from the counts of the chunks before it, then qsa_select's
//        in-chunk compaction; chunk 0 sets nsel and zeroes the row's histograms for the next layer
// hst starts zeroed (host) and is left zeroed. cnt[row] = {thr, ties, then per chunk {above, equal}}.
struct QsaMtArgs { uint pass, ch, cmax; };

static inline void qsa_pick(device atomic_uint* h, uint need, ushort lane, threadgroup uint* lo_hi) {
  uint cnt[8], owned = 0;
  for (uint j = 0; j < 8; j++) {
    cnt[j] = atomic_load_explicit(&h[8 * lane + j], memory_order_relaxed);
    owned += cnt[j];
  }
  const uint above = simd_sum(owned) - simd_prefix_inclusive_sum(owned);
  if (above < need && need <= above + owned) {
    uint cum = above;
    for (int j = 7; j >= 0; j--) {
      if (cum + cnt[j] >= need) { lo_hi[0] = 8 * lane + uint(j); lo_hi[1] = need - cum; break; }
      cum += cnt[j];
    }
  }
}

kernel void qsa_mt(device const float* scores [[buffer(0)]], device atomic_uint* hst [[buffer(1)]],
                   device uint* cnt [[buffer(2)]], device uint* sel [[buffer(3)]], device uint* nsel [[buffer(4)]],
                   constant AttnArgs& a [[buffer(5)]], constant QsaMtArgs& q [[buffer(6)]],
                   uint2 g [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint lh[256];
  threadgroup uint lo_hi[2];
  threadgroup uint sgc[2][32];
  const uint chunk = g.x, row = g.y;
  if (row >= a.M) return;
  const uint nb = (a.p0 + row + 1) / a.ratio, k = a.budget / a.ratio;
  if (nb <= k) { if (q.pass == 5 && chunk == 0 && t == 0) nsel[row] = 0xFFFFFFFFu; return; }
  const uint c0 = chunk * q.ch;
  if (c0 >= nb) return;
  const uint c1 = min(nb, c0 + q.ch);
  device const float* sc = scores + size_t(row) * (a.cap / a.ratio);
  device atomic_uint* H = hst + size_t(row) * 1024;
  device uint* C = cnt + size_t(row) * (2 * q.cmax + 2);
  if (q.pass <= 4) {
    uint prefix = 0, mask = 0, need = k;
    for (uint p = 0; p < min(q.pass, 4u); p++) {
      if (sg == 0) qsa_pick(H + p * 256, need, lane, lo_hi);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      prefix |= lo_hi[0] << (24 - 8 * p);
      mask |= 255u << (24 - 8 * p);
      need = lo_hi[1];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (q.pass < 4) {
      const uint shift = 24 - 8 * q.pass;
      if (t < 256) atomic_store_explicit(&lh[t], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint b = c0 + t; b < c1; b += 1024) {
        const uint v = as_type<uint>(sc[b]);
        if ((v & mask) == prefix) atomic_fetch_add_explicit(&lh[(v >> shift) & 255u], 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (t < 256) {
        const uint c = atomic_load_explicit(&lh[t], memory_order_relaxed);
        if (c) atomic_fetch_add_explicit(&H[q.pass * 256 + t], c, memory_order_relaxed);
      }
      return;
    }
    // pass 4: prefix is thr, need the ties to take
    uint na = 0, nt = 0;
    for (uint b = c0 + t; b < c1; b += 1024) {
      const uint v = as_type<uint>(sc[b]);
      na += v > prefix ? 1u : 0u;
      nt += v == prefix ? 1u : 0u;
    }
    const uint sa = simd_sum(na), st = simd_sum(nt);
    if (lane == 0) { sgc[0][sg] = sa; sgc[1][sg] = st; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      const uint ta = simd_sum(sgc[0][lane]), tt = simd_sum(sgc[1][lane]);
      if (lane == 0) {
        C[2 + 2 * chunk] = ta;
        C[3 + 2 * chunk] = tt;
        if (chunk == 0) { C[0] = prefix; C[1] = need; }
      }
    }
    return;
  }
  // pass 5: ordered write
  const uint thr = C[0], ties_needed = C[1];
  uint pa = 0, pt = 0;
  for (uint c = lane; c < chunk; c += 32) { pa += C[2 + 2 * c]; pt += C[3 + 2 * c]; }
  pa = simd_sum(pa);
  pt = simd_sum(pt);
  const uint tt = uint(sg) * 32 + lane;
  const uint R = (c1 - c0 + 1023) / 1024, b0 = c0 + tt * R, b1 = min(c1, b0 + R);
  uint na = 0, nt = 0;
  for (uint b = b0; b < b1; b++) {
    const uint v = as_type<uint>(sc[b]);
    na += v > thr ? 1u : 0u;
    nt += v == thr ? 1u : 0u;
  }
  const uint sga = simd_sum(na), sgt = simd_sum(nt);
  if (lane == 0) { sgc[0][sg] = sga; sgc[1][sg] = sgt; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint va = sgc[0][lane], vt = sgc[1][lane];
  const uint above_before = pa + simd_shuffle(simd_prefix_exclusive_sum(va), sg) + simd_prefix_exclusive_sum(na);
  uint tie_before = pt + simd_shuffle(simd_prefix_exclusive_sum(vt), sg) + simd_prefix_exclusive_sum(nt);
  uint out = above_before + min(tie_before, ties_needed);
  for (uint b = b0; b < b1; b++) {
    const uint v = as_type<uint>(sc[b]);
    if (v > thr || (v == thr && tie_before < ties_needed)) {
      if (v == thr) tie_before++;
      sel[size_t(row) * k + out++] = b;
    }
  }
  if (chunk == 0) {
    if (t == 0) nsel[row] = k;
    atomic_store_explicit(&H[t], 0u, memory_order_relaxed);  // 1024 threads, 4 x 256 bins
  }
}

// Threadgroup per (row, kv head, split); simdgroup g handles query head kvh * G + g.
// A row's tokens are cut into S = min(8, ceil(ntok / 128)) contiguous ranges (fixed by the
// row's position alone), each walked in 16-token tiles staged once in threadgroup memory
// and shared by the G heads. Partial (max, sum, acc) per split; attn_merge combines them in
// split order.
constant uint SMAX = 32;  // part stride per (row, head); model.h ASPLIT
// Key splits of one row (attn_rows*, attn_merge). A function of the row's own key count only, so decode, verify and
// lanes split a row identically (spec == plain). Default: 32 splits of >= 32 keys = 2 kv heads x 32 = 64 threadgroups
// per decode row, one per core on a 64-core M5 Ultra; the old sizing (<= 16 splits of 128 keys) left most cores idle at
// decode (2026-12-10: -0.17 to -0.21 ms per M=1 step at 256..32K context, KL vs f32 unchanged within CI).
// skeys == 128 (DANKATTN_ATTN_SPLIT=0) restores the old sizing bit for bit.
static inline uint nsplits(uint ntok, uint skeys) {
  if (skeys == 0u) { const uint k = max(32u, (ntok + 31u) / 32u); return min(32u, (ntok + k - 1u) / k); }
  return min(16u, (ntok + 127u) / 128u);
}

kernel void attn_rows(device const float* q [[buffer(0)]], device const float* gate [[buffer(1)]],
                      device const bfloat* Kc [[buffer(2)]], device const bfloat* Vc [[buffer(3)]],
                      device const uint* sel [[buffer(4)]], device const uint* nsel [[buffer(5)]],
                      device float* part [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                      uint3 g [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                      uint3 ntg [[threads_per_threadgroup]]) {
  constexpr uint TT = 16;
  threadgroup bfloat Ks[TT][256], Vs[TT][256];
  threadgroup uint toks[TT];
  const uint ntid = ntg.x;
  const uint row = g.x, kvh = g.y, sp = g.z, G = a.nh / a.nkv, h = kvh * G + sg;
  const uint pos = a.p0 + row;
  const uint k = a.budget / a.ratio;
  const bool all = nsel[row] == 0xFFFFFFFFu;
  const uint nb_sel = all ? 0 : nsel[row];
  const uint tail0 = ((pos + 1) / a.ratio) * a.ratio;
  const uint ntok = all ? pos + 1 : nb_sel * a.ratio + (pos + 1 - tail0);
  const uint S = nsplits(ntok, a.skeys);
  if (sp >= S) return;
#ifdef ATTN_TILE_SPLITS
  // Partition in complete 32-key tensor tiles (TT) across S splits so boundary lengths like
  // 2049 keys schedule 65 tiles instead of 95 (+46% wasted tiles), while staying identical for
  // multiples of 32*S (e.g. 2048). Since nsplits guarantees S <= ceil(ntok / 32), every split
  // gets at least one full tile and only the final split can have a masked tail.
  const uint ntiles = (ntok + TT - 1u) / TT;
  const uint base_t = ntiles / S;
  const uint rem_t = ntiles - base_t * S;
  const uint t0 = sp * base_t + min(sp, rem_t);
  const uint t1 = t0 + base_t + (sp < rem_t ? 1u : 0u);
  const uint j_begin = min(ntok, t0 * TT);
  const uint j_end = min(ntok, t1 * TT);
#else
  const uint per = (ntok + S - 1) / S, j_begin = sp * per, j_end = min(ntok, j_begin + per);
#endif
  const float scale = rsqrt(float(a.hd));
  float qv[8];
  for (int i = 0; i < 8; i++) qv[i] = q[(row * a.nh + h) * a.hd + lane * 8 + i];
  float m = -INFINITY, lsum = 0.0f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (uint j0 = j_begin; j0 < j_end; j0 += TT) {
    const uint nt = min(TT, j_end - j0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < nt) {
      const uint j = j0 + t;
      uint tok;
      if (all) tok = j;
      else if (j < nb_sel * a.ratio) tok = sel[size_t(row) * k + j / a.ratio] * a.ratio + j % a.ratio;
      else tok = tail0 + (j - nb_sel * a.ratio);
      toks[t] = tok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = t; e < nt * (a.hd / 8); e += ntid) {
      const uint jj = e / (a.hd / 8), d8 = e % (a.hd / 8);
      const size_t base = (size_t(toks[jj]) * a.nkv + kvh) * a.hd + d8 * 8;
      *(threadgroup uint4*)&Ks[jj][d8 * 8] = *(device const uint4*)(Kc + base);
      *(threadgroup uint4*)&Vs[jj][d8 * 8] = *(device const uint4*)(Vc + base);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint jj = 0; jj < nt; jj++) {
      float d = 0.0f;
      for (int i = 0; i < 8; i++) d = fma(qv[i], float(Ks[jj][lane * 8 + i]), d);
      d = simd_sum(d) * scale;
      const float mn = max(m, d);
      const float c = exp(m - mn), p = exp(d - mn);
      lsum = lsum * c + p;
      for (int i = 0; i < 8; i++) acc[i] = acc[i] * c + p * float(Vs[jj][vperm(lane * 8 + i)]);
      m = mn;
    }
  }
  // partials: [row][h][split] -> (m, l, acc[hd])
  device float* pp = part + ((size_t(row) * a.nh + h) * SMAX + sp) * (a.hd + 2);
  if (lane == 0) { pp[0] = m; pp[1] = lsum; }
  for (int i = 0; i < 8; i++) pp[2 + lane * 8 + i] = acc[i];
}

// The same attention on the M5 matrix units (16x32x32 bf16 cooperative tensors, f32
// accumulate). Per row the GQA group's heads (padded to 16) are the M side; keys go in
// 32-key tiles. Simdgroup sg computes S over dims sg*64..+64; the four partials are summed
// in sg order in threadgroup memory, every simdgroup runs the same online softmax, and
// P stays in registers (the S destination layout is the PV left-operand layout) while sg
// accumulates O for its 64 dims. Q and P enter as bf16 hi + lo pairs, so products carry
// ~16 mantissa bits; K and V are bf16 already. Only this row's data enters its result, so
// prefill, verify and decode stay bit-identical. hd == 256, G <= 16, 128 threads.
kernel void attn_rows_mma(device const float* q [[buffer(0)]], device const float* gate [[buffer(1)]],
                          device const bfloat* Kc [[buffer(2)]], device const bfloat* Vc [[buffer(3)]],
                          device const uint* sel [[buffer(4)]], device const uint* nsel [[buffer(5)]],
                          device float* part [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                          uint3 g [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]], ushort l [[thread_index_in_simdgroup]] LANE_PARAMS) {
  constexpr uint TT = 32, HD = 256;
  threadgroup float Sp[4][16][32];
  const uint row = g.x, kvh = g.y, sp = g.z, G = a.nh / a.nkv;
  const uint pos = ROW_POS(row);
#ifdef LANES
  Kc = lt[rowlane[row]].Kc; Vc = lt[rowlane[row]].Vc;
#endif
  const uint k = a.budget / a.ratio;
  const bool all = nsel[row] == 0xFFFFFFFFu;
  const uint nb_sel = all ? 0 : nsel[row];
  const uint tail0 = ((pos + 1) / a.ratio) * a.ratio;
  const uint ntok = all ? pos + 1 : nb_sel * a.ratio + (pos + 1 - tail0);
  const uint S = nsplits(ntok, a.skeys);
  if (sp >= S) return;
#ifdef ATTN_TILE_SPLITS
  // Partition in complete 32-key tensor tiles (TT) across S splits so boundary lengths like
  // 2049 keys schedule 65 tiles instead of 95 (+46% wasted tiles), while staying identical for
  // multiples of 32*S (e.g. 2048). Since nsplits guarantees S <= ceil(ntok / 32), every split
  // gets at least one full tile and only the final split can have a masked tail.
  const uint ntiles = (ntok + TT - 1u) / TT;
  const uint base_t = ntiles / S;
  const uint rem_t = ntiles - base_t * S;
  const uint t0 = sp * base_t + min(sp, rem_t);
  const uint t1 = t0 + base_t + (sp < rem_t ? 1u : 0u);
  const uint j_begin = min(ntok, t0 * TT);
  const uint j_end = min(ntok, t1 * TT);
#else
  const uint per = (ntok + S - 1) / S, j_begin = sp * per, j_end = min(ntok, j_begin + per);
#endif
  const float scale = rsqrt(float(HD));
  auto tokof = [&](uint j) -> uint {
    if (all) return j;
    if (j < nb_sel * a.ratio) return sel[size_t(row) * k + j / a.ratio] * a.ratio + j % a.ratio;
    return tail0 + (j - nb_sel * a.ratio);
  };
  // cooperative-tensor lane maps (convert/layout.py): left/dest element i -> (m0 + 8((i>>2)&1),
  // n0 + (i&3) + 16(i>>3)); right element i -> (k: n0 + (i&3) + 16(i>>4), n: m0 + 8((i>>2)&3))
  const ushort m0 = ((l >> 1) & 3) + 4 * (l >> 4), n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1);
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
#define LEFT op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>()
  auto q0h = LEFT; auto q0l = LEFT; auto q1h = LEFT; auto q1l = LEFT; auto xa = LEFT; auto xl = LEFT;
#undef LEFT
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto cs = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  auto c8 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();  // kv8: one group's S
  auto o0 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  auto o1 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  // Q hi/lo for this simdgroup's two 32-dim k-steps
  for (int ks = 0; ks < 2; ks++)
    for (int i = 0; i < 16; i++) {
      const uint hh = m0 + 8 * ((i >> 2) & 1), d = sg * 64 + ks * 32 + n0 + (i & 3) + 16 * (i >> 3);
      const float v = hh < G ? q[(size_t(row) * a.nh + kvh * G + hh) * HD + d] : 0.0f;
      const bfloat hi = bfloat(v), lo = bfloat(v - float(hi));
      if (ks == 0) { q0h[i] = hi; q0l[i] = lo; } else { q1h[i] = hi; q1l[i] = lo; }
    }
  for (int i = 0; i < 16; i++) { o0[i] = 0.0f; o1[i] = 0.0f; }
  float m[2] = {-INFINITY, -INFINITY}, lsum[2] = {0.0f, 0.0f};
  device const bfloat* Kh = Kc + kvh * HD;
  device const bfloat* Vh = Vc + kvh * HD;
  const size_t tstride = size_t(a.nkv) * HD;
  // kv8: int8 values enter the matrix units exactly (|v| <= 127 is exact in bf16); a key's scale multiplies its
  // group's S partial, and a value's scale multiplies P before the hi/lo split
  device const char* K8 = (device const char*)Kc + kvh * HD;
  device const char* V8 = (device const char*)Vc + kvh * HD;
  device const half* Ksc = kv8_scales(Kc, a);
  device const half* Vsc = kv8_scales(Vc, a);
  for (uint j0 = j_begin; j0 < j_end; j0 += TT) {
    // S partial over dims sg*64..+64: right operand K^T (k = dim, n = key)
    for (int i = 0; i < 16; i++) cs[i] = 0.0f;
    uint tv[8];  // this lane's keys as P / S columns: element i -> key n0 + (i&3) + 16(i>>3) = tv[(i>>3)*4 + (i&3)]
    for (int hh = 0; hh < 2; hh++)
      for (int e = 0; e < 4; e++) {
        const uint j = j0 + n0 + e + 16 * hh;
        tv[hh * 4 + e] = j < j_end ? tokof(j) : 0xFFFFFFFFu;
      }
    if (a.kv8) {
      uint tk[4];
      for (int qq = 0; qq < 4; qq++) {
        const uint j = j0 + m0 + 8 * qq;
        tk[qq] = j < j_end ? tokof(j) : 0xFFFFFFFFu;
      }
      for (int ks = 0; ks < 2; ks++) {
        const uint d = sg * 64 + ks * 32 + n0, grp = sg * 2 + ks;
        for (int qq = 0; qq < 4; qq++)
          for (int hh = 0; hh < 2; hh++) {
            uint w = 0;
            if (tk[qq] != 0xFFFFFFFFu) w = *(device const uint*)(K8 + tk[qq] * tstride + d + 16 * hh);
            const char4 c4 = as_type<char4>(w);
            for (int e = 0; e < 4; e++) wb[hh * 16 + qq * 4 + e] = bfloat(float(c4[e]));
          }
        for (int i = 0; i < 16; i++) c8[i] = 0.0f;
        if (ks == 0) { op.run(q0h, wb, c8); op.run(q0l, wb, c8); }
        else { op.run(q1h, wb, c8); op.run(q1l, wb, c8); }
        for (int i = 0; i < 16; i++) {
          const uint tt = tv[(i >> 3) * 4 + (i & 3)];
          const float sc = tt != 0xFFFFFFFFu ? float(Ksc[(size_t(tt) * a.nkv + kvh) * (HD / 32) + grp]) : 0.0f;
          cs[i] = fma(c8[i], sc, cs[i]);
        }
      }
    } else {
      uint tk[4];
      for (int qq = 0; qq < 4; qq++) {
        const uint j = j0 + m0 + 8 * qq;
        tk[qq] = j < j_end ? tokof(j) : 0xFFFFFFFFu;
      }
      for (int ks = 0; ks < 2; ks++) {
        const uint d = sg * 64 + ks * 32 + n0;
        for (int qq = 0; qq < 4; qq++)
          for (int hh = 0; hh < 2; hh++) {
            uint2 w = 0;
            if (tk[qq] != 0xFFFFFFFFu) w = *(device const uint2*)(Kh + tk[qq] * tstride + d + 16 * hh);
            const bfloat4 b4 = as_type<bfloat4>(w);
            for (int e = 0; e < 4; e++) wb[hh * 16 + qq * 4 + e] = b4[e];
          }
        if (ks == 0) { op.run(q0h, wb, cs); op.run(q0l, wb, cs); }
        else { op.run(q1h, wb, cs); op.run(q1l, wb, cs); }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);  // every simdgroup done reading the last tile's S
    for (int i = 0; i < 16; i++) Sp[sg][i][l] = cs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s[16];
    for (int i = 0; i < 16; i++) {
      const uint j = j0 + n0 + (i & 3) + 16 * (i >> 3);
      s[i] = j < j_end ? (((Sp[0][i][l] + Sp[1][i][l]) + Sp[2][i][l]) + Sp[3][i][l]) * scale : -INFINITY;
    }
    // online softmax per row r (elements with (i>>2)&1 == r); a row's 32 keys sit in lanes l, l^1, l^8, l^9
    float c[2];
    for (int r = 0; r < 2; r++) {
      float mb = -INFINITY;
      for (int i = 0; i < 16; i++) if (((i >> 2) & 1) == r) mb = max(mb, s[i]);
      mb = max(mb, simd_shuffle_xor(mb, 1));
      mb = max(mb, simd_shuffle_xor(mb, 8));
      const float mn = max(m[r], mb);
      c[r] = exp(m[r] - mn);
      float bs = 0.0f;
      for (int i = 0; i < 16; i++)
        if (((i >> 2) & 1) == r) { s[i] = exp(s[i] - mn); bs += s[i]; }
      bs += simd_shuffle_xor(bs, 1);
      bs += simd_shuffle_xor(bs, 8);
      lsum[r] = lsum[r] * c[r] + bs;
      m[r] = mn;
    }
    if (simd_any(c[0] != 1.0f || c[1] != 1.0f)) {
      for (int i = 0; i < 16; i++) {
        const float cc = c[(i >> 2) & 1];
        o0[i] *= cc;
        o1[i] *= cc;
      }
    }
    // O += P V for dims sg*64 + nc*32: right operand V (k = key, n = dim), V stored vperm'd
    if (a.kv8) {
      for (int nc = 0; nc < 2; nc++) {
        const uint d = sg * 64 + nc * 32 + m0 * 4, grp = sg * 2 + nc;
        for (int i = 0; i < 16; i++) {
          const uint tt = tv[(i >> 3) * 4 + (i & 3)];
          const float ps = tt != 0xFFFFFFFFu ? s[i] * float(Vsc[(size_t(tt) * a.nkv + kvh) * (HD / 32) + grp]) : 0.0f;
          const bfloat hi = bfloat(ps);
          xa[i] = hi;
          xl[i] = bfloat(ps - float(hi));
        }
        for (int hh = 0; hh < 2; hh++)
          for (int e = 0; e < 4; e++) {
            uint w = 0;
            if (tv[hh * 4 + e] != 0xFFFFFFFFu) w = *(device const uint*)(V8 + tv[hh * 4 + e] * tstride + d);
            const char4 c4 = as_type<char4>(w);
            for (int jq = 0; jq < 4; jq++) wb[hh * 16 + jq * 4 + e] = bfloat(float(c4[jq]));
          }
        if (nc == 0) { op.run(xa, wb, o0); op.run(xl, wb, o0); }
        else { op.run(xa, wb, o1); op.run(xl, wb, o1); }
      }
      continue;
    }
    for (int i = 0; i < 16; i++) {
      const bfloat hi = bfloat(s[i]);
      xa[i] = hi;
      xl[i] = bfloat(s[i] - float(hi));
    }
    {
      for (int nc = 0; nc < 2; nc++) {
        const uint d = sg * 64 + nc * 32 + m0 * 4;
        for (int hh = 0; hh < 2; hh++)
          for (int e = 0; e < 4; e++) {
            uint2 w = 0;
            if (tv[hh * 4 + e] != 0xFFFFFFFFu) w = *(device const uint2*)(Vh + tv[hh * 4 + e] * tstride + d);
            const bfloat4 b4 = as_type<bfloat4>(w);
            for (int jq = 0; jq < 4; jq++) wb[hh * 16 + jq * 4 + e] = b4[jq];
          }
        if (nc == 0) { op.run(xa, wb, o0); op.run(xl, wb, o0); }
        else { op.run(xa, wb, o1); op.run(xl, wb, o1); }
      }
    }
  }
  // Same SMAX * (HD + 2) floats per head in either layout.
  for (int r = 0; r < 2; r++) {
    const uint hh = m0 + 8 * r;
    if (hh >= G) continue;
#ifdef ATTN_PLANAR
    device float* meta = part + (size_t(row) * a.nh + kvh * G + hh) * SMAX * (HD + 2);
    if (sg == 0 && n0 == 0) { meta[sp] = m[r]; meta[SMAX + sp] = lsum[r]; }
    device float* values = meta + 2 * SMAX + sp * HD;
#else
    device float* pp = part + ((size_t(row) * a.nh + kvh * G + hh) * SMAX + sp) * (HD + 2);
    if (sg == 0 && n0 == 0) { pp[0] = m[r]; pp[1] = lsum[r]; }
    device float* values = pp + 2;
#endif
    for (int i = 0; i < 16; i++) {
      if (((i >> 2) & 1) != r) continue;
      const uint dn = n0 + (i & 3) + 16 * (i >> 3);
      values[sg * 64 + dn] = o0[i];
      values[sg * 64 + 32 + dn] = o1[i];
    }
  }
}

// Merge a row's splits in split order, apply the output gate -> frag. (row, head) per TG.
kernel void attn_merge(device const float* part [[buffer(0)]], device const float* gate [[buffer(1)]],
                       device const uint* nsel [[buffer(2)]], device act_t* of [[buffer(3)]],
                       constant AttnArgs& a [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                       ushort t [[thread_index_in_threadgroup]] LANE_PARAMS) {
  const uint row = g.x, h = g.y, pos = ROW_POS(row);
  const bool all = nsel[row] == 0xFFFFFFFFu;
  const uint nb_sel = all ? 0 : nsel[row];
  const uint tail0 = ((pos + 1) / a.ratio) * a.ratio;
  const uint ntok = all ? pos + 1 : nb_sel * a.ratio + (pos + 1 - tail0);
  const uint S = nsplits(ntok, a.skeys);
  device const float* pp = part + (size_t(row) * a.nh + h) * SMAX * (a.hd + 2);
#ifdef ATTN_PLANAR
  // One split per lane (S <= 32). Each SIMD group reads two contiguous
  // headers, then broadcasts each scale and denominator in split order.
  const ushort lane = t & 31;
  const float mx = lane < S ? pp[lane] : -INFINITY;
  const float den = lane < S ? pp[SMAX + lane] : 0.0f;
  const float c = exp(mx - simd_max(mx));
  device const float* values = pp + 2 * SMAX + t;
  float L = 0.0f, o = 0.0f;
#pragma clang loop unroll_count(4)
  for (uint s = 0; s < S; s++) {
    const float v = values[s * 256];
    const float scale = simd_shuffle(c, ushort(s));
    L += simd_shuffle(den, ushort(s)) * scale;
    o += v * scale;
  }
#else
  float M_ = -INFINITY;
  for (uint s = 0; s < S; s++) M_ = max(M_, pp[s * (a.hd + 2)]);
  float L = 0.0f, o = 0.0f;
  for (uint s = 0; s < S; s++) {
    const float c = exp(pp[s * (a.hd + 2)] - M_);
    L += pp[s * (a.hd + 2) + 1] * c;
    o += pp[s * (a.hd + 2) + 2 + t] * c;
  }
#endif
  o = o / L * sigm(gate[row * a.nh * a.hd + h * a.hd + t]);
  of[frag_off(a.row0 + row, h * a.hd + t, a.nh * a.hd)] = act_t(o);
}

// Tiled FlashAttention prefill for dense causal chunks (!sparse, M > MAXM, hd == 256).
// One 128-thread TG per (16-row Q tile, query head h): 16x fewer K/V reads than attn_rows_mma,
// single-bf16 Q/P (no hi+lo double op), and fused gate + frag_off write-out (no attn_merge).
kernel void attn_prefill_mma(device const float* q [[buffer(0)]], device const float* gate [[buffer(1)]],
                             device const bfloat* Kc [[buffer(2)]], device const bfloat* Vc [[buffer(3)]],
                             device act_t* of [[buffer(4)]], constant AttnArgs& a [[buffer(5)]],
                             constant uint& pf_fast [[buffer(6)]],
                             uint2 g [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort l [[thread_index_in_simdgroup]]) {
  constexpr uint TT = 32, HD = 256;
  threadgroup float Sp[4][16][32];
  const uint ntiles = (a.M + 15) / 16;
  const uint q0 = (ntiles - 1 - g.x) * 16, h = g.y, G = a.nh / a.nkv, kvh = h / G;
  if (q0 >= a.M) return;
  const uint q_end = min(q0 + 16, a.M);
  const uint j_end = a.p0 + q_end;
  const float scale = rsqrt(float(HD));
  const ushort m0 = ((l >> 1) & 3) + 4 * (l >> 4), n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1);
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
#define LEFT op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>()
  auto q0h = LEFT; auto q1h = LEFT; auto xa = LEFT;
#undef LEFT
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto cs = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  auto o0 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  auto o1 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  for (int ks = 0; ks < 2; ks++)
    for (int i = 0; i < 16; i++) {
      const uint row = q0 + m0 + 8 * ((i >> 2) & 1);
      const uint d = sg * 64 + ks * 32 + n0 + (i & 3) + 16 * (i >> 3);
      const bfloat v = row < a.M ? bfloat(q[(size_t(row) * a.nh + h) * HD + d]) : bfloat(0.0f);
      if (ks == 0) q0h[i] = v; else q1h[i] = v;
    }
  for (int i = 0; i < 16; i++) { o0[i] = 0.0f; o1[i] = 0.0f; }
  float m[2] = {-INFINITY, -INFINITY}, lsum[2] = {0.0f, 0.0f};
  const uint row_pos[2] = {a.p0 + q0 + m0, a.p0 + q0 + m0 + 8};
  device const bfloat* Kh = Kc + kvh * HD;
  device const bfloat* Vh = Vc + kvh * HD;
  const size_t tstride = size_t(a.nkv) * HD;
  device const char* K8 = (device const char*)Kc + kvh * HD;
  device const char* V8 = (device const char*)Vc + kvh * HD;
  device const half* Ksc = kv8_scales(Kc, a);
  device const half* Vsc = kv8_scales(Vc, a);
  for (uint j0 = 0; j0 < j_end; j0 += TT) {
    for (int i = 0; i < 16; i++) cs[i] = 0.0f;
    if (a.kv8) {
      for (int ks = 0; ks < 2; ks++) {
        const uint d = sg * 64 + ks * 32 + n0, grp = sg * 2 + ks;
        for (int qq = 0; qq < 4; qq++) {
          const uint jj = j0 + m0 + 8 * qq;
          const float sc = jj < j_end ? float(Ksc[(size_t(jj) * a.nkv + kvh) * (HD / 32) + grp]) : 0.0f;
          for (int hh = 0; hh < 2; hh++) {
            const uint w = jj < j_end ? *(device const uint*)(K8 + jj * tstride + d + 16 * hh) : 0u;
            const char4 c4 = as_type<char4>(w);
            for (int e = 0; e < 4; e++) wb[hh * 16 + qq * 4 + e] = bfloat(float(c4[e]) * sc);
          }
        }
        if (ks == 0) op.run(q0h, wb, cs); else op.run(q1h, wb, cs);
      }
    } else {
      for (int ks = 0; ks < 2; ks++) {
        const uint d = sg * 64 + ks * 32 + n0;
        for (int qq = 0; qq < 4; qq++) {
          const uint jj = j0 + m0 + 8 * qq;
          for (int hh = 0; hh < 2; hh++) {
            const uint2 w = jj < j_end ? *(device const uint2*)(Kh + jj * tstride + d + 16 * hh) : uint2(0);
            const bfloat4 b4 = as_type<bfloat4>(w);
            for (int e = 0; e < 4; e++) wb[hh * 16 + qq * 4 + e] = b4[e];
          }
        }
        if (ks == 0) op.run(q0h, wb, cs); else op.run(q1h, wb, cs);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < 16; i++) Sp[sg][i][l] = cs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s[16];
    // The first query can see the entire tile. Unaligned p0 can leave two boundary tiles.
    if (pf_fast && j0 + TT <= a.p0 + q0 + 1u) {
      for (int i = 0; i < 16; i++)
        s[i] = (((Sp[0][i][l] + Sp[1][i][l]) + Sp[2][i][l]) + Sp[3][i][l]) * scale;
    } else for (int i = 0; i < 16; i++) {
      const uint r = (i >> 2) & 1;
      const uint j = j0 + n0 + (i & 3) + 16 * (i >> 3);
      s[i] = (j <= row_pos[r] && j < j_end) ? (((Sp[0][i][l] + Sp[1][i][l]) + Sp[2][i][l]) + Sp[3][i][l]) * scale : -INFINITY;
    }
    float c[2];
    for (int r = 0; r < 2; r++) {
      float mb = -INFINITY;
      for (int i = 0; i < 16; i++) if (((i >> 2) & 1) == r) mb = max(mb, s[i]);
      mb = max(mb, simd_shuffle_xor(mb, 1));
      mb = max(mb, simd_shuffle_xor(mb, 8));
      const float mn = max(m[r], mb);
      c[r] = m[r] == -INFINITY ? 0.0f : exp(m[r] - mn);
      float bs = 0.0f;
      for (int i = 0; i < 16; i++)
        if (((i >> 2) & 1) == r) { s[i] = (s[i] == -INFINITY) ? 0.0f : exp(s[i] - mn); bs += s[i]; }
      bs += simd_shuffle_xor(bs, 1);
      bs += simd_shuffle_xor(bs, 8);
      lsum[r] = lsum[r] * c[r] + bs;
      m[r] = mn;
    }
    if (simd_any(c[0] != 1.0f || c[1] != 1.0f)) {
      for (int i = 0; i < 16; i++) {
        const float cc = c[(i >> 2) & 1];
        o0[i] *= cc;
        o1[i] *= cc;
      }
    }
    if (a.kv8) {
      for (int nc = 0; nc < 2; nc++) {
        const uint d = sg * 64 + nc * 32 + m0 * 4, grp = sg * 2 + nc;
        for (int i = 0; i < 16; i++) {
          const uint jj = j0 + n0 + (i & 3) + 16 * (i >> 3);
          const float ps = jj < j_end ? s[i] * float(Vsc[(size_t(jj) * a.nkv + kvh) * (HD / 32) + grp]) : 0.0f;
          xa[i] = bfloat(ps);
        }
        for (int hh = 0; hh < 2; hh++)
          for (int e = 0; e < 4; e++) {
            const uint jj = j0 + n0 + e + 16 * hh;
            const uint w = jj < j_end ? *(device const uint*)(V8 + jj * tstride + d) : 0u;
            const char4 c4 = as_type<char4>(w);
            for (int jq = 0; jq < 4; jq++) wb[hh * 16 + jq * 4 + e] = bfloat(float(c4[jq]));
          }
        if (nc == 0) op.run(xa, wb, o0); else op.run(xa, wb, o1);
      }
    } else {
      for (int i = 0; i < 16; i++) xa[i] = bfloat(s[i]);
      for (int nc = 0; nc < 2; nc++) {
        const uint d = sg * 64 + nc * 32 + m0 * 4;
        for (int hh = 0; hh < 2; hh++)
          for (int e = 0; e < 4; e++) {
            const uint jj = j0 + n0 + e + 16 * hh;
            const uint2 w = jj < j_end ? *(device const uint2*)(Vh + jj * tstride + d) : uint2(0);
            const bfloat4 b4 = as_type<bfloat4>(w);
            for (int jq = 0; jq < 4; jq++) wb[hh * 16 + jq * 4 + e] = b4[jq];
          }
        if (nc == 0) op.run(xa, wb, o0); else op.run(xa, wb, o1);
      }
    }
  }
  const float invL[2] = {1.0f / lsum[0], 1.0f / lsum[1]};
  for (int i = 0; i < 16; i++) {
    const uint r = (i >> 2) & 1;
    const uint row = q0 + m0 + 8 * r;
    if (row >= a.M) continue;
    const uint dn = n0 + (i & 3) + 16 * (i >> 3);
    const uint d0 = sg * 64 + dn, d1 = d0 + 32;
    const size_t gb = (size_t(row) * a.nh + h) * HD;
    of[frag_off(row, h * HD + d0, a.nh * HD)] = act_t(o0[i] * invL[r] * sigm(gate[gb + d0]));
    of[frag_off(row, h * HD + d1, a.nh * HD)] = act_t(o1[i] * invL[r] * sigm(gate[gb + d1]));
  }
}

// Fast sparse prefill attention for M > MAXM (hd == 256, G <= 16, 128 threads, no split-K).
// One TG per (row, kvh): single-bf16 Q/P (no hi+lo double op), inline kv8 dequant, and fused
// output gate + frag_off write-out (no attn_part / attn_merge).
kernel void attn_rows_pf_mma(device const float* q [[buffer(0)]], device const float* gate [[buffer(1)]],
                             device const bfloat* Kc [[buffer(2)]], device const bfloat* Vc [[buffer(3)]],
                             device const uint* sel [[buffer(4)]], device const uint* nsel [[buffer(5)]],
                             device act_t* of [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                             constant uint& pf_fast [[buffer(8)]],
                             uint2 g [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort l [[thread_index_in_simdgroup]]) {
  constexpr uint TT = 32, HD = 256;
  threadgroup float Sp[4][16][32];
  const uint row = g.x, kvh = g.y, G = a.nh / a.nkv;
  const uint pos = a.p0 + row;
  const bool r4 = (a.ratio == 4u);
  const uint k = r4 ? (a.budget >> 2) : (a.budget / a.ratio);
  const bool all = ((r4 ? ((pos + 1) >> 2) : ((pos + 1) / a.ratio)) <= k) || (nsel[row] == 0xFFFFFFFFu);
  const uint nb_sel = all ? 0 : nsel[row];
  const uint nb_tok = r4 ? (nb_sel << 2) : (nb_sel * a.ratio);
  const uint tail0 = r4 ? ((pos + 1) & ~3u) : (((pos + 1) / a.ratio) * a.ratio);
  const uint ntok = all ? pos + 1 : nb_tok + (pos + 1 - tail0);
  const float scale = rsqrt(float(HD));
  const size_t sel_row = size_t(row) * k;
  auto tokof = [&](uint j) -> uint {
    if (all) return j;
    if (j < nb_tok) return r4 ? ((sel[sel_row + (j >> 2)] << 2) | (j & 3u)) : (sel[sel_row + j / a.ratio] * a.ratio + j % a.ratio);
    return tail0 + (j - nb_tok);
  };
  const ushort m0 = ((l >> 1) & 3) + 4 * (l >> 4), n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1);
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
#define LEFT op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>()
  auto q0h = LEFT; auto q1h = LEFT; auto xa = LEFT;
#undef LEFT
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto cs = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  auto o0 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  auto o1 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  for (int ks = 0; ks < 2; ks++)
    for (int i = 0; i < 16; i++) {
      const uint hh = m0 + 8 * ((i >> 2) & 1), d = sg * 64 + ks * 32 + n0 + (i & 3) + 16 * (i >> 3);
      const bfloat v = hh < G ? bfloat(q[(size_t(row) * a.nh + kvh * G + hh) * HD + d]) : bfloat(0.0f);
      if (ks == 0) q0h[i] = v; else q1h[i] = v;
    }
  for (int i = 0; i < 16; i++) { o0[i] = 0.0f; o1[i] = 0.0f; }
  float m[2] = {-INFINITY, -INFINITY}, lsum[2] = {0.0f, 0.0f};
  device const bfloat* Kh = Kc + kvh * HD;
  device const bfloat* Vh = Vc + kvh * HD;
  const size_t tstride = size_t(a.nkv) * HD;
  device const char* K8 = (device const char*)Kc + kvh * HD;
  device const char* V8 = (device const char*)Vc + kvh * HD;
  device const half* Ksc = kv8_scales(Kc, a);
  device const half* Vsc = kv8_scales(Vc, a);
  const int nr = G > 8 ? 2 : 1;
  for (uint j0 = 0; j0 < ntok; j0 += TT) {
    for (int i = 0; i < 16; i++) cs[i] = 0.0f;
    uint tv[8];
    // n0 and j0 are multiples of four. One selected block supplies four V addresses.
    if (pf_fast && r4 && !all && j0 + TT <= nb_tok) {
      for (int hh = 0; hh < 2; hh++) {
        const uint base = sel[sel_row + ((j0 + n0 + 16 * hh) >> 2)] << 2;
        for (int e = 0; e < 4; e++) tv[hh * 4 + e] = base + e;
      }
    } else for (int hh = 0; hh < 2; hh++)
      for (int e = 0; e < 4; e++) {
        const uint j = j0 + n0 + e + 16 * hh;
        tv[hh * 4 + e] = j < ntok ? tokof(j) : 0xFFFFFFFFu;
      }
    uint tk[4];
    for (int qq = 0; qq < 4; qq++) {
      const uint j = j0 + m0 + 8 * qq;
      tk[qq] = j < ntok ? tokof(j) : 0xFFFFFFFFu;
    }
    if (a.kv8) {
      for (int ks = 0; ks < 2; ks++) {
        const uint d = sg * 64 + ks * 32 + n0, grp = sg * 2 + ks;
        for (int qq = 0; qq < 4; qq++) {
          const uint tt = tk[qq];
          const float sc = tt != 0xFFFFFFFFu ? float(Ksc[(size_t(tt) * a.nkv + kvh) * (HD / 32) + grp]) : 0.0f;
          for (int hh = 0; hh < 2; hh++) {
            const uint w = tt != 0xFFFFFFFFu ? *(device const uint*)(K8 + tt * tstride + d + 16 * hh) : 0u;
            const char4 c4 = as_type<char4>(w);
            for (int e = 0; e < 4; e++) wb[hh * 16 + qq * 4 + e] = bfloat(float(c4[e]) * sc);
          }
        }
        if (ks == 0) op.run(q0h, wb, cs); else op.run(q1h, wb, cs);
      }
    } else {
      for (int ks = 0; ks < 2; ks++) {
        const uint d = sg * 64 + ks * 32 + n0;
        for (int qq = 0; qq < 4; qq++) {
          const uint tt = tk[qq];
          for (int hh = 0; hh < 2; hh++) {
            const uint2 w = tt != 0xFFFFFFFFu ? *(device const uint2*)(Kh + tt * tstride + d + 16 * hh) : uint2(0);
            const bfloat4 b4 = as_type<bfloat4>(w);
            for (int e = 0; e < 4; e++) wb[hh * 16 + qq * 4 + e] = b4[e];
          }
        }
        if (ks == 0) op.run(q0h, wb, cs); else op.run(q1h, wb, cs);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (nr == 1) {
      for (int h = 0; h < 2; h++) for (int e = 0; e < 4; e++) { const int i = h * 8 + e; Sp[sg][i][l] = cs[i]; }
    } else {
      for (int i = 0; i < 16; i++) Sp[sg][i][l] = cs[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s[16];
    if (nr == 1) {
      for (int i = 0; i < 16; i++) s[i] = 0.0f;
      for (int h = 0; h < 2; h++) for (int e = 0; e < 4; e++) {
        const int i = h * 8 + e;
        const uint j = j0 + n0 + e + 16 * h;
        s[i] = j < ntok ? (((Sp[0][i][l] + Sp[1][i][l]) + Sp[2][i][l]) + Sp[3][i][l]) * scale : -INFINITY;
      }
    } else {
      for (int i = 0; i < 16; i++) {
        const uint j = j0 + n0 + (i & 3) + 16 * (i >> 3);
        s[i] = j < ntok ? (((Sp[0][i][l] + Sp[1][i][l]) + Sp[2][i][l]) + Sp[3][i][l]) * scale : -INFINITY;
      }
    }
    float c[2] = {0.0f, 0.0f};
    for (int r = 0; r < nr; r++) {
      float mb = -INFINITY;
      for (int i = 0; i < 16; i++) if (((i >> 2) & 1) == r) mb = max(mb, s[i]);
      mb = max(mb, simd_shuffle_xor(mb, 1));
      mb = max(mb, simd_shuffle_xor(mb, 8));
      const float mn = max(m[r], mb);
      c[r] = exp(m[r] - mn);
      float bs = 0.0f;
      for (int i = 0; i < 16; i++)
        if (((i >> 2) & 1) == r) { s[i] = exp(s[i] - mn); bs += s[i]; }
      bs += simd_shuffle_xor(bs, 1);
      bs += simd_shuffle_xor(bs, 8);
      lsum[r] = lsum[r] * c[r] + bs;
      m[r] = mn;
    }
    if (simd_any(c[0] != 1.0f || c[1] != 1.0f)) {
      for (int i = 0; i < 16; i++) {
        const float cc = c[(i >> 2) & 1];
        o0[i] *= cc;
        o1[i] *= cc;
      }
    }
    if (a.kv8) {
      for (int nc = 0; nc < 2; nc++) {
        const uint d = sg * 64 + nc * 32 + m0 * 4, grp = sg * 2 + nc;
        float vsc[8];
        for (int t = 0; t < 8; t++)
          vsc[t] = tv[t] != 0xFFFFFFFFu ? float(Vsc[(size_t(tv[t]) * a.nkv + kvh) * (HD / 32) + grp]) : 0.0f;
        for (int i = 0; i < 16; i++) xa[i] = bfloat(s[i] * vsc[(i >> 3) * 4 + (i & 3)]);
        for (int hh = 0; hh < 2; hh++)
          for (int e = 0; e < 4; e++) {
            const uint tt = tv[hh * 4 + e];
            const uint w = tt != 0xFFFFFFFFu ? *(device const uint*)(V8 + tt * tstride + d) : 0u;
            const char4 c4 = as_type<char4>(w);
            for (int jq = 0; jq < 4; jq++) wb[hh * 16 + jq * 4 + e] = bfloat(float(c4[jq]));
          }
        if (nc == 0) op.run(xa, wb, o0); else op.run(xa, wb, o1);
      }
    } else {
      for (int i = 0; i < 16; i++) xa[i] = bfloat(s[i]);
      for (int nc = 0; nc < 2; nc++) {
        const uint d = sg * 64 + nc * 32 + m0 * 4;
        for (int hh = 0; hh < 2; hh++)
          for (int e = 0; e < 4; e++) {
            const uint tt = tv[hh * 4 + e];
            const uint2 w = tt != 0xFFFFFFFFu ? *(device const uint2*)(Vh + tt * tstride + d) : uint2(0);
            const bfloat4 b4 = as_type<bfloat4>(w);
            for (int jq = 0; jq < 4; jq++) wb[hh * 16 + jq * 4 + e] = b4[jq];
          }
        if (nc == 0) op.run(xa, wb, o0); else op.run(xa, wb, o1);
      }
    }
  }
  const float invL[2] = {1.0f / lsum[0], nr > 1 ? 1.0f / lsum[1] : 0.0f};
  for (int i = 0; i < 16; i++) {
    const uint r = (i >> 2) & 1;
    const uint hh = m0 + 8 * r;
    if (hh >= G) continue;
    const uint h = kvh * G + hh;
    const uint dn = n0 + (i & 3) + 16 * (i >> 3);
    const uint d0 = sg * 64 + dn, d1 = d0 + 32;
    const size_t gb = (size_t(row) * a.nh + h) * HD;
    of[frag_off(a.row0 + row, h * HD + d0, a.nh * HD)] = act_t(o0[i] * invL[r] * sigm(gate[gb + d0]));
    of[frag_off(a.row0 + row, h * HD + d1, a.nh * HD)] = act_t(o1[i] * invL[r] * sigm(gate[gb + d1]));
  }
}

// Partition the sorted QSA lists at sampled keys from row zero. Each lane merges
// a disjoint key interval, so equal keys stay together. The sum of input ranks
// reserves enough space even without duplicates. Compact in lane order to keep
// exactly the serial tile boundaries and FP32 softmax order. SG 0 borrows the
// unused score buffer for two Rows*512 uint arrays until the metadata barrier.
template <int Rows>
static inline uint pf_merge_blocks(device const uint* sel, device const uint* nsel,
                                   uint row, uint stride, ushort lane, threadgroup uint* scratch) {
  uint idx[Rows], end[Rows];
  const uint pivot = sel[size_t(row) * stride + (uint(lane) * nsel[row] / 32u)];
  uint start = 0;
  for (int r = 0; r < Rows; r++) {
    uint lo = 0, hi = nsel[row + r];
    while (lo < hi) {
      const uint mid = (lo + hi) >> 1;
      if (sel[size_t(row + r) * stride + mid] < pivot) lo = mid + 1;
      else hi = mid;
    }
    idx[r] = lane == 0 ? 0u : lo;
    const uint next = simd_shuffle_down(idx[r], 1);
    end[r] = lane == 31 ? nsel[row + r] : next;
    start += idx[r];
  }
  uint count = 0;
  for (;;) {
    uint key = 0xFFFFFFFFu, v[Rows];
    for (int r = 0; r < Rows; r++) {
      v[r] = idx[r] < end[r] ? sel[size_t(row + r) * stride + idx[r]] : 0xFFFFFFFFu;
      key = min(key, v[r]);
    }
    if (key == 0xFFFFFFFFu) break;
    uint mask = 0;
    for (int r = 0; r < Rows; r++) {
      if (v[r] == key) { mask |= 1u << r; idx[r]++; }
    }
    scratch[start + count++] = (key << Rows) | mask;
  }
  const uint offset = simd_prefix_exclusive_sum(count);
  for (uint i = 0; i < count; i++) scratch[Rows * 512 + offset + i] = scratch[start + i];
  simdgroup_barrier(mem_flags::mem_threadgroup);
  return simd_sum(count);
}

// 2-row batched sparse prefill attention for M > MAXM, G <= 8, hd == 256, ratio == 4, budget/ratio <= 512.
// Packs 2 adjacent query rows (2 x G <= 16 heads) into one 16x32 NAX tile so tiles are 100% full,
// merging their sorted QSA block lists into a union with a 2-bit per-token validity mask.
kernel void attn_rows_pf2_mma(device const float* q [[buffer(0)]], device const float* gate [[buffer(1)]],
                              device const bfloat* Kc [[buffer(2)]], device const bfloat* Vc [[buffer(3)]],
                              device const uint* sel [[buffer(4)]], device const uint* nsel [[buffer(5)]],
                              device act_t* of [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                              constant uint& pf_fast [[buffer(8)]],
                              uint2 g [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]], ushort l [[thread_index_in_simdgroup]]) {
  constexpr uint TT = 32, HD = 256;
  threadgroup float Sp[4][16][32];
  threadgroup uint ublk[1024];
  threadgroup uint utail_tok[4];
  threadgroup ushort utail_msk[4];
  threadgroup uint sh_meta[2];  // [0] = nu, [1] = n_utail
  const uint row0 = g.x * 2u, row1 = row0 + 1u;
  const bool has1 = row1 < a.M;
  const uint kvh = g.y, G = a.nh / a.nkv;
  const uint pos0 = a.p0 + row0;
  const uint pos1 = has1 ? (a.p0 + row1) : pos0;
  const uint k = a.budget >> 2;
  const bool all0 = (((pos0 + 1u) >> 2) <= k) || (nsel[row0] == 0xFFFFFFFFu);
  const bool all1 = !has1 || (((pos1 + 1u) >> 2) <= k) || (nsel[row1] == 0xFFFFFFFFu);
  const bool both_all = all0 && all1;
  uint nu = 0u, n_utail = 0u;
  if (!both_all) {
    uint u = 0u;
    // Mixed dense/sparse groups and short final groups retain the serial merge.
    const bool parallel = pf_fast && !all0 && !all1 && nsel[row0] > 0u;
    if (sg == 0 && parallel) {
      threadgroup uint* scratch = (threadgroup uint*)Sp;
      u = pf_merge_blocks<2>(sel, nsel, row0, k, l, scratch);
      threadgroup const uint* blocks = scratch + 1024;
      for (uint i = l; i < u; i += 32u) ublk[i] = blocks[i];
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg == 0 && l == 0) {
      if (!parallel) {
        const uint nb0 = all0 ? ((pos0 + 1u) >> 2) : nsel[row0];
        const uint nb1 = !has1 ? 0u : (all1 ? ((pos1 + 1u) >> 2) : nsel[row1]);
        const size_t sr0 = size_t(row0) * k, sr1 = size_t(row1) * k;
        uint i0 = 0u, i1 = 0u;
        while (i0 < nb0 && i1 < nb1) {
          const uint b0 = all0 ? i0 : sel[sr0 + i0];
          const uint b1 = all1 ? i1 : sel[sr1 + i1];
          if (b0 < b1) { ublk[u++] = (b0 << 2) | 1u; i0++; }
          else if (b1 < b0) { ublk[u++] = (b1 << 2) | 2u; i1++; }
          else { ublk[u++] = (b0 << 2) | 3u; i0++; i1++; }
        }
        while (i0 < nb0) { const uint b0 = all0 ? i0 : sel[sr0 + i0]; ublk[u++] = (b0 << 2) | 1u; i0++; }
        while (i1 < nb1) { const uint b1 = all1 ? i1 : sel[sr1 + i1]; ublk[u++] = (b1 << 2) | 2u; i1++; }
      }
      const uint tail0_0 = (pos0 + 1u) & ~3u;
      const uint tail0_1 = (pos1 + 1u) & ~3u;
      uint nt = 0u;
      if (has1 && tail0_1 != tail0_0) {
        // pos0 % 4 == 2, pos1 % 4 == 3: row1 completed block b_tail = tail0_0 >> 2
        const uint b_tail = tail0_0 >> 2;
        bool in1 = false;
        if (u > 0u && (ublk[u - 1u] >> 2) == b_tail) { in1 = true; u--; }
        for (uint t = tail0_0; t <= pos0; t++) {
          utail_tok[nt] = t;
          utail_msk[nt] = in1 ? 3u : 1u;
          nt++;
        }
        if (in1) {
          utail_tok[nt] = pos1;
          utail_msk[nt] = 2u;
          nt++;
        }
      } else {
        for (uint t = tail0_0; t <= pos1; t++) {
          utail_tok[nt] = t;
          utail_msk[nt] = (t <= pos0 ? 1u : 0u) | (has1 && t <= pos1 ? 2u : 0u);
          nt++;
        }
      }
      sh_meta[0] = u;
      sh_meta[1] = nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    nu = sh_meta[0];
    n_utail = sh_meta[1];
  }
  const uint nb_tok = nu << 2;
  const uint ntok = both_all ? (pos1 + 1u) : (nb_tok + n_utail);
  const float scale = rsqrt(float(HD));
  const ushort m0 = ((l >> 1) & 3) + 4 * (l >> 4), n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1);
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
#define LEFT op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>()
  auto q0h = LEFT; auto q1h = LEFT; auto xa = LEFT;
#undef LEFT
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto cs = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  auto o0 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  auto o1 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  for (int ks = 0; ks < 2; ks++)
    for (int i = 0; i < 16; i++) {
      const uint r = (i >> 2) & 1;
      const uint row_i = r ? row1 : row0;
      const uint d = sg * 64 + ks * 32 + n0 + (i & 3) + 16 * (i >> 3);
      const bfloat v = ((r == 0u || has1) && m0 < G) ? bfloat(q[(size_t(row_i) * a.nh + kvh * G + m0) * HD + d]) : bfloat(0.0f);
      if (ks == 0) q0h[i] = v; else q1h[i] = v;
    }
  for (int i = 0; i < 16; i++) { o0[i] = 0.0f; o1[i] = 0.0f; }
  float m[2] = {-INFINITY, -INFINITY}, lsum[2] = {0.0f, 0.0f};
  device const bfloat* Kh = Kc + kvh * HD;
  device const bfloat* Vh = Vc + kvh * HD;
  const size_t tstride = size_t(a.nkv) * HD;
  device const char* K8 = (device const char*)Kc + kvh * HD;
  device const char* V8 = (device const char*)Vc + kvh * HD;
  device const half* Ksc = kv8_scales(Kc, a);
  device const half* Vsc = kv8_scales(Vc, a);
  auto tok_and_msk = [&](uint j, thread uint& tok, thread ushort& msk) {
    if (j >= ntok) { tok = 0xFFFFFFFFu; msk = 0u; return; }
    if (both_all) {
      tok = j;
      msk = (j <= pos0 ? 1u : 0u) | (has1 && j <= pos1 ? 2u : 0u);
    } else if (j < nb_tok) {
      const uint u = ublk[j >> 2];
      tok = ((u >> 2) << 2) | (j & 3u);
      msk = ushort(u & 3u);
    } else {
      const uint ti = j - nb_tok;
      tok = utail_tok[ti];
      msk = utail_msk[ti];
    }
  };
  for (uint j0 = 0; j0 < ntok; j0 += TT) {
    for (int i = 0; i < 16; i++) cs[i] = 0.0f;
    uint tv[8];
    ushort tm[8];
    for (int hh = 0; hh < 2; hh++)
      for (int e = 0; e < 4; e++) {
        const uint j = j0 + n0 + e + 16 * hh;
        tok_and_msk(j, tv[hh * 4 + e], tm[hh * 4 + e]);
      }
    uint tk[4];
    for (int qq = 0; qq < 4; qq++) {
      const uint j = j0 + m0 + 8 * qq;
      ushort dummy;
      tok_and_msk(j, tk[qq], dummy);
    }
    if (a.kv8) {
      for (int ks = 0; ks < 2; ks++) {
        const uint d = sg * 64 + ks * 32 + n0, grp = sg * 2 + ks;
        for (int qq = 0; qq < 4; qq++) {
          const uint tt = tk[qq];
          const float sc = tt != 0xFFFFFFFFu ? float(Ksc[(size_t(tt) * a.nkv + kvh) * (HD / 32) + grp]) : 0.0f;
          for (int hh = 0; hh < 2; hh++) {
            const uint w = tt != 0xFFFFFFFFu ? *(device const uint*)(K8 + tt * tstride + d + 16 * hh) : 0u;
            const char4 c4 = as_type<char4>(w);
            for (int e = 0; e < 4; e++) wb[hh * 16 + qq * 4 + e] = bfloat(float(c4[e]) * sc);
          }
        }
        if (ks == 0) op.run(q0h, wb, cs); else op.run(q1h, wb, cs);
      }
    } else {
      for (int ks = 0; ks < 2; ks++) {
        const uint d = sg * 64 + ks * 32 + n0;
        for (int qq = 0; qq < 4; qq++) {
          const uint tt = tk[qq];
          for (int hh = 0; hh < 2; hh++) {
            const uint2 w = tt != 0xFFFFFFFFu ? *(device const uint2*)(Kh + tt * tstride + d + 16 * hh) : uint2(0);
            const bfloat4 b4 = as_type<bfloat4>(w);
            for (int e = 0; e < 4; e++) wb[hh * 16 + qq * 4 + e] = b4[e];
          }
        }
        if (ks == 0) op.run(q0h, wb, cs); else op.run(q1h, wb, cs);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < 16; i++) Sp[sg][i][l] = cs[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s[16];
    for (int i = 0; i < 16; i++) {
      const uint r = (i >> 2) & 1;
      const bool ok = ((tm[(i >> 3) * 4 + (i & 3)] >> r) & 1u) != 0u;
      s[i] = ok ? (((Sp[0][i][l] + Sp[1][i][l]) + Sp[2][i][l]) + Sp[3][i][l]) * scale : -INFINITY;
    }
    float c[2] = {0.0f, 0.0f};
    const int nr = has1 ? 2 : 1;
    for (int r = 0; r < nr; r++) {
      float mb = -INFINITY;
      for (int i = 0; i < 16; i++) if (((i >> 2) & 1) == r) mb = max(mb, s[i]);
      mb = max(mb, simd_shuffle_xor(mb, 1));
      mb = max(mb, simd_shuffle_xor(mb, 8));
      const float mn = max(m[r], mb);
      c[r] = (mn == -INFINITY) ? 1.0f : exp(m[r] - mn);
      float bs = 0.0f;
      for (int i = 0; i < 16; i++)
        if (((i >> 2) & 1) == r) {
          s[i] = (mn == -INFINITY) ? 0.0f : exp(s[i] - mn);
          bs += s[i];
        }
      bs += simd_shuffle_xor(bs, 1);
      bs += simd_shuffle_xor(bs, 8);
      lsum[r] = lsum[r] * c[r] + bs;
      m[r] = mn;
    }
    if (simd_any(c[0] != 1.0f || c[1] != 1.0f)) {
      for (int i = 0; i < 16; i++) {
        const float cc = c[(i >> 2) & 1];
        o0[i] *= cc;
        o1[i] *= cc;
      }
    }
    if (a.kv8) {
      for (int nc = 0; nc < 2; nc++) {
        const uint d = sg * 64 + nc * 32 + m0 * 4, grp = sg * 2 + nc;
        float vsc[8];
        for (int t = 0; t < 8; t++)
          vsc[t] = tv[t] != 0xFFFFFFFFu ? float(Vsc[(size_t(tv[t]) * a.nkv + kvh) * (HD / 32) + grp]) : 0.0f;
        for (int i = 0; i < 16; i++) xa[i] = bfloat(s[i] * vsc[(i >> 3) * 4 + (i & 3)]);
        for (int hh = 0; hh < 2; hh++)
          for (int e = 0; e < 4; e++) {
            const uint tt = tv[hh * 4 + e];
            const uint w = tt != 0xFFFFFFFFu ? *(device const uint*)(V8 + tt * tstride + d) : 0u;
            const char4 c4 = as_type<char4>(w);
            for (int jq = 0; jq < 4; jq++) wb[hh * 16 + jq * 4 + e] = bfloat(float(c4[jq]));
          }
        if (nc == 0) op.run(xa, wb, o0); else op.run(xa, wb, o1);
      }
    } else {
      for (int i = 0; i < 16; i++) xa[i] = bfloat(s[i]);
      for (int nc = 0; nc < 2; nc++) {
        const uint d = sg * 64 + nc * 32 + m0 * 4;
        for (int hh = 0; hh < 2; hh++)
          for (int e = 0; e < 4; e++) {
            const uint tt = tv[hh * 4 + e];
            const uint2 w = tt != 0xFFFFFFFFu ? *(device const uint2*)(Vh + tt * tstride + d) : uint2(0);
            const bfloat4 b4 = as_type<bfloat4>(w);
            for (int jq = 0; jq < 4; jq++) wb[hh * 16 + jq * 4 + e] = b4[jq];
          }
        if (nc == 0) op.run(xa, wb, o0); else op.run(xa, wb, o1);
      }
    }
  }
  const float invL[2] = {1.0f / lsum[0], has1 ? 1.0f / lsum[1] : 0.0f};
  for (int i = 0; i < 16; i++) {
    const uint r = (i >> 2) & 1;
    if ((r != 0u && !has1) || m0 >= G) continue;
    const uint row_i = r ? row1 : row0;
    const uint h = kvh * G + m0;
    const uint dn = n0 + (i & 3) + 16 * (i >> 3);
    const uint d0 = sg * 64 + dn, d1 = d0 + 32;
    const size_t gb = (size_t(row_i) * a.nh + h) * HD;
    of[frag_off(a.row0 + row_i, h * HD + d0, a.nh * HD)] = act_t(o0[i] * invL[r] * sigm(gate[gb + d0]));
    of[frag_off(a.row0 + row_i, h * HD + d1, a.nh * HD)] = act_t(o1[i] * invL[r] * sigm(gate[gb + d1]));
  }
}

// 4-row TG-shared sparse prefill attention (256 threads = 2 quads x 4 simdgroups, kv8 only).
// Quad 0 handles (row0, row1) and Quad 1 handles (row2, row3) with identical per-thread register count
// to attn_rows_pf2_mma (zero register spilling), while all 256 threads cooperatively load K8/V8 tiles
// via coalesced 128-bit uint4 reads into shared KV_tg[32][256] (8 KB), halving KV DRAM bandwidth.
// TG memory: KV_tg (8704 B) + KVsc_tg (512 B) + Sp[2] (16384 B) + ublk_id/hi/msk (6144 B) + tail/meta (120 B) = 31864 B (< 32 KiB).
// 20-bit block IDs (16-bit ublk_id + 4-bit nibble-packed ublk_hi) support up to 1,048,575 blocks (~4M tokens).
static inline uint ublk_load(threadgroup const ushort* lo, threadgroup const uchar* hi, uint idx) {
  return uint(lo[idx]) | (((uint(hi[idx >> 1]) >> ((idx & 1u) << 2)) & 0xFu) << 16);
}

kernel void attn_rows_pf4_tg_mma(device const float* q [[buffer(0)]], device const float* gate [[buffer(1)]],
                                 device const bfloat* Kc [[buffer(2)]], device const bfloat* Vc [[buffer(3)]],
                                 device const uint* sel [[buffer(4)]], device const uint* nsel [[buffer(5)]],
                                 device act_t* of [[buffer(6)]], constant AttnArgs& a [[buffer(7)]],
                                 constant uint& pf_fast [[buffer(8)]],
                                 uint2 g [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]], ushort l [[thread_index_in_simdgroup]]) {
  constexpr uint TT = 32, HD = 256;
  threadgroup char KV_tg[32][272];
  threadgroup half KVsc_tg[32][8];
  threadgroup float Sp[2][4][16][32];
  threadgroup ushort ublk_id[2048];
  threadgroup uchar ublk_hi[1024];
  threadgroup uchar ublk_msk[1024];
  threadgroup uint utail_tok[8];
  threadgroup ushort utail_msk[8];
  threadgroup ushort tok_msk[32];
  threadgroup uint sh_meta[2];  // [0] = nu, [1] = n_utail
  const uint tid = sg * 32u + l;
  const uint q_id = sg >> 2;
  const uint sg4 = sg & 3u;
  const uint row0 = g.x * 4u;
  const bool has[4] = {true, (row0 + 1u) < a.M, (row0 + 2u) < a.M, (row0 + 3u) < a.M};
  const uint kvh = g.y, G = a.nh / a.nkv;
  const uint pos[4] = {
    a.p0 + row0,
    has[1] ? (a.p0 + row0 + 1u) : (a.p0 + row0),
    has[2] ? (a.p0 + row0 + 2u) : (a.p0 + row0),
    has[3] ? (a.p0 + row0 + 3u) : (a.p0 + row0)
  };
  const uint pos_max = pos[has[3] ? 3 : (has[2] ? 2 : (has[1] ? 1 : 0))];
  const uint k = a.budget >> 2;
  const bool all_r[4] = {
    (((pos[0] + 1u) >> 2) <= k) || (nsel[row0] == 0xFFFFFFFFu),
    !has[1] || (((pos[1] + 1u) >> 2) <= k) || (nsel[row0 + 1u] == 0xFFFFFFFFu),
    !has[2] || (((pos[2] + 1u) >> 2) <= k) || (nsel[row0 + 2u] == 0xFFFFFFFFu),
    !has[3] || (((pos[3] + 1u) >> 2) <= k) || (nsel[row0 + 3u] == 0xFFFFFFFFu)
  };
  const bool all4 = all_r[0] && all_r[1] && all_r[2] && all_r[3];
  uint nu = 0u, n_utail = 0u;
  if (!all4) {
    uint u = 0u;
    // Mixed dense/sparse groups and short final groups retain the serial merge.
    const bool parallel = pf_fast && !all_r[0] && !all_r[1] && !all_r[2] && !all_r[3] && nsel[row0] > 0u;
    if (sg == 0 && parallel) {
      threadgroup uint* scratch = (threadgroup uint*)Sp;
      u = pf_merge_blocks<4>(sel, nsel, row0, k, l, scratch);
      threadgroup const uint* blocks = scratch + 2048;
      for (uint i = l; i < u; i += 32u) ublk_id[i] = ushort(blocks[i] >> 4);
      for (uint i = 2u * l; i < u; i += 64u) {
        const uint high_msk = i + 1u < u ? (blocks[i + 1u] & 15u) << 4 : 0u;
        ublk_msk[i >> 1] = uchar((blocks[i] & 15u) | high_msk);
        const uint high_hi = i + 1u < u ? ((blocks[i + 1u] >> 20) & 0xFu) << 4 : 0u;
        ublk_hi[i >> 1] = uchar(((blocks[i] >> 20) & 0xFu) | high_hi);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg == 0 && l == 0) {
      if (!parallel) {
        uint nb[4], idx[4] = {0u, 0u, 0u, 0u};
        size_t sr[4];
        for (int r = 0; r < 4; r++) {
          nb[r] = !has[r] ? 0u : (all_r[r] ? ((pos[r] + 1u) >> 2) : nsel[row0 + r]);
          sr[r] = size_t(row0 + r) * k;
        }
        for (;;) {
          uint mn = 0xFFFFFFFFu;
          uint bv[4];
          for (int r = 0; r < 4; r++) {
            bv[r] = (idx[r] < nb[r]) ? (all_r[r] ? idx[r] : sel[sr[r] + idx[r]]) : 0xFFFFFFFFu;
            if (bv[r] < mn) mn = bv[r];
          }
          if (mn == 0xFFFFFFFFu) break;
          uint msk = 0u;
          for (int r = 0; r < 4; r++) {
            if (bv[r] == mn) { msk |= (1u << r); idx[r]++; }
          }
          ublk_id[u] = ushort(mn);
          if ((u & 1u) == 0u) {
            ublk_msk[u >> 1] = uchar(msk);
            ublk_hi[u >> 1] = uchar((mn >> 16) & 0xFu);
          } else {
            ublk_msk[u >> 1] |= uchar(msk << 4);
            ublk_hi[u >> 1] |= uchar(((mn >> 16) & 0xFu) << 4);
          }
          u++;
        }
      }
      const uint tail0_0 = (pos[0] + 1u) & ~3u;
      const uint b_start = tail0_0 >> 2;
      uint b_msk = 0u;
      if (u > 0u && ublk_load(ublk_id, ublk_hi, u - 1u) == b_start) {
        u--;
        b_msk = (uint(ublk_msk[u >> 1]) >> ((u & 1u) << 2)) & 0xFu;
      }
      uint nt = 0u;
      for (uint t = tail0_0; t <= pos_max; t++) {
        uint tm_val = 0u;
        for (int r = 0; r < 4; r++) {
          if (!has[r]) continue;
          const uint tail0_r = (pos[r] + 1u) & ~3u;
          if (t < tail0_r) {
            if ((b_msk >> r) & 1u) tm_val |= (1u << r);
          } else if (t <= pos[r]) {
            tm_val |= (1u << r);
          }
        }
        if (tm_val != 0u) {
          utail_tok[nt] = t;
          utail_msk[nt] = ushort(tm_val);
          nt++;
        }
      }
      sh_meta[0] = u;
      sh_meta[1] = nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    nu = sh_meta[0];
    n_utail = sh_meta[1];
  }
  const uint nb_tok = nu << 2;
  const uint ntok = all4 ? (pos_max + 1u) : (nb_tok + n_utail);
  const float scale = rsqrt(float(HD));
  const ushort m0 = ((l >> 1) & 3) + 4 * (l >> 4), n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1);
  constexpr auto desc =
      matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
#define LEFT op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>()
  auto q0h = LEFT; auto q1h = LEFT; auto xa = LEFT;
#undef LEFT
  auto wb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto cs = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  auto o0 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  auto o1 = op.template get_destination_cooperative_tensor<decltype(xa), decltype(wb), float>();
  const uint my_r0 = row0 + q_id * 2u, my_r1 = my_r0 + 1u;
  const bool my_has0 = my_r0 < a.M, my_has1 = my_r1 < a.M;
  const uint my_msk_shift = q_id * 2u;
  const int my_nr = my_has1 ? 2 : (my_has0 ? 1 : 0);
  for (int ks = 0; ks < 2; ks++)
    for (int i = 0; i < 16; i++) {
      const uint r = (i >> 2) & 1;
      const uint row_i = r ? my_r1 : my_r0;
      const bool ok_r = r ? my_has1 : my_has0;
      const uint d = sg4 * 64 + ks * 32 + n0 + (i & 3) + 16 * (i >> 3);
      const bfloat v = (ok_r && m0 < G) ? bfloat(q[(size_t(row_i) * a.nh + kvh * G + m0) * HD + d]) : bfloat(0.0f);
      if (ks == 0) q0h[i] = v; else q1h[i] = v;
    }
  for (int i = 0; i < 16; i++) { o0[i] = 0.0f; o1[i] = 0.0f; }
  float m[2] = {-INFINITY, -INFINITY}, lsum[2] = {0.0f, 0.0f};
  const size_t tstride = size_t(a.nkv) * HD;
  device const char* K8 = (device const char*)Kc + kvh * HD;
  device const char* V8 = (device const char*)Vc + kvh * HD;
  device const half* Ksc = kv8_scales(Kc, a);
  device const half* Vsc = kv8_scales(Vc, a);
  const uint t_idx = tid >> 3;
  const uint g_idx = tid & 7u;
  const uint d_off = g_idx * 32u;
  for (uint j0 = 0; j0 < ntok; j0 += TT) {
    // Cooperative coalesced K8 + Ksc load for 32 tokens x 256 B (2 x uint4 per thread)
    const uint j = j0 + t_idx;
    uint tt = 0xFFFFFFFFu;
    ushort mk = 0u;
    if (j < ntok) {
      if (all4) {
        tt = j;
        mk = (j <= pos[0] ? 1u : 0u) | (has[1] && j <= pos[1] ? 2u : 0u) |
             (has[2] && j <= pos[2] ? 4u : 0u) | (has[3] && j <= pos[3] ? 8u : 0u);
      } else if (j < nb_tok) {
        const uint bi = j >> 2;
        tt = (ublk_load(ublk_id, ublk_hi, bi) << 2) | (j & 3u);
        mk = ushort((uint(ublk_msk[bi >> 1]) >> ((bi & 1u) << 2)) & 0xFu);
      } else {
        const uint ti = j - nb_tok;
        tt = utail_tok[ti];
        mk = utail_msk[ti];
      }
    }
    if (g_idx == 0u) tok_msk[t_idx] = mk;
    {
      threadgroup uint4* dst = (threadgroup uint4*)(&KV_tg[t_idx][d_off]);
      if (tt != 0xFFFFFFFFu) {
        const device uint4* src = (const device uint4*)(K8 + size_t(tt) * tstride + d_off);
        dst[0] = src[0];
        dst[1] = src[1];
        KVsc_tg[t_idx][g_idx] = Ksc[(size_t(tt) * a.nkv + kvh) * (HD / 32) + g_idx];
      } else {
        dst[0] = uint4(0u);
        dst[1] = uint4(0u);
        KVsc_tg[t_idx][g_idx] = half(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Q * K^T from shared KV_tg
    for (int i = 0; i < 16; i++) cs[i] = 0.0f;
    for (int ks = 0; ks < 2; ks++) {
      const uint d = sg4 * 64 + ks * 32 + n0, grp = sg4 * 2 + ks;
      for (int qq = 0; qq < 4; qq++) {
        const uint tj = m0 + 8 * qq;
        const float sc = float(KVsc_tg[tj][grp]);
        for (int hh = 0; hh < 2; hh++) {
          const uint w = *(threadgroup const uint*)(&KV_tg[tj][d + 16 * hh]);
          const char4 c4 = as_type<char4>(w);
          for (int e = 0; e < 4; e++) wb[hh * 16 + qq * 4 + e] = bfloat(float(c4[e]) * sc);
        }
      }
      if (ks == 0) op.run(q0h, wb, cs); else op.run(q1h, wb, cs);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Write Sp AND cooperatively load V8 + Vsc into KV_tg in parallel before a single barrier!
    for (int i = 0; i < 16; i++) Sp[q_id][sg4][i][l] = cs[i];
    {
      threadgroup uint4* dst = (threadgroup uint4*)(&KV_tg[t_idx][d_off]);
      if (tt != 0xFFFFFFFFu) {
        const device uint4* src = (const device uint4*)(V8 + size_t(tt) * tstride + d_off);
        dst[0] = src[0];
        dst[1] = src[1];
        KVsc_tg[t_idx][g_idx] = Vsc[(size_t(tt) * a.nkv + kvh) * (HD / 32) + g_idx];
      } else {
        dst[0] = uint4(0u);
        dst[1] = uint4(0u);
        KVsc_tg[t_idx][g_idx] = half(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Softmax for this quad's 2 rows
    float s[16];
    for (int i = 0; i < 16; i++) {
      const uint r = (i >> 2) & 1;
      const uint tj = n0 + (i & 3) + 16 * (i >> 3);
      const bool ok = ((tok_msk[tj] >> (my_msk_shift + r)) & 1u) != 0u;
      s[i] = ok ? (((Sp[q_id][0][i][l] + Sp[q_id][1][i][l]) + Sp[q_id][2][i][l]) + Sp[q_id][3][i][l]) * scale : -INFINITY;
    }
    float c[2] = {0.0f, 0.0f};
    for (int r = 0; r < my_nr; r++) {
      float mb = -INFINITY;
      for (int i = 0; i < 16; i++) if (((i >> 2) & 1) == r) mb = max(mb, s[i]);
      mb = max(mb, simd_shuffle_xor(mb, 1));
      mb = max(mb, simd_shuffle_xor(mb, 8));
      const float mn = max(m[r], mb);
      c[r] = (mn == -INFINITY) ? 1.0f : exp(m[r] - mn);
      float bs = 0.0f;
      for (int i = 0; i < 16; i++)
        if (((i >> 2) & 1) == r) {
          s[i] = (mn == -INFINITY) ? 0.0f : exp(s[i] - mn);
          bs += s[i];
        }
      bs += simd_shuffle_xor(bs, 1);
      bs += simd_shuffle_xor(bs, 8);
      lsum[r] = lsum[r] * c[r] + bs;
      m[r] = mn;
    }
    if (simd_any(c[0] != 1.0f || c[1] != 1.0f)) {
      for (int i = 0; i < 16; i++) {
        const float cc = c[(i >> 2) & 1];
        o0[i] *= cc;
        o1[i] *= cc;
      }
    }
    // P * V from shared KV_tg
    for (int nc = 0; nc < 2; nc++) {
      const uint d = sg4 * 64 + nc * 32 + m0 * 4, grp = sg4 * 2 + nc;
      float vsc[8];
      for (int hh = 0; hh < 2; hh++)
        for (int e = 0; e < 4; e++)
          vsc[hh * 4 + e] = float(KVsc_tg[n0 + e + 16 * hh][grp]);
      for (int i = 0; i < 16; i++) xa[i] = bfloat(s[i] * vsc[(i >> 3) * 4 + (i & 3)]);
      for (int hh = 0; hh < 2; hh++)
        for (int e = 0; e < 4; e++) {
          const uint tj = n0 + e + 16 * hh;
          const uint w = *(threadgroup const uint*)(&KV_tg[tj][d]);
          const char4 c4 = as_type<char4>(w);
          for (int jq = 0; jq < 4; jq++) wb[hh * 16 + jq * 4 + e] = bfloat(float(c4[jq]));
        }
      if (nc == 0) op.run(xa, wb, o0); else op.run(xa, wb, o1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float invL[2] = {my_has0 ? 1.0f / lsum[0] : 0.0f, my_has1 ? 1.0f / lsum[1] : 0.0f};
  for (int i = 0; i < 16; i++) {
    const uint r = (i >> 2) & 1;
    if ((r == 0u ? !my_has0 : !my_has1) || m0 >= G) continue;
    const uint row_i = r ? my_r1 : my_r0;
    const uint h = kvh * G + m0;
    const uint dn = n0 + (i & 3) + 16 * (i >> 3);
    const uint d0 = sg4 * 64 + dn, d1 = d0 + 32;
    const size_t gb = (size_t(row_i) * a.nh + h) * HD;
    of[frag_off(a.row0 + row_i, h * HD + d0, a.nh * HD)] = act_t(o0[i] * invL[r] * sigm(gate[gb + d0]));
    of[frag_off(a.row0 + row_i, h * HD + d1, a.nh * HD)] = act_t(o1[i] * invL[r] * sigm(gate[gb + d1]));
  }
}
