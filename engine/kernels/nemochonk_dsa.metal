#include <metal_stdlib>
using namespace metal;
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#include "common.metal"
#include "../nemochonk/dsa_args.h"

kernel void nc_layernorm_f32(device const float* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                             device const bfloat* b [[buffer(2)]], device float* y [[buffer(3)]],
                             constant NcNormArgs& a [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                             ushort t [[thread_index_in_threadgroup]]) {
  threadgroup float sh[4];
  x += row * a.width;
  y += row * a.width;
  if (a.width == 3072) {
    device const float4* xv = (device const float4*)x;
    device const bfloat4* wv = (device const bfloat4*)w;
    device const bfloat4* bv = (device const bfloat4*)b;
    device float4* yv = (device float4*)y;
    const uint base = t / 4 + (t & 3) * 32;
    float4 values[6];
    float sum = 0;
    for (uint i = 0; i < 6; ++i) {
      values[i] = transpose_lane4(xv[base + i * 128], t);
      for (uint j = 0; j < 4; ++j) sum += values[i][j];
    }
    const float mean = tg_sum(sum, sh, t, 128) / 3072.0f;
    float var = 0;
    for (uint i = 0; i < 6; ++i) {
      const float4 z = values[i] - mean;
      for (uint j = 0; j < 4; ++j) var = fma(z[j], z[j], var);
    }
    const float inv = rsqrt(tg_sum(var, sh, t, 128) / 3072.0f + 1e-6f);
    for (uint d = t; d < 768; d += 128)
      yv[d] = (xv[d] - mean) * inv * float4(wv[d]) + float4(bv[d]);
    return;
  }
  float sum = 0;
  for (uint d = t; d < a.width; d += 128) sum += x[d];
  float mean = tg_sum(sum, sh, t, 128) / float(a.width);
  float var = 0;
  for (uint d = t; d < a.width; d += 128) {
    float z = x[d] - mean;
    var = fma(z, z, var);
  }
  float inv = rsqrt(tg_sum(var, sh, t, 128) / float(a.width) + 1e-6f);
  for (uint d = t; d < a.width; d += 128) {
    float z = (x[d] - mean) * inv * float(w[d]) + float(b[d]);
    y[d] = a.width == 128 ? float(bfloat(z)) : z;
  }
}

// E4M3FN: subnormal step 2^-9, exponent 15 remains finite through 0x7e.
// Round discarded mantissa bits to nearest even including exponent carries.
static inline uchar nc_pack8(float x) {
  uint u = as_type<uint>(min(fabs(x), 448.0f));
  uint m = u < 0x3c800000u ? uint(rint(as_type<float>(u) * 512.0f))
                            : ((u + 0x7ffffu + ((u >> 20) & 1u)) >> 20) - 960u;
  return uchar(m | ((as_type<uint>(x) >> 24) & 128u));
}

static inline float nc_unpack8(uchar x) {
  uint m = uint(x) & 127u;
  float v = m < 8 ? float(m) / 512.0f : as_type<float>((m + 960u) << 20);
  return (x & 128) ? -v : v;
}

static inline void nc_quant128(device const float* src, device uchar* dst,
                               device float* scales, uint group, uint lane) {
  float4 v = ((device const float4*)src)[lane];
  float4 av = fabs(v);
  float peak = simd_max(max(max(av.x, av.y), max(av.z, av.w)));
  float sc = as_type<float>((as_type<uint>(peak / 448.0f) + 0x7fffffu) & 0x7f800000u);
  if (!lane) scales[group] = sc;
  v *= sc == 0 ? 0.0f : 1.0f / sc;
  ((device uchar4*)dst)[group * 32 + lane] =
      uchar4(nc_pack8(v.x), nc_pack8(v.y), nc_pack8(v.z), nc_pack8(v.w));
}

static inline uint nc_phys(device const uint* pt, uint logical_pos) {
  return (pt[logical_pos >> NC_PAGE_SHIFT] << NC_PAGE_SHIFT) | (logical_pos & NC_PAGE_MASK);
}

kernel void nc_idx_key_store(device const float* ki [[buffer(0)]], device uchar* ki8 [[buffer(1)]],
                             device float* ks [[buffer(2)]], device const uint* pt [[buffer(3)]],
                             constant NcDsaArgs& a [[buffer(4)]],
                             uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
  nc_quant128(ki + row * 128, ki8, ks, nc_phys(pt, a.p0 + row), lane);
}

kernel void nc_idx_fp8_quant_store(device const float* qi [[buffer(0)]], device const float* ki [[buffer(1)]],
                                   device uchar* qi8 [[buffer(2)]], device uchar* ki8 [[buffer(3)]],
                                   device float* qs [[buffer(4)]], device float* ks [[buffer(5)]],
                                   device const uint* pt [[buffer(6)]], constant NcDsaArgs& a [[buffer(7)]],
                                   uint row [[threadgroup_position_in_grid]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
  for (uint h = 4 * row; h < 4 * row + 4; ++h) nc_quant128(qi + h * 128, qi8, qs, h, lane);
  nc_quant128(ki + row * 128, ki8, ks, nc_phys(pt, a.p0 + row), lane);
}

kernel void nc_kv_store_fp8(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                            device uchar* K [[buffer(2)]], device uchar* V [[buffer(3)]],
                            device float* sk [[buffer(4)]], device float* sv [[buffer(5)]],
                            device const uint* pt [[buffer(6)]], constant NcDsaArgs& a [[buffer(7)]],
                            uint2 g [[threadgroup_position_in_grid]],
                            ushort lane [[thread_index_in_simdgroup]]) {
  const uint half_idx = g.y & 1;
  const uint src_i = g.x * 2 + half_idx;
  const uint dst_i = nc_phys(pt, a.p0 + g.x) * 2 + half_idx;
  nc_quant128((g.y < 2 ? k : v) + src_i * 128, g.y < 2 ? K : V, g.y < 2 ? sk : sv, dst_i, lane);
}

kernel void nc_kv_store_bf16(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                             device bfloat* K [[buffer(2)]], device bfloat* V [[buffer(3)]],
                             device const uint* pt [[buffer(4)]], constant NcDsaArgs& a [[buffer(5)]],
                             uint i [[thread_position_in_grid]]) {
  const uint row = i >> 8, col = i & 255u;
  const size_t phys = size_t(nc_phys(pt, a.p0 + row)) * 256 + col;
  K[phys] = bfloat(k[i]);
  V[phys] = bfloat(v[i]);
}

static inline float4 nc_expand(uchar4 x) {
  return float4(nc_unpack8(x.x), nc_unpack8(x.y), nc_unpack8(x.z), nc_unpack8(x.w));
}

// Both paths share scaling and sortable encoding. Matrix accumulation can round differently.
static inline float nc_idx_weight(float w, float scale) {
  return w * scale * 0.04419417382415922f;
}

static inline float nc_idx_accumulate(float score, float4 query, float4 key, float scale, float weight) {
  float d = simd_sum(dot(query, key));
  score += max(d * scale, 0.0f) * weight;
  return score;
}

static inline uint nc_idx_bits(float score) {
  uint bits = as_type<uint>(score);
  return bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
}

#define NC_IDX_BUFFERS device const uchar4* q [[buffer(0)]], device const uchar4* k [[buffer(1)]], \
    device const float* qs [[buffer(2)]], device const float* ks [[buffer(3)]], \
    device const float* wi [[buffer(4)]], device uint* selected [[buffer(5)]], \
    device uint* scratch [[buffer(6)]], device const uint* pt [[buffer(7)]], constant NcIndexArgs& a [[buffer(8)]]

// One SIMD group computes [4 queries x 4 heads, 32 keys]. Use the same
// cooperative fragment layout as nc_dsa_prefill, accumulating four K slices.
kernel void nc_idx_scores(NC_IDX_BUFFERS, uint2 g [[threadgroup_position_in_grid]],
                          ushort t [[thread_index_in_threadgroup]]) {
  const uint r0 = g.y * NC_IDX_BQ, base = g.x * NC_IDX_TILE_K;
  const uint last = a.p0 + a.first + min(r0 + NC_IDX_BQ, a.rows) - 1;
  if (last < 2048 || base > last) return;

  threadgroup bfloat lut[256];
  threadgroup bfloat4 queries[NC_IDX_BQ * 4][32], keys[NC_IDX_BK][32];
  threadgroup float weights[NC_IDX_BQ * 4], scales[NC_IDX_BK];
  const ushort sg = t / 32, l = t % 32;
  for (uint i = t; i < 256; i += NC_IDX_SG * 32) lut[i] = bfloat(nc_unpack8(uchar(i)));
  if (t < NC_IDX_BQ * 4) {
    uint h = (a.first + r0) * 4 + t;
    weights[t] = r0 + t / 4 < a.rows ? nc_idx_weight(wi[h], qs[h]) : 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = sg; j < NC_IDX_BQ * 4; j += NC_IDX_SG) {
    uint h = (a.first + r0) * 4 + j;
    uchar4 x = r0 + j / 4 < a.rows ? q[h * 32 + l] : uchar4(0);
    queries[j][l] = bfloat4(lut[x.x], lut[x.y], lut[x.z], lut[x.w]);
  }

  const ushort m0 = ((l >> 1) & 3) + 4 * (l >> 4), n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1);
  constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
  // Q and weights stay resident. All SIMD groups finish reading the
  // previous K panel before any lane reuses its keys or scales.
  // Each 128-token tile lies inside a single 256-token physical page.
  const uint pbase = nc_phys(pt, base);
  #pragma clang loop unroll(disable)
  for (uint s0 = base; s0 < base + NC_IDX_TILE_K && s0 <= last; s0 += NC_IDX_BK) {
    const uint ps0 = pbase + (s0 - base);
    if (s0 != base) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < NC_IDX_BK) scales[t] = s0 + t <= last ? ks[ps0 + t] : 0;
    for (uint j = sg; j < NC_IDX_BK; j += NC_IDX_SG) {
      uchar4 x = s0 + j <= last ? k[size_t(ps0 + j) * 32 + l] : uchar4(0);
      keys[j][l] = bfloat4(lut[x.x], lut[x.y], lut[x.z], lut[x.w]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = 0; i < 16; ++i) acc[i] = 0;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint d = c * 8 + n0 / 4 + 4 * u;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
          bfloat4 v = keys[m0 + 8 * b][d];
          for (int e = 0; e < 4; ++e) right[16*u + 4*b + e] = v[e];
          if (b < 2) {
            bfloat4 x = queries[16 * sg + m0 + 8 * b][d];
            for (int e = 0; e < 4; ++e) left[8*u + 4*b + e] = x[e];
          }
        }
      }
      op.run(left, right, acc);
    }
    // Lane bits 1 and 2 select the head. Gather in head order, assigning
    // one of each group's four adjacent output columns to each lane.
    for (int i = 0; i < 4; ++i) {
      uint h = 16 * sg + m0 + 8 * (i & 1), r = r0 + h / 4;
      uint j = n0 + 16 * (i >> 1);
      float4 v = float4(acc[4*i], acc[4*i+1], acc[4*i+2], acc[4*i+3]);
      float4 scale = float4(scales[j], scales[j+1], scales[j+2], scales[j+3]);
      float4 weighted = max(v * scale, float4(0)) * weights[h];
      float4 score = float4(0);
      #pragma unroll
      for (ushort b = 0; b < 4; ++b)
        score += simd_shuffle(weighted, ushort((l & ~6u) | (b << 1)));
      uint s = s0 + j + (h & 3), pos = a.p0 + a.first + r;
      if (r < a.rows && pos >= 2048 && s <= pos)
        scratch[size_t(r) * a.stride + s] = nc_idx_bits(score[h & 3]);
    }
  }
}

kernel void nc_idx_scores_small(NC_IDX_BUFFERS, uint g [[threadgroup_position_in_grid]],
                                ushort t [[thread_index_in_threadgroup]]) {
  const uint lane = t % 32;
  const uint limit = a.p0 + a.first + a.rows;
  if (a.rows == 1) {
    // Single-row decode: keep the four head queries resident while each warp
    // scans sixteen consecutive keys. Sixteen aligned keys stay in one page.
    const uint first = g * 128 + (t / 32) * 16;
    if (first >= limit) return;
    const uint row = a.first, pos = a.p0 + row, phys = nc_phys(pt, first);
    float4 query[4];
    float weight[4];
    #pragma unroll
    for (uint h = 0; h < 4; ++h) {
      query[h] = nc_expand(q[(row * 4 + h) * 32 + lane]);
      weight[h] = nc_idx_weight(wi[row * 4 + h], qs[row * 4 + h]);
    }
    for (uint j = 0; j < 16; ++j) {
      const uint s = first + j;
      if (s >= limit) break;
      if (pos < max(2048u, s)) continue;
      const float4 key = nc_expand(k[size_t(phys + j) * 32 + lane]);
      const float scale = ks[phys + j];
      float score = 0;
      #pragma unroll
      for (uint h = 0; h < 4; ++h)
        score = nc_idx_accumulate(score, query[h], key, scale, weight[h]);
      if (!lane) scratch[s] = nc_idx_bits(score);
    }
    return;
  }
  const uint first = g * 32 + (t / 32) * 4;
  if (first >= limit) return;
  // Multi-row verification: four consecutive keys stay within one 256-token
  // physical page. Load them once and reuse each query/weight set across all four.
  const uint phys = nc_phys(pt, first);
  float4 keys[4];
  float scales[4];
  #pragma unroll
  for (uint j = 0; j < 4; ++j) {
    if (first + j < limit) {
      keys[j] = nc_expand(k[size_t(phys + j) * 32 + lane]);
      scales[j] = ks[phys + j];
    } else {
      keys[j] = float4(0);
      scales[j] = 0;
    }
  }
  for (uint r = 0; r < a.rows; ++r) {
    uint row = a.first + r, pos = a.p0 + row;
    float4 query[4];
    float weight[4];
    #pragma unroll
    for (uint h = 0; h < 4; ++h) {
      query[h] = nc_expand(q[(row * 4 + h) * 32 + lane]);
      weight[h] = nc_idx_weight(wi[row * 4 + h], qs[row * 4 + h]);
    }
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
      const uint s = first + j;
      if (s >= limit || pos < max(2048u, s)) continue;
      float score = 0;
      #pragma unroll
      for (uint h = 0; h < 4; ++h)
        score = nc_idx_accumulate(score, query[h], keys[j], scales[j], weight[h]);
      if (!lane) scratch[size_t(r) * a.stride + s] = nc_idx_bits(score);
    }
  }
}

// Per row: original scores, compact scores, original token IDs, then
// [cut, remaining rank, candidate count, partition offsets..., histograms...].
// Store inclusive suffix counts so the winning bin also gives scatter sizes.
kernel void nc_idx_hist(NC_IDX_BUFFERS, uint2 g [[threadgroup_position_in_grid]],
                        ushort t [[thread_index_in_threadgroup]]) {
  uint n = a.p0 + a.first + g.y + 1, sg = t / 32, lane = t % 32;
  if (n <= 2048) return;
  scratch += size_t(g.y) * a.stride;
  threadgroup atomic_uint hist[8][256];
  threadgroup uint totals[8];
  for (uint j = 0; j < 8; ++j) atomic_store_explicit(&hist[j][t], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint lo = n * g.x / a.parts, hi = n * (g.x + 1) / a.parts;
  // Exponent bins are often hot. Combine all votes for lane zero's
  // bin into one atomic, keeping the final partial SIMD group converged.
  for (uint i = lo + sg * 32; i < hi; i += 256) {
    uint bin = i + lane < hi ? scratch[i + lane] >> 24 : 256u;
    uint common = simd_shuffle(bin, ushort(0));
    uint votes = simd_sum(uint(bin == common));
    if (!lane) atomic_fetch_add_explicit(&hist[sg][common], votes, memory_order_relaxed);
    if (bin != common && bin < 256)
      atomic_fetch_add_explicit(&hist[sg][bin], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint count = 0;
  for (uint j = 0; j < 8; ++j) count += atomic_load_explicit(&hist[j][255-t], memory_order_relaxed);
  uint sum = simd_sum(count);
  if (!lane) totals[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  count = count + simd_prefix_exclusive_sum(count);
  for (uint j = 0; j < sg; ++j) count += totals[j];
  scratch[2 * a.width + 3 + a.parts + 256 * g.x + t] = count;
}

kernel void nc_idx_cut(NC_IDX_BUFFERS, uint r [[threadgroup_position_in_grid]],
                       ushort t [[thread_index_in_threadgroup]]) {
  if (a.p0 + a.first + r < 2048) return;
  device uint* meta = scratch + size_t(r) * a.stride + 2 * a.width;
  device uint* partial = meta + 3 + a.parts;
  uint count = 0;
  for (uint p = 0; p < a.parts; ++p) count += partial[p * 256 + t];
  threadgroup uint counts[256];
  counts[t] = count;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = t ? counts[t-1] : 0;
  if (before < 2048 && count >= 2048) {
    meta[0] = (255u - t) << 24;
    meta[1] = 2048 - before;
    meta[2] = count;
    uint offset = 0;
    for (uint p = 0; p < a.parts; ++p) {
      meta[3+p] = offset;
      offset += partial[p * 256 + t];
    }
  }
}

// Keep the higher bins (at most 2047 tokens) alongside the threshold
// bucket to preserve ascending token order across all strictly greater hits.
// Skip copying when a broad bucket would make compaction unprofitable.
kernel void nc_idx_compact(NC_IDX_BUFFERS, uint2 g [[threadgroup_position_in_grid]],
                           ushort t [[thread_index_in_threadgroup]]) {
  uint n = a.p0 + a.first + g.y + 1, sg = t / 32, lane = t % 32;
  if (n <= 2048) return;
  scratch += size_t(g.y) * a.stride;
  device const uint* meta = scratch + 2 * a.width;
  if (meta[2] > n / 2) return;
  const uint cut = meta[0], lo = n * g.x / a.parts, hi = n * (g.x + 1) / a.parts;
  uint offset = meta[3+g.x];
  threadgroup uint totals[8];
  // Each SIMD group owns a contiguous run of stripes. Keep each score
  // live through the group scan, then scatter in stripe and lane order.
  for (uint tile = lo; tile < hi; tile += 256 * NC_IDX_ITEMS) {
    uint start = tile + sg * 32 * NC_IDX_ITEMS + lane;
    uint values[NC_IDX_ITEMS], count = 0;
    #pragma unroll
    for (uint j = 0; j < NC_IDX_ITEMS; ++j) {
      uint s = start + 32 * j;
      values[j] = s < hi ? scratch[s] : 0;
      count += s < hi && values[j] >= cut;
    }
    uint sum = simd_sum(count);
    if (!lane) totals[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint dst = offset;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
      uint size = totals[j];
      if (j < sg) dst += size;
      offset += size;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint j = 0; j < NC_IDX_ITEMS; ++j) {
      uint s = start + 32 * j, z = values[j];
      uint keep = s < hi && z >= cut;
      uint index = dst + simd_prefix_exclusive_sum(keep);
      if (keep) {
        scratch[a.width + index] = z;
        scratch[a.width + a.width / 2 + index] = s;
      }
      dst += simd_sum(keep);
    }
  }
}

kernel void nc_idx_score_topk2048(NC_IDX_BUFFERS, uint r [[threadgroup_position_in_grid]],
                                  ushort t [[thread_index_in_threadgroup]], ushort nt [[threads_per_threadgroup]]) {
  uint row = a.first + r, n = a.p0 + row + 1;
  selected += row * 2048;
  if (n <= 2048) {
    for (uint i = t; i < n; i += nt) selected[i] = i;
    return;
  }
  scratch += size_t(r) * a.stride;
  uint sg = t / 32, lane = t % 32;
  device const uint* meta = scratch + 2 * a.width;
  device const uint* tokens = scratch + a.width + a.width / 2;
  bool compacted = meta[2] <= n / 2;
  if (compacted) {
    n = meta[2];
    scratch += a.width;
  }

  // Stripe the hot exponent bins across eight histograms. Decode uses
  // 32 SIMD groups per row, prefill uses eight. Scan bins high to low.
  threadgroup atomic_uint hist[8][256];
  threadgroup uint totals[8], cut, rank_left;
  if (!t) { cut = meta[0]; rank_left = meta[1]; }
  for (int shift = 16; shift >= 0; shift -= 8) {
    for (uint j = t / 256; j < 8; j += nt / 256)
      atomic_store_explicit(&hist[j][t % 256], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint prefix = cut, rank = rank_left, mask = 0xffffff00u << shift;
    for (uint i = t; i < n; i += nt) {
      uint z = scratch[i];
      if ((z & mask) == prefix)
        atomic_fetch_add_explicit(&hist[sg % 8][(z >> shift) & 255], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint bin = 255 - (t % 256), count = 0, before = 0;
    if (t < 256) {
      for (uint j = 0; j < 8; ++j)
        count += atomic_load_explicit(&hist[j][bin], memory_order_relaxed);
      uint total = simd_sum(count);
      before = simd_prefix_exclusive_sum(count);
      if (!lane) totals[sg] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 256) {
      for (uint j = 0; j < sg; ++j) before += totals[j];
      // rank is one-based. Equality at the upper boundary stays in this bin.
      if (before < rank && rank <= before + count) {
        cut = prefix | (bin << shift);
        rank_left = rank - before;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup uint greater[32], equal[32];
  uint lo = n * t / nt, hi = n * (t + 1) / nt;
  uint ng = 0, ne = 0;
  for (uint i = lo; i < hi; ++i) {
    ng += scratch[i] > cut;
    ne += scratch[i] == cut;
  }
  uint gsum = simd_sum(ng), esum = simd_sum(ne);
  if (!lane) { greater[sg] = gsum; equal[sg] = esum; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint go = simd_prefix_exclusive_sum(ng), eo = 2048 - rank_left + simd_prefix_exclusive_sum(ne);
  uint ga = lane < nt / 32 ? greater[lane] : 0;
  uint ea = lane < nt / 32 ? equal[lane] : 0;
  go += simd_shuffle(simd_prefix_exclusive_sum(ga), ushort(sg));
  eo += simd_shuffle(simd_prefix_exclusive_sum(ea), ushort(sg));
  for (uint i = lo; i < hi; ++i) {
    if (scratch[i] > cut) selected[go++] = compacted ? tokens[i] : i;
    else if (scratch[i] == cut && eo < 2048) selected[eo++] = compacted ? tokens[i] : i;
  }
}
#undef NC_IDX_BUFFERS

#define NC_ATTN_BUFFERS device const float* q [[buffer(0)]], device const uchar* K [[buffer(1)]], \
    device const uchar* V [[buffer(2)]], device const float* sk [[buffer(3)]], \
    device const float* sv [[buffer(4)]], device const uint* selected [[buffer(5)]], \
    device float* dst [[buffer(6)]], device const uint* pt [[buffer(7)]], constant NcDsaArgs& a [[buffer(8)]]

static inline float4 nc_load4(device const uchar* cache, device const float* scales,
                             uint token, uint d, uint fp8) {
  uint off = token * 256 + d;
  if (fp8) return nc_expand(((device const uchar4*)cache)[off / 4]) * scales[off / 128];
  return float4(((device const bfloat4*)cache)[off / 4]);
}

// E4M3FN in four parallel lanes. Handle the subnormal step explicitly
// and insert the sign bit after conversion (including negative zero).
static inline float4 nc_decode_fp8(uchar4 bytes) {
  uint4 x = uint4(bytes), m = x & 127u;
  uint4 bits = select((m + 960u) << 20, as_type<uint4>(float4(m) * (1.0f / 512)), m < 8u);
  return as_type<float4>(bits | ((x & 128u) << 24));
}

static inline void nc_decode_kv(device const uchar* cache, uint off, uint fp8, float2 scales,
                                ushort i, thread float4& lo, thread float4& hi) {
  if (fp8) {
    float2 scale = simd_shuffle(scales, i);
    lo = nc_decode_fp8(((device const uchar4*)cache)[off]) * scale.x;
    hi = nc_decode_fp8(((device const uchar4*)cache)[off + 32]) * scale.y;
  } else {
    lo = float4(((device const bfloat4*)cache)[off]);
    hi = float4(((device const bfloat4*)cache)[off + 32]);
  }
}

// Eight SIMD groups score up to 16 keys each for a pair of heads. Keep
// the original 16 logical splits: changing softmax boundaries changes BF16 results.
kernel void nc_dsa_decode(NC_ATTN_BUFFERS, uint3 g [[threadgroup_position_in_grid]],
                          ushort t [[thread_index_in_threadgroup]]) {
  const uint pos = a.p0 + g.x, n = min(pos + 1, 2048u), h = g.x * 16 + 2 * g.y;
  const uint begin = n * g.z / 16, count = n * (g.z + 1) / 16 - begin;
  const ushort sg = t / 32, l = t % 32, j = l % 16, head = l / 16;
  const uint offset = sg * 16, index = offset + j;
  threadgroup uint tokens[128];
  threadgroup float2 vscale[128];
  threadgroup float2 peaks[8];
  threadgroup float2 weights[2][128];
  uint token = begin + index;
  float2 ks = float2(1);
  if (!head && index < count) {
    if (pos >= 2048) token = selected[g.x * 2048 + token];
    token = nc_phys(pt, token);
    tokens[index] = token;
    if (a.fp8) {
      ks = ((device const float2*)sk)[token];
      vscale[index] = ((device const float2*)sv)[token];
    }
  }

  device const float4* qp = (device const float4*)(q + h * 256) + l;
  const float4 q00 = qp[0], q01 = qp[32], q10 = qp[64], q11 = qp[96];
  float score = -INFINITY;
  for (ushort i = 0; i < 16 && offset + i < count; ++i) {
    uint off = simd_shuffle(token, i) * 64 + l;
    float4 k0, k1;
    nc_decode_kv(K, off, a.fp8, ks, i, k0, k1);
    float d0 = simd_sum(dot(q00, k0) + dot(q01, k1));
    float d1 = simd_sum(dot(q10, k0) + dot(q11, k1));
    if (j == i) score = (head ? d1 : d0) / 16.0f;
  }

  // Only max is associative. Compute the previous running peak per key,
  // then apply both multipliers in original key order below.
  float peak = score;
  for (ushort step = 1; step < 16; step *= 2) {
    float prev = simd_shuffle(peak, ushort(j >= step ? l - step : l));
    peak = max(peak, prev);
  }
  float peak0 = simd_shuffle(peak, ushort(15)), peak1 = simd_shuffle(peak, ushort(31));
  if (!l) peaks[sg] = float2(peak0, peak1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float before = -INFINITY;
  for (ushort i = 0; i < sg; ++i) before = max(before, peaks[i][head]);
  float prev = simd_shuffle(peak, ushort(j ? l - 1 : l));
  if (index < count) {
    float mx = j ? max(before, prev) : before, next = max(mx, score);
    weights[head][index] = float2(exp(mx - next), exp(score - next));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float2 out = float2(0), den = float2(0);
  #pragma unroll 4
  for (uint i = 0; i < count; ++i) {
    uint s = tokens[i], off = s * 256 + t;
    float v = a.fp8 ? nc_unpack8(V[off]) * vscale[i][t / 128] : float(((device const bfloat*)V)[off]);
    float2 w0 = weights[0][i], w1 = weights[1][i];
    float2 keep = float2(w0.x, w1.x), p = float2(w0.y, w1.y);
    out = out * keep + v * p;
    den = den * keep + p;
  }
  device float* part = dst + (h * 16 + g.z) * 258;
  part[2 + t] = out.x;
  part[16 * 258 + 2 + t] = out.y;
  if (!t) {
    float2 mx = float2(-INFINITY);
    for (ushort i = 0; i < 8; ++i) mx = max(mx, peaks[i]);
    part[0] = mx.x;
    part[1] = den.x;
    part[16 * 258] = mx.y;
    part[16 * 258 + 1] = den.y;
  }
}

#include "nemochonk_quant.metal"

kernel void nc_dsa_merge(device const float* part [[buffer(0)]], device bfloat* frag [[buffer(1)]],
#ifdef NC_DSA_LORA_WO
                         device float* rows [[buffer(2)]],
#endif
                         uint2 g [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
  uint h = g.x * 16 + g.y;
  part += h * 16 * 258;
  float mx = -INFINITY, den = 0, val = 0;
  for (uint i = 0; i < 16; ++i) mx = max(mx, part[i * 258]);
  for (uint i = 0; i < 16; ++i) {
    float f = exp(part[i * 258] - mx);
    den += f * part[i * 258 + 1];
    val += f * part[i * 258 + 2 + t];
  }
  // Each SIMD group covers one aligned MX block. Preserve the merge rounding.
  const float v = float(bfloat(val / den));
#ifdef NC_DSA_LORA_WO
  // Preserve the same pre-MX activation as nc_dsa_prefill.
  rows[h * 256 + t] = v;
#endif
  float scale;
  uchar code;
  frag[frag_off(g.x, g.y * 256 + t, 4096)] = nc_quant_value(v, scale, code);
}

// Each lane starts with four words from one token. Pack the same
// dimension modulo four into a word, then transpose words across lane
// bits 1 and 2. The result is four tokens, each with four PV rows.
static inline uint4 nc_prefill_v_words(uint4 words, ushort l) {
  const uchar4 a = as_type<uchar4>(words.x), b = as_type<uchar4>(words.y);
  const uchar4 c = as_type<uchar4>(words.z), d = as_type<uchar4>(words.w);
  uint4 x = uint4(as_type<uint>(uchar4(a.x,b.x,c.x,d.x)),
                  as_type<uint>(uchar4(a.y,b.y,c.y,d.y)),
                  as_type<uint>(uchar4(a.z,b.z,c.z,d.z)),
                  as_type<uint>(uchar4(a.w,b.w,c.w,d.w)));
  const uint2 pair = simd_shuffle_xor((l & 2) ? x.xz : x.yw, 2);
  if (l & 2) x.xz = pair; else x.yw = pair;
  const uint2 halfpair = simd_shuffle_xor((l & 4) ? x.xy : x.zw, 4);
  if (l & 4) x.xy = halfpair; else x.zw = halfpair;
  return x;
}

static inline bfloat4 nc_prefill_expand(uint word, float scale, threadgroup const float* lut) {
  const uchar4 x = as_type<uchar4>(word);
  return bfloat4(float4(lut[x.x], lut[x.y], lut[x.z], lut[x.w]) * scale);
}

struct NcPrefillScratch {
  float4 scores[4][4][32]; // QK slice, head quartet, lane
  bfloat4 prob[4][32];
  float2 norm[16]; // previous output multiplier, running denominator
};

// One 16-head tile per query. Each of four SIMD groups computes 64
// dimensions of QK, exchanges scores, and owns two 32-wide PV fragments.
template<bool Sparse, bool FP8>
static inline void nc_dsa_prefill_row(device const float* q, device const uchar* K, device const uchar* V,
                                      device const float* sk, device const float* sv, device const uint* selected,
                                      device float* dst, device const uint* pt, constant NcDsaArgs& a, uint row, ushort sg, ushort l,
                                      threadgroup NcPrefillScratch& sh, threadgroup const float* lut) {
  const uint n = Sparse ? 2048u : a.p0 + row + 1;
  const ushort m0 = ((l >> 1) & 3) + 4 * (l >> 4), n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1);
  constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
#define LEFT op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>()
  auto q0 = LEFT; auto q1 = LEFT; auto p = LEFT;
#undef LEFT
  auto w = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
#define DEST op.template get_destination_cooperative_tensor<decltype(p), decltype(w), float>()
  auto cs = DEST; auto o0 = DEST; auto o1 = DEST;
#undef DEST
  for (int i = 0; i < 16; ++i) {
    uint h = m0 + 8 * ((i >> 2) & 1), d = sg * 64 + n0 + (i & 3) + 16 * (i >> 3);
    uint off = (row * 16 + h) * 256 + d;
    q0[i] = bfloat(q[off]); q1[i] = bfloat(q[off + 32]);
    o0[i] = 0; o1[i] = 0;
  }
  float mx = -INFINITY, den = 0;
  uint index = Sparse ? nc_phys(pt, selected[row * 2048 + l]) : nc_phys(pt, l);
  // Pipeline just the first K vector to bound live state across PV.
  uint4 firstK = uint4(0);
  if (Sparse && FP8)
    firstK = ((device const uint4*)K)[size_t(simd_shuffle(index, m0)) * 16 + sg * 4 + n0 / 4];
  for (uint j0 = 0; j0 < n; j0 += 32) {
    // Sparse rows always have 64 full tiles. Dense 32-token tiles lie inside one 256-token page.
    const uint pbase = Sparse ? 0u : nc_phys(pt, j0);
    const uint nextIndex = Sparse && j0 + 32 < n
        ? nc_phys(pt, selected[row * 2048 + j0 + 32 + l])
        : (j0 + 32 < n ? nc_phys(pt, j0 + 32) + l : 0u);
    // Both 32-wide fragments share a single 128-wide scale. Fetch one
    // scale pair per lane and shuffle it along with the token number.
    const uint group = index * 2 + (sg >> 1);
    const bool valid = FP8 && (Sparse || j0 + l < n);
    const float ks = valid ? sk[group] : 0.0f;
    const float vs = valid ? sv[group] : 0.0f;
    for (int i = 0; i < 16; ++i) cs[i] = 0;
    // The four lanes with the same m0 span a token's entire 64-byte
    // slice. Transpose four packed words across lane bits 0 and 3 so
    // each lane gets its n0 word for both halves of both QK fragments.
    uint4 packed[4];
    float scale[4];
    if (FP8) {
      #pragma unroll
      for (int b = 0; b < 4; ++b) {
        const ushort col = m0 + 8 * b;
        const uint token = Sparse ? simd_shuffle(index, col) : (pbase + col);
        scale[b] = simd_shuffle(ks, col);
        uint4 x = uint4(0);
        if (Sparse && b == 0) x = firstK;
        else if (Sparse || j0 + col < n)
          x = ((device const uint4*)K)[size_t(token) * 16 + sg * 4 + n0 / 4];
        const uint2 pair = simd_shuffle_xor((l & 1) ? x.xz : x.yw, 1);
        if (l & 1) x.xz = pair; else x.yw = pair;
        const uint2 halfpair = simd_shuffle_xor((l & 8) ? x.xy : x.zw, 8);
        if (l & 8) x.xy = halfpair; else x.zw = halfpair;
        packed[b] = x;
      }
    }
    if (Sparse && FP8 && j0 + 32 < n)
      firstK = ((device const uint4*)K)[size_t(simd_shuffle(nextIndex, m0)) * 16 + sg * 4 + n0 / 4];
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      #pragma unroll
      for (int b = 0; b < 4; ++b) {
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
          bfloat4 v = bfloat4(0);
          if (FP8) {
            v = nc_prefill_expand(packed[b][2 * c + u], scale[b], lut);
          } else {
            const ushort col = m0 + 8 * b;
            const uint token = Sparse ? simd_shuffle(index, col) : (pbase + col);
            const size_t off = size_t(token) * 256 + sg * 64 + c * 32 + n0 + 16 * u;
            if (Sparse || j0 + col < n) v = ((device const bfloat4*)K)[off / 4];
          }
          for (int e = 0; e < 4; ++e) w[u * 16 + b * 4 + e] = v[e];
        }
      }
      if (!c) op.run(q0, w, cs); else op.run(q1, w, cs);
    }
    // Stage the first sparse V vector across score exchange and softmax.
    uint4 firstV = uint4(0);
    if (Sparse && FP8) {
      const uint token = simd_shuffle(index, ushort(n0 + (m0 & 3)));
      firstV = ((device const uint4*)V)[size_t(token) * 16 + sg * 4 + (l >> 4)];
    }
    // The preceding probability barrier also retired all reads of scores.
    // Move the token-half bit from i to lane bit 4, giving each SIMD
    // group four complete heads and each lane four consecutive scores.
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      sh.scores[sg][2 * (i & 1) + (l >> 4)][(l & 15) + 16 * (i >> 1)] =
          float4(cs[4*i], cs[4*i+1], cs[4*i+2], cs[4*i+3]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 scores = (sh.scores[0][sg][l] + sh.scores[1][sg][l] +
                     sh.scores[2][sg][l] + sh.scores[3][sg][l]) / 16.0f;
    float next = mx;
    for (int e = 0; e < 4; ++e) {
      if (!Sparse && j0 + n0 + 16 * (l >> 4) + e >= n) scores[e] = -INFINITY;
      next = max(next, scores[e]);
    }
    next = max(next, simd_shuffle_xor(next, 16));
    next = max(next, simd_shuffle_xor(next, 1));
    next = max(next, simd_shuffle_xor(next, 8));
    const float keep = exp(mx - next);
    const float4 prob = exp(scores - next);
    sh.prob[sg][l] = bfloat4(prob);
    // Preserve the original eight serial additions before the XOR tree.
    float sum = 0;
    for (int e = 0; e < 4; ++e) sum += prob[e];
    // Upper lanes finish their lower partners' sums.
    sum = simd_shuffle_xor(sum, 16);
    for (int e = 0; e < 4; ++e) sum += prob[e];
    sum = simd_shuffle(sum, ushort(l | 16));
    sum += simd_shuffle_xor(sum, 1);
    sum += simd_shuffle_xor(sum, 8);
    den = den * keep + sum;
    mx = next;
    if (l < 16 && n0 == 0) sh.norm[4 * sg + (l >> 1)] = float2(keep, den);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const bfloat4 weights = sh.prob[2 * (i & 1) + (l >> 4)][(l & 15) + 16 * (i >> 1)];
      for (int e = 0; e < 4; ++e) p[4*i+e] = weights[e];
    }
    const float rescale0 = sh.norm[m0].x;
    const float rescale1 = sh.norm[m0 + 8].x;
    if (simd_any(rescale0 != 1.0f || rescale1 != 1.0f)) {
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float rescale = (i & 1) ? rescale1 : rescale0;
        for (int e = 0; e < 4; ++e) {
          o0[4*i+e] *= rescale;
          o1[4*i+e] *= rescale;
        }
      }
    }
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      #pragma unroll
      for (int u = 0; u < 2; ++u) {
        const uint d = sg * 64 + c * 32;
        if (FP8) {
          // Two lanes per token load its full 32-byte slice. Exchange
          // alternating words so each lane holds dimensions 8*b + [0,3]
          // or 8*b + [4,7] for all b, according to lane bit 4.
          const ushort part = m0 & 3, high = l >> 4;
          const ushort col = n0 + 16 * u + part;
          const uint token = Sparse ? simd_shuffle(index, col) : (pbase + col);
          uint4 x = uint4(0);
          if (Sparse && !c && !u) x = firstV;
          else if (Sparse || j0 + col < n)
            x = ((device const uint4*)V)[(size_t(token) * 256 + d) / 16 + high];
          const uint2 other = simd_shuffle_xor(high ? x.xz : x.yw, 16);
          const uint4 words = high ? uint4(other, x.yw) : uint4(x.xz, other);
          const uint4 tokens = nc_prefill_v_words(words, l);
          #pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float scale = simd_shuffle(vs, ushort(n0 + 16 * u + e));
            const bfloat4 values = nc_prefill_expand(tokens[e], scale, lut);
            for (int b = 0; b < 4; ++b) w[u * 16 + b * 4 + e] = values[b];
          }
        } else {
          for (int e = 0; e < 4; ++e) {
            const ushort col = n0 + 16 * u + e;
            const uint token = Sparse ? simd_shuffle(index, col) : (pbase + col);
            for (int b = 0; b < 4; ++b)
              w[u * 16 + b * 4 + e] = (Sparse || j0 + col < n)
                  ? ((device const bfloat*)V)[size_t(token) * 256 + d + m0 + 8 * b] : bfloat(0);
          }
        }
      }
      if (!c) op.run(p, w, o0); else op.run(p, w, o1);
    }
    index = nextIndex;
  }
  for (int i = 0; i < 16; ++i) {
    uint r = (i >> 2) & 1, d = sg * 64 + n0 + (i & 3) + 16 * (i >> 3);
    uint off = (row * 16 + m0 + 8 * r) * 256 + d;
    const float divisor = sh.norm[m0 + 8 * r].y;
    dst[off] = float(bfloat(o0[i] / divisor));
    dst[off + 32] = float(bfloat(o1[i] / divisor));
  }
}

kernel void nc_dsa_prefill(NC_ATTN_BUFFERS, uint row [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort l [[thread_index_in_simdgroup]]) {
  threadgroup NcPrefillScratch sh;
  // A chunk can straddle the top-k boundary. Specialize once per TG.
  const bool sparse = a.p0 + row >= 2048;
  // Amortize E4M3 expansion over all tiles in the row. Keep the same
  // FP32 scale multiply and BF16 rounding as nc_load4.
  threadgroup float lut[256];
  if (a.fp8) {
    const ushort t = sg * 32 + l;
    const float magnitude = nc_unpack8(uchar(t));
    lut[t] = magnitude;
    lut[t + 128] = -magnitude;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sparse) nc_dsa_prefill_row<true, true>(q, K, V, sk, sv, selected, dst, pt, a, row, sg, l, sh, lut);
    else nc_dsa_prefill_row<false, true>(q, K, V, sk, sv, selected, dst, pt, a, row, sg, l, sh, lut);
  } else {
    if (sparse) nc_dsa_prefill_row<true, false>(q, K, V, sk, sv, selected, dst, pt, a, row, sg, l, sh, lut);
    else nc_dsa_prefill_row<false, false>(q, K, V, sk, sv, selected, dst, pt, a, row, sg, l, sh, lut);
  }
}
#undef NC_ATTN_BUFFERS

// ---- Batched AR/MTP multi-lane DSA kernels (1-2 rows per lane, B <= 16) ----

kernel void nc_idx_key_store_lanes(device const float* ki [[buffer(0)]], device uchar* ki8 [[buffer(1)]],
                                   device float* ks [[buffer(2)]], device const uint* pt [[buffer(3)]],
                                   constant NcDsaLanesArgs& a [[buffer(4)]],
                                   uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
  if (row >= a.B) return;
  const uint phys = nc_phys(pt + size_t(a.lanes[row].lane_id) * NC_MAX_PAGES, a.lanes[row].pos);
  nc_quant128(ki + row * 128, ki8, ks, phys, lane);
}

kernel void nc_idx_fp8_quant_store_lanes(device const float* qi [[buffer(0)]], device const float* ki [[buffer(1)]],
                                         device uchar* qi8 [[buffer(2)]], device uchar* ki8 [[buffer(3)]],
                                         device float* qs [[buffer(4)]], device float* ks [[buffer(5)]],
                                         device const uint* pt [[buffer(6)]], constant NcDsaLanesArgs& a [[buffer(7)]],
                                         uint row [[threadgroup_position_in_grid]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
  if (row >= a.B) return;
  for (uint h = 4 * row; h < 4 * row + 4; ++h) nc_quant128(qi + h * 128, qi8, qs, h, lane);
  const uint phys = nc_phys(pt + size_t(a.lanes[row].lane_id) * NC_MAX_PAGES, a.lanes[row].pos);
  nc_quant128(ki + row * 128, ki8, ks, phys, lane);
}

kernel void nc_kv_store_fp8_lanes(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                                  device uchar* K [[buffer(2)]], device uchar* V [[buffer(3)]],
                                  device float* sk [[buffer(4)]], device float* sv [[buffer(5)]],
                                  device const uint* pt [[buffer(6)]], constant NcDsaLanesArgs& a [[buffer(7)]],
                                  uint2 g [[threadgroup_position_in_grid]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
  if (g.x >= a.B) return;
  const uint half_idx = g.y & 1;
  const uint src_i = g.x * 2 + half_idx;
  const uint phys = nc_phys(pt + size_t(a.lanes[g.x].lane_id) * NC_MAX_PAGES, a.lanes[g.x].pos);
  const uint dst_i = phys * 2 + half_idx;
  nc_quant128((g.y < 2 ? k : v) + src_i * 128, g.y < 2 ? K : V, g.y < 2 ? sk : sv, dst_i, lane);
}

kernel void nc_kv_store_bf16_lanes(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                                   device bfloat* K [[buffer(2)]], device bfloat* V [[buffer(3)]],
                                   device const uint* pt [[buffer(4)]], constant NcDsaLanesArgs& a [[buffer(5)]],
                                   uint row [[threadgroup_position_in_grid]],
                                   ushort t [[thread_index_in_threadgroup]]) {
  if (row >= a.B) return;
  const uint p = nc_phys(pt + size_t(a.lanes[row].lane_id) * NC_MAX_PAGES, a.lanes[row].pos);
  const size_t phys = size_t(p) * 256 + t;
  const size_t src = size_t(row) * 256 + t;
  K[phys] = bfloat(k[src]);
  V[phys] = bfloat(v[src]);
}

#define NC_IDX_LANES_BUFFERS device const uchar4* q [[buffer(0)]], device const uchar4* k [[buffer(1)]], \
    device const float* qs [[buffer(2)]], device const float* ks [[buffer(3)]], \
    device const float* wi [[buffer(4)]], device uint* selected [[buffer(5)]], \
    device uint* scratch [[buffer(6)]], device const uint* pt [[buffer(7)]], constant NcDsaLanesArgs& a [[buffer(8)]]

// Up to four consecutive rows sharing a page table form one 16x32
// matrix product (four heads per row). Every SIMD group directly reads
// a 32-key panel. Unrelated requests never share key addresses.
kernel void nc_idx_scores_mpp_lanes(NC_IDX_LANES_BUFFERS, uint2 g [[threadgroup_position_in_grid]],
                                    ushort t [[thread_index_in_threadgroup]]) {
  const uint r0 = g.y, id = a.lanes[r0].lane_id;
  if (r0 % 4 && a.lanes[r0-1].lane_id == id) return;
  uint end = r0 + 1, last = a.lanes[r0].pos;
  while (end < a.B && end % 4 && a.lanes[end].lane_id == id) {
    last = max(last, a.lanes[end].pos);
    ++end;
  }
  const uint base = 128*g.x + 32*(t/32);
  if (base > last || last < 2048) return;
  const uint p = nc_phys(pt + size_t(id)*NC_MAX_PAGES, base);
  const ushort l = t % 32, m0 = ((l >> 1) & 3) + 4 * (l >> 4);
  const ushort n0 = 4 * (l & 1) + 8 * ((l >> 3) & 1);
  constexpr auto desc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<decltype(left), decltype(right), float>();
  for (int i = 0; i < 16; ++i) acc[i] = 0;
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    for (int u = 0; u < 2; ++u) {
      uint d = c * 8 + n0 / 4 + 4 * u;
      for (int b = 0; b < 4; ++b) {
        uint j = m0 + 8 * b;
        float4 v = base+j <= last ? nc_expand(k[size_t(p+j)*32+d]) : float4(0);
        for (int e = 0; e < 4; ++e) right[16*u + 4*b + e] = bfloat(v[e]);
        if (b < 2) {
          uint h = 4*r0+j;
          float4 x = h < 4*end ? nc_expand(q[h*32+d]) : float4(0);
          for (int e = 0; e < 4; ++e) left[8*u + 4*b + e] = bfloat(x[e]);
        }
      }
    }
    op.run(left, right, acc);
  }
  for (int i = 0; i < 4; ++i) {
    uint h = 4*r0 + m0 + 8*(i&1), r = h/4;
    uint j = n0 + 16*(i>>1);
    float4 v = float4(acc[4*i],acc[4*i+1],acc[4*i+2],acc[4*i+3]), scale;
    for (int e = 0; e < 4; ++e) scale[e] = base+j+e <= last ? ks[p+j+e] : 0;
    float4 val = max(v*scale,float4(0)) * (r < end ? nc_idx_weight(wi[h],qs[h]) : 0);
    float4 score = float4(0);
    for (ushort b = 0; b < 4; ++b) score += simd_shuffle(val, ushort((l & ~6u) | (b << 1)));
    uint s = base+j+(h&3);
    if (r < end && a.lanes[r].pos >= max(2048u,s))
      scratch[size_t(r)*a.stride+s] = nc_idx_bits(score[h&3]);
  }
}



kernel void nc_idx_scores_small_lanes(NC_IDX_LANES_BUFFERS, uint2 g [[threadgroup_position_in_grid]],
                                      ushort t [[thread_index_in_threadgroup]]) {
  const uint b = g.y;
  if (b >= a.B) return;
  const uint pos = a.lanes[b].pos;
  const uint s = g.x * 8 + t / 32, lane = t % 32;
  if (pos < 2048 || s > pos) return;
  const uint phys = nc_phys(pt + size_t(a.lanes[b].lane_id) * NC_MAX_PAGES, s);
  const float4 key = nc_expand(k[size_t(phys) * 32 + lane]);
  const float scale = ks[phys];
  float score = 0;
  for (uint h = b * 4; h < b * 4 + 4; ++h)
    score = nc_idx_accumulate(score, nc_expand(q[h * 32 + lane]), key, scale, nc_idx_weight(wi[h], qs[h]));
  if (!lane) scratch[size_t(b) * a.stride + s] = nc_idx_bits(score);
}

kernel void nc_idx_scores_four_lanes(NC_IDX_LANES_BUFFERS, uint2 g [[threadgroup_position_in_grid]],
                                      ushort t [[thread_index_in_threadgroup]]) {
  const uint b = g.y;
  if (b >= a.B) return;
  const uint pos = a.lanes[b].pos;
  const uint first = g.x * 32 + (t / 32) * 4, lane = t % 32;
  if (pos < 2048 || first > pos) return;
  // Four consecutive keys never cross a 256-token page boundary.
  const uint phys = nc_phys(pt + size_t(a.lanes[b].lane_id) * NC_MAX_PAGES, first);
  float4 query[4];
  float weight[4];
  #pragma unroll
  for (uint h = 0; h < 4; ++h) {
    query[h] = nc_expand(q[(b * 4 + h) * 32 + lane]);
    weight[h] = nc_idx_weight(wi[b * 4 + h], qs[b * 4 + h]);
  }
  #pragma unroll
  for (uint j = 0; j < 4; ++j) {
    if (first + j > pos) break;
    const float4 key = nc_expand(k[size_t(phys + j) * 32 + lane]);
    const float scale = ks[phys + j];
    float score = 0;
    #pragma unroll
    for (uint h = 0; h < 4; ++h)
      score = nc_idx_accumulate(score, query[h], key, scale, weight[h]);
    if (!lane) scratch[size_t(b) * a.stride + first + j] = nc_idx_bits(score);
  }
}

// Adjacent verification rows on the same lane read the same keys.
// Keep the two causal limits separate, including at the dense/sparse boundary.
kernel void nc_idx_scores_pair_lanes(NC_IDX_LANES_BUFFERS, uint2 g [[threadgroup_position_in_grid]],
                                      ushort t [[thread_index_in_threadgroup]]) {
  const uint b = g.y * 2;
  const uint first = g.x * 32 + (t / 32) * 4, lane = t % 32;
  const uint last = a.lanes[b + 1].pos;
  if (last < 2048 || first > last) return;
  const uint phys = nc_phys(pt + size_t(a.lanes[b].lane_id) * NC_MAX_PAGES, first);
  float4 query[8];
  float weight[8];
  #pragma unroll
  for (uint h = 0; h < 8; ++h) {
    query[h] = nc_expand(q[(b * 4 + h) * 32 + lane]);
    weight[h] = nc_idx_weight(wi[b * 4 + h], qs[b * 4 + h]);
  }
  #pragma unroll
  for (uint j = 0; j < 4; ++j) {
    if (first + j > last) break;
    const float4 key = nc_expand(k[size_t(phys + j) * 32 + lane]);
    const float scale = ks[phys + j];
    #pragma unroll
    for (uint r = 0; r < 2; ++r) {
      const uint pos = a.lanes[b + r].pos;
      if (pos < 2048 || first + j > pos) continue;
      float score = 0;
      #pragma unroll
      for (uint h = 4*r; h < 4*r + 4; ++h)
        score = nc_idx_accumulate(score, query[h], key, scale, weight[h]);
      if (!lane) scratch[size_t(b + r) * a.stride + first + j] = nc_idx_bits(score);
    }
  }
}

kernel void nc_idx_hist_lanes(NC_IDX_LANES_BUFFERS, uint2 g [[threadgroup_position_in_grid]],
                              ushort t [[thread_index_in_threadgroup]]) {
  if (g.y >= a.B) return;
  const uint n = a.lanes[g.y].pos + 1, sg = t / 32, lane = t % 32;
  if (n <= 2048) return;
  scratch += size_t(g.y) * a.stride;
  threadgroup atomic_uint hist[8][256];
  threadgroup uint totals[8];
  for (uint j = 0; j < 8; ++j) atomic_store_explicit(&hist[j][t], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint lo = n * g.x / a.parts, hi = n * (g.x + 1) / a.parts;
  for (uint i = lo + sg * 32; i < hi; i += 256) {
    uint bin = i + lane < hi ? scratch[i + lane] >> 24 : 256u;
    uint common = simd_shuffle(bin, ushort(0));
    uint votes = simd_sum(uint(bin == common));
    if (!lane) atomic_fetch_add_explicit(&hist[sg][common], votes, memory_order_relaxed);
    if (bin != common && bin < 256)
      atomic_fetch_add_explicit(&hist[sg][bin], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint count = 0;
  for (uint j = 0; j < 8; ++j) count += atomic_load_explicit(&hist[j][255-t], memory_order_relaxed);
  uint sum = simd_sum(count);
  if (!lane) totals[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  count = count + simd_prefix_exclusive_sum(count);
  for (uint j = 0; j < sg; ++j) count += totals[j];
  scratch[2 * a.width + 3 + a.parts + 256 * g.x + t] = count;
}

kernel void nc_idx_cut_lanes(NC_IDX_LANES_BUFFERS, uint r [[threadgroup_position_in_grid]],
                             ushort t [[thread_index_in_threadgroup]]) {
  if (r >= a.B || a.lanes[r].pos < 2048) return;
  device uint* meta = scratch + size_t(r) * a.stride + 2 * a.width;
  device uint* partial = meta + 3 + a.parts;
  uint count = 0;
  for (uint p = 0; p < a.parts; ++p) count += partial[p * 256 + t];
  threadgroup uint counts[256];
  counts[t] = count;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = t ? counts[t-1] : 0;
  if (before < 2048 && count >= 2048) {
    meta[0] = (255u - t) << 24;
    meta[1] = 2048 - before;
    meta[2] = count;
    uint offset = 0;
    for (uint p = 0; p < a.parts; ++p) {
      meta[3+p] = offset;
      offset += partial[p * 256 + t];
    }
  }
}

kernel void nc_idx_compact_lanes(NC_IDX_LANES_BUFFERS, uint2 g [[threadgroup_position_in_grid]],
                                 ushort t [[thread_index_in_threadgroup]]) {
  if (g.y >= a.B) return;
  const uint n = a.lanes[g.y].pos + 1, sg = t / 32, lane = t % 32;
  if (n <= 2048) return;
  scratch += size_t(g.y) * a.stride;
  device const uint* meta = scratch + 2 * a.width;
  if (meta[2] > n / 2) return;
  const uint cut = meta[0], lo = n * g.x / a.parts, hi = n * (g.x + 1) / a.parts;
  uint offset = meta[3+g.x];
  threadgroup uint totals[8];
  for (uint tile = lo; tile < hi; tile += 256 * NC_IDX_ITEMS) {
    uint start = tile + sg * 32 * NC_IDX_ITEMS + lane;
    uint values[NC_IDX_ITEMS], count = 0;
    #pragma unroll
    for (uint j = 0; j < NC_IDX_ITEMS; ++j) {
      uint s = start + 32 * j;
      values[j] = s < hi ? scratch[s] : 0;
      count += s < hi && values[j] >= cut;
    }
    uint sum = simd_sum(count);
    if (!lane) totals[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint dst = offset;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
      uint size = totals[j];
      if (j < sg) dst += size;
      offset += size;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint j = 0; j < NC_IDX_ITEMS; ++j) {
      uint s = start + 32 * j, z = values[j];
      uint keep = s < hi && z >= cut;
      uint index = dst + simd_prefix_exclusive_sum(keep);
      if (keep) {
        scratch[a.width + index] = z;
        scratch[a.width + a.width / 2 + index] = s;
      }
      dst += simd_sum(keep);
    }
  }
}

kernel void nc_idx_score_topk2048_lanes(NC_IDX_LANES_BUFFERS, uint r [[threadgroup_position_in_grid]],
                                        ushort t [[thread_index_in_threadgroup]], ushort nt [[threads_per_threadgroup]]) {
  if (r >= a.B) return;
  uint n = a.lanes[r].pos + 1;
  selected += r * 2048;
  if (n <= 2048) {
    for (uint i = t; i < n; i += nt) selected[i] = i;
    return;
  }
  scratch += size_t(r) * a.stride;
  uint sg = t / 32, lane = t % 32;
  device const uint* meta = scratch + 2 * a.width;
  device const uint* tokens = scratch + a.width + a.width / 2;
  bool compacted = meta[2] <= n / 2;
  if (compacted) {
    n = meta[2];
    scratch += a.width;
  }
  threadgroup atomic_uint hist[8][256];
  threadgroup uint totals[8], cut, rank_left;
  if (!t) { cut = meta[0]; rank_left = meta[1]; }
  for (int shift = 16; shift >= 0; shift -= 8) {
    for (uint j = t / 256; j < 8; j += nt / 256)
      atomic_store_explicit(&hist[j][t % 256], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint prefix = cut, rank = rank_left, mask = 0xffffff00u << shift;
    for (uint i = t; i < n; i += nt) {
      uint z = scratch[i];
      if ((z & mask) == prefix)
        atomic_fetch_add_explicit(&hist[sg % 8][(z >> shift) & 255], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint bin = 255 - (t % 256), count = 0, before = 0;
    if (t < 256) {
      for (uint j = 0; j < 8; ++j)
        count += atomic_load_explicit(&hist[j][bin], memory_order_relaxed);
      uint total = simd_sum(count);
      before = simd_prefix_exclusive_sum(count);
      if (!lane) totals[sg] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 256) {
      for (uint j = 0; j < sg; ++j) before += totals[j];
      if (before < rank && rank <= before + count) {
        cut = prefix | (bin << shift);
        rank_left = rank - before;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup uint greater[32], equal[32];
  uint lo = n * t / nt, hi = n * (t + 1) / nt;
  uint ng = 0, ne = 0;
  for (uint i = lo; i < hi; ++i) {
    ng += scratch[i] > cut;
    ne += scratch[i] == cut;
  }
  uint gsum = simd_sum(ng), esum = simd_sum(ne);
  if (!lane) { greater[sg] = gsum; equal[sg] = esum; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint go = simd_prefix_exclusive_sum(ng), eo = 2048 - rank_left + simd_prefix_exclusive_sum(ne);
  uint ga = lane < nt / 32 ? greater[lane] : 0;
  uint ea = lane < nt / 32 ? equal[lane] : 0;
  go += simd_shuffle(simd_prefix_exclusive_sum(ga), ushort(sg));
  eo += simd_shuffle(simd_prefix_exclusive_sum(ea), ushort(sg));
  for (uint i = lo; i < hi; ++i) {
    if (scratch[i] > cut) selected[go++] = compacted ? tokens[i] : i;
    else if (scratch[i] == cut && eo < 2048) selected[eo++] = compacted ? tokens[i] : i;
  }
}
#undef NC_IDX_LANES_BUFFERS

kernel void nc_dsa_decode_lanes(device const float* q [[buffer(0)]], device const uchar* K [[buffer(1)]],
                                device const uchar* V [[buffer(2)]], device const float* sk [[buffer(3)]],
                                device const float* sv [[buffer(4)]], device const uint* selected [[buffer(5)]],
                                device float* dst [[buffer(6)]], device const uint* pt [[buffer(7)]],
                                constant NcDsaLanesArgs& a [[buffer(8)]],
                                uint3 g [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
  const uint b = g.x;
  if (b >= a.B) return;
  const uint pos = a.lanes[b].pos;
  device const uint* lpt = pt + size_t(a.lanes[b].lane_id) * NC_MAX_PAGES;
  const uint n = min(pos + 1, 2048u), h = b * 16 + 2 * g.y;
  const uint begin = n * g.z / 16, count = n * (g.z + 1) / 16 - begin;
  const ushort sg = t / 32, l = t % 32, j = l % 16, head = l / 16;
  const uint offset = sg * 16, index = offset + j;
  threadgroup uint tokens[128];
  threadgroup float2 vscale[128];
  threadgroup float2 peaks[8];
  threadgroup float2 weights[2][128];
  uint token = begin + index;
  float2 ks = float2(1);
  if (!head && index < count) {
    if (pos >= 2048) token = selected[b * 2048 + token];
    token = nc_phys(lpt, token);
    tokens[index] = token;
    if (a.fp8) {
      ks = ((device const float2*)sk)[token];
      vscale[index] = ((device const float2*)sv)[token];
    }
  }

  device const float4* qp = (device const float4*)(q + h * 256) + l;
  const float4 q00 = qp[0], q01 = qp[32], q10 = qp[64], q11 = qp[96];
  float score = -INFINITY;
  for (ushort i = 0; i < 16 && offset + i < count; ++i) {
    size_t off = size_t(simd_shuffle(token, i)) * 64 + l;
    float4 k0, k1;
    nc_decode_kv(K, uint(off), a.fp8, ks, i, k0, k1);
    float d0 = simd_sum(dot(q00, k0) + dot(q01, k1));
    float d1 = simd_sum(dot(q10, k0) + dot(q11, k1));
    if (j == i) score = (head ? d1 : d0) / 16.0f;
  }

  float peak = score;
  for (ushort step = 1; step < 16; step *= 2) {
    float prev = simd_shuffle(peak, ushort(j >= step ? l - step : l));
    peak = max(peak, prev);
  }
  float peak0 = simd_shuffle(peak, ushort(15)), peak1 = simd_shuffle(peak, ushort(31));
  if (!l) peaks[sg] = float2(peak0, peak1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float before = -INFINITY;
  for (ushort i = 0; i < sg; ++i) before = max(before, peaks[i][head]);
  float prev = simd_shuffle(peak, ushort(j ? l - 1 : l));
  if (index < count) {
    float mx = j ? max(before, prev) : before, next = max(mx, score);
    weights[head][index] = float2(exp(mx - next), exp(score - next));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float2 out = float2(0), den = float2(0);
  #pragma unroll 4
  for (uint i = 0; i < count; ++i) {
    size_t off = size_t(tokens[i]) * 256 + t;
    float v = a.fp8 ? nc_unpack8(V[off]) * vscale[i][t / 128] : float(((device const bfloat*)V)[off]);
    float2 w0 = weights[0][i], w1 = weights[1][i];
    float2 keep = float2(w0.x, w1.x), p = float2(w0.y, w1.y);
    out = out * keep + v * p;
    den = den * keep + p;
  }
  device float* part = dst + (h * 16 + g.z) * 258;
  part[2 + t] = out.x;
  part[16 * 258 + 2 + t] = out.y;
  if (!t) {
    float2 mx = float2(-INFINITY);
    for (ushort i = 0; i < 8; ++i) mx = max(mx, peaks[i]);
    part[0] = mx.x;
    part[1] = den.x;
    part[16 * 258] = mx.y;
    part[16 * 258 + 1] = den.y;
  }
}
