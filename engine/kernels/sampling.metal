// Shared bit-exact GPU sampling helpers (threadgroup sum, radix float keys, Gumbel draw,
// min_p / top_k / top_p truncation cutoff, and GPU OPMK bitmask + logprobs kernel)
// included by hy4.metal / inkling2.metal and compiled standalone by engine/core/gpu_sample.h.
// Math and reduction order are intentionally fixed so decode, verify, and speculation stay bit-identical.
#ifdef DANK_SAMPLING_STANDALONE
#include <metal_stdlib>
using namespace metal;
#endif
#include "common.metal"

static inline uint fkey(float f) {
  if (isnan(f)) return 0u;
  if (f == 0.0f) return 0x80000000u;  // Treat signed zeros as one tie.
  const uint u = as_type<uint>(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static inline float fkey_inv(uint k) {
  return as_type<float>((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

static inline uint hmix(uint x) {
  x ^= x >> 16; x *= 0x7feb352du;
  x ^= x >> 15; x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

// Deterministic Gumbel noise fixed by (seed, position, token): exact categorical sampling at temperature T.
static inline float gumbel(uint s0, uint s1, uint pos, uint t) {
  const uint h = hmix(hmix(hmix(s0 ^ 0x9E3779B9u) ^ s1) ^ hmix(pos * 0x85EBCA6Bu + 0x27d4eb2fu) ^ (t * 0xC2B2AE35u));
  // 23 bits: x + 0.5 is exact in f32, so u stays strictly inside (0, 1) (24 bits rounded 2^24 - 0.5 up to 1.0 -> +inf).
  const float u = (float(h >> 9) + 0.5f) * (1.0f / 8388608.0f);
  return -log(-log(u));
}

// Weights in [0,1] fit one uint at 2^31 resolution. Even UINT_MAX
// contributions fit the two-word sum. The barrier before the scan completes all carries.
constant float TOP_P_SCALE = 2147483648.0f;
constant uint TOP_P_WORDS = 2 * 256;
static inline void top_p_add(threadgroup atomic_uint* hist, uint b, uint weight) {
  const uint old = atomic_fetch_add_explicit(&hist[b], weight, memory_order_relaxed);
  if (old + weight < old)
    atomic_fetch_add_explicit(&hist[256 + b], 1u, memory_order_relaxed);
}

static inline ulong top_p_mass(threadgroup atomic_uint* hist, uint b) {
  const ulong hi = atomic_load_explicit(&hist[256 + b], memory_order_relaxed);
  return (hi << 32) | atomic_load_explicit(&hist[b], memory_order_relaxed);
}

// Select a prefix in descending (ordered float key, complemented token ID)
// order. Count tokens for top-k, or sum fixed-point mass for top-p. Walk
// all four value bytes before breaking a boundary tie by ascending ID.
struct TopKCut {
  float value;
  uint last_id;
};

static inline bool in_top_k(float v, uint id, TopKCut cut) {
  return isfinite(v) && (v > cut.value || (v == cut.value && id <= cut.last_id));
}

static inline bool mask_ok(device const uint* mask, uint use_mask, uint i) {
  return !use_mask || (((mask[i >> 5] >> (i & 31u)) & 1u) != 0u);
}

// ceil(total * p) without rounding a large total through float. The 24-bit
// mantissa product is split so a total of up to 2^63 fits throughout.
static inline ulong nucleus_target(ulong total, float p) {
  if (!total) return 0ul;
  const uint bits = as_type<uint>(p);
  const ulong mantissa = (bits & 0x7fffffu) | 0x800000u;
  const uint shift = 126u - (bits >> 23);
  if (shift >= 63u) return 1ul;
  const ulong rounded = (total >> 24) * mantissa +
                        (((total & 0xfffffful) * mantissa + 0xfffffful) >> 24);
  return ((rounded - 1ul) >> shift) + 1ul;
}

static inline TopKCut radix_cut(device const float* r, device const uint* mask, uint use_mask,
                               uint N, float scale, TopKCut support, float peak, float p, uint k,
                               threadgroup atomic_uint* hist, threadgroup uint* state,
                               ushort tid, ushort ntg) {
  const bool weighted = p > 0.0f;
  uint prefix = 0u, prefix_mask = 0u, value_key = 0u;
  ulong need = k;
  for (int shift = 56; shift >= 0; shift -= 8) {
    const bool by_id = shift < 32;
    const uint bit = uint(shift) & 31u;
    for (uint j = tid; j < TOP_P_WORDS; j += ntg)
      atomic_store_explicit(&hist[j], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < N; i += ntg) {
      if (!mask_ok(mask, use_mask, i)) continue;
      const float v = r[i] * scale;
      if (!in_top_k(v, i, support)) continue;
      const uint key = fkey(v);
      if (by_id && key != value_key) continue;
      const uint part = by_id ? ~i : key;
      if ((part & prefix_mask) != prefix) continue;
      const uint weight = weighted ? uint(exp(v - peak) * TOP_P_SCALE + 0.5f) : 1u;
      if (weight) top_p_add(hist, (part >> bit) & 255u, weight);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      if (weighted && shift == 56) {
        ulong total = 0ul;
        for (uint b = 0; b < 256u; ++b) total += top_p_mass(hist, b);
        need = nucleus_target(total, p);
      }
      state[0] = 0u;
      state[1] = 0u;
      for (int b = 255; b >= 0 && need; --b) {
        const ulong mass = top_p_mass(hist, uint(b));
        if (mass >= need) {
          state[0] = prefix | (uint(b) << bit);
          state[1] = (mass == need) ? 2u : 1u;
          break;
        }
        need -= mass;
      }
      // The histogram is dead until the next pass. Broadcast the residual
      // in its first two words so native callers only need state[2].
      atomic_store_explicit(&hist[0], uint(need), memory_order_relaxed);
      atomic_store_explicit(&hist[1], uint(need >> 32), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix = state[0];
    const uint status = state[1];
    need = (ulong(atomic_load_explicit(&hist[1], memory_order_relaxed)) << 32) |
           atomic_load_explicit(&hist[0], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!status) return support;  // fewer than k eligible tokens
    prefix_mask |= 255u << bit;
    if (shift == 32) {
      value_key = prefix;
      if (status == 2u) {
        const float value = fkey_inv(value_key);
        return TopKCut{value, value == support.value ? support.last_id : 0xFFFFFFFFu};
      }
      prefix = prefix_mask = 0u;
    }
  }
  return TopKCut{fkey_inv(value_key), ~prefix};
}

static inline TopKCut trunc_cut(device const float* r, device const uint* mask, uint use_mask,
                               uint N, float it, float peak, float lmin, float top_p, uint top_k,
                               threadgroup atomic_uint* hist, threadgroup uint* state,
                               ushort tid, ushort ntg) {
  TopKCut cut = {peak + lmin, 0xFFFFFFFFu};
  if (top_k && top_k < N)
    cut = radix_cut(r, mask, use_mask, N, it, cut, peak, 0.0f, top_k, hist, state, tid, ntg);
  if (top_p > 0.0f && top_p < 1.0f)
    cut = radix_cut(r, mask, use_mask, N, it, cut, peak, top_p, 0u, hist, state, tid, ntg);
  return cut;
}

// Native rows use the same finite support for truncation and confidence.
// Each SIMD group writes one maximum. All threads read the same peak.
static inline float sampling_peak(device const float* r, uint N, float scale,
                                  threadgroup float* bm, ushort tid, ushort ntg) {
  float v = -INFINITY;
  for (uint i = tid; i < N; i += ntg) {
    const float l = r[i] * scale;
    if (isfinite(l)) v = max(v, l);
  }
  v = simd_max(v);
  if ((tid & 31u) == 0u) bm[tid / 32] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float peak = bm[0];
  for (uint s = 1; s < ntg / 32; ++s) peak = max(peak, bm[s]);
  return peak;
}

#ifdef DANK_SAMPLING_STANDALONE

struct DankSampleArgs {
  uint V;              // valid vocab size
  uint use_mask;       // 1: apply bitmask[i >> 5] & (1u << (i & 31))
  uint want_lp;        // 1: compute chosen_lp + top n_top logprobs
  uint n_top;          // 0..20
  float temp;          // <= 0: greedy
  float top_p;         // (0, 1)
  uint top_k;          // > 0
  float min_p;         // > 0
  uint s0, s1;         // seed lo/hi
  uint pos;            // token position
  uint selected;       // < V: logprobs for the token already sampled by the model
#if !defined(DANK_SAMPLING_ROWS) && !defined(DANK_EXACT_ROWS)
  uint logits_stride;  // float stride between rows (0 for single row)
  uint mask_words;     // uint32 stride between row masks (0 for single row)
#endif
};

struct DankSampleOut {
  uint chosen;
  float chosen_lp;
  uint n_top;
  uint _pad;
  uint top_ids[24];
  float top_lps[24];
};

#ifdef DANK_SAMPLING_ROWS
// With full support, argmax needs no normalization. Distribute the exact
// same seeded draws over groups and use the smallest token ID on ties.
struct SamplePart { float value; uint id; };
inline SamplePart sample_reduce(SamplePart v, threadgroup SamplePart* tmp, ushort tid, ushort ntg) {
  const ushort lane = tid & 31;
  float high = simd_max(v.value);
  uint winner = simd_min(v.value == high ? v.id : 0xffffffffu);
  if (lane == 0) tmp[tid >> 5] = SamplePart{high, winner};
  threadgroup_barrier(mem_flags::mem_threadgroup);
  SamplePart group = lane < ntg / 32 ? tmp[lane] : SamplePart{-INFINITY, 0xffffffffu};
  high = simd_max(group.value);
  winner = simd_min(group.value == high ? group.id : 0xffffffffu);
  return SamplePart{high, winner};
}

kernel void dank_sample_parts(device const float* logits [[buffer(0)]], device SamplePart* partial [[buffer(1)]],
                              constant DankSampleArgs* rows [[buffer(2)]], constant uint& parts [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                              ushort2 shape [[threads_per_threadgroup]]) {
  threadgroup SamplePart tmp[32];
  constant DankSampleArgs& a = rows[tg.y];
  device const float* r = logits + size_t(tg.y) * a.V;
  const bool sample = a.temp > 0.0f;
  const float it = sample ? 1.0f / a.temp : 1.0f;
  SamplePart best{-INFINITY, 0xffffffffu};
  for (uint i = tg.x * shape.x + tid; i < a.V; i += parts * shape.x) {
    const float val = r[i];
    if (!isfinite(val)) continue;
    const float ls = val * it;
    if (ls == INFINITY) { best = SamplePart{INFINITY, 0xffffffffu}; break; }
    if (!isfinite(ls)) continue;
    const float g = sample ? ls + gumbel(a.s0, a.s1, a.pos, i) : val;
    if (g > best.value) best = SamplePart{g, i};
  }
  SamplePart p = sample_reduce(best, tmp, tid, shape.x);
  if (!tid) partial[tg.y * parts + tg.x] = p;
}

kernel void dank_sample_merge(device const SamplePart* partial [[buffer(0)]], device uint* choices [[buffer(1)]],
                              constant uint& parts [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]], ushort ntg [[threads_per_threadgroup]]) {
  threadgroup SamplePart tmp[32];
  SamplePart v = tid < parts ? partial[row * parts + tid] : SamplePart{-INFINITY, 0xffffffffu};
  SamplePart p = sample_reduce(v, tmp, tid, ntg);
  if (!tid) choices[row] = p.id;
}

// Unconstrained server verification. One threadgroup per independently
// seeded row, preserving the scalar GPU sampler's math and tie breaking.
kernel void dank_sample_rows(device const float* logits [[buffer(0)]],
                             device uint* choices [[buffer(1)]],
                             constant DankSampleArgs* rows [[buffer(2)]],
                             uint row [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]]) {
  const DankSampleArgs a = rows[row];
  device const float* r = logits + size_t(row) * a.V;
  device const uint* mask = nullptr;
#elif defined(DANK_EXACT_ROWS)
kernel void dank_sample_exact_rows(device const float* logits [[buffer(0)]],
                                   device const uint* masks [[buffer(1)]],
                                   device DankSampleOut* results [[buffer(2)]],
                                   constant DankSampleArgs* rows [[buffer(3)]],
                                   uint row [[threadgroup_position_in_grid]],
                                   ushort tid [[thread_index_in_threadgroup]]) {
  const DankSampleArgs a = rows[row];
  device const float* r = logits + size_t(row) * a.V;
  device const uint* mask = masks + size_t(row) * ((a.V + 31) / 32);
  device DankSampleOut* out = results + row;
#else
// One threadgroup (1024 threads) per row: GPU masked sampler + exact logprobs / top-K logprobs.
// Eliminates the 800 KB logits memcpy and 200k-element CPU scan on OPMK and logprobs requests,
// and batches speculative verify rows into a single GPU dispatch.
kernel void dank_sample_masked_lp(device const float* logits [[buffer(0)]],
                                  device const uint* masks [[buffer(1)]],
                                  device DankSampleOut* outs [[buffer(2)]],
                                  constant DankSampleArgs* args [[buffer(3)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  ushort tid [[thread_index_in_threadgroup]]) {
  const DankSampleArgs a = args[row];
  device const float* r = logits + size_t(row) * a.logits_stride;
  device const uint* mask = masks + size_t(row) * a.mask_words;
  device DankSampleOut* out = outs + row;
#endif
  constexpr ushort NTG = 1024;
  threadgroup float sh_v[32];
  threadgroup uint sh_i[32];
  threadgroup atomic_uint hist[TOP_P_WORDS];
  threadgroup uint pref_need[2];
  threadgroup atomic_uint top_cnt;
  threadgroup uint top_ids[64];
  threadgroup float top_vals[64];

  const ushort sg = tid >> 5;
  const ushort lane = tid & 31u;

  // Helper: reduce (val, id) max across 1024 threads with smallest-id tie-break into (sh_v[0], sh_i[0]).
  // Pass 1: find max_l and best_id over allowed tokens.
  float lv = -INFINITY;
  uint li = 0xFFFFFFFFu;
  for (uint i = tid; i < a.V; i += NTG) {
    if (!mask_ok(mask, a.use_mask, i)) continue;
    const float v = r[i];
    if (!isfinite(v)) continue;
    if (v > lv || (v == lv && i < li)) { lv = v; li = i; }
  }
  for (ushort off = 16; off > 0; off >>= 1) {
    const float ov = simd_shuffle_down(lv, off);
    const uint oi = simd_shuffle_down(li, off);
    if (ov > lv || (ov == lv && oi < li)) { lv = ov; li = oi; }
  }
  if (lane == 0) { sh_v[sg] = lv; sh_i[sg] = li; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float bv = sh_v[0];
    uint bi = sh_i[0];
    for (ushort s = 1; s < 32; s++) {
      if (sh_v[s] > bv || (sh_v[s] == bv && sh_i[s] < bi)) { bv = sh_v[s]; bi = sh_i[s]; }
    }
    sh_v[0] = bv;
    sh_i[0] = bi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float max_l = sh_v[0];
  uint chosen = sh_i[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);  // finish reads before reusing sh_v/sh_i

  // Pass 2: temperature + min_p / top_k / top_p + deterministic Gumbel-max sampling.
  if (a.selected < a.V) {
    chosen = mask_ok(mask, a.use_mask, a.selected) && isfinite(r[a.selected]) ? a.selected : 0xFFFFFFFFu;
  } else if (a.temp > 0.0f && isfinite(max_l)) {
    const float it = 1.0f / a.temp;
    const float M_ = max_l * it;
    const float lmin = (a.min_p > 0.0f) ? log(a.min_p) : -INFINITY;
    const TopKCut cut = trunc_cut(r, mask, a.use_mask, a.V, it, M_, lmin, a.top_p, a.top_k,
                                 hist, pref_need, tid, NTG);

    float bg = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint i = tid; i < a.V; i += NTG) {
      if (!mask_ok(mask, a.use_mask, i)) continue;
      const float ls = r[i] * it;
      if (in_top_k(ls, i, cut)) {
        const float g = ls + gumbel(a.s0, a.s1, a.pos, i);
        if (g > bg || (g == bg && i < bi)) { bg = g; bi = i; }
      }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
      const float og = simd_shuffle_down(bg, off);
      const uint oi = simd_shuffle_down(bi, off);
      if (og > bg || (og == bg && oi < bi)) { bg = og; bi = oi; }
    }
    if (lane == 0) { sh_v[sg] = bg; sh_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float best_g = sh_v[0];
      uint best_id = sh_i[0];
      for (ushort s = 1; s < 32; s++) {
        if (sh_v[s] > best_g || (sh_v[s] == best_g && sh_i[s] < best_id)) { best_g = sh_v[s]; best_id = sh_i[s]; }
      }
      sh_i[0] = best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    chosen = sh_i[0];
  }

#ifdef DANK_SAMPLING_ROWS
  if (tid == 0) choices[row] = chosen;
#else
  // Pass 3: exact log-softmax logprob + top-K logprobs over the (masked) distribution.
  float chosen_lp = 0.0f;
  uint n_out = 0u;
  if (a.want_lp && chosen < a.V) {
    uint valid = 0u;
    float z = 0.0f;
    for (uint i = tid; i < a.V; i += NTG) {
      if (!mask_ok(mask, a.use_mask, i)) continue;
      if (!isfinite(r[i])) continue;
      ++valid;
      z += exp(r[i] - max_l);
    }
    const float Z = tg_sum(z, sh_v, tid, NTG);
    const float lse = max_l + log(max(Z, 1e-30f));
    chosen_lp = r[chosen] - lse;

    // Count the same finite, allowed logits used by the radix passes.
    const uint population = a.n_top ? uint(tg_sum(float(valid), sh_v, tid, NTG)) : 0u;
    const uint k_want = min(min(a.n_top, 20u), population);
    if (k_want > 0u) {
      const TopKCut kth = radix_cut(r, mask, a.use_mask, a.V, 1.0f, TopKCut{-INFINITY, 0xFFFFFFFFu},
                                    max_l, 0.0f, k_want, hist, pref_need, tid, NTG);
      if (tid == 0) atomic_store_explicit(&top_cnt, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < a.V; i += NTG) {
        if (!mask_ok(mask, a.use_mask, i)) continue;
        const float v = r[i];
        if (isfinite(v) && in_top_k(v, i, kth)) {
          const uint slot = atomic_fetch_add_explicit(&top_cnt, 1u, memory_order_relaxed);
          if (slot < 64u) { top_ids[slot] = i; top_vals[slot] = v; }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        const uint cnt = min(atomic_load_explicit(&top_cnt, memory_order_relaxed), 64u);
        for (uint i = 1; i < cnt; i++) {
          const float kv = top_vals[i];
          const uint ki = top_ids[i];
          int j = int(i) - 1;
          while (j >= 0 && (kv > top_vals[j] || (kv == top_vals[j] && ki < top_ids[j]))) {
            top_vals[j + 1] = top_vals[j];
            top_ids[j + 1] = top_ids[j];
            j--;
          }
          top_vals[j + 1] = kv;
          top_ids[j + 1] = ki;
        }
        n_out = min(cnt, k_want);
        for (uint i = 0; i < n_out; i++) {
          out->top_ids[i] = top_ids[i];
          out->top_lps[i] = top_vals[i] - lse;
        }
      }
    }
  }
  if (tid == 0) {
    out->chosen = chosen;
    out->chosen_lp = chosen_lp;
    out->n_top = n_out;
  }
#endif
}

#endif  // DANK_SAMPLING_STANDALONE
