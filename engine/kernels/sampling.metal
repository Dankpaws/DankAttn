// Shared bit-exact GPU sampling helpers (threadgroup sum, radix float keys, Gumbel draw,
// min_p / top_k / top_p truncation floor, and GPU OPMK bitmask + logprobs kernel)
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
// contributions fit the two-word sum. tg_sum finishes carries before the scan.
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

// Independent rounding of the float target and fixed-point weights can
// leave a shortfall. Stop at the last occupied bin, not an empty tail.
static inline uint top_p_bin(threadgroup atomic_uint* hist, float target) {
  const ulong need = ulong(target * TOP_P_SCALE);
  ulong acc = 0;
  uint last = 0;
  for (uint b = 0; b < 256; ++b) {
    const ulong h = top_p_mass(hist, b);
    if (h) last = b;
    acc += h;
    if (acc >= need) return b;
  }
  return last;
}

// Compute the logit floor (in scaled-logit space r[i] * it) for min_p, top_k (4-pass 8-bit MSB radix select,
// exact), and top_p (coarse 256-bin 0.125 log-prob histogram + fine 256-bin pass inside the bracket).
static inline float trunc_floor(device const float* r, uint N, float it, float M_, float lmin,
                                float top_p, uint top_k, threadgroup float* bm,
                                threadgroup atomic_uint* hist, threadgroup uint* pref_need,
                                ushort tid, ushort ntg) {
  float floor_ = M_ + lmin;
  if (top_k > 0 && top_k < N) {
    if (tid == 0) { pref_need[0] = 0; pref_need[1] = top_k; }
    uint mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
      for (uint i = tid; i < 256; i += ntg) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint p = pref_need[0];
      for (uint i = tid; i < N; i += ntg) {
        const uint k = fkey(r[i] * it);
        if ((k & mask) == p) atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        uint acc = 0, nd = pref_need[1];
        for (int b = 255; b >= 0; b--) {
          const uint h = atomic_load_explicit(&hist[b], memory_order_relaxed);
          if (acc + h >= nd) { pref_need[0] = p | (uint(b) << shift); pref_need[1] = nd - acc; break; }
          acc += h;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mask |= 255u << shift;
    }
    floor_ = max(floor_, fkey_inv(pref_need[0]));
  }
  if (top_p > 0.0f && top_p < 1.0f) {
    for (uint i = tid; i < TOP_P_WORDS; i += ntg) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float z = 0.0f;
    for (uint i = tid; i < N; i += ntg) {
      const float l = r[i] * it;
      if (l >= floor_) {
        const float w = exp(l - M_);
        z += w;
        const uint b = uint(clamp(int((M_ - l) * 8.0f), 0, 255));
        top_p_add(hist, b, uint(w * TOP_P_SCALE + 0.5f));
      }
    }
    const float Z = tg_sum(z, bm, tid, ntg);
    const float target = top_p * Z;
    if (tid == 0) {
      pref_need[0] = top_p_bin(hist, target);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint bstar = pref_need[0];
    const float lo = bstar < 255 ? max(floor_, M_ - float(bstar + 1) * 0.125f) : max(floor_, M_ - 40.0f);
    const float hi = M_ - float(bstar) * 0.125f;
    if (hi > lo) {
      for (uint i = tid; i < TOP_P_WORDS; i += ntg) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float inv_w = 256.0f / (hi - lo);
      float above = 0.0f;
      for (uint i = tid; i < N; i += ntg) {
        const float l = r[i] * it;
        if (l >= hi) {
          above += exp(l - M_);
        } else if (l >= lo) {
          const float w = exp(l - M_);
          const uint b = uint(clamp(int((hi - l) * inv_w), 0, 255));
          top_p_add(hist, b, uint(w * TOP_P_SCALE + 0.5f));
        }
      }
      const float A = tg_sum(above, bm, tid, ntg);
      if (tid == 0) {
        const float rem = max(0.0f, target - A);
        pref_need[0] = top_p_bin(hist, rem);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float fine_lo = hi - float(pref_need[0] + 1) * ((hi - lo) / 256.0f);
      floor_ = max(floor_, fine_lo);
    } else {
      floor_ = max(floor_, lo);
    }
  }
  return floor_;
}

#ifdef DANK_SAMPLING_STANDALONE

struct DankSampleArgs {
  uint V;          // valid vocab size
  uint use_mask;   // 1: apply bitmask[i >> 5] & (1u << (i & 31))
  uint want_lp;    // 1: compute chosen_lp + top n_top logprobs
  uint n_top;      // 0..20
  float temp;      // <= 0: greedy
  float top_p;     // (0, 1)
  uint top_k;      // > 0
  float min_p;     // > 0
  uint s0, s1;     // seed lo/hi
  uint pos;        // token position
  uint selected;   // < V: logprobs for the token already sampled by the model
};

struct DankSampleOut {
  uint chosen;
  float chosen_lp;
  uint n_top;
  uint _pad;
  uint top_ids[24];
  float top_lps[24];
};

static inline bool mask_ok(device const uint* mask, uint use_mask, uint i) {
  return !use_mask || (((mask[i >> 5] >> (i & 31u)) & 1u) != 0u);
}

struct TopKCut {
  float value;
  uint last_id;
};

static inline bool in_top_k(float v, uint id, TopKCut cut) {
  return v > cut.value || (v == cut.value && id <= cut.last_id);
}

// Select descending logit, then ascending ID. The residual rank after the
// value passes is the number of ties to keep. Only split ties need ID passes.
static inline TopKCut radix_kth_masked(device const float* r, device const uint* mask, uint use_mask,
                                       uint N, float scale, uint k_want,
                                       threadgroup atomic_uint* hist, threadgroup uint* pref_need,
                                       ushort tid, ushort ntg) {
  if (tid == 0) { pref_need[0] = 0u; pref_need[1] = k_want; }
  uint prefix_mask = 0u;
  uint value_key = 0u;
  for (int shift = 56; shift >= 0; shift -= 8) {
    const bool by_id = shift < 32;
    const uint bit = uint(shift) & 31u;
    for (uint i = tid; i < 256u; i += ntg) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint p = pref_need[0];
    for (uint i = tid; i < N; i += ntg) {
      if (!mask_ok(mask, use_mask, i)) continue;
      const float v = r[i] * scale;
      if (!isfinite(v)) continue;
      const uint key = fkey(v);
      if (by_id && key != value_key) continue;
      const uint k = by_id ? ~i : key;
      if ((k & prefix_mask) == p) atomic_fetch_add_explicit(&hist[(k >> bit) & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      uint nd = pref_need[1];
      pref_need[2] = 0u;
      for (int b = 255; b >= 0; b--) {
        const uint h = atomic_load_explicit(&hist[b], memory_order_relaxed);
        if (h >= nd) {
          pref_need[0] = p | (uint(b) << bit);
          pref_need[1] = nd;
          pref_need[2] = h;
          break;
        }
        nd -= h;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!pref_need[2]) return TopKCut{-INFINITY, 0xFFFFFFFFu}; // fewer than K finite tokens
    prefix_mask |= 255u << bit;
    if (shift == 32) {
      value_key = pref_need[0];
      if (pref_need[1] == pref_need[2]) return TopKCut{fkey_inv(value_key), 0xFFFFFFFFu};
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) pref_need[0] = 0u;
      prefix_mask = 0u;
    }
  }
  return TopKCut{fkey_inv(value_key), ~pref_need[0]};
}

// Single-threadgroup (1024 threads) GPU masked sampler + exact logprobs / top-K logprobs.
// Eliminates the 800 KB logits memcpy and 200k-element CPU scan on OPMK and logprobs requests.
kernel void dank_sample_masked_lp(device const float* r [[buffer(0)]],
                                  device const uint* mask [[buffer(1)]],
                                  device DankSampleOut* out [[buffer(2)]],
                                  constant DankSampleArgs& a [[buffer(3)]],
                                  ushort tid [[thread_index_in_threadgroup]]) {
  constexpr ushort NTG = 1024;
  threadgroup float sh_v[32];
  threadgroup uint sh_i[32];
  threadgroup atomic_uint hist[TOP_P_WORDS];
  threadgroup uint pref_need[3];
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
    const float lmin = (a.min_p > 0.0f) ? log(a.min_p) : -1e30f;
    float floor_ = M_ + lmin;
    TopKCut cut = {-INFINITY, 0xFFFFFFFFu};
    if (a.top_k > 0u && a.top_k < a.V) {
      cut = radix_kth_masked(r, mask, a.use_mask, a.V, it, a.top_k, hist, pref_need, tid, NTG);
      floor_ = max(floor_, cut.value);
    }
    if (a.top_p > 0.0f && a.top_p < 1.0f) {
      for (uint i = tid; i < TOP_P_WORDS; i += NTG) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float z = 0.0f;
      for (uint i = tid; i < a.V; i += NTG) {
        if (!mask_ok(mask, a.use_mask, i)) continue;
        const float l = r[i] * it;
        if (!isfinite(l) || !in_top_k(l, i, cut)) continue;
        if (l >= floor_) {
          const float w = exp(l - M_);
          z += w;
          const uint b = uint(clamp(int((M_ - l) * 8.0f), 0, 255));
          top_p_add(hist, b, uint(w * TOP_P_SCALE + 0.5f));
        }
      }
      const float Z = tg_sum(z, sh_v, tid, NTG);
      const float target = a.top_p * Z;
      if (tid == 0) {
        pref_need[0] = top_p_bin(hist, target);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint bstar = pref_need[0];
      const float lo = bstar < 255u ? max(floor_, M_ - float(bstar + 1u) * 0.125f) : max(floor_, M_ - 40.0f);
      const float hi = M_ - float(bstar) * 0.125f;
      if (hi > lo) {
        for (uint i = tid; i < TOP_P_WORDS; i += NTG) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_w = 256.0f / (hi - lo);
        float above = 0.0f;
        for (uint i = tid; i < a.V; i += NTG) {
          if (!mask_ok(mask, a.use_mask, i)) continue;
          const float l = r[i] * it;
          if (!isfinite(l) || !in_top_k(l, i, cut)) continue;
          if (l >= hi) {
            above += exp(l - M_);
          } else if (l >= lo) {
            const float w = exp(l - M_);
            const uint b = uint(clamp(int((hi - l) * inv_w), 0, 255));
            top_p_add(hist, b, uint(w * TOP_P_SCALE + 0.5f));
          }
        }
        const float A = tg_sum(above, sh_v, tid, NTG);
        if (tid == 0) {
          const float rem = max(0.0f, target - A);
          pref_need[0] = top_p_bin(hist, rem);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        floor_ = max(floor_, hi - float(pref_need[0] + 1u) * ((hi - lo) / 256.0f));
      } else {
        floor_ = max(floor_, lo);
      }
    }

    float bg = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint i = tid; i < a.V; i += NTG) {
      if (!mask_ok(mask, a.use_mask, i)) continue;
      const float ls = r[i] * it;
      if (isfinite(ls) && ls >= floor_ && in_top_k(ls, i, cut)) {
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
      const TopKCut kth = radix_kth_masked(r, mask, a.use_mask, a.V, 1.0f, k_want, hist, pref_need, tid, NTG);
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
}

#endif  // DANK_SAMPLING_STANDALONE
