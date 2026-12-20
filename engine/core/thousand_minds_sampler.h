#pragma once

#include "sample.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

namespace dankattn::minds {

enum class SamplerBackend : uint8_t {
  CpuFull = 0,
  NativeQwen = 1,
};

struct SamplingPolicy {
  SamplerBackend backend = SamplerBackend::NativeQwen;
  float temperature = 0.8f;
  float top_p = 0.95f;
  uint32_t top_k = 64;
  float min_p = 0.0f;
  float rep_pen = 1.0f;
  float freq_pen = 0.0f;
  float pres_pen = 0.0f;
  std::vector<std::pair<uint32_t, float>> logit_bias;
  uint32_t eos_id = 0;
  std::vector<uint32_t> stop_ids;
};

struct PreparedCandidates {
  SamplerBackend backend = SamplerBackend::NativeQwen;
  float inv_temp = 1.0f;
  float temp = 1.0f;
  bool greedy = false;
  uint32_t greedy_tok = 0;
  std::vector<uint32_t> ids;  // Retained IDs in the backend's canonical order.
  std::vector<float> logits;  // Adjusted, before temperature scaling.
  std::vector<float> logprobs;  // Log probabilities over the retained IDs at T=1.
  float entropy = 0.0f;         // Shannon entropy in nats.
  float top1_prob = 1.0f;
};

struct SeedPartition {
  uint32_t token = 0;
  bool stopped = false;
  float token_logprob = 0.0f;
  std::vector<uint32_t> seed_indices;  // Request indices, in active list order.
};

struct BatchSampleItem {
  const float* raw_logits = nullptr;
  const std::unordered_map<uint32_t, uint32_t>* seen_counts = nullptr;
  const std::vector<uint32_t>* allowed = nullptr;
  const std::vector<uint32_t>* active_seed_indices = nullptr;
  uint32_t abs_pos = 0;
};

namespace sampler_detail {

inline uint64_t mix64(uint64_t v) {
  v += 0x9E3779B97F4A7C15ull;
  v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
  v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
  return v ^ (v >> 31);
}

inline float native_noise(uint64_t seed, uint32_t pos, uint32_t token) {
  const uint64_t h = mix64(seed ^ mix64(uint64_t(pos) * 0x9E3779B97F4A7C15ull ^ (uint64_t(token) << 1)));
  const float u = (float(h >> 41) + 0.5f) / 8388608.0f;
  return -std::log(-std::log(u));
}

// sampling.metal radix selection distinguishes +0 from -0 and puts NaNs last.
inline uint32_t fkey(float v) {
  if (std::isnan(v)) return 0;
  uint32_t bits;
  static_assert(sizeof(bits) == sizeof(v));
  std::memcpy(&bits, &v, sizeof(bits));
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

struct Candidate {
  float value;  // CpuFull ranks scaled logits. NativeQwen ranks raw adjusted logits.
  uint32_t token;
};

inline bool higher(const Candidate& a, const Candidate& b) {
  return a.value > b.value || (a.value == b.value && a.token < b.token);
}

inline bool higher_key(const Candidate& a, const Candidate& b) {
  const uint32_t ka = fkey(a.value), kb = fkey(b.value);
  return ka > kb || (ka == kb && a.token < b.token);
}

// Fixed-width reductions let the compiler vectorize the common case where
// the entire block misses. Recheck hits in ID order using the current floor.
constexpr uint32_t block_size = 16;

template <bool Strict>
inline bool block_hits(const float* row, float floor, float inv_temp = 1.0f) {
  // Compare four contiguous groups in parallel. All-ones masks let GCC and
  // Clang OR the vector comparisons before doing one horizontal reduction.
  static_assert(block_size % 4 == 0);
  constexpr uint32_t stride = block_size / 4;
  const auto mask = [&](uint32_t j) {
    const float v = row[j] * inv_temp;
    return -unsigned(Strict ? v > floor : v >= floor);
  };
  unsigned hit = 0;
  for (uint32_t j = 0; j < stride; ++j)
    hit |= mask(j) | mask(j + stride) | mask(j + 2 * stride) | mask(j + 3 * stride);
  return hit != 0;
}

inline Candidate argmax(const float* row, uint32_t size) {
  Candidate best{-std::numeric_limits<float>::infinity(), 0};
  uint32_t i = 0;
  for (; size - i >= block_size; i += block_size) {
    if (!block_hits<true>(row + i, best.value)) continue;
    for (uint32_t j = 0; j < block_size; ++j)
      if (row[i + j] > best.value) best = {row[i + j], i + j};
  }
  for (; i < size; ++i)
    if (row[i] > best.value) best = {row[i], i};
  return best;
}

// ops.metal uses at most 64 slots, including for requests above that limit.
constexpr uint32_t native_limit = 64;

inline size_t native_top_k(const float* row, uint32_t size, const std::vector<uint32_t>* mask,
                           uint32_t k, Candidate* ranked, uint32_t& greedy_tok) {
  // Pack the radix key and inverted ID once per admission. Larger is better.
  uint64_t heap[native_limit];
  const std::greater<uint64_t> better;
  const auto token = [](uint64_t key) { return ~uint32_t(key); };
  size_t n = 0;
  Candidate best{-std::numeric_limits<float>::infinity(), 0};
  const auto consider = [&](uint32_t id) {
    const Candidate c{row[id], id};
    if (higher(c, best)) best = c;
    const uint64_t key = (uint64_t(fkey(c.value)) << 32) | ~id;
    if (n < k) {
      heap[n++] = key;
      if (n == k) std::make_heap(heap, heap + n, better);
    } else if (key > heap[0]) {
      // Replace the minimum with one sift-down per admission.
      size_t i = 0;
      while (2 * i + 1 < n) {
        size_t child = 2 * i + 1;
        if (child + 1 < n && heap[child + 1] < heap[child]) ++child;
        if (heap[child] >= key) break;
        heap[i] = heap[child];
        i = child;
      }
      heap[i] = key;
    }
  };
  if (mask) {
    for (uint32_t id : *mask)
      if (id < size) consider(id);
  } else {
    uint32_t i = 0;
    while (i < size && i < k) consider(i++);
    while (i < size) {
      const float floor = row[token(heap[0])];
      // Later IDs lose ties. Only a -0 or NaN floor needs the full radix
      // comparison (+0 beats -0, and even -infinity beats NaN).
      if (std::isnan(floor) || (floor == 0.0f && std::signbit(floor))) {
        const uint32_t min_key = uint32_t(heap[0] >> 32);
        while (i < size && fkey(row[i]) <= min_key) ++i;
      } else {
        while (size - i >= block_size && !block_hits<true>(row + i, floor)) i += block_size;
        while (i < size && !(row[i] > floor)) ++i;
      }
      if (i < size) consider(i++);
    }
  }
  greedy_tok = best.token;
  for (size_t i = 0; i < n; ++i) {
    const uint32_t id = token(heap[i]);
    ranked[i] = {row[id], id};
  }
  // choose_candidate uses numeric equality for signed zeros after selection.
  std::sort(ranked, ranked + n, [](const Candidate& a, const Candidate& b) {
    if (std::isnan(a.value) || std::isnan(b.value)) return higher_key(a, b);
    return higher(a, b);
  });
  return n;
}

inline size_t cpu_keep(const std::vector<Candidate>& ranked, float max_s, float top_p) {
  if (!(top_p > 0.0f && top_p < 1.0f) || ranked.size() < 2) return ranked.size();
  // sample.h subtracts in FP32, then exponentiates and sums in FP64.
  double sum = 0.0;
  for (const auto& c : ranked) sum += std::exp(double(c.value - max_s));
  const double limit = double(top_p) * sum;
  double acc = 0.0;
  for (size_t i = 0; i < ranked.size(); ++i) {
    acc += std::exp(double(ranked[i].value - max_s));
    if (acc >= limit) return i + 1;
  }
  return ranked.size();
}

inline size_t native_keep(const Candidate* ranked, size_t n, const SamplingPolicy& policy) {
  // ops.metal choose_candidate divides each weight by the FP32 denominator
  // before adding it, including when top_p is zero or one.
  const float temp = policy.temperature;
  const float mx = ranked[0].value / temp;
  if (policy.min_p > 0.0f) {
    const float threshold = mx + std::log(policy.min_p);
    while (n > 1 && ranked[n - 1].value / temp < threshold) --n;
  }
  float den = 0.0f;
  for (size_t i = 0; i < n; ++i) den += std::exp(ranked[i].value / temp - mx);
  float cum = 0.0f;
  for (size_t i = 0; i < n; ++i) {
    cum += std::exp(ranked[i].value / temp - mx) / den;
    if (cum >= policy.top_p) return i + 1;
  }
  return n;
}

}  // namespace sampler_detail

// Use the adjusted logits at T=1, independent of the temperature used for sampling.
inline void compute_candidate_logprobs(PreparedCandidates& cand) {
  const auto& logits = cand.logits;
  const size_t n = logits.size();
  if (n <= 1) {
    cand.logprobs.assign(n, 0.0f);
    cand.entropy = 0.0f;
    cand.top1_prob = 1.0f;
    return;
  }

  // CpuFull ranks scaled floats, so rounding can put the raw maximum after a tie.
  constexpr float inf = std::numeric_limits<float>::infinity();
  float mx = -inf;
  for (float v : logits) mx = std::max(mx, v);
  const auto shifted = [mx](float v) -> double {
    // Split mass across +infinities, or uniformly if all scores are unusable.
    if (mx == inf) return v == inf ? 0.0 : -inf;
    if (mx == -inf) return 0.0;
    return std::isnan(v) ? -inf : double(v) - mx;
  };

  // H = log(Z) - sum(exp(d) * d) / Z for d = logit - max. Keep the shift
  // separate even in the final subtraction to preserve small log probabilities.
  double z = 0.0, weighted = 0.0;
  for (float v : logits) {
    const double d = shifted(v);
    if (d == -inf) continue;
    const double weight = std::exp(d);
    z += weight;
    weighted += weight * d;
  }
  const double log_z = std::log(z);
  cand.logprobs.resize(n);
  for (size_t i = 0; i < n; ++i) cand.logprobs[i] = float(shifted(logits[i]) - log_z);
  cand.entropy = float(log_z - weighted / z);
  cand.top1_prob = float(1.0 / z);
}

// Prepare once per prefix. A null or empty mask admits the full vocabulary.
inline PreparedCandidates prepare_candidates(
    const float* raw_logits, uint32_t vocab_size, const SamplingPolicy& policy,
    const std::unordered_map<uint32_t, uint32_t>* seen_counts = nullptr,
    const std::vector<uint32_t>* allowed = nullptr) {
  PreparedCandidates out;
  out.backend = policy.backend;
  out.temp = policy.temperature;
  out.greedy = !(out.temp > 0.0f);
  if (!out.greedy) out.inv_temp = 1.0f / out.temp;
  if (!vocab_size) return out;

  // Mirror scheduler.h apply_penalties without pulling Metal into this header.
  const float* logits = raw_logits;
  const bool penalize = seen_counts && !seen_counts->empty() &&
      (policy.rep_pen != 1.0f || policy.freq_pen != 0.0f || policy.pres_pen != 0.0f);
  if (penalize || !policy.logit_bias.empty()) {
    thread_local std::vector<float> adjusted;
    adjusted.assign(raw_logits, raw_logits + vocab_size);
    if (penalize) {
      for (const auto& [tid, count] : *seen_counts) {
        if (tid >= vocab_size) continue;
        float v = adjusted[tid];
        if (policy.rep_pen != 1.0f) v = v > 0.0f ? v / policy.rep_pen : v * policy.rep_pen;
        if (policy.freq_pen != 0.0f) v -= policy.freq_pen * float(count);
        if (policy.pres_pen != 0.0f) v -= policy.pres_pen;
        adjusted[tid] = v;
      }
    }
    for (const auto& [tid, bias] : policy.logit_bias)
      if (tid < vocab_size) adjusted[tid] += bias;
    logits = adjusted.data();
  }

  using namespace sampler_detail;
  const auto* mask = allowed && !allowed->empty() ? allowed : nullptr;
  std::vector<uint32_t> unique_mask;
  if (mask && policy.backend == SamplerBackend::CpuFull &&
      std::adjacent_find(mask->begin(), mask->end(),
          [](uint32_t a, uint32_t b) { return a >= b; }) != mask->end()) {
    unique_mask = *mask;
    sample::canonicalize(unique_mask);
    mask = &unique_mask;
  }
  const auto retain = [&](const Candidate* ranked, size_t keep) {
    out.ids.reserve(keep);
    out.logits.reserve(keep);
    for (size_t i = 0; i < keep; ++i) {
      const uint32_t tid = ranked[i].token;
      out.ids.push_back(tid);
      out.logits.push_back(logits[tid]);
    }
    compute_candidate_logprobs(out);
  };
  if (!out.greedy && policy.backend == SamplerBackend::NativeQwen) {
    // Serving maps k=0 to 64. Select and track the raw argmax in one scan.
    const uint32_t k = policy.top_k ? std::min(policy.top_k, native_limit) : native_limit;
    Candidate ranked[native_limit];
    const size_t n = native_top_k(logits, vocab_size, mask, k, ranked, out.greedy_tok);
    if (n) retain(ranked, native_keep(ranked, n, policy));
    return out;
  }

  Candidate best{-std::numeric_limits<float>::infinity(), 0};
  if (mask) {
    for (uint32_t id : *mask) {
      if (id >= vocab_size) continue;
      const Candidate c{logits[id], id};
      if (higher(c, best)) best = c;
    }
  } else {
    best = argmax(logits, vocab_size);
  }
  out.greedy_tok = best.token;
  if (out.greedy) return out;

  // sample.h scales before ranking. The -18 floor only applies without a mask.
  const float max_s = best.value * out.inv_temp;
  float cut = -std::numeric_limits<float>::infinity();
  if (policy.min_p > 0.0f) cut = max_s + std::log(policy.min_p);
  thread_local std::vector<Candidate> ranked;
  ranked.clear();
  const uint32_t k = policy.top_k;
  const auto consider = [&](uint32_t id) {
    const Candidate c{logits[id] * out.inv_temp, id};
    if (!(c.value >= cut)) return;
    if (k && ranked.size() == k) {
      if (!higher(c, ranked.front())) return;
      std::pop_heap(ranked.begin(), ranked.end(), higher);
      ranked.back() = c;
      std::push_heap(ranked.begin(), ranked.end(), higher);
    } else {
      ranked.push_back(c);
      if (ranked.size() == k) std::make_heap(ranked.begin(), ranked.end(), higher);
    }
  };
  if (mask) {
    for (uint32_t id : *mask)
      if (id < vocab_size) consider(id);
  } else {
    cut = std::max(cut, max_s - 18.0f);
    uint32_t i = 0;
    for (; vocab_size - i >= block_size; i += block_size) {
      // A dense row can pass the cutoff almost everywhere. Once k tokens
      // qualify, later IDs must strictly beat the worst retained score.
      if (k && ranked.size() == k) {
        if (!block_hits<true>(logits + i, ranked.front().value, out.inv_temp)) continue;
      } else if (!block_hits<false>(logits + i, cut, out.inv_temp)) {
        continue;
      }
      if (k) {
        for (uint32_t j = 0; j < block_size; ++j) consider(i + j);
      } else {
        // Uncapped rows only need the inclusive cutoff, with no per-ID heap checks.
        for (uint32_t j = 0; j < block_size; ++j) {
          const float value = logits[i + j] * out.inv_temp;
          if (value >= cut) ranked.push_back({value, i + j});
        }
      }
    }
    for (; i < vocab_size; ++i) consider(i);
  }
  std::sort(ranked.begin(), ranked.end(), higher);
  retain(ranked.data(), cpu_keep(ranked, max_s, policy.top_p));
  return out;
}

inline uint32_t sample_one(const PreparedCandidates& cand, uint64_t seed, uint32_t abs_pos) {
  if (cand.greedy || cand.ids.empty()) return cand.greedy_tok;
  const bool cpu = cand.backend == SamplerBackend::CpuFull;
  uint32_t chosen = cpu ? cand.greedy_tok : cand.ids.front();
  float best = -std::numeric_limits<float>::infinity();
  for (size_t i = 0; i < cand.ids.size(); ++i) {
    const uint32_t tid = cand.ids[i];
    const float scaled = cpu ? cand.logits[i] * cand.inv_temp : cand.logits[i] / cand.temp;
    const float noise = cpu ? sample::gumbel_noise(seed, abs_pos, tid)
                            : sampler_detail::native_noise(seed, abs_pos, tid);
    const float score = scaled + noise;
    if (score > best || (cpu && score == best && tid < chosen)) {
      best = score;
      chosen = tid;
    }
  }
  return chosen;
}

// Bucket by token in ascending order, preserving the identities of repeated seeds.
inline std::vector<SeedPartition> sample_and_partition(
    const PreparedCandidates& cand, const std::vector<uint64_t>& all_seeds,
    const std::vector<uint32_t>& active_seed_indices, uint32_t abs_pos, const SamplingPolicy& policy) {
  std::vector<SeedPartition> result;
  if (active_seed_indices.empty()) return result;
  const auto stopped = [&](uint32_t tok) {
    return tok == policy.eos_id ||
           std::find(policy.stop_ids.begin(), policy.stop_ids.end(), tok) != policy.stop_ids.end();
  };
  const auto token_logprob = [&](uint32_t tok) {
    const size_t i = std::find(cand.ids.begin(), cand.ids.end(), tok) - cand.ids.begin();
    return i < cand.logprobs.size() ? cand.logprobs[i] : 0.0f;  // Greedy fallback.
  };
  if (cand.greedy || cand.ids.size() <= 1 || active_seed_indices.size() == 1) {
    const uint32_t tok = sample_one(cand, all_seeds[active_seed_indices.front()], abs_pos);
    result.push_back({tok, stopped(tok), token_logprob(tok), active_seed_indices});
    return result;
  }

  std::map<uint32_t, std::vector<uint32_t>> buckets;
  for (uint32_t idx : active_seed_indices)
    buckets[sample_one(cand, all_seeds[idx], abs_pos)].push_back(idx);
  result.reserve(buckets.size());
  for (auto& [tok, indices] : buckets)
    result.push_back({tok, stopped(tok), token_logprob(tok), std::move(indices)});
  return result;
}

// Synchronous. Inputs are borrowed for this call, and each item writes only
// its own output slot. A null active list is equivalent to an empty one.
inline void sample_batch_parallel(
    const std::vector<BatchSampleItem>& items, uint32_t vocab_size,
    const std::vector<uint64_t>& all_seeds, const SamplingPolicy& policy,
    std::vector<std::vector<SeedPartition>>& out_partitions) {
  out_partitions.resize(items.size());
  const auto sample_item = [&](size_t i) {
    const auto& item = items[i];
    if (!item.active_seed_indices || item.active_seed_indices->empty() ||
        (!item.raw_logits && vocab_size)) {
      out_partitions[i].clear();
      return;
    }
    const auto cand = prepare_candidates(item.raw_logits, vocab_size, policy,
                                         item.seen_counts, item.allowed);
    out_partitions[i] = sample_and_partition(cand, all_seeds, *item.active_seed_indices,
                                             item.abs_pos, policy);
  };
#ifdef __APPLE__
  if (items.size() >= 2) {
    dispatch_apply(items.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t i) { sample_item(i); });
    return;
  }
#endif
  for (size_t i = 0; i < items.size(); ++i) sample_item(i);
}

}  // namespace dankattn::minds
