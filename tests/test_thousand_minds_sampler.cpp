// g++ -O2 -std=c++17 -Iengine tests/test_thousand_minds_sampler.cpp -o /tmp/test_tm_sampler && /tmp/test_tm_sampler
#include "core/thousand_minds_sampler.h"
#include "core/sample.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace dankattn::minds;
using Tokens = std::vector<uint32_t>;
using Logits = std::vector<float>;
using Seeds = std::vector<uint64_t>;
using Counts = std::unordered_map<uint32_t, uint32_t>;
constexpr uint32_t num_seeds = 1024;
constexpr uint32_t qwen_vocab = 248320;

#define CHECK(expr) do { if (!(expr)) { \
  std::fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #expr); \
  std::abort(); \
} } while (false)

const char* name(SamplerBackend backend) {
  return backend == SamplerBackend::CpuFull ? "CpuFull" : "NativeQwen";
}

// scheduler.h depends on Metal. Reproduce apply_penalties here by looking up
// each vocabulary ID and applying all of its biases in request order.
Logits reference_logits(Logits row, const SamplingPolicy& p, const Counts* seen) {
  for (uint32_t t = 0; t < row.size(); ++t) {
    float& v = row[t];
    if (seen && seen->count(t)) {
      if (p.rep_pen != 1.0f) v = v > 0.0f ? v / p.rep_pen : v * p.rep_pen;
      if (p.freq_pen != 0.0f) v -= p.freq_pen * float(seen->at(t));
      if (p.pres_pen != 0.0f) v -= p.pres_pen;
    }
    for (const auto& bias : p.logit_bias)
      if (bias.first == t) v += bias.second;
  }
  return row;
}

uint64_t reference_mix64(uint64_t v) {
  v += 0x9E3779B97F4A7C15ull;
  v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
  v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
  return v ^ (v >> 31);
}

// Single-row ops.metal oracle. Fully sort the eligible indices to find the
// exact radix top-k, then follow choose_candidate for this seed alone.
uint32_t native_oracle(const Logits& row, const SamplingPolicy& p, const Tokens* allowed,
                       uint64_t seed, uint32_t pos) {
  Tokens ids;
  if (allowed && !allowed->empty()) {
    for (uint32_t t : *allowed)
      if (t < row.size()) ids.push_back(t);
  } else {
    ids.resize(row.size());
    std::iota(ids.begin(), ids.end(), 0u);
  }
  if (ids.empty()) return 0;
  const float temp = p.temperature;
  if (temp <= 0.0f) {
    uint32_t chosen = 0;
    float best = -std::numeric_limits<float>::infinity();
    for (uint32_t t : ids) {
      if (row[t] > best || (row[t] == best && t < chosen)) {
        best = row[t];
        chosen = t;
      }
    }
    return chosen;
  }
  std::sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) {
    const float x = row[a], y = row[b];
    if (std::isnan(x) || std::isnan(y))
      return std::isnan(x) == std::isnan(y) ? a < b : std::isnan(y);
    if (x != y) return x > y;
    if (std::signbit(x) != std::signbit(y)) return std::signbit(y);
    return a < b;
  });
  const uint32_t k = p.top_k == 0 ? 64u : std::min(p.top_k, 64u);
  if (ids.size() > k) ids.resize(k);
  size_t n = ids.size();
  for (size_t i = 1; i < n; ++i) {
    for (size_t j = i; j > 0; --j) {
      const uint32_t a = ids[j], b = ids[j - 1];
      if (!(row[a] > row[b] || (row[a] == row[b] && a < b))) break;
      std::swap(ids[j], ids[j - 1]);
    }
  }
  const float mx = row[ids[0]] / temp;
  if (p.min_p > 0.0f) {
    const float threshold = mx + std::log(p.min_p);
    while (n > 1 && row[ids[n - 1]] / temp < threshold) --n;
  }
  float den = 0.0f;
  for (size_t i = 0; i < n; ++i) den += std::exp(row[ids[i]] / temp - mx);
  float cum = 0.0f;
  size_t keep = n;
  for (size_t i = 0; i < n; ++i) {
    cum += std::exp(row[ids[i]] / temp - mx) / den;
    if (cum >= p.top_p) {
      keep = i + 1;
      break;
    }
  }
  float best = -std::numeric_limits<float>::infinity();
  uint32_t chosen = ids[0];
  for (size_t i = 0; i < keep; ++i) {
    const uint32_t tok = ids[i];
    const uint64_t h = reference_mix64(seed ^ reference_mix64(
        uint64_t(pos) * 0x9E3779B97F4A7C15ull ^ (uint64_t(tok) << 1)));
    const float u = (float((h >> 41) & 0x7FFFFFull) + 0.5f) / 8388608.0f;
    const float g = -std::log(-std::log(u));
    const float score = row[tok] / temp + g;
    if (score > best) {
      best = score;
      chosen = tok;
    }
  }
  return chosen;
}

uint32_t serial_token(const Logits& row, const SamplingPolicy& p, const Tokens* allowed,
                      uint64_t seed, uint32_t pos) {
  if (p.backend == SamplerBackend::NativeQwen) return native_oracle(row, p, allowed, seed, pos);
  float lp;
  std::vector<std::pair<uint32_t, float>> tops;
  // sample.h returns UINT32_MAX when no finite candidate exists; CpuFull falls back to 0.
  const uint32_t tok = dankattn::sample::sample_and_logprobs(
      row.data(), uint32_t(row.size()), allowed, p.temperature, p.top_p, p.top_k, p.min_p,
      seed, pos, false, 0, lp, tops);
  return tok == UINT32_MAX ? 0u : tok;
}

void check_distribution(const PreparedCandidates& cand) {
  CHECK(cand.logprobs.size() == cand.ids.size());
  CHECK(cand.entropy >= 0.0f);
  CHECK(cand.top1_prob > 0.0f && cand.top1_prob <= 1.0f);
  if (cand.ids.size() <= 1) {
    CHECK(cand.logprobs.empty() || cand.logprobs.front() == 0.0f);
    CHECK(cand.entropy == 0.0f && cand.top1_prob == 1.0f);
    return;
  }
  double total = 0.0, entropy = 0.0, peak = 0.0;
  for (float lp : cand.logprobs) {
    CHECK(lp <= 0.0f);
    const double prob = std::exp(double(lp));
    total += prob;
    if (prob > 0.0) entropy -= prob * lp;
    peak = std::max(peak, prob);
  }
  CHECK(std::abs(total - 1.0) < 1e-5);
  CHECK(std::abs(cand.entropy - entropy) < 1e-5);
  CHECK(std::abs(cand.top1_prob - peak) < 1e-5);
}

void check_partition_logprob(const PreparedCandidates& cand, const SeedPartition& part) {
  for (size_t i = 0; i < cand.ids.size(); ++i) {
    if (cand.ids[i] == part.token) {
      CHECK(part.token_logprob == cand.logprobs[i]);
      return;
    }
  }
  CHECK(part.token == cand.greedy_tok && part.token_logprob == 0.0f);
}

void test_distribution(SamplerBackend backend) {
  SamplingPolicy p;
  p.backend = backend;
  p.top_k = 2;
  p.top_p = 1.0f;
  p.temperature = 4.0f;
  // A large common offset must cancel even when adding ln(2) to it would round away.
  const Logits flat(2, 1e20f);
  const auto uniform = prepare_candidates(flat.data(), 2, p);
  check_distribution(uniform);
  CHECK(uniform.ids.size() == 2);
  CHECK(std::abs(uniform.entropy - std::log(2.0)) < 1e-6);
  CHECK(uniform.top1_prob == 0.5f);

  // T=4 keeps both candidates through the CPU cutoff and native FP32 top-p.
  const Logits peaked{0, 40};
  const auto sharp = prepare_candidates(peaked.data(), 2, p);
  check_distribution(sharp);
  CHECK(sharp.ids == Tokens({1, 0}));
  CHECK(sharp.top1_prob > 0.99999f && sharp.entropy < 1e-5f);
  CHECK(sharp.logprobs[1] == -40.0f);

  // After bias and top-k, the retained logits are [4, 3] at either temperature.
  const Logits row{3, 1, 2};
  p.logit_bias = {{2, 2.0f}};
  const double log_z = std::log1p(std::exp(-1.0));
  for (float temp : {0.5f, 2.0f}) {
    p.temperature = temp;
    auto cand = prepare_candidates(row.data(), 3, p);
    check_distribution(cand);
    CHECK(cand.ids == Tokens({2, 0}));
    CHECK(std::abs(cand.logprobs[0] + log_z) < 1e-6);
    CHECK(std::abs(cand.logprobs[1] + 1.0 + log_z) < 1e-6);
    const auto parts = sample_and_partition(cand, {42}, {0}, 7, p);
    CHECK(parts.size() == 1);
    check_partition_logprob(cand, parts.front());

    // A confidence-based greedy override still scores the original distribution.
    cand.greedy = true;
    const auto greedy = sample_and_partition(cand, {42, 43}, {0, 1}, 7, p);
    CHECK(greedy.size() == 1 && greedy.front().token == 2);
    CHECK(greedy.front().token_logprob == cand.logprobs[0]);
  }
}

void test_parity(SamplerBackend backend) {
  const bool cpu = backend == SamplerBackend::CpuFull;
  Seeds seeds(num_seeds);
  std::iota(seeds.begin(), seeds.end(), uint64_t(0));
  for (size_t i = 512; i < seeds.size(); ++i) seeds[i] *= 0x9e3779b97f4a7c15ull;
  seeds[512] = UINT64_MAX;
  seeds[513] = uint64_t(1) << 63;
  seeds[514] = 0x0663ab9c00000002ull;  // CpuFull noise collision with seed 0.
  Tokens active(num_seeds);
  std::iota(active.rbegin(), active.rend(), 0u);
  SamplingPolicy p;
  p.backend = backend;
  p.eos_id = 1;
  p.stop_ids = {2, 5, 29};
  size_t cases = 0;
  auto verify = [&](const Logits& row, uint32_t pos, const Tokens* allowed = nullptr,
                    const Counts* seen = nullptr) {
    ++cases;
    const Logits adjusted = reference_logits(row, p, seen);
    const auto cand = prepare_candidates(row.data(), uint32_t(row.size()), p, seen, allowed);
    CHECK(cand.backend == backend && cand.ids.size() == cand.logits.size());
    CHECK(cand.greedy == (p.temperature <= 0.0f));
    check_distribution(cand);
    for (size_t i = 0; i < cand.ids.size(); ++i) {
      CHECK(cand.ids[i] < adjusted.size());
      CHECK(std::memcmp(&cand.logits[i], &adjusted[cand.ids[i]], sizeof(float)) == 0);
    }
    const auto parts = sample_and_partition(cand, seeds, active, pos, p);
    Tokens actual(num_seeds, UINT32_MAX);
    for (size_t i = 0; i < parts.size(); ++i) {
      const auto& part = parts[i];
      check_partition_logprob(cand, part);
      CHECK(i == 0 || parts[i - 1].token < part.token);
      CHECK(!part.seed_indices.empty());
      CHECK(std::is_sorted(part.seed_indices.rbegin(), part.seed_indices.rend()));
      CHECK(part.stopped == (part.token == 1 || part.token == 2 || part.token == 5 || part.token == 29));
      for (uint32_t idx : part.seed_indices) {
        CHECK(idx < num_seeds && actual[idx] == UINT32_MAX);
        actual[idx] = part.token;
      }
    }
    for (uint32_t idx : active) {
      const uint32_t expected = serial_token(adjusted, p, allowed, seeds[idx], pos);
      const uint32_t one = sample_one(cand, seeds[idx], pos);
      if (actual[idx] != expected || one != expected) {
        std::fprintf(stderr, "%s case %zu seed %llu pos %u T=%g k=%u p=%g min_p=%g "
                             "serial=%u one=%u partition=%u\n",
                     name(backend), cases, (unsigned long long)seeds[idx], pos, p.temperature,
                     p.top_k, p.top_p, p.min_p, expected, one, actual[idx]);
        std::abort();
      }
    }
    return cand;
  };

  std::mt19937 rng(73);
  Logits row(97);
  for (float& v : row) v = (int(rng() % 257) - 128) / 32.0f;
  const Tokens empty, invalid{200, UINT32_MAX}, single{5}, sparse{29, 0, 82, 4, 1, 1000, 2, 5};
  Tokens dense(row.size());
  std::iota(dense.rbegin(), dense.rend(), 0u);
  verify({}, 0);
  verify(row, 1, &empty);
  verify(row, 1, &invalid);
  verify(row, 1, &single);
  verify(row, UINT32_MAX, &dense);
  for (float temp : {-1.0f, 0.0f, 0.0001f, 0.7f, 0.8f, 1.0f, 12.0f}) {
    p.temperature = temp;
    for (uint32_t k : {0u, 1u, 2u, 20u, 63u, 64u, 65u, 97u, UINT32_MAX}) {
      p.top_k = k;
      verify(row, 131071 + k);
    }
    verify(row, 4096, &sparse);
    CHECK(verify(Logits(97, 3.0f), 0, &sparse).greedy_tok == 0);
  }

  p.temperature = 1.0f;
  p.top_k = 0;
  for (float top_p : {0.0f, 0.1f, 0.5f, 0.95f, 1.0f, 1.1f}) {
    p.top_p = top_p;
    for (float min_p : {0.0f, 0.01f, 0.5f, 1.0f, 1.1f}) {
      p.min_p = min_p;
      verify(row, 17);
      verify(row, UINT32_MAX, &sparse);
    }
  }
  p.min_p = 0.0f;
  p.top_p = 0.3f;
  CHECK(verify(Logits(10), 19).ids.size() == (cpu ? 4u : 3u));
  p.top_p = 1.0f;
  CHECK(verify(Logits(97), 48).ids.size() == (cpu ? 97u : 64u));
  const Tokens all{2, 1, 0};
  CHECK(verify({0, -18, -19}, 2).ids.size() == (cpu ? 2u : 1u));
  CHECK(verify({0, -18, -19}, 2, &all).ids.size() == (cpu ? 3u : 1u));
  const float inf = std::numeric_limits<float>::infinity();
  verify({-inf, -inf, -inf}, 11);
  verify(Logits(6, -inf), 11, &single);
  if (cpu) {
    // sample.h skips non-finite logits (returning 1); CpuFull retains +inf ordering (returning 0).
    const Logits inf_row{inf, 0, inf, -inf};
    const auto cand = prepare_candidates(inf_row.data(), uint32_t(inf_row.size()), p);
    CHECK(cand.greedy_tok == 0 && sample_one(cand, seeds.front(), 12) == 0);
  } else {
    verify({inf, 0, inf, -inf}, 12);
  }
  verify({1, std::numeric_limits<float>::quiet_NaN(), 2, -inf}, 13);
  const Tokens tied{77, 51, 29, 11, 82, 37, 4, 61, 44};
  p.top_k = 3;
  CHECK(verify(Logits(97), 1, &tied).ids == Tokens({4, 11, 29}));
  p.top_k = 1;
  CHECK(verify({-0.0f, 0.0f}, 8).ids.front() == (cpu ? 0u : 1u));
  CHECK(verify(Logits(97), 1, &sparse).ids == Tokens{0});
  p.temperature = 0.8f;
  CHECK(verify({1.80000031f, 1.80000043f}, 1).ids.front() == (cpu ? 0u : 1u));
  p.top_k = 2;
  p.top_p = 0.0f;
  CHECK(verify({-0.0f, 0.0f}, 8).ids.size() == (cpu ? 2u : 1u));
  p.top_p = 1.0f;
  // Equal rounded noisy scores. CpuFull takes the smaller ID, NativeQwen
  // takes the first sorted candidate, and reciprocal scaling changes the tie.
  if (cpu) {
    p.temperature = 1.0f;
    CHECK(sample_one(verify({16777216.f, 16777218.f}, 1), 1, 1) == 0);
  } else {
    p.temperature = 0.7f;
    CHECK(sample_one(verify({4194307.f, 4194308.f}, 0), 2, 0) == 1);
  }

  const Logits signed_row{0, 1.5f, -0.5f, 1, -3, 2, -1, 0.75f};
  const Counts seen{{0, 1}, {1, 3}, {2, 2}, {3, 0}, {4, 6}, {999, 4}};
  const Tokens repeated{5, 3, 5, 2, 1, 999, 0};
  p.temperature = 1.0f;
  p.top_k = 0;
  p.rep_pen = 1.5f;
  verify(signed_row, 40, nullptr, &seen);
  p.rep_pen = 1.0f;
  p.freq_pen = 0.125f;
  verify(signed_row, 40, nullptr, &seen);
  p.freq_pen = 0.0f;
  p.pres_pen = -0.25f;
  verify(signed_row, 40, nullptr, &seen);
  p.rep_pen = 1.5f;
  p.freq_pen = 0.125f;
  p.logit_bias = {{2, 2}, {1, -0.25f}, {3, 16777216.f}, {3, -16777216.f}, {3, 0.5f}, {999, 1}};
  verify(signed_row, 41);
  verify(signed_row, 42, nullptr, &seen);
  verify(signed_row, 43, &repeated, &seen);
  p.top_p = 0.85f;
  p.top_k = 4;
  verify(signed_row, 44, &repeated, &seen);
  p.temperature = 0;
  verify(signed_row, 45, &repeated, &seen);

  // Equal seed values still refer to distinct request indices.
  p.temperature = 1.0f;
  const auto cand = prepare_candidates(row.data(), uint32_t(row.size()), p);
  CHECK(sample_and_partition(cand, seeds, {}, 3, p).empty());
  seeds[901] = seeds[7] = seeds[127];
  const Tokens subset{901, 7, 127};
  const auto buckets = sample_and_partition(cand, seeds, subset, 3, p);
  CHECK(buckets.size() == 1 && buckets[0].seed_indices == subset);
  check_partition_logprob(cand, buckets.front());
  std::printf("%s: %zu cases x %u seeds, %zu/%zu tokens matched (100%%)\n",
              name(backend), cases, num_seeds, cases * num_seeds, cases * num_seeds);
}

void test_vocab_boundary(SamplerBackend backend) {
  SamplingPolicy p;
  p.backend = backend;
  p.temperature = 1.0f;
  p.top_p = 1.0f;
  p.top_k = 64;
  Logits row(qwen_vocab, -2.0f);
  const auto check = [&](const Tokens& expected) {
    const auto cand = prepare_candidates(row.data(), qwen_vocab, p);
    check_distribution(cand);
    CHECK(cand.ids == expected);
    CHECK(cand.greedy_tok == expected.front());
    for (size_t i = 0; i < expected.size(); ++i)
      CHECK(std::memcmp(&cand.logits[i], &row[expected[i]], sizeof(float)) == 0);
    CHECK(sample_one(cand, UINT64_MAX, 37) == serial_token(row, p, nullptr, UINT64_MAX, 37));
  };

  Tokens ids(64);
  std::iota(ids.begin(), ids.end(), 0u);
  check(ids);  // Every token ties, including token 64.

  // Late arrivals displace all but three of the boundary ties. The first
  // losing tie is just across a block boundary. A one-ULP lead must win.
  for (uint32_t t : {7u, 63u, 79u, 80u, 4444u, qwen_vocab / 2}) row[t] = 1.0f;
  std::fill(row.end() - 61, row.end(), std::nextafter(1.0f, 2.0f));
  std::iota(ids.begin(), ids.begin() + 61, qwen_vocab - 61);
  ids[61] = 7;
  ids[62] = 63;
  ids[63] = 79;
  check(ids);

  // The initial heap contains NaNs, then -0 becomes the floor. Native
  // selection prefers +0, but the final numeric sort interleaves the signs.
  std::fill(row.begin(), row.end(), -1.0f);
  std::fill_n(row.begin(), 64, std::numeric_limits<float>::quiet_NaN());
  std::fill_n(row.begin() + 64, 64, -0.0f);
  row[65] = row[qwen_vocab - 1] = 0.0f;
  std::iota(ids.begin(), ids.end(), 64u);
  if (backend == SamplerBackend::NativeQwen) ids.back() = qwen_vocab - 1;
  check(ids);
  if (backend == SamplerBackend::NativeQwen) {
    p.top_k = 256;
    check(ids);  // Metal still has 64 slots.
  } else {
    p.top_k = 0;
    p.temperature = 0.5f;
    std::fill(row.begin(), row.end(), std::nextafter(-9.0f, -10.0f));
    row[73] = -9.0f;
    row.back() = 0.0f;
    check({qwen_vocab - 1, 73});  // Inclusive FP32 max_s - 18 cutoff.
  }
}

void test_batch(SamplerBackend backend) {
  SamplingPolicy p;
  p.backend = backend;
  p.rep_pen = 1.5f;
  p.freq_pen = 0.125f;
  p.logit_bias = {{2, 0.5f}, {2, -0.125f}, {6, 1.0f}};
  p.stop_ids = {5};
  const Seeds seeds{42, 23, 42, UINT64_MAX, 109, 0};
  const Tokens active{5, 3, 0, 1, 4, 2}, subset{2, 0, 3}, stop{5}, empty;
  const Counts seen{{0, 5}, {2, 1}, {5, 3}};
  const Logits a{3, -1, 2, 0, 2, 1, 1}, b{-1, 1, 0, 1, 2, 2, -2};
  const std::vector<BatchSampleItem> items{
      {a.data(), &seen, nullptr, &active, 37},
      {b.data(), nullptr, &stop, &subset, 13},
      {a.data(), nullptr, &empty, &subset, UINT32_MAX},
      {b.data(), &seen, nullptr, &active, 0},
      {a.data(), &seen, nullptr, &empty, 43},
      {}};
  std::vector<std::vector<SeedPartition>> out(items.size(), {{123, true, -1.0f, {2}}});
  sample_batch_parallel(items, uint32_t(a.size()), seeds, p, out);
  CHECK(out.size() == items.size());
  for (size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    if (!item.active_seed_indices) {
      CHECK(out[i].empty());
      continue;
    }
    const auto cand = prepare_candidates(item.raw_logits, uint32_t(a.size()), p,
                                         item.seen_counts, item.allowed);
    const auto expected = sample_and_partition(cand, seeds, *item.active_seed_indices, item.abs_pos, p);
    CHECK(out[i].size() == expected.size());
    for (size_t j = 0; j < expected.size(); ++j) {
      CHECK(out[i][j].token == expected[j].token);
      check_partition_logprob(cand, out[i][j]);
      CHECK(out[i][j].stopped == expected[j].stopped);
      CHECK(out[i][j].seed_indices == expected[j].seed_indices);
    }
  }
  sample_batch_parallel({items[1]}, uint32_t(a.size()), seeds, p, out);
  CHECK(out.size() == 1 && out[0].size() == 1 && out[0][0].stopped);
  CHECK(out[0][0].token == 5 && out[0][0].seed_indices == subset);
  sample_batch_parallel({}, uint32_t(a.size()), seeds, p, out);
  CHECK(out.empty());
}

void benchmark_vocab(SamplerBackend backend, uint32_t top_k) {
  using Clock = std::chrono::steady_clock;
  using Microseconds = std::chrono::duration<double, std::micro>;
  constexpr uint32_t iterations = 100;
  SamplingPolicy p;
  p.backend = backend;
  p.top_k = top_k;
  // Rotate through synthetic rows. Keep RNG and scratch warmup out of the timing.
  std::mt19937 rng(951);
  std::normal_distribution<float> logit(0.0f, 10.0f);
  std::vector<Logits> rows(16, Logits(qwen_vocab));
  for (auto& row : rows) {
    for (float& v : row) v = logit(rng);
    CHECK(!prepare_candidates(row.data(), qwen_vocab, p).ids.empty());
  }
  const Seeds seeds{42};
  const Tokens active{0};
  Microseconds prep{}, total{};
  uint64_t checksum = 0;
  for (uint32_t i = 0; i < iterations; ++i) {
    const auto& row = rows[i % rows.size()];
    const auto start = Clock::now();
    const auto cand = prepare_candidates(row.data(), qwen_vocab, p);
    const auto prepared = Clock::now();
    const auto parts = sample_and_partition(cand, seeds, active, i, p);
    const auto end = Clock::now();
    prep += prepared - start;
    total += end - start;
    checksum = checksum * 31 + parts.front().token;
  }
  std::printf("%-10s vocab=%u k=%u x %u: prepare %.3f µs/call, "
              "prepare + partition (1 seed) %.3f µs/call, checksum %016llx\n",
              name(backend), qwen_vocab, top_k, iterations, prep.count() / iterations,
              total.count() / iterations, (unsigned long long)checksum);
}

// A small preference depends on the full prefix. All choices remain live.
Logits synthetic_logits(const Tokens& prefix, uint32_t choices) {
  uint32_t hash = 2166136261u;
  for (uint32_t token : prefix) hash = (hash ^ token) * 16777619u;
  Logits row(choices);
  row[(hash >> 16) % choices] = 0.125f;
  return row;
}

void benchmark(SamplerBackend backend, uint32_t choices, uint32_t steps) {
  using Clock = std::chrono::steady_clock;
  using Milliseconds = std::chrono::duration<double, std::milli>;
  constexpr uint32_t prompt_length = 23;
  SamplingPolicy p;
  p.backend = backend;
  p.temperature = 1.0f;
  p.top_p = 1.0f;
  p.top_k = choices;
  p.eos_id = UINT32_MAX;
  Seeds seeds(num_seeds);
  std::iota(seeds.begin(), seeds.end(), uint64_t(42));

  // Count serial prefixes independently to check that each shared evaluation
  // corresponds to exactly one distinct prefix, including the empty root.
  std::vector<Tokens> serial(num_seeds);
  std::set<Tokens> prefixes;
  Milliseconds serial_ms{}, shared_ms{};
  for (size_t i = 0; i < seeds.size(); ++i) {
    for (uint32_t depth = 0; depth < steps; ++depth) {
      prefixes.insert(serial[i]);
      const auto row = synthetic_logits(serial[i], choices);
      const auto start = Clock::now();
      const uint32_t tok = serial_token(row, p, nullptr, seeds[i], prompt_length + depth);
      serial_ms += Clock::now() - start;
      serial[i].push_back(tok);
    }
  }

  struct Node {
    Tokens prefix, indices;
  };
  std::vector<Node> frontier(1);
  frontier[0].indices.resize(num_seeds);
  std::iota(frontier[0].indices.begin(), frontier[0].indices.end(), 0u);
  size_t shared = 0;
  for (uint32_t depth = 0; depth < steps; ++depth) {
    std::vector<Node> next;
    for (const auto& node : frontier) {
      CHECK(prefixes.erase(node.prefix) == 1);
      ++shared;
      const auto row = synthetic_logits(node.prefix, choices);
      const auto start = Clock::now();
      const auto cand = prepare_candidates(row.data(), choices, p);
      auto parts = sample_and_partition(cand, seeds, node.indices, prompt_length + depth, p);
      shared_ms += Clock::now() - start;
      for (auto& part : parts) {
        CHECK(!part.stopped && !part.seed_indices.empty());
        next.push_back({node.prefix, std::move(part.seed_indices)});
        next.back().prefix.push_back(part.token);
      }
    }
    frontier = std::move(next);
  }
  CHECK(prefixes.empty());
  std::vector<bool> matched(num_seeds);
  size_t total = 0;
  for (const auto& leaf : frontier) {
    for (uint32_t i : leaf.indices) {
      CHECK(i < num_seeds && !matched[i] && leaf.prefix == serial[i]);
      matched[i] = true;
      ++total;
    }
  }
  CHECK(total == num_seeds);
  const size_t independent = size_t(num_seeds) * steps;
  std::printf("%-10s %2u choices x %2u steps: %zu/%u seeds matched (100%%), "
              "reduction %zu/%zu = %.9fx, CPU sampling serial %.3f ms, shared %.3f ms\n",
              name(backend), choices, steps, total, num_seeds, independent, shared,
              double(independent) / double(shared), serial_ms.count(), shared_ms.count());
}

}  // namespace

int main() {
  for (const auto backend : {SamplerBackend::CpuFull, SamplerBackend::NativeQwen}) {
    test_distribution(backend);
    test_parity(backend);
    test_vocab_boundary(backend);
    test_batch(backend);
    benchmark_vocab(backend, 64);
    if (backend == SamplerBackend::CpuFull) benchmark_vocab(backend, 0);
    for (uint32_t depth : {3u, 5u, 10u}) benchmark(backend, 2, depth);
    benchmark(backend, 32, 32);
  }
  std::puts("ALL THOUSAND MINDS SAMPLER TESTS PASSED");
}
