// Shared CLI helpers (binary token-ID loading, FNV-1a logit hashing, f16 dump, score runner)
// for all DankAttn binaries.
#pragma once
#include "../mtl.h"
#include "env.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace dankattn::cli {

inline constexpr uint64_t FNV1A_OFFSET = 1469598103934665603ull;
inline constexpr uint64_t FNV1A_PRIME = 1099511628211ull;

inline void fnv1a_update(uint64_t& h, const void* data, size_t nbytes) {
  const auto* p = static_cast<const unsigned char*>(data);
  for (size_t i = 0; i < nbytes; i++) {
    h ^= p[i];
    h *= FNV1A_PRIME;
  }
}

inline std::vector<uint32_t> read_ids(const std::string& path) {
  std::string s = mtl::slurp(path);
  std::vector<uint32_t> v(s.size() / 4);
  if (!v.empty()) memcpy(v.data(), s.data(), v.size() * 4);
  return v;
}

inline void write_zero_rows(FILE* f, size_t n_rows, size_t vocab, bool as_f32 = false) {
  if (n_rows == 0 || vocab == 0) return;
  if (as_f32) {
    std::vector<float> z(vocab, 0.0f);
    for (size_t r = 0; r < n_rows; r++) fwrite(z.data(), 4, vocab, f);
  } else {
    std::vector<__fp16> z(vocab, __fp16(0.0f));
    for (size_t r = 0; r < n_rows; r++) fwrite(z.data(), 2, vocab, f);
  }
}

inline void write_logits(FILE* f, const float* lg, size_t n, std::vector<__fp16>& scratch, bool as_f32 = false) {
  if (as_f32) {
    fwrite(lg, 4, n, f);
  } else {
    scratch.resize(n);
    for (size_t j = 0; j < n; j++) scratch[j] = __fp16(lg[j]);
    fwrite(scratch.data(), 2, n, f);
  }
}

struct ScoreResult {
  double gpu_ms = 0.0;
  double pf_ms = 0.0;
  uint64_t hash = FNV1A_OFFSET;
};

// Shared teacher-forced `score` driver:
// - Optionally prefills `n_prefill` tokens via `prefill_fn(n_prefill, &pf_ms)` and writes zero rows.
// - Steps remaining tokens in `max_m` chunks via `step_fn(chunk, &step_ms, &out_ptr, &out_count)`.
// - Computes FNV-1a over the raw f32 logits and writes f16 (or f32) rows to `out_path`.
template <typename PrefillFn, typename StepFn>
inline ScoreResult run_score(const char* out_path, const std::vector<uint32_t>& ids, size_t vocab,
                             size_t n_prefill, size_t max_m, PrefillFn&& prefill_fn, StepFn&& step_fn,
                             bool as_f32 = false) {
  FILE* f = !std::strcmp(out_path, "-") ? stdout : fopen(out_path, "wb");
  if (!f) mtl::die("score: cannot open output");
  ScoreResult res;
  if (n_prefill > 0) {
    prefill_fn(n_prefill, &res.pf_ms);
    write_zero_rows(f, n_prefill, vocab, as_f32);
  }
  std::vector<__fp16> hbuf;
  for (size_t i = n_prefill; i < ids.size(); i += max_m) {
    const size_t n_tok = std::min(ids.size() - i, max_m);
    std::vector<uint32_t> chunk(ids.begin() + i, ids.begin() + i + n_tok);
    double ms = 0.0;
    const float* lg = nullptr;
    size_t n_floats = 0;
    step_fn(chunk, &ms, &lg, &n_floats);
    res.gpu_ms += ms;
    fnv1a_update(res.hash, lg, n_floats * sizeof(float));
    write_logits(f, lg, n_floats, hbuf, as_f32);
  }
  if (std::fflush(f) || std::ferror(f) || (f != stdout && std::fclose(f))) mtl::die("score: write failed");
  return res;
}

struct LogitDiff {
  size_t n_diff = 0;
  float max_abs = 0.0f;
  uint32_t argmax_a = 0, argmax_b = 0;
};

inline LogitDiff compare_logits(const float* a, const float* b, size_t n) {
  LogitDiff d;
  float ma = -1e30f, mb = -1e30f;
  for (size_t i = 0; i < n; i++) {
    if (a[i] != b[i]) {
      d.n_diff++;
      const float df = std::fabs(a[i] - b[i]);
      if (df > d.max_abs) d.max_abs = df;
    }
    if (a[i] > ma) { ma = a[i]; d.argmax_a = uint32_t(i); }
    if (b[i] > mb) { mb = b[i]; d.argmax_b = uint32_t(i); }
  }
  return d;
}

}  // namespace dankattn::cli
