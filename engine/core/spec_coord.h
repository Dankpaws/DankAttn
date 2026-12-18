// Shared speculation coordination primitives for DankAttn engines:
//  - Fan-out-aware MoE expected-tokens-per-cost draft length selector (`MoECostModel`, `select_draft_k`)
//  - EMA acceptance update for context-lookup proposals (`update_lookup_ema`)
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace dankattn::spec {

// Parametric MoE verification cost model:
//   cost(M) = c_draft + c0 + c_moe * (1 - k_miss^M)
// where M = 1 + k is the number of rows in the verify step (anchor + k drafts).
// For eco / DRAM-traffic mode, `c_draft_k0` may be 0.0 (no draft cost when k=0).
struct MoECostModel {
  double k_miss = 0.0;      // per-row probability an expert is NOT activated: (E - topk) / E
  double c0 = 0.0;          // fixed per-step dense cost (ms or GB)
  double c_moe = 0.0;       // MoE fan-out scale already divided by lane sharing factor
  double c_draft = 0.0;     // amortized draft cost per lane (ms or GB)
  double c_draft_k0 = -1.0; // if >= 0, overrides c_draft at k=0 (baseline M=1)
};

// Choose k in [0, min(max_k, probs.size())] maximizing E[tokens] / cost(1 + k).
inline size_t select_draft_k(const std::vector<float>& probs, size_t max_k, const MoECostModel& cm,
                             double p_scale = 1.0) {
  const size_t lim = std::min(max_k, probs.size());
  if (lim == 0) return 0;
  const double d0 = cm.c_draft_k0 >= 0.0 ? cm.c_draft_k0 : cm.c_draft;
  double best_rate = 1.0 / (d0 + cm.c0 + cm.c_moe * (1.0 - cm.k_miss));
  size_t best_k = 0;
  double cum_p = 1.0;
  double exp_tok = 1.0;
  double miss = cm.k_miss;
  for (size_t k = 0; k < lim; k++) {
    const double pk = std::min(1.0, std::max(0.0, double(probs[k]) * p_scale));
    cum_p *= pk;
    exp_tok += cum_p;
    miss *= cm.k_miss;
    const double rate = exp_tok / (cm.c_draft + cm.c0 + cm.c_moe * (1.0 - miss));
    if (rate > best_rate) {
      best_rate = rate;
      best_k = k + 1;
    }
  }
  return best_k;
}

// Update bucketed EMA acceptance rates for lookup-only proposals (`src[i] == 1`) up to the first
// rejection (`i <= accepted`). Optional `on_tested(bool hit)` records counters.
template <typename BucketFn, typename OnTestedFn>
inline void update_lookup_ema(double* rates, const std::vector<uint8_t>& src,
                              const std::vector<uint32_t>& clen, uint32_t accepted,
                              BucketFn&& bucket_fn, OnTestedFn&& on_tested) {
  const uint32_t n = uint32_t(src.size());
  for (uint32_t i = 0; i < n && i <= accepted; i++) {
    if (src[i] != 1u) continue;
    double& r = rates[bucket_fn(clen[i])];
    const bool hit = (i < accepted);
    r = 0.9 * r + 0.1 * (hit ? 1.0 : 0.0);
    on_tested(hit);
  }
}

// Deferred-commit state machine for Model::generate()'s speculation loop.
// Every non-fused verify leaves `pending == true` with `a_prev + 1` rows waiting
// to be committed. Every commit path (bundled into the next draft pass, fused on
// GPU, or flushed via settle()) clears `pending` immediately when consumed so a
// verification is committed at most once even if the loop breaks before the next
// verify (e.g. cancelled exact speculation, EOF on xh->ctrl(), or forced-token stop).
struct CommitState {
  bool first = true;
  bool pending = false;
  bool have_draft = false;
  uint32_t a_prev = 0;

  bool needs_draft_commit() const { return !first && pending; }

  // Consume any pending verify to be bundled with the upcoming draft pass.
  bool take_draft_commit() {
    if (first) return false;
    const bool do_commit = pending;
    pending = false;
    return do_commit;
  }

  void after_draft() { first = false; }

  bool take_prefetched_draft() {
    if (!have_draft) return false;
    have_draft = false;
    return true;
  }

  void mark_pending(uint32_t accepted) {
    a_prev = accepted;
    pending = true;
  }

  void on_fused_verify(uint32_t accepted) {
    pending = false;
    first = false;
    a_prev = accepted;
  }

  void mark_prefetched_draft() { have_draft = true; }

  void on_burst_done() {
    first = true;
    have_draft = false;
  }

  // Consume any pending verify for settle(); returns true iff a commit is needed.
  bool take_settle() {
    if (!pending) return false;
    pending = false;
    first = true;
    return true;
  }
};

}  // namespace dankattn::spec
