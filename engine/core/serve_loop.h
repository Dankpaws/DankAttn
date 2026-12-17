// Unified serving-loop building blocks shared across DankAttn engines (Hy4, Inkling2, ERNIE-5.5,
// and future models). All customization points are C++20 template callables so there is zero
// virtual dispatch on the per-token hot path.
#pragma once
#include "proto.h"
#include "scheduler.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

namespace dankattn::serve_loop {

struct VerifiedTok {
  uint32_t tok = 0;
  float lp = 0.0f;
  std::vector<std::pair<uint32_t, float>> tops;
};

struct ExactSpecResult {
  bool stopped = false;   // true if request finished (stop token, max_new, cancel, EOF)
  bool did_ff = false;    // true if handled via OPFF jump-forward
  uint32_t emitted = 0;   // number of accepted draft tokens emitted (0..drafts.size())
  uint32_t mrows = 0;     // total rows fed to verify_step (1 + drafts.size())
  double verify_ms = 0.0; // GPU time reported by verify_step
};

// Unified bit-exact speculative verify round for constrained-decoding (OPMK/OPFF), logprobs,
// and/or sampling-penalty requests.
//
// Caller has already emitted anchor `anchor` (and flushed stdout) and positioned the model at `p0`.
//
// Adapter hooks (all zero-overhead lambdas/functors):
//   emit_tok(uint32_t tok) -> bool (true if stopped)
//   is_stop_tok(uint32_t tok) -> bool
//   feed_ff_batch(const std::vector<uint32_t>& batch) -> bool
//       Feeds anchor + OPFF forced span, updates anchor via sample_or_jump_forward_gpu, returns
//       true if the request stopped/cancelled.
//   verify_step(const std::vector<uint32_t>& v, double* out_ms) -> void
//   rollback_cancel(uint32_t p0, uint32_t mrows) -> void
//   sample_row(uint32_t r, uint32_t pos, const std::vector<uint32_t>* allow,
//              float& out_lp, std::vector<std::pair<uint32_t, float>>& out_tops) -> uint32_t
//   commit_round(uint32_t p0, uint32_t mrows, uint32_t emitted,
//                const std::vector<uint32_t>& v, double verify_ms) -> void
struct NoopSampleBatch {
  bool operator()(uint32_t, uint32_t, const std::vector<const std::vector<uint32_t>*>&,
                  std::vector<GpuSampler::BatchRowOut>&) const {
    return false;
  }
};

template <typename EmitFn, typename IsStopFn, typename FeedFFBatchFn, typename VerifyStepFn,
          typename RollbackCancelFn, typename SampleRowFn, typename CommitRoundFn,
          typename SampleBatchFn = NoopSampleBatch>
inline ExactSpecResult run_exact_spec_round(
    sched::Inbox& in, sched::Req& q, uint32_t& anchor, uint32_t p0, uint32_t cap,
    uint32_t gen_n, bool thinking, uint32_t nthink, std::vector<uint32_t>& drafts,
    EmitFn&& emit_tok, IsStopFn&& is_stop_tok, FeedFFBatchFn&& feed_ff_batch,
    VerifyStepFn&& verify_step, RollbackCancelFn&& rollback_cancel,
    SampleRowFn&& sample_row, CommitRoundFn&& commit_round,
    SampleBatchFn&& sample_batch = NoopSampleBatch{}, uint32_t vocab = UINT32_MAX) {
  ExactSpecResult res;
  const bool constrained = (q.flags & 64u) != 0u;
  const bool want_lp = (q.flags & 128u) != 0u;
  const bool has_pen = (q.flags & 256u) != 0u;
  const uint32_t tok_in = anchor;

  // 1) Consume anchor's control message (OPFF jump-forward or OPMK_0 mask)
  std::vector<uint32_t> mask0;
  if (constrained) {
    bool is_ff = false;
    if (!in.pop_ctrl(q.rid, q.cancel, is_ff, mask0)) {
      res.stopped = true;
      return res;
    }
    if (is_ff) {
      for (uint32_t t : mask0) {
        if (t >= vocab) {
          res.stopped = true;
          return res;
        }
      }
      res.did_ff = true;
      std::vector<uint32_t> batch;
      batch.reserve(1u + mask0.size());
      batch.push_back(tok_in);
      bool stopped = false;
      for (uint32_t t : mask0) {
        batch.push_back(t);
        if (has_pen) q.seen_counts[t]++;
        if (emit_tok(t)) { stopped = true; break; }
      }
      fflush(stdout);
      if (stopped) {
        res.stopped = true;
        return res;
      }
      res.stopped = feed_ff_batch(batch);
      return res;
    }
    // Early reject: if drafts[0] is disallowed by mask0, skip speculative rows
    if (!drafts.empty() && !mask0.empty() &&
        std::find(mask0.begin(), mask0.end(), drafts[0]) == mask0.end()) {
      drafts.clear();
    }
  }

  // 2) Send SPEC_PROBE so frontend computes masks[1..k] while GPU executes verify_step(v)
  std::vector<uint32_t> v;
  v.reserve(1u + drafts.size());
  v.push_back(tok_in);
  v.insert(v.end(), drafts.begin(), drafts.end());
  const uint32_t mrows = uint32_t(v.size());
  res.mrows = mrows;
  if (constrained && !drafts.empty()) proto::send_spec_probe(q.rid, drafts);
  double gms = 0.0;
  verify_step(v, &gms);
  res.verify_ms = gms;

  // 3) Collect speculative masks (already computed during GPU step)
  std::vector<std::vector<uint32_t>> spec_masks;
  if (constrained && !drafts.empty()) {
    if (!in.pop_spec_masks(q.rid, q.cancel, spec_masks)) {
      rollback_cancel(p0, mrows);
      res.stopped = true;
      return res;
    }
  }

  // 4) Bit-exact verify over logits[0..mrows-1] (batched in one GPU dispatch when independent)
  std::vector<VerifiedTok> verified;
  verified.reserve(mrows);
  uint32_t batch_n = 1u;
  while (batch_n < mrows &&
         (!constrained || batch_n <= spec_masks.size()) &&
         (gen_n + batch_n < q.max_new) &&
         !(thinking && q.budget && nthink + batch_n >= q.budget) &&
         (p0 + batch_n + 1u < cap)) {
    batch_n++;
  }
  std::vector<GpuSampler::BatchRowOut> batch_out;
  bool used_batch = false;
  if (batch_n > 1u && !has_pen) {
    std::vector<const std::vector<uint32_t>*> allows(batch_n, nullptr);
    if (constrained) {
      allows[0] = &mask0;
      for (uint32_t r = 1u; r < batch_n; r++) allows[r] = &spec_masks[r - 1u];
    }
    used_batch = sample_batch(batch_n, p0 + 1u, allows, batch_out);
  }
  for (uint32_t r = 0; r < mrows; r++) {
    VerifiedTok vt;
    if (used_batch && r < batch_out.size()) {
      vt.tok = batch_out[r].chosen;
      vt.lp = batch_out[r].chosen_lp;
      vt.tops = std::move(batch_out[r].tops);
    } else {
      const std::vector<uint32_t>* allow = nullptr;
      if (constrained) allow = (r == 0u) ? &mask0 : &spec_masks[r - 1u];
      vt.tok = sample_row(r, p0 + 1u + r, allow, vt.lp, vt.tops);
    }
    if (has_pen) q.seen_counts[vt.tok]++;
    const bool can_cont =
        (r + 1u < mrows) &&
        (vt.tok == v[r + 1u]) &&
        (!constrained || r < spec_masks.size()) &&
        !is_stop_tok(vt.tok) &&
        (gen_n + r + 1u < q.max_new) &&
        !(thinking && q.budget && nthink + r + 1u >= q.budget) &&
        (p0 + r + 2u < cap);
    verified.push_back(std::move(vt));
    if (!can_cont) break;
  }

  const uint32_t emitted = uint32_t(verified.size()) - 1u;
  res.emitted = emitted;

  // 5) Emit accepted drafts, logprobs, and next anchor's logprob (unless it is a stop token)
  bool stop = false;
  if (emitted > 0u) {
    if (constrained) proto::send_spec_accept(q.rid, emitted);
    for (uint32_t j = 0; j < emitted && !stop; j++) {
      if (want_lp) proto::send_logprob(q.rid, verified[j].tok, verified[j].lp, verified[j].tops);
      stop = emit_tok(verified[j].tok);
    }
  }
  if (!stop && want_lp && !is_stop_tok(verified[emitted].tok)) {
    proto::send_logprob(q.rid, verified[emitted].tok, verified[emitted].lp, verified[emitted].tops);
  }
  anchor = verified[emitted].tok;
  fflush(stdout);

  // 6) Engine-specific state rollback / drafter commit / telemetry update
  commit_round(p0, mrows, emitted, v, gms);
  res.stopped = stop;
  return res;
}

}  // namespace dankattn::serve_loop
