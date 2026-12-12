#pragma once
#include "transform_edit.h"

namespace dankattn {

// An edit cursor belongs to this generate() call. Carry it across fully
// verified runs, never across a short chain, rejection or buffer boundary.
struct EditRun {
  using Plan = BurstEdit::BurstPlan;
  using Draft = TransformEdit::Draft;
  Plan next{};
  bool fallback = false;
  unsigned failures = 0;
  void short_result(unsigned size, unsigned accepted) {
    if (size && size == accepted) failures = 0;
    else if (accepted * 2 < size) ++failures;
  }

  unsigned resumed = 0, extended = 0, backoff = 0, relocked = 0, literal_runs = 0;

  template<class Stop>
  Draft select(Plan& plan, const BurstEdit& lk, const TransformEdit& edits,
               const std::vector<uint32_t>& tail, size_t prompt_size,
               unsigned budget, unsigned vocab, Stop stop, bool measure) {
    const bool continuing = next.fire;
    if (continuing) plan = next;
    next = {};
    if (backoff) {
      --backoff;
      plan.fire = false;
      return {};
    }
    const unsigned rows = std::min(budget, continuing ? 256u : lk.has_prediction() ? 48u : 96u);
    if (!continuing && !lk.cooldown && lk.has_prediction() && edits.compound) {
      const auto& file = lk.pred_idx.tok;
      const auto pos = edits.relock(file, tail, vocab, stop);
      if (pos != BurstEdit::NONE) {
        auto d = edits.propose(file, pos, rows, vocab, stop, measure);
        if (d.replacements && d.tokens.size() >= 15) {
          plan = {true, BurstEdit::SRC_PRED, pos, 4, std::min(rows, unsigned(d.tokens.size() + 1))};
          ++relocked;
          return d;
        }
      }
    }
    const bool regular = plan.fire;
    if (!regular) {
      if (lk.cooldown || lk.good < 6) return {};
      const auto m = lk.find(tail);
      if (!m.valid() || m.len < 6 || (!m.fwd_hit && m.len < 10)) return {};
      plan = {false, m.src, m.pos, m.len, 0};
    }
    const bool history = plan.src == BurstEdit::SRC_HIST;
    const auto& source = lk.buf_of(plan.src);
    // After learning starts, avoid spending a wide verify on an earlier
    // generated line which resembles the source but contains different IDs.
    const size_t end = history ? prompt_size : source.size();
    auto draft = edits.propose(source, plan.pos, rows, vocab, stop, measure, end);
    const unsigned minimum = lk.has_prediction() ? 16u : 24u;
    if (draft.tokens.size() < minimum - 1 || (!continuing && !draft.replacements)) {
      // Another file in the same prompt may already contain the migrated
      // code. Preserve a strong literal burst, bounded by the prompt, even
      // when the current read also provided an explicit prediction.
      plan.fire = regular && !continuing && !draft.changed;
      if (plan.fire && history) {
        const size_t available = plan.pos < end ? end - plan.pos : 0;
        plan.rows = unsigned(std::min<size_t>(plan.rows, available + 1));
        plan.fire = lk.has_prediction() && plan.len >= 16 && plan.rows >= minimum;
        if (plan.fire) ++literal_runs;
      }
      return {};
    }
    plan.fire = true;
    plan.rows = std::min(rows, unsigned(draft.tokens.size() + 1));
    if (continuing) ++resumed;
    else ++extended;
    return draft;
  }

  void finish(const Plan& plan, const Draft& draft, unsigned rows, unsigned accepted, unsigned bonus) {
    if (accepted + 1 != rows) {
      if (draft.changed) {
        backoff = 4;
        // A counterexample makes subsequent long guesses costly. Return
        // sizing to Burst Edit, retaining verified replacements.
        if (plan.src == BurstEdit::SRC_PRED) fallback = true;
      }
      return;
    }
    const auto pos = draft.resume(accepted, bonus);
    if (pos != BurstEdit::NONE) next = {true, plan.src, pos, plan.len, 0};
  }
};
}  // namespace dankattn
