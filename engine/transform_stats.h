#pragma once
#include "transform_edit.h"
#include <cstdio>

namespace dankattn {

// Generation-local measurements. No token IDs, source text or rule contents
// leave the process. A "miss" is a rejected source proposal, not necessarily
// a physical rollback (a chunk can end exactly at the mismatch).
struct TransformStats {
  using Tokens = std::vector<uint32_t>;
  using Source = BurstEdit::Source;
  using Draft = TransformEdit::Draft;
  unsigned bursts = 0, burst_edits = 0, chain_edits = 0, copies = 0;
  unsigned proposed = 0, tested = 0, accepted = 0, passed = 0;
  unsigned df_compared = 0, df_same = 0, rows = 0, rounds = 0;
  unsigned rollbacks = 0, refed = 0, misses = 0, recovered = 0, abandoned = 0;
  unsigned gap_rounds = 0, gap_tokens = 0;
  double refeed_ms = 0, verify_ms = 0, gap_ms = 0;
  Source lost = BurstEdit::SRC_NONE;
  unsigned at = 0, since = 0, round = 0;
  double before_ms = 0;

  void hit(Source src, unsigned p, unsigned n, unsigned window) {
    if (lost != src || p < at || p - at > window) return;
    ++recovered;
    gap_tokens += n - since;
    gap_rounds += rounds - round;
    gap_ms += verify_ms - before_ms;
    lost = BurstEdit::SRC_NONE;
  }

  // n is the number emitted before the round, a the verified draft prefix.
  // Each round normally emits a+1 tokens. Do not count a stop/budget cut
  // as a mismatch if the bonus token is the proposed token.
  void record(unsigned n, unsigned a, unsigned bonus, unsigned fed, double ms,
              const uint32_t* candidates, unsigned size, const Draft& draft,
              const BurstEdit& lk, Source burst_src, unsigned start,
              const Source* sources = nullptr, const uint32_t* positions = nullptr,
              const Tokens* df = nullptr) {
    const bool burst = burst_src != BurstEdit::SRC_NONE;
    bursts += burst;
    burst_edits += burst && draft.changed;
    chain_edits += !burst && draft.changed && size;
    const auto source = [&](unsigned i) { return burst ? burst_src : sources[i]; };
    const auto offset = [&](unsigned i) {
      return draft.changed ? draft.offsets[i] : burst ? start + i : positions[i];
    };
    for (unsigned i = 0; i < size; ++i) {
      if (source(i) == BurstEdit::SRC_NONE) continue;
      const bool edit = draft.changed && draft.replaced[i];
      proposed += edit;
      if (i < a) {
        hit(source(i), offset(i), n + i, lk.fwd_win);
        copies += !edit;
        accepted += edit;
      }
      if (edit && (i < a || (i == a && candidates[i] != bonus))) ++tested;
      // A neural draft is comparable only up to its first divergence.
      if (edit && i < a && df && i < df->size() &&
          std::equal(candidates, candidates + i, df->begin())) {
        ++df_compared;
        df_same += candidates[i] == (*df)[i];
      }
    }
    if (burst && draft.changed) {
      const auto& buf = lk.buf_of(burst_src);
      for (unsigned i = 0; i < a; ++i) {
        if (start + i >= buf.size() || buf[start + i] == FlatNgramIndex::SENTINEL) break;
        if (candidates[i] != buf[start + i]) { ++passed; break; }
      }
    }
    ++rounds;
    rows += fed;
    verify_ms += ms;
    if (a < size && candidates[a] != bonus && source(a) != BurstEdit::SRC_NONE) {
      ++misses;
      abandoned += lost != BurstEdit::SRC_NONE;
      lost = source(a);
      at = offset(a);
      since = n + a + 1;
      round = rounds;
      before_ms = verify_ms;
    }
  }

  void report(double draft_ms) const {
    std::fprintf(stderr, "EDIT_STATS rounds=%u rows=%u verify_ms=%.3f draft_ms=%.3f bursts=%u"
        " burst_edits=%u chain_edits=%u copies=%u proposed=%u tested=%u accepted=%u passed=%u"
        " df_compared=%u df_same=%u rollbacks=%u refed=%u refeed_ms=%.3f misses=%u"
        " recovered=%u abandoned=%u pending=%u gap_tokens=%u gap_rounds=%u gap_ms=%.3f\n",
        rounds, rows, verify_ms, draft_ms, bursts, burst_edits, chain_edits, copies,
        proposed, tested, accepted, passed, df_compared, df_same, rollbacks, refed,
        refeed_ms, misses, recovered, abandoned, unsigned(lost != BurstEdit::SRC_NONE),
        gap_tokens, gap_rounds, gap_ms);
  }
};
}  // namespace dankattn
