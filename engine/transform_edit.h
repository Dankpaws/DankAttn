#pragma once
#include "core/burst_edit.h"
#include <array>

namespace dankattn {

// One generate() call. Learn small replacements flanked by literal copies.
// Only committed output teaches the table. Drafts are disposable, even when
// the model changes its mind halfway through a migration.
class TransformEdit {
  using Index = FlatNgramIndex;
  using Tokens = std::vector<uint32_t>;
  static constexpr size_t flank = 4, width = 8;
  struct Rule {
    std::array<uint32_t, width> from{}, to{};
    size_t old_n = 0, new_n = 0;
    uint32_t left = 0, right = 0;
    unsigned hits = 0;
    bool anchored = false;
  };
  std::array<Rule, 16> rules{};
  size_t count = 0, seen;
  const size_t start;

  void record(const uint32_t* a, size_t na, const uint32_t* b, size_t nb, bool anchored = false) {
    for (size_t i = 0; i < count; ++i) {
      auto& r = rules[i];
      if (r.old_n != na || !std::equal(a, a + na, r.from.begin())) continue;
      // A one-sided edit consumes a shared anchor. Distinguish different
      // insertion contexts even when they share the same punctuation.
      if (r.anchored != anchored || (anchored && (a[-1] != r.left || a[na] != r.right))) continue;
      // Ambiguous substitutions stay disabled for the rest of this reply.
      if (r.new_n != nb || !std::equal(b, b + nb, r.to.begin())) r.hits = 0;
      else if (r.hits == 1) { r.hits = 2; active = true; }
      return;
    }
    if (count == rules.size()) return;
    auto& r = rules[count++];
    r.anchored = anchored;
    r.old_n = na;
    r.new_n = nb;
    std::copy_n(a, na, r.from.begin());
    std::copy_n(b, nb, r.to.begin());
    r.left = a[-1];
    r.right = a[na];
    r.hits = 1;
  }

  bool learn(const Index& idx, size_t limit, const Tokens& h, size_t end) {
    if (idx.head.empty()) return false;
    const auto& s = idx.tok;
    const auto* b = h.data() + end - flank;
    // The index points one past the indexed triple. Use the first three
    // tokens of the right flank so a match can end at the last source token.
    unsigned budget = Index::CAND;
    for (auto p = idx.head[Index::bucket_of(b)]; p != Index::NONE && budget; p = idx.prev[p], --budget) {
      if (p >= limit || p < Index::N + flank) continue;
      const auto* a = s.data() + p - Index::N;
      if (a[-1] == b[-1] || !std::equal(b, b + flank, a)) continue;
      // A pure insertion or deletion includes the first common token
      // on the right. Both cursors advance only after that anchor matches.
      const size_t old_max = std::min(width, size_t(p) - Index::N - flank);
      const size_t new_max = std::min(width, end - start - 2 * flank);
      for (size_t i = 0; i <= old_max; ++i) {
        if (i && *(a - i) == Index::SENTINEL) break;
        if (std::find(a - i - flank, a - i, Index::SENTINEL) != a - i) break;
        for (size_t j = i ? 0 : 1; j <= new_max; ++j) {
          if (i && j && *(a - i) == *(b - j)) continue;
          if (!std::equal(a - i - flank, a - i, b - j - flank)) continue;
          const bool anchor = !i || !j;
          if (anchor && (i == width || j == width)) continue;
          record(a - i, i + anchor, b - j, j + anchor, anchor);
          return true;
        }
      }
    }
    return false;
  }

 public:
  bool active = false;
  explicit TransformEdit(size_t prompt_size) : seen(prompt_size), start(prompt_size) {}

  void observe(const BurstEdit& lk, const Tokens& h) {
    while (seen < h.size()) {
      ++seen;
      if (seen - start < 2 * flank) continue;
      if (lk.has_prediction() && learn(lk.pred_idx, lk.pred_idx.tok.size(), h, seen)) continue;
      learn(lk.hist_idx, std::min(start, lk.hist_idx.tok.size()), h, seen);
    }
  }

  // offsets[k] is the source cursor after accepting k draft tokens. A
  // partially verified replacement stays at its source until the last token.
  struct Draft {
    Tokens tokens, offsets;
    std::vector<uint8_t> replaced;  // populated only for diagnostics
    bool changed = false;
    unsigned replacements = 0;

    // The verifier also returns one target-chosen bonus token. It can
    // advance the cursor only when it ends a whole source operation.
    uint32_t resume(size_t accepted, uint32_t bonus) const {
      if (accepted >= tokens.size() || tokens[accepted] != bonus ||
          offsets[accepted + 1] == offsets[accepted]) return Index::NONE;
      return offsets[accepted + 1];
    }
  };

  template<class Stop>
  Draft propose(const Tokens& s, size_t pos, size_t cap, uint32_t vocab, Stop stop, bool measure = false,
                size_t end = SIZE_MAX) const {
    end = std::min(end, s.size());
    Draft d;
    d.offsets.push_back(uint32_t(pos));
    while (pos < end && d.tokens.size() < cap && s[pos] < vocab) {
      const Rule* best = nullptr;
      for (size_t i = 0; i < count; ++i) {
        const auto& r = rules[i];
        if (r.hits < 2 || !pos || r.old_n >= end - pos || s[pos] != r.from[0]) continue;
        const bool left = s[pos - 1] == r.left, right = s[pos + r.old_n] == r.right;
        if (r.anchored ? !(left && right) : !(left || right)) continue;
        if (!std::equal(r.from.begin(), r.from.begin() + r.old_n, s.data() + pos)) continue;
        if (std::any_of(s.begin() + pos, s.begin() + pos + r.old_n, stop)) continue;
        if (!best || r.old_n > best->old_n) best = &r;
      }
      const size_t n = best ? best->new_n : 1;
      for (size_t k = 0; k < n && d.tokens.size() < cap; ++k) {
        const auto t = best ? best->to[k] : s[pos];
        if (t >= vocab) return d;
        d.changed |= best != nullptr;
        d.tokens.push_back(t);
        if (measure) d.replaced.push_back(best != nullptr);
        if (k + 1 == n) {
          pos += best ? best->old_n : 1;
          if (best) ++d.replacements;
        }
        d.offsets.push_back(uint32_t(pos));
        if (stop(t)) return d;
      }
    }
    return d;
  }
};
}  // namespace dankattn
