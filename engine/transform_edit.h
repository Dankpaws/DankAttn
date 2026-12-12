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
    uint32_t left = 0, right = 0, before_left = 0;
    unsigned hits = 0;
    bool anchored = false;
    size_t arg = 0, out = 0, len = 0;

    // Match literal prefix and suffix around a bounded copied argument.
    // A tokenizer may encode successive IDs with different numbers of tokens.
    size_t match_size(const uint32_t* at, size_t available) const {
      if (!len)
        return available > old_n && std::equal(from.begin(), from.begin() + old_n, at) ? old_n : 0;
      if (available <= arg || at[-1] != left || !std::equal(from.begin(), from.begin() + arg, at)) return 0;
      const size_t fixed = old_n - len;
      for (size_t n = 1; n <= 3 && fixed + n < available; ++n) {
        if (at[arg + n - 1] == Index::SENTINEL) break;
        if (at[fixed + n] == right &&
            std::equal(from.begin() + arg + len, from.begin() + old_n, at + arg + n))
          return fixed + n;
      }
      return 0;
    }

    size_t output_size(size_t consumed) const { return new_n + consumed - old_n; }
    bool copies(size_t k, size_t consumed) const {
      return len && k >= out && k < out + (consumed - (old_n - len));
    }
    uint32_t emit(const uint32_t* at, size_t k, size_t consumed) const {
      if (!len || k < out) return to[k];
      if (copies(k, consumed)) return at[arg + (k - out)];
      return to[k + old_n - consumed];
    }

    // Infer one short variable inside two otherwise identical rewrites.
    // Both examples must preserve that value at the same output offset.
    // Keep literal tokens on each side in both source and replacement.
    bool generalize(const uint32_t* a, const uint32_t* b) {
      if (hits != 1 || len || old_n < 3 || new_n < 3 ||
          a[-1] != left || a[old_n] != right) return false;
      size_t i = 0, j = 0;
      while (i < old_n && from[i] == a[i]) ++i;
      while (j < new_n && to[j] == b[j]) ++j;
      if (!i || !j || i >= old_n - 1 || j >= new_n - 1) return false;
      for (size_t n = 1; n <= 3 && i + n < old_n && j + n < new_n; ++n) {
        if (from[i+n-1] != to[j+n-1] || a[i+n-1] != b[j+n-1]) break;
        if (!std::equal(a+i+n, a+old_n, from.begin()+i+n) ||
            !std::equal(b+j+n, b+new_n, to.begin()+j+n)) continue;
        arg = i;
        out = j;
        len = n;
        return true;
      }
      return false;
    }

    bool context_matches(const uint32_t* at, bool have_two) const {
      if (len) return true;  // match_size() checks the variable-length context
      const bool same_left = at[-1] == left, same_right = at[old_n] == right;
      if (!anchored) return same_left || same_right;
      // A deletion can follow a changing row ID (payload_1, payload_2).
      // Require the whole deleted span, its anchor and the next token,
      // plus either the preceding token or the separator before that ID.
      return same_right && (same_left || (old_n > 1 && have_two && at[-2] == before_left));
    }
  };
  std::array<Rule, 16> rules{};
  size_t count = 0, seen;
  const size_t start;

  size_t aligned_at = 0;
  uint32_t aligned_pos = Index::NONE;

  // A paired rewrite or two independent substitutions can establish a
  // source position. Avoid relocking on a lone punctuation change.
  bool record(const uint32_t* a, size_t na, const uint32_t* b, size_t nb, bool anchored = false) {
    for (size_t i = 0; i < count; ++i) {
      auto& r = rules[i];
      if (r.match_size(a, na + 1) != na) continue;
      // A one-sided edit consumes a shared anchor. Distinguish different
      // insertion contexts even when they share the same punctuation.
      if (r.anchored != anchored) continue;
      if ((anchored || r.len) && !r.context_matches(a, true)) continue;
      // Ambiguous substitutions stay disabled for the rest of this reply.
      if (r.output_size(na) != nb) r.hits = 0;
      for (size_t k = 0; r.hits && k < nb; ++k)
        if (r.emit(a, k, na) != b[k]) r.hits = 0;
      if (r.hits == 1) { r.hits = 2; active = true; }
      if (r.hits != 2 || anchored) return false;
      if (r.len) return true;
      for (size_t j = 0; j < count; ++j)
        if (j != i && !rules[j].anchored && rules[j].hits == 2) return true;
      return false;
    }
    if (!anchored) {
      for (size_t i = 0; i < count; ++i) {
        auto& r = rules[i];
        if (r.anchored || r.old_n != na || r.new_n != nb || !r.generalize(a, b)) continue;
        r.hits = 2;
        ++compound;
        active = true;
        return true;
      }
    }
    if (count == rules.size()) return false;
    auto& r = rules[count++];
    r.anchored = anchored;
    r.old_n = na;
    r.new_n = nb;
    std::copy_n(a, na, r.from.begin());
    std::copy_n(b, nb, r.to.begin());
    r.before_left = a[-2];
    r.left = a[-1];
    r.right = a[na];
    r.hits = 1;
    return false;
  }

  bool learn(const Index& idx, size_t limit, const Tokens& h, size_t end, bool prediction) {
    if (idx.head.empty()) return false;
    const auto& s = idx.tok;
    const auto* b = h.data() + end - flank;
    // The index points one past the indexed triple. Use the first three
    // tokens of the right flank so a match can end at the last source token.
    // Repeated rows share the suffix. The newest match may belong to
    // another row and spuriously replace its ID as well as the edit.
    const uint32_t* best = nullptr;
    size_t old_n = 0, new_n = 0, cost = 2 * width + 1;
    unsigned budget = Index::CAND;
    for (auto p = idx.head[Index::bucket_of(b)]; p != Index::NONE && budget; p = idx.prev[p], --budget) {
      if (p >= limit || p < Index::N + flank) continue;
      const auto* a = s.data() + p - Index::N;
      if (!std::equal(b, b + flank, a)) continue;
      if (a[-1] == b[-1]) {
        if (std::equal(a - flank, a, b - flank)) return false;
        continue;
      }
      // A pure insertion or deletion includes the first common token
      // on the right. Both cursors advance only after that anchor matches.
      const size_t old_max = std::min(width, size_t(p) - Index::N - flank);
      const size_t new_max = std::min(width, end - start - 2 * flank);
      for (size_t i = 0; i <= old_max && i < cost; ++i) {
        if (i && *(a - i) == Index::SENTINEL) break;
        if (std::find(a - i - flank, a - i, Index::SENTINEL) != a - i) break;
        for (size_t j = i ? 0 : 1; j <= new_max && i + j < cost; ++j) {
          if (i && j && *(a - i) == *(b - j)) continue;
          if (!std::equal(a - i - flank, a - i, b - j - flank)) continue;
          const bool anchor = !i || !j;
          if (anchor && (i == width || j == width)) continue;
          best = a - i;
          old_n = i;
          new_n = j;
          cost = i + j;
          break;
        }
      }
    }
    if (!best) return false;
    const bool anchor = !old_n || !new_n;
    if (record(best, old_n + anchor, b - new_n, new_n + anchor, anchor) && prediction) {
      aligned_at = end;
      aligned_pos = uint32_t(best - s.data() + old_n + flank);
    }
    return true;
  }

 public:
  bool active = false;
  unsigned compound = 0;
  // Defer the search on long prompts with a small reply budget. If the
  // answer grows into a rewrite, observe() catches up on verified tokens.
  static size_t delay(size_t prompt, size_t budget, bool prediction) {
    if (budget < 64) return SIZE_MAX;
    return !prediction && prompt >= 8192 && budget < prompt / 8 ? 128 : 0;
  }
  explicit TransformEdit(size_t prompt_size) : seen(prompt_size), start(prompt_size) {}

  void observe(const BurstEdit& lk, const Tokens& h) {
    while (seen < h.size()) {
      ++seen;
      if (seen - start < 2 * flank) continue;
      if (lk.has_prediction() && learn(lk.pred_idx, lk.pred_idx.tok.size(), h, seen, true)) continue;
      learn(lk.hist_idx, std::min(start, lk.hist_idx.tok.size()), h, seen, false);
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
      size_t consumed = 1;
      for (size_t i = 0; i < count; ++i) {
        const auto& r = rules[i];
        if (r.hits < 2 || !pos || s[pos] != r.from[0]) continue;
        const auto size = r.match_size(s.data() + pos, end - pos);
        if (!size || !r.context_matches(s.data() + pos, pos >= 2)) continue;
        if (std::any_of(s.begin() + pos, s.begin() + pos + size, stop)) continue;
        if (!best || size > consumed) { best = &r; consumed = size; }
      }
      const size_t n = best ? best->output_size(consumed) : 1;
      for (size_t k = 0; k < n && d.tokens.size() < cap; ++k) {
        const auto t = best ? best->emit(s.data() + pos, k, consumed) : s[pos];
        if (t >= vocab) return d;
        d.changed |= best != nullptr;
        d.tokens.push_back(t);
        if (measure) d.replaced.push_back(best && !best->copies(k, consumed));
        if (k + 1 == n) {
          pos += consumed;
          if (best) ++d.replacements;
        }
        d.offsets.push_back(uint32_t(pos));
        if (stop(t)) return d;
      }
    }
    return d;
  }

  // The last learned right flank is a known source position. Replay from
  // there through the confirmed tail (including the pending target token).
  // Never enter halfway through a substitution, or cross a file separator.
  template<class Stop>
  uint32_t relock(const Tokens& source, const Tokens& tail, uint32_t vocab, Stop stop) const {
    if (aligned_pos == Index::NONE || seen - aligned_at >= 32) return Index::NONE;
    const size_t gap = seen - aligned_at + 1;
    if (gap > tail.size()) return Index::NONE;
    auto d = propose(source, aligned_pos, gap, vocab, stop);
    if (d.tokens.size() != gap || d.offsets[gap] == d.offsets[gap - 1] ||
        !std::equal(d.tokens.begin(), d.tokens.end(), tail.end() - gap)) return Index::NONE;
    return d.offsets.back();
  }
};
}  // namespace dankattn
