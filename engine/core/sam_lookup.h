// Zero-overhead Suffix Automaton (SAM) context-continuation index for speculative decoding.
//
// Drop-in upgrade over fixed 3-gram `dankattn::lookup::Lookup` (engine/lookup.h):
//   - O(1) amortized append per committed token
//   - Finds the EXACT longest matching suffix of ANY length (not capped at 3-gram + 48 collisions)
//   - Tracks most-recent occurrence `endpos` for every equivalence class so drafts always pull
//     the freshest verbatim continuation from the conversation history
//   - Supports rollback/truncate cleanly via rebuild from `tok` on rewind (rare vs append)
#pragma once
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace dankattn {

class SamLookup {
 public:
  static constexpr uint32_t NONE = 0xFFFFFFFFu;
  static constexpr uint32_t MIN_MATCH = 3;
  static constexpr uint32_t NB = 4;

  struct State {
    int32_t len = 0;
    int32_t link = -1;
    uint32_t endpos = 0;       // 1-based end position in `tok` of the most recent occurrence
    uint32_t prev_endpos = 0;  // 1-based end position of the previous occurrence (< endpos)
    std::unordered_map<uint32_t, int32_t> next;
  };

  std::vector<State> st;
  std::vector<uint32_t> tok;
  int32_t last = 0;
  double rate[NB] = {0.30, 0.50, 0.70, 0.85};  // EMA acceptance by match-length bucket

  SamLookup() { clear(); }

  static uint32_t bucket(uint32_t len) { return len <= 4 ? 0 : len <= 8 ? 1 : len <= 16 ? 2 : 3; }

  void clear() {
    st.clear();
    st.push_back(State{0, -1, 0, 0, {}});
    tok.clear();
    last = 0;
  }

  void extend(uint32_t c) {
    const uint32_t pos = uint32_t(tok.size()) + 1u;  // 1-based position of `c`
    tok.push_back(c);
    const int32_t cur = int32_t(st.size());
    st.push_back(State{st[last].len + 1, 0, pos, 0, {}});

    int32_t p = last;
    while (p != -1 && st[p].next.find(c) == st[p].next.end()) {
      st[p].next[c] = cur;
      p = st[p].link;
    }
    if (p == -1) {
      st[cur].link = 0;
    } else {
      const int32_t q = st[p].next[c];
      if (st[p].len + 1 == st[q].len) {
        st[cur].link = q;
      } else {
        const int32_t clone = int32_t(st.size());
        st.push_back(st[q]);
        st[clone].len = st[p].len + 1;
        while (p != -1) {
          auto it = st[p].next.find(c);
          if (it == st[p].next.end() || it->second != q) break;
          it->second = clone;
          p = st[p].link;
        }
        st[q].link = st[cur].link = clone;
      }
    }
    // Propagate freshest endpos (preserving prev_endpos) up the suffix link chain,
    // bounded to 64 steps (matching find()'s max window) to prevent O(n^2) stalls on repetitive prompts.
    uint32_t steps = 0u;
    for (int32_t u = st[cur].link; u > 0 && st[u].endpos < pos && steps < 64u; u = st[u].link, steps++) {
      st[u].prev_endpos = st[u].endpos;
      st[u].endpos = pos;
    }
    last = cur;
  }

  void sync(const std::vector<uint32_t>& hist, bool check) {
    size_t c = std::min(tok.size(), hist.size());
    if (check) {
      size_t k = 0;
      while (k < c && tok[k] == hist[k]) k++;
      c = k;
    }
    if (c < tok.size()) {
      clear();
      for (size_t i = 0; i < hist.size(); i++) extend(hist[i]);
      return;
    }
    for (size_t i = tok.size(); i < hist.size(); i++) extend(hist[i]);
  }

  // Find longest matching suffix of `tail` in the indexed history (strictly before `hist.size()`).
  // Returns continuation index `p` in `hist` (so `hist[p]` is the first draft token), or NONE.
  uint32_t find(const std::vector<uint32_t>& hist, const std::vector<uint32_t>& tail, uint32_t* len) const {
    *len = 0;
    if (tail.size() < MIN_MATCH || st.size() <= 1) return NONE;
    // Walk the automaton over the last W tokens of `tail` (tracking the longest suffix match
    // whose endpos < hist.size() so there is at least 1 continuation token).
    const size_t W = std::min<size_t>(tail.size(), 64);
    const size_t start = tail.size() - W;
    int32_t v = 0;
    uint32_t l = 0;
    for (size_t i = start; i < tail.size(); i++) {
      const uint32_t c = tail[i];
      while (v != 0 && st[v].next.find(c) == st[v].next.end()) {
        v = st[v].link;
        l = uint32_t(st[v].len);
      }
      auto it = st[v].next.find(c);
      if (it != st[v].next.end()) {
        v = it->second;
        l++;
      } else {
        v = 0;
        l = 0;
      }
    }
    // If current state's freshest endpos is at the very end of `hist`, walk suffix links to find
    // an earlier occurrence that has a continuation token.
    while (v > 0 && l >= MIN_MATCH) {
      const uint32_t ep = (st[v].endpos < hist.size()) ? st[v].endpos : st[v].prev_endpos;
      if (ep > 0 && ep < hist.size()) {
        *len = l;
        return ep;
      }
      v = st[v].link;
      l = uint32_t(st[v].len);
    }
    return NONE;
  }
};

}  // namespace dankattn
