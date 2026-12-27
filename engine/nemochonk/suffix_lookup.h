#pragma once
#include "config.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace nemochonk {

// Request-local 3-gram suffix index using a flat open-bucket intrusive chain:
// Amortized O(1) insert, zero ring eviction in long coding sessions, and ~0.75 MiB at 64K
// (vs 8.25 MiB for the old 64K x 32 ring). Verify collisions against history.
class SuffixLookup {
 public:
  static constexpr uint32_t N = 3, MAXLEN = 32, LONG_MATCH = 128, CAND = 32;
  static constexpr uint32_t NONE = 0xFFFFFFFFu;

  struct Result {
    uint32_t p = 0, match_len = 0, prop_len = 0;
    bool clipped = false;
  };

  void init(uint32_t capacity) {
    const uint32_t cap = std::max<uint32_t>(capacity, 1024);
    uint32_t buckets = 1;
    while (buckets < cap * 2 && buckets < (1u << 21)) buckets <<= 1;
    head_.assign(buckets, NONE);
    prev_.assign(cap, NONE);
    mask_ = buckets - 1;
    indexed_ = 0;
    first_ = 0;
  }

  void reset() noexcept {
    if (!head_.empty()) std::fill(head_.begin(), head_.end(), NONE);
    if (!prev_.empty()) std::fill(prev_.begin(), prev_.end(), NONE);
    indexed_ = 0;
    first_ = 0;
  }

  // Decoder owns one append-only history per request, including on resume.
  // Call reset() for in-place edits that preserve both ends of the old prefix.
  // Zero heap allocations once capacity covers history.size().
  void sync(std::span<const uint32_t> history) {
    if (history.size() < indexed_ ||
        (indexed_ && (history.front() != first_ ||
                      !std::equal(boundary_.begin(), boundary_.end(),
                                  history.begin() + ptrdiff_t(indexed_ - N)))))
      reset();
    if (history.size() <= N || history.size() == indexed_) return;

    // Grow heads and links together. Keeping the initial mask would let
    // collisions exhaust the bounded candidate scan before old matches.
    // init resets indexed_ so the loop rebuilds once per capacity doubling.
    if (history.size() > prev_.size()) init(next_cap(uint32_t(history.size())));

    for (uint32_t p = std::max<uint32_t>(indexed_, N); p < history.size(); ++p) {
      const uint32_t h = bucket(history.data() + p - N);
      uint32_t& slot = head_[h & mask_];
      prev_[p] = slot;
      slot = p;
    }
    indexed_ = uint32_t(history.size());
    first_ = history.front();
    std::copy_n(history.end() - N, N, boundary_.begin());
  }

  Result find(std::span<const uint32_t> history, std::span<const uint32_t> tail,
              uint32_t room, uint32_t match_cap = MAXLEN) const noexcept {
    if (!room || tail.size() < N || !indexed_ || head_.empty()) return {};
    const uint32_t h = bucket(tail.data() + tail.size() - N);
    const uint32_t limit = uint32_t(std::min<size_t>(std::min(match_cap, LONG_MATCH), tail.size()));
    // Keep only longest matches, grouping by first continuation token.
    // Traversal is newest first, so the first group wins equal vote counts.
    struct Group { uint32_t p, votes; };
    Group groups[CAND];
    uint32_t longest = N, used = 0, seen = 0;
    for (uint32_t p = head_[h & mask_]; p != NONE && seen < CAND; p = prev_[p], ++seen) {
      if (p >= history.size()) continue;
      uint32_t m = 0;
      while (m < limit && m < p && history[p - 1 - m] == tail[tail.size() - 1 - m]) ++m;
      if (m < longest) continue;
      if (m > longest) {
        longest = m;
        used = 0;
      }
      uint32_t j = 0;
      while (j < used && history[groups[j].p] != history[p]) ++j;
      if (j == used) groups[used++] = {p, 1};
      else ++groups[j].votes;
    }
    if (!used) return {};
    Group best = groups[0];
    uint32_t total = best.votes;
    for (uint32_t j = 1; j < used; ++j) {
      total += groups[j].votes;
      if (groups[j].votes > best.votes) best = groups[j];
    }
    // Start at three rows for a lone trigram. Reward corroboration by
    // up to three rows. Halve the budget without a majority.
    uint32_t span = longest + std::min(3u, best.votes - 1);
    span = std::min(span, MAXM - 1);
    if (best.votes * 2 <= total) span = (span + 1) / 2;
    span = std::min(span, uint32_t(history.size() - best.p));
    return {best.p, longest, std::min(room, span), room < span};
  }

 private:
  static uint32_t next_cap(uint32_t n) noexcept {
    uint32_t cap = 16384;
    while (cap < n) cap <<= 1;
    return cap;
  }

  static uint32_t bucket(const uint32_t* t) noexcept {
    uint64_t h = 1469598103934665603ull;
    for (uint32_t i = 0; i < N; ++i) h = (h ^ t[i]) * 1099511628211ull;
    return uint32_t(h ^ (h >> 32));
  }

  std::vector<uint32_t> head_;
  std::vector<uint32_t> prev_;
  uint32_t mask_ = 0;
  uint32_t indexed_ = 0, first_ = 0;
  std::array<uint32_t, N> boundary_{};
};

} // namespace nemochonk
