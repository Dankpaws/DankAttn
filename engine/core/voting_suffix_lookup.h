#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace dankattn {

// Request-local index. Each hash bucket is a ring of continuation positions
// (the first token AFTER a trigram). Verify collisions against history itself.
template<uint32_t MaxRows>
class VotingSuffixLookup {
  static_assert(MaxRows > 1);
 public:
  static constexpr uint32_t N = 3, MAXLEN = 32, LONG_MATCH = 128, CAND = 32;
  struct Result {
    uint32_t p = 0, match_len = 0, prop_len = 0;
    bool clipped = false;
  };

  void reset() {
    std::fill(count.begin(), count.end(), 0);
    indexed = 0;
  }

  // Decoder owns one append-only history per request, including on resume.
  // Call reset() for in-place edits that preserve both ends of the old prefix.
  void sync(std::span<const uint32_t> history) {
    if (history.size() < indexed ||
        (indexed && (history.front() != first ||
                     !std::equal(boundary.begin(), boundary.end(), history.begin()+indexed-N))))
      reset();
    if (history.size() <= N || history.size() == indexed) return;
    if (count.empty()) {
      // Leave unused slots untouched. Only count[b] entries can be read.
      positions.reset(new uint32_t[BUCKETS * CAND]);
      count.resize(BUCKETS);
    }
    for (uint32_t p = std::max(indexed, N); p < history.size(); ++p) {
      auto b = bucket(history.data()+p-N);
      positions[b*CAND + count[b]++ % CAND] = p;
    }
    indexed = uint32_t(history.size());
    first = history.front();
    std::copy_n(history.end()-N, N, boundary.begin());
  }

  Result find(std::span<const uint32_t> history, std::span<const uint32_t> tail,
              uint32_t room, uint32_t match_cap = MAXLEN) const {
    if (!room || tail.size() < N || !indexed) return {};
    uint32_t b = bucket(tail.data()+tail.size()-N);
    uint32_t limit = uint32_t(std::min<size_t>(std::min(match_cap, LONG_MATCH), tail.size()));
    // Keep only longest matches, grouping by first continuation token.
    // Traversal is newest first, so the first group wins equal vote counts.
    struct Group { uint32_t p, votes; };
    Group groups[CAND];
    uint32_t longest = N, used = 0;
    for (uint32_t i = 0; i < std::min(count[b], CAND); ++i) {
      uint32_t p = positions[b*CAND + (count[b]-1-i) % CAND];
      if (p >= history.size()) continue;
      uint32_t m = 0;
      while (m < limit && m < p && history[p-1-m] == tail[tail.size()-1-m]) ++m;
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
    uint32_t span = longest + std::min(3u, best.votes-1);
    span = std::min(span, MaxRows-1);
    if (best.votes * 2 <= total) span = (span+1)/2;
    span = std::min(span, uint32_t(history.size()-best.p));
    return {best.p, longest, std::min(room, span), room < span};
  }

 private:
  static constexpr uint32_t BUCKETS = 1u << 16;
  static uint32_t bucket(const uint32_t* t) {
    uint64_t h = 1469598103934665603ull;
    for (uint32_t i = 0; i < N; ++i) h = (h ^ t[i]) * 1099511628211ull;
    return uint32_t(h ^ (h >> 32)) % BUCKETS;
  }

  std::unique_ptr<uint32_t[]> positions;
  std::vector<uint32_t> count;
  uint32_t indexed = 0, first = 0;
  std::array<uint32_t, N> boundary{};
};

} // namespace dankattn
