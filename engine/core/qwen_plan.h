#pragma once
#include "loop_guard.h"
#include "proto.h"

// Scheduling can change cost, never the requested sampling rule or the output limit.
// Pure host policy, also exercised without Metal by tests/test_qwen_plan.cpp.
namespace dankattn::plan {
constexpr uint32_t reserve = 8;

// Include the token that ends the round. The verifier commits the previous
// anchor and all but that last token. Only emission advances the real guard.
template<class EndsRound>
inline uint32_t speculative_prefix(const std::vector<uint32_t>& tokens, sched::LoopGuard guard,
                                   uint32_t limit, EndsRound ends_round) {
  for (uint32_t i = 0; i < tokens.size(); ++i)
    if (ends_round(tokens[i]) || guard.push(tokens[i], limit)) return i + 1;
  return uint32_t(tokens.size());
}

struct Plan {
  uint32_t output;
  bool fits_lane(size_t prompt, uint32_t cap, size_t min_out) const {
    if (!output || cap <= reserve || prompt >= cap - reserve) return false;
    const size_t room = cap - reserve - prompt;
    return room >= output && room > min_out;
  }
};

inline Plan make(const proto::Request& q, uint32_t cap) {
  const size_t n = q.ids.size();
  const uint32_t room = cap > reserve && n < cap - reserve ? uint32_t(cap - reserve - n) : 0;
  return {std::min(q.max_new, room)};
}

// A checkpoint has no draft ring. Leave enough rows to refill it from
// scratch and always leave at least the final prompt token to sample.
constexpr size_t vision_checkpoint_limit(size_t shared_text, size_t prompt, size_t window) {
  const size_t tail = std::max<size_t>(window, 1);
  return prompt > tail ? std::min(shared_text, prompt - tail) : 0;
}

// A main slot can lend the unused end of each cache to up to three lanes.
// Keep the full stride (the int8 scales still live at the end of the slot).
// A borrower needs 16 bytes of values and 1 byte of scales per 16
// owner values. Give all four conversations the same admission limit.
// Leave lookahead and align down to 4K tokens. Check the actual byte
// bounds of every Metal view, including block-key padding, at startup.
struct Loan {
  uint32_t limit = 0, count = 0;
  bool fits_slot(const proto::Request& q) const {
    return q.ids.size() < limit && uint64_t(q.max_new) + reserve <= limit - q.ids.size();
  }
};

constexpr Loan loan(uint32_t cap, uint32_t base, uint32_t lanes) {
  if (!lanes || cap < 262144 || cap % 4096 || base < 32768) return {};
  const uint32_t width = uint32_t(uint64_t(cap - 64) * 16 / (16 + 3 * 17)) / 4096 * 4096;
  if (base >= width) return {};
  return {width, std::min(lanes, 3u)};
}

// The main slot must fit its whole share plus speculative lookahead
// without growing while the workers hold the rest of the budget.
constexpr uint32_t pool_rows = 262144;
constexpr bool elastic_pool(uint32_t cap, uint32_t lookahead) {
  const auto share = loan(cap, 32768, 3);
  return cap > pool_rows && share.count && uint64_t(share.limit) + lookahead <= pool_rows;
}

// Prefer a bounded suffix of this lane's own conversation. A sibling
// borrowing a long system prompt is still a new request.
constexpr bool warm_turn(size_t prompt, size_t reused, bool forked, size_t minimum) {
  return !forked && reused >= minimum && reused > prompt / 2 &&
         reused <= prompt && prompt - reused <= 16384;
}

template<class Groups>
auto oldest_ready(Groups& groups) {
  auto best = groups.end();
  for (auto it = groups.begin(); it != groups.end(); ++it) {
    const auto& g = it->second;
    if (g.empty() || g.size() < g.front()->grp1) continue;
    if (best == groups.end() || g.back()->arrived < best->second.back()->arrived) best = it;
  }
  return best;
}

}  // namespace dankattn::plan
