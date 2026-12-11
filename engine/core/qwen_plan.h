#pragma once
#include "proto.h"

// Scheduling can change cost, never the requested sampling rule or the output limit.
// Pure host policy, also exercised without Metal by tests/test_qwen_plan.cpp.
namespace dankattn::plan {
constexpr uint32_t reserve = 8;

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
