#pragma once
#include <algorithm>
#include <cstdint>

namespace nemochonk {
// Measure elapsed cost for the entire batch, and useful tokens per lane.
// A lane that abandons draft KV must stay on AR until its next admission.
struct LanePolicy {
  uint32_t depth = 1, samples = 0, tokens = 0, full = 0;
  double elapsed = 0;
  void observe(uint32_t tried, uint32_t kept, double ms, double baseline, uint32_t limit) {
    if (!depth || !tried || baseline <= 0) return;
    elapsed += ms;
    tokens += kept;
    full += kept == tried + 1;
    if (++samples < 8) return;
    const double gain = tokens * baseline / elapsed;
    if (gain < 0.97) --depth;
    else if (gain > 1.05 && full >= 4 && depth < limit) ++depth;
    else if (full <= 1 && depth > 1) --depth;
    elapsed = 0;
    samples = tokens = full = 0;
  }
};
}
