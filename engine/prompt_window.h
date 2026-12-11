#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace dankattn {
// Hashing M new rows only reads the preceding order-1 tokens, including EOS.
// Own the window so background lookups can outlive mutations of the sequence.
inline std::vector<uint32_t> prompt_window(const std::vector<uint32_t>& history,
                                           const uint32_t* rows, size_t count, size_t order) {
  const size_t keep = std::min(history.size(), order - 1);
  std::vector<uint32_t> out;
  out.reserve(keep + count);
  out.insert(out.end(), history.end() - keep, history.end());
  out.insert(out.end(), rows, rows + count);
  return out;
}
}
