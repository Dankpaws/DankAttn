// Shared CLI helpers (binary token-ID loading, FNV-1a logit hashing, CSV parsing) for DankAttn binaries.
#pragma once
#include "../mtl.h"
#include "env.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace dankattn::cli {

inline std::vector<uint32_t> read_ids(const std::string& path) {
  std::string s = mtl::slurp(path);
  std::vector<uint32_t> v(s.size() / 4);
  if (!v.empty()) memcpy(v.data(), s.data(), v.size() * 4);
  return v;
}

}  // namespace dankattn::cli
