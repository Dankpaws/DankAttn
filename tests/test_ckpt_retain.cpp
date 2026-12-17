#include "core/ckpt_retain.h"
#include <cassert>

int main() {
  using qwen::CkptPos;
  const auto kept = [](const std::vector<CkptPos>& c, size_t newest = 8, size_t ends = 2) {
    std::vector<size_t> out;
    auto k = qwen::ckpt_retain(c, 1024, newest, 8192, ends);
    for (size_t i = 0; i < c.size(); i++) if (k[i]) out.push_back(c[i].pos);
    return out;
  };
  // Grid only: the existing rule (8 newest, every 8192, pinned).
  std::vector<CkptPos> g;
  for (size_t p = 4096; p <= 49152; p += 4096) g.push_back({p, 0});
  g[0].pinned = 3;
  assert((kept(g) == std::vector<size_t>{4096, 8192, 16384, 20480, 24576, 28672, 32768, 36864, 40960, 45056, 49152}));
  // Prompt ends: each new one is kept, and only the two newest survive, even pinned or outside the newest window.
  std::vector<CkptPos> c{{4096, 0}, {5000, 9}, {8192, 0}, {9001, 0}, {12288, 0}, {14333, 0}};
  assert((kept(c) == std::vector<size_t>{4096, 8192, 9001, 12288, 14333}));
  assert((kept(c, 2) == std::vector<size_t>{8192, 9001, 12288, 14333}));  // a lane keeps 2 grid ones
  assert((kept(c, 8, 0) == std::vector<size_t>{4096, 8192, 12288}));
  // Off-grid prompt ends do not displace grid checkpoints from the `newest` grid window (even without % 8192).
  std::vector<CkptPos> non_far{{4096, 0}, {5000, 0}, {12288, 0}, {14333, 0}};
  assert((kept(non_far, 2) == std::vector<size_t>{4096, 5000, 12288, 14333}));
  assert((kept({{4096, 0}, {5000, 0}, {12288, 0}, {13312, 0}, {14333, 0}}, 2) ==
          std::vector<size_t>{5000, 12288, 13312, 14333}));
  // A prompt end that is the only checkpoint is kept; grid positions never count as prompt ends.
  assert((kept({{2111, 0}}) == std::vector<size_t>{2111}));
  assert((kept({{1024, 0}, {2048, 0}}, 1) == std::vector<size_t>{2048}));
  return 0;
}
