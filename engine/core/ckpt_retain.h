#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qwen {

// Which recurrent-state checkpoints Model::save_ckpt keeps, oldest first. Checkpoints on the grid (pos a multiple
// of grid) keep the existing rule: the `newest` most recent grid checkpoints, every `far` tokens further back, and
// pinned ones. Counting `newest` over grid checkpoints only keeps off-grid prompt ends from pushing out a grid
// checkpoint when `newest` is small (such as a pooled lane).
// Off-grid checkpoints are prompt ends saved by generate(): only the `ends` newest are kept, whatever their age or
// pin, so they add at most `ends` checkpoints to a conversation. (fork_prefix and restore_ckpt can still pin an
// off-grid checkpoint, which temporarily uses one of the `ckpt_pins` slots until it rotates out.)
struct CkptPos { size_t pos; uint64_t pinned; };

inline std::vector<bool> ckpt_retain(const std::vector<CkptPos>& c, size_t grid, size_t newest, size_t far, size_t ends) {
  size_t grid_rem = 0, off_rem = 0;
  for (auto& k : c) {
    if (k.pos % grid != 0) ++off_rem;
    else ++grid_rem;
  }
  std::vector<bool> keep(c.size());
  for (size_t i = 0; i < c.size(); i++) {
    if (c[i].pos % grid != 0) {
      keep[i] = off_rem-- <= ends;  // older prompt ends go first
    } else {
      keep[i] = grid_rem-- <= newest || c[i].pos % far == 0 || c[i].pinned;
    }
  }
  return keep;
}

}  // namespace qwen
