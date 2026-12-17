#pragma once
#include "config.h"
#include "../core/mtl4.h"
#include "../core/proto.h"
#include <memory>
#include <span>

// Integration boundary: pack v1, raw BF16 rows and mm2 MX codes with exact UE8M0 aux scales.
// All engine-facing activations are row-major floats except BF16 streams,
// embedding rows and the packed left operands. Target and MTP logits/hidden
// have distinct lifetimes. Each step completes before host sampling or restore.
// OPUS VisImg pads each whole frame to 768 BF16 values per patch.
// Read the first h*w*588 values as contiguous row-major CHW patches.
namespace nemochonk {
using Tokens = std::vector<uint32_t>;
using Rows = std::span<const uint32_t>;

struct Model {
  struct Impl;
  mtl::Ctx C;
  dankattn::Mtl4Runtime gpu;
  std::unique_ptr<Impl> impl;
  id<MTLBuffer> logits = nil;
  uint32_t cap, pos = 0, mtp_pos = 0;
  bool has_mtp = false, profile = false;
  double gpu_ms = 0;
  std::map<std::string, double> timings;

  Model(const std::string& pack, uint32_t capacity);
  ~Model();
  void reset();
  void save();
  void restore();
  std::string images(Rows ids, const std::vector<dankattn::proto::VisImg>& imgs,
                     const std::atomic<bool>* cancel = nullptr);
  void step(Rows ids, bool want_logits = true, bool prefill = false);
  // One token per target row, valid until the next greedy step.
  Rows step_greedy(Rows ids, bool prefill = false);
  // Depth zero advances the shifted prefix without projecting logits.
  Tokens draft_multi(Rows shifted, uint32_t depth);
  const float* row(size_t r) const { return (const float*)logits.contents + r * VOCAB; }
};
} // namespace nemochonk
