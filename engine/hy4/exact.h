// A single verify produces several independent rows. Keep greedy / seeded
// mask sampling and top logprobs in one submission. Penalties remain serial.
#pragma once
#include "../core/gpu_sample.h"

namespace hy4 {

struct ExactBatch {
  using Sampler = dankattn::GpuSampler;
  using Ids = std::vector<uint32_t>;
  static constexpr uint32_t limit = 16;
  id<MTLComputePipelineState> pipe = nil;
  id<MTLBuffer> masks = nil, results = nil;
  uint32_t cap = 0;
  dankattn::Mtl4Runtime* owner = nullptr;

  void init(mtl::Ctx& c, uint32_t words, dankattn::Mtl4Runtime* runtime) {
    if (!pipe) {
      const auto src = mtl::slurp(mtl::tree_root() + "/engine/kernels/sampling.metal");
      pipe = c.pipe(src, "dank_sample_exact_rows", {{"DANK_SAMPLING_STANDALONE", "1"}, {"DANK_EXACT_ROWS", "1"}});
    }
    if (words > cap) {
      cap = words;
      masks = c.buf(size_t(limit) * words * sizeof(uint32_t));
      results = c.buf(limit * sizeof(Sampler::Out));
      owner = nullptr;
    }
    if (runtime && runtime->enabled && runtime != owner) {
      runtime->add_buffers({masks, results});
      owner = runtime;
    }
  }

  // logits are contiguous, one row per generated position. The caller
  // ensures all positions are independent and provides only valid controls.
  const Sampler::Out* run(mtl::Ctx& c, dankattn::Mtl4Runtime* runtime, id<MTLBuffer> logits, size_t offset,
                          uint32_t count, Sampler::Args a, const Ids* first, const std::vector<Ids>& next,
                          const dankattn::proto::PackedMask* packed) {
    const uint32_t words = (a.V + 31) / 32;
    if (!words || !count || count > limit || (first && count - 1 > next.size()))
      mtl::die("invalid exact sampler span");
    init(c, words, runtime);
    Sampler::Args rows[limit];
    for (uint32_t i = 0; i < count; ++i, ++a.pos) {
      const Ids* ids = !first ? nullptr : i ? &next[i-1] : first;
      a.use_mask = ids && !ids->empty();
      if (a.use_mask) {
        auto dst = (uint32_t*)masks.contents + size_t(i) * words;
        // A long string argument often uses the same DFA mask for
        // several consecutive draft rows. Copy only after comparing
        // every ID, including the last one. Logits and RNG stay per row.
        const auto* prev = i > 1 ? &next[i-2] : first;
        if (i && ids->size() > words && *ids == *prev) {
          std::copy_n(dst - words, words, dst);
        } else if (!packed || !packed->upload(ids, dst, words)) {
          std::fill_n(dst, words, 0u);
          for (uint32_t id : *ids)
            if (id < a.V) dst[id >> 5] |= 1u << (id & 31u);
        }
      }
      rows[i] = a;
    }
    const bool use4 = runtime && runtime->enabled;
    id<MTLCommandBuffer> cb = use4 ? nil : [c.q commandBuffer];
    id<MTLComputeCommandEncoder> e = use4 ? runtime->begin(false) : [cb computeCommandEncoder];
    [e setComputePipelineState:pipe];
    [e setBuffer:logits offset:offset atIndex:0];
    [e setBuffer:masks offset:0 atIndex:1];
    [e setBuffer:results offset:0 atIndex:2];
    [e setBytes:rows length:sizeof(rows[0]) * count atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(1024,1,1)];
    if (use4) runtime->commit_and_wait();
    else {
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) mtl::die("exact sampler", cb.error);
    }
    return (const Sampler::Out*)results.contents;
  }
};

} // namespace hy4
