// Qwen4 vision tower (Qwen3-VL ViT) on a standalone DankAttn vision sub-pack (<pack>/vision,
// written by convert/pack_vision.py). Self-contained: own file mapping, pipelines and prefill matmul
// dispatch, so it runs (and is tested) without the text model.
#pragma once
#include "core/pack.h"
#include "mtl.h"
#include <cstdint>
#include <string>
#include <vector>

namespace qwen {

// Shared layout check for full text+vision and standalone vtower.
bool use_m4_fragment_layout(mtl::Ctx& C);

struct QVision {
  struct Block {
    dankattn::Raw ln1_w, ln1_b, ln2_w, ln2_b, qkv_b, o_b, fc1_b, fc2_b;
    dankattn::Lin qkv, o, fc1, fc2;
  };
  bool ok = false;
  uint32_t nL = 0, H = 0, I = 0, Ipad = 0, nh = 0, hd = 0, ps = 16, tps = 2, merge = 2, side = 48, out_H = 0;
  float eps = 1e-6f, theta = 10000.0f;
  uint32_t image_token_id = 0, video_token_id = 0, vision_start_id = 0, vision_end_id = 0;
  uint32_t mrope_section[3] = {11, 11, 10};
  bool mrope_interleaved = true;
  size_t mapped_bytes = 0;

  // Load <dir>/manifest.json; false (and ok stays false) when there is no vision sub-pack.
  bool load(mtl::Ctx& C, const std::string& dir, bool m4_fragments);
  uint32_t patch_dim() const { return 3u * tps * ps * ps; }
  // pixels: bf16 [T*h*w][still_frame ? 768 : patch_dim] in merge-window order (the HF processor's patch order).
  // When still_frame is true (T == 1), 768-wide (c, y, x) patches are duplicated across tps temporal slices on GPU.
  // Returns f32 [T*h*w/4][out_H], one row per <|image_pad|>, in the same order.
  // When err != nullptr, allocation/runtime failures set *err and return empty instead of aborting.
  std::vector<float> encode(const uint16_t* pixels, uint32_t T, uint32_t h, uint32_t w, double* gpu_ms = nullptr,
                            bool still_frame = false, std::string* err = nullptr);

 private:
  mtl::Ctx* C = nullptr;
  std::vector<id<MTLBuffer>> files;
  dankattn::Lin patch_w, merge_fc1, merge_fc2;
  dankattn::Raw patch_b, pos_embed, merge_ln_w, merge_ln_b, merge_fc1_b, merge_fc2_b;
  std::vector<Block> B;
  id<MTLComputePipelineState> k_mmp[2] = {nil, nil};  // [gs64]
  id<MTLComputePipelineState> k_to_frag, k_to_frag_still, k_patch_pos, k_ln_frag, k_rope, k_attn, k_attn_mma, k_res,
      k_gelu_tanh, k_gelu_erf, k_merge_ln, k_bias_out;
  id<MTLBuffer> dummy = nil, zero_bias = nil;
};

}  // namespace qwen
