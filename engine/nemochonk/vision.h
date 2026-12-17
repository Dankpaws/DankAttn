#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mtl { struct Ctx; }
namespace nemochonk {
struct NcVision;
struct NcImage {
  const float* pixels; // normalized contiguous RGB [3,height,width]
  uint32_t height, width; // positive multiples of 28, up to 1540
};

// Context must outlive the tower. Returns null if the overlay is absent.
std::shared_ptr<NcVision> nc_vision_load(mtl::Ctx& ctx, const std::string& pack_dir);
// Concatenated FP32 [sum(height*width/784),3072], in prompt order.
std::vector<float> nc_vision_encode_images(const NcVision& tower, const std::vector<NcImage>& images,
                                           std::string* error = nullptr);
// On count mismatch return false without changing any rows. Call before block 0
// on CPU-visible FP32 [M,3072] or BF16 [M,3,3072] after nc_embed_repeat.
bool nc_vision_splice_embeddings(const uint32_t* ids, size_t M, const std::vector<float>& images,
                                 float* embeddings);
bool nc_vision_splice_embeddings(const uint32_t* ids, size_t M, const std::vector<float>& images,
                                 uint16_t* streams);
} // namespace nemochonk
