#pragma once
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <type_traits>
#include "dsa_args.h"

namespace nemochonk {
inline constexpr char FAMILY[] = "nemochonk", BINARY[] = "build/dankattn-nemochonk";
constexpr uint32_t PORT = 8345, D = 3072, VOCAB = 262144, MAX_CTX = 1 << 20, MAXM = 16;
#ifndef DANKATTN_NC_PFM
#define DANKATTN_NC_PFM 2048
#endif
constexpr uint32_t PFM = DANKATTN_NC_PFM;
static_assert(PFM >= 2048 && PFM <= 8192 && PFM % 16 == 0,
              "NemoChonk prefill capacity must be 2048..8192 in whole 16-row fragments");
inline bool tail_fold_enabled() {
  const char* value = std::getenv("DANKATTN_NC_TAIL_FOLD");
  return !value || std::string_view(value) != "0";
}
constexpr float NORM_EPS = 1e-5f, MAX_FORGET = .1f, INDEX_EPS = 1e-6f;
constexpr uint32_t N_STREAMS = 3, N_SUBLAYERS = 72, N_BLOCKS = 40, N_GDP = 32, N_DSA = 8;
constexpr uint32_t N_MOE = 28, N_DENSE = 4, N_NO_FFN = 8; // 40 mixers minus 32 FFNs in the checkpoint pattern
constexpr bool TRUNK_FP8_KV = true, MTP_FP8_KV = false;
constexpr uint32_t GDP_HEADS = 24, DK = 128, DV = 64, K_HH = 3, CONV_K = 4;
constexpr uint32_t QKV = GDP_HEADS * (DK + K_HH * (DK + DV)), O_GATE = GDP_HEADS * DV;
constexpr uint32_t Q_HEADS = 16, KV_HEADS = 1, HEAD_DIM = 256, INDEX_HEADS = 4, INDEX_DIM = 128;
constexpr uint32_t INDEX_TOPK = 2048, FP8_GROUP = 128, ASPLIT = 16, MX_GROUP = 32;
constexpr float ATTN_SCALE = 1.f / 16, ROUTED_SCALE = 3.16f, CLAMP = 16.f;
constexpr uint32_t EXPERTS = 512, TOP_K = 10, LATENT = 768, EXPERT_H = 4096, SHARED_H = 4096;
constexpr uint32_t DENSE_H = 12288, MTP_LAYERS = 1, MTP_DEPTH = 3, MAX_MTP_DEPTH = 4;
constexpr uint32_t VIT_LAYERS = 30, D_VIT = 2048, VIT_HEADS = 16, VIT_DIM = 128;
constexpr uint32_t PATCH = 14, MERGE = 2, MAX_IMAGE = 1540, MERGED_D = D_VIT * MERGE * MERGE;
constexpr float VIT_THETA = 1e4f;
constexpr uint32_t EOS = 2, IMG = 10, IMG_BREAK = 12, IMG_END = 13, THINK = 34, THINK_END = 35;
constexpr uint64_t WIRED_LIMIT = 173ull << 29; // 86.5 GiB

constexpr uint32_t score_stride(uint32_t width, uint32_t parts) {
  return 2*width + 3 + 257*parts;
}

// Include the widest metadata layout so even a tiny override can hold
// a complete query tile at the maximum configured context.
constexpr uint64_t score_tile_bytes(uint32_t cap) {
  return uint64_t(NC_IDX_BQ)*score_stride(cap,32)*sizeof(uint32_t);
}

inline uint64_t requested_score_bytes(uint32_t cap, uint64_t available) {
  uint32_t mb = cap >= 65536 && available >= (1024ull<<20) ? 1024 : 256;
  if (const char* value = std::getenv("DANKATTN_NC_SCORE_MB")) {
    const char* end = value + std::string_view(value).size();
    uint32_t parsed = 0;
    auto result = std::from_chars(value,end,parsed);
    if (result.ec == std::errc{} && result.ptr == end && parsed) mb = parsed;
  }
  const uint64_t full = uint64_t(PFM)*score_stride(cap,4)*sizeof(uint32_t);
  return std::min({available,full,std::max(score_tile_bytes(cap),uint64_t(mb)<<20)});
}

constexpr uint64_t score_bytes(uint32_t cap, uint64_t available = WIRED_LIMIT) {
  if (!cap) return 0;
  // Compile-time arena estimates retain the original environment-free limit.
  if (std::is_constant_evaluated())
    return std::min<uint64_t>({available,uint64_t(PFM)*cap*sizeof(uint32_t),256u<<20});
  return requested_score_bytes(cap,available);
}

constexpr uint32_t score_rows(uint32_t cap, uint32_t stride) {
  return uint32_t(score_bytes(cap) / sizeof(uint32_t) / stride);
}

constexpr uint32_t score_batch_rows(uint64_t bytes, uint32_t stride, uint32_t rows) {
  const uint64_t fit = bytes / sizeof(uint32_t) / stride;
  return fit >= rows ? rows : uint32_t(fit / NC_IDX_BQ * NC_IDX_BQ);
}

constexpr uint64_t scratch_bytes(uint32_t cap) {
  // Reserve 1.25 MiB per prefill row including fixed buffers and alignment.
  // FP32 residual streams add two bytes per element over the BF16 arena.
  return uint64_t(PFM)*((1280u<<10) + N_STREAMS*D*2) + score_bytes(cap);
}

inline constexpr std::string_view PATTERN =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
struct Block {
  uint32_t mixer_layer, ffn_layer, cache; // cache index within this mixer family
  bool gdp, moe, dense;
};
inline constexpr auto BLOCKS = [] {
  std::array<Block, N_BLOCKS> table{};
  uint32_t g = 0, a = 0, b = 0, e = 0, d = 0;
  for (uint32_t i = 0; i < PATTERN.size();) {
    uint32_t m = i++;
    bool gdp = PATTERN[m] == 'M';
    if (!gdp && PATTERN[m] != '*') throw "invalid mixer";
    bool moe = i < PATTERN.size() && PATTERN[i] == 'E';
    bool dense = i < PATTERN.size() && PATTERN[i] == '-';
    table[b++] = {m, moe || dense ? i++ : N_SUBLAYERS, gdp ? g++ : a++, gdp, moe, dense};
    e += moe;
    d += dense;
  }
  if (g != N_GDP || a != N_DSA || b != N_BLOCKS || e != N_MOE || d != N_DENSE || b-e-d != N_NO_FFN) throw "bad topology";
  return table;
}();
static_assert(PATTERN.size() == N_SUBLAYERS && QKV == 16896);
} // namespace nemochonk
