// PLE n-gram embedding rows, gathered on the CPU from an SSD-resident table.
#pragma once
#include "core/pack_identity.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace qwen {

struct NgramTable {
  dankattn::PackIdentity pack_identity;
  struct Shard { const uint8_t *w, *s, *b; uint64_t rows; };
  std::vector<Shard> shards;
  std::vector<int64_t> head_size, head_off, mult;
  uint32_t ngram_size = 3, heads_per = 8, dim = 160, group = 32, eos = 0, H = 0, bits = 4;
  bool inl = false;  // 8-bit inline layout: per row bf16 scale[G], bf16 bias[G], uint8 code[dim]
  bool fp16 = false;
  uint64_t rows_per_shard = 0;
  uint32_t files = 0;  // distinct files the shards live in (bounds concurrent page faults, see rows_bf16)
  mutable std::unique_ptr<uint8_t[]> cache_buf;
  size_t cache_mask = 0;
  size_t cache_stride = 0;
  bool cache_get(uint64_t row, uint16_t* dst) const;
  void cache_put(uint64_t row, const uint16_t* src) const;

  NgramTable(const std::string& json_path, uint32_t hidden);
  // Embedding rows for the last M tokens of `hist`, written as bf16 in the matmul
  // left-operand fragment layout (K = heads * dim).
  void rows_frag(const std::vector<uint32_t>& hist, uint32_t M, uint16_t* frag, bool exclusive = false) const;
  // Same rows written at rows row0.. of a frag the caller has zeroed (row0 + M <= 16).
  void rows_frag_at(const std::vector<uint32_t>& hist, uint32_t M, uint32_t row0, uint16_t* frag) const;
  // Plain [M][heads * dim] bf16 rows (what the f32 and frag forms are built from).
  void rows_bf16(const std::vector<uint32_t>& hist, uint32_t M, uint16_t* out, bool exclusive = false) const;
  // Plain [M][heads * dim] f32 rows (tests).
  void rows_f32(const std::vector<uint32_t>& hist, uint32_t M, float* out) const;
};

}  // namespace qwen
