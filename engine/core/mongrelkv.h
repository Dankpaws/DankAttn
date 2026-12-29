// Portable C++20 MongrelKV hydration bridge for DankAttn (consumes canonical <mongrelkv.h>).
// Zero duplicated wire codec code; compiles on both Apple Silicon (Metal 4) and Linux hosts.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#ifndef DANKATTN_HAS_MONGRELKV
#if defined(__has_include)
#if __has_include(<mongrelkv.h>)
#define DANKATTN_HAS_MONGRELKV 1
#else
#define DANKATTN_HAS_MONGRELKV 0
#endif
#else
#define DANKATTN_HAS_MONGRELKV 0
#endif
#endif

#if DANKATTN_HAS_MONGRELKV
#include <mongrelkv.h>
#endif

namespace dankattn::mongrelkv {

// Exact match with engine/kernels/attn.metal:18: stays inside each 32-dim chunk.
inline constexpr uint32_t vperm(uint32_t d) {
  return (d & ~31u) + (d & 7u) * 4u + ((d >> 3) & 3u);
}

// Exact inverse of vperm(d) inside each 32-dim chunk: vperm_inv(vperm(d)) == d.
inline constexpr uint32_t vperm_inv(uint32_t p) {
  return (p & ~31u) + ((p & 3u) << 3) + ((p >> 2) & 7u);
}

struct Qwen4Geometry {
  uint32_t H = 0;          // hidden_size
  uint32_t HC = 0;         // hyper-connection stream count
  uint32_t nL = 0;         // num_hidden_layers
  uint32_t vocab = 0;      // vocab_size
  uint32_t nkv = 0;        // num_key_value_heads
  uint32_t hd = 0;         // attention head_dim
  uint32_t ihd = 0;        // indexer head_dim
  uint32_t ratio = 0;      // indexer compress_ratio (pool stride)
  uint32_t nk = 0;         // GDN num_k_heads
  uint32_t nv = 0;         // GDN num_v_heads
  uint32_t dk = 0;         // GDN key_head_dim
  uint32_t dv = 0;         // GDN value_head_dim
  uint32_t dconv = 4;      // GDN conv kernel size (DankAttn allocates 3 = dconv - 1 history rows)
  uint32_t ple_conv_k = 4; // PLE conv kernel size (step.inc: ksz=4, dil=3, hist=9)
  uint32_t ple_ngram = 3;  // PLE ngram size (dilation)
  uint32_t cap = 0;        // serving maximum sequence capacity
  std::vector<uint8_t> is_attn; // [nL]: 1 for QSA attention layer, 0 for GDN linear layer
  std::vector<uint8_t> is_ple;  // [nL]: 1 for PLE conv layer, 0 otherwise
};

struct Qwen4LayerView {
  float* S = nullptr;
  size_t S_bytes = 0;
  float* convh = nullptr;
  size_t convh_bytes = 0;
  void* Kc = nullptr;
  size_t Kc_bytes = 0;
  void* Vc = nullptr;
  size_t Vc_bytes = 0;
  uint16_t* rawk = nullptr;
  size_t rawk_bytes = 0;
  float* bk = nullptr;
  size_t bk_bytes = 0;
  float* plehist = nullptr;
  size_t plehist_bytes = 0;
};

struct Qwen4SlotView {
  std::vector<Qwen4LayerView> layers;
  float* h_last_row = nullptr;
  size_t h_last_row_bytes = 0;
  uint32_t kv_cap = 0; // allocated rows in Kc/Vc/rawk and scale stride for kv8
  bool kv8 = false;    // false = BF16 Kc/Vc, true = Q8_0 (int8 + half scale per 32 dims)
};

struct HydratedQwen4Info {
  uint32_t version = 0;
  uint32_t n_pos = 0;
  uint32_t populated_qsa = 0;
  uint32_t populated_gdn = 0;
  bool mtp_present = false;
  std::vector<uint32_t> tok_hist;
};

inline constexpr bool compiled_in() {
  return DANKATTN_HAS_MONGRELKV != 0;
}

// Two-phase atomic hydration of an MHSP v1/v2 page into a DankAttn Qwen4 slot.
// Phase 1 validates wire framing, magic/version/quant, geometry, buffer sizes,
// and finite conversions into staged host memory without touching any target buffer.
// Phase 2 commits all staged buffers atomically.
// MKKV and CHSP payloads are wire-validated first and then rejected fail-closed as
// unsupported architectures for Qwen4.
bool hydrate_qwen4_slot(const Qwen4Geometry& geom,
                        const Qwen4SlotView& slot,
                        const uint8_t* wire,
                        size_t wire_len,
                        uint32_t pos_offset,
                        size_t suffix_len,
                        HydratedQwen4Info* out_info,
                        std::string* out_err);

// Inspect just the required n_pos from an MHSP wire blob (for elastic KV allocation
// before building Qwen4SlotView). Returns false if not a valid MHSP envelope.
bool peek_mhsp_n_pos(const uint8_t* wire,
                     size_t wire_len,
                     uint32_t* out_n_pos,
                     std::string* out_err);

struct ExtractQwen4Options {
  uint8_t kv_type = 0;       // 0 = F16, 1 = Q8_0
  uint8_t rec_quant = 1;     // 0 = FP32 (v1), 1 = Int8Group32 (v2), 2 = Bf16 (v2)
  uint8_t model_fp[32]{};
  uint8_t tokenizer_fp[32]{};
  uint8_t adapter_fp[32]{};
};

// Extract a canonical MHSP v1/v2 page from a hydrated/prefilled DankAttn Qwen4 slot
// via canonical mk_mhsp_encode (zero duplicated wire codec code).
bool extract_qwen4_slot(const Qwen4Geometry& geom,
                        const Qwen4SlotView& slot,
                        uint32_t n_pos,
                        const uint32_t* tok_hist,
                        size_t tok_hist_len,
                        const ExtractQwen4Options& opts,
                        std::vector<uint8_t>& out_wire,
                        std::string* out_err);

}  // namespace dankattn::mongrelkv
