#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef __APPLE__
#include <compression.h>
#endif

// Transparent, Play-2-ready SSD checkpoint & page store for NemoChonk's paged Radix pool.
// Pure C++20 (no ObjC/Metal dependency) so all hashing, layout, checksum, dedup,
// and quota logic unit-tests directly on Linux as well as macOS.
namespace nemochonk::kvstore {

constexpr uint32_t PAGE_MAGIC = 0x50434E44u; // "DNCP"
constexpr uint32_t CKPT_MAGIC = 0x43434E44u; // "DNCC"
// V1 entries do not identify the active adapter or draft provenance.
constexpr uint32_t FORMAT_VER = 2u;
constexpr uint32_t PAGE_TOKENS = 256u;
constexpr uint32_t SUBBLOCK_TOKENS = 16u;
constexpr uint32_t SUBBLOCKS_PER_PAGE = PAGE_TOKENS / SUBBLOCK_TOKENS; // 16
constexpr uint32_t TRUNK_LAYERS = 8u;

// Per-token byte strides (exact match with nemochonk.mm copy_page_tokens).
constexpr size_t TRUNK_K_STRIDE = 256;
constexpr size_t TRUNK_V_STRIDE = 256;
constexpr size_t TRUNK_SK_STRIDE = 8;
constexpr size_t TRUNK_SV_STRIDE = 8;
constexpr size_t TRUNK_KV_STRIDE = TRUNK_K_STRIDE + TRUNK_V_STRIDE + TRUNK_SK_STRIDE + TRUNK_SV_STRIDE; // 528
constexpr size_t TRUNK_IDX_STRIDE = 128;
constexpr size_t TRUNK_ISC_STRIDE = 4;
constexpr size_t TRUNK_INDEX_STRIDE = TRUNK_IDX_STRIDE + TRUNK_ISC_STRIDE; // 132

constexpr size_t DRAFT_K_STRIDE = 512;
constexpr size_t DRAFT_V_STRIDE = 512;
constexpr size_t DRAFT_IDX_STRIDE = 128;
constexpr size_t DRAFT_ISC_STRIDE = 4;
constexpr size_t DRAFT_TOTAL_STRIDE = DRAFT_K_STRIDE + DRAFT_V_STRIDE + DRAFT_IDX_STRIDE + DRAFT_ISC_STRIDE; // 1156

constexpr size_t PAGE_TRUNK_INDEX_BYTES = TRUNK_LAYERS * PAGE_TOKENS * TRUNK_INDEX_STRIDE; // 270,336
constexpr size_t PAGE_TRUNK_KV_BYTES = TRUNK_LAYERS * PAGE_TOKENS * TRUNK_KV_STRIDE;       // 1,081,344
constexpr size_t PAGE_DRAFT_BYTES = PAGE_TOKENS * DRAFT_TOTAL_STRIDE;                      // 295,936

inline size_t page_raw_bytes(bool has_mtp) {
  return PAGE_TRUNK_INDEX_BYTES + PAGE_TRUNK_KV_BYTES + (has_mtp ? PAGE_DRAFT_BYTES : 0);
}

inline size_t tail_raw_bytes(uint32_t tokens, bool has_mtp) {
  return size_t(tokens) * (TRUNK_LAYERS * (TRUNK_INDEX_STRIDE + TRUNK_KV_STRIDE) + (has_mtp ? DRAFT_TOTAL_STRIDE : 0));
}

struct Hash128 {
  uint64_t h0 = 0, h1 = 0;
  bool operator==(const Hash128& o) const { return h0 == o.h0 && h1 == o.h1; }
  bool operator!=(const Hash128& o) const { return !(*this == o); }
  std::string hex() const {
    char buf[34];
    std::snprintf(buf, sizeof(buf), "%016llx_%016llx",
                  (unsigned long long)h0, (unsigned long long)h1);
    return std::string(buf);
  }
};

struct Hash128Hasher {
  size_t operator()(const Hash128& h) const noexcept {
    return size_t(h.h0 ^ (h.h1 * 0x9e3779b97f4a7c15ull));
  }
};

inline uint64_t fnv1a_64(const void* data, size_t len, uint64_t seed = 14695981039346656037ull) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h = seed;
  for (size_t i = 0; i < len; ++i) {
    h ^= uint64_t(p[i]);
    h *= 1099511628211ull;
  }
  return h;
}

inline Hash128 hash128_step(uint64_t pack_fp, Hash128 prev, const void* data, size_t len, uint64_t domain) {
  uint64_t hdr[4] = {pack_fp, prev.h0, prev.h1, domain};
  uint64_t a = fnv1a_64(hdr, sizeof(hdr), 14695981039346656037ull);
  a = fnv1a_64(data, len, a);
  uint64_t b = fnv1a_64(hdr, sizeof(hdr), 0x84222325cbf29ce4ull ^ domain);
  b = fnv1a_64(data, len, b);
  return {a, b};
}

// AR and draft-bearing pages can have the same target K/V but different
// draft K/V. Draft row i consumes token i+1, including at a page boundary.
inline std::vector<Hash128> chain_page_prefixes(uint64_t pack_fp, const uint32_t* ids, uint32_t n_full_pages,
                                               uint32_t adapter, bool has_mtp, bool speculative) {
  std::vector<Hash128> out(n_full_pages);
  const bool shifted = has_mtp && speculative;
  Hash128 cur{FORMAT_VER, adapter | (uint64_t(has_mtp) << 32) | (uint64_t(shifted) << 33)};
  for (uint32_t p = 0; p < n_full_pages; ++p) {
    cur = hash128_step(pack_fp, cur, ids + size_t(p) * PAGE_TOKENS,
                       (PAGE_TOKENS + uint32_t(shifted)) * sizeof(uint32_t), 0x50414745ull);
    out[p] = cur;
  }
  return out;
}

// Matching IDs and shifted labels are necessary but insufficient. A short
// continuation and a wide prefill can produce different KV for the same IDs.
// Use the checksum of the actual uncompressed page, independent of its codec.
inline Hash128 page_id(uint64_t pack_fp, Hash128 prefix, uint64_t payload_hash) {
  return hash128_step(pack_fp, prefix, &payload_hash, sizeof(payload_hash), 0x53544154ull);
}

inline Hash128 checkpoint_hash(uint64_t pack_fp, const uint32_t* ids, size_t n_tokens,
                               uint32_t mtp_pos, uint32_t pending, bool speculative, bool has_logits,
                               uint32_t adapter, bool has_mtp) {
  uint64_t meta[4] = {uint64_t(n_tokens), uint64_t(mtp_pos), uint64_t(pending),
                      (uint64_t(has_mtp) << 2) | (uint64_t(speculative) << 1) | uint64_t(has_logits)};
  Hash128 h = hash128_step(pack_fp, {FORMAT_VER, adapter}, meta, sizeof(meta), 0x434B5054ull);
  return hash128_step(pack_fp, h, ids, n_tokens * sizeof(uint32_t), 0x544F4B53ull);
}

struct PageHeader {
  uint32_t magic = PAGE_MAGIC;
  uint32_t version = FORMAT_VER;
  uint32_t flags = 0; // bit 0: has_mtp, bit 1: lz4
  uint32_t n_dsa = TRUNK_LAYERS;
  uint32_t page_size = PAGE_TOKENS;
  uint32_t subblock_size = SUBBLOCK_TOKENS;
  uint64_t raw_bytes = 0;
  uint64_t stored_bytes = 0;
  uint64_t payload_hash = 0;
  uint64_t pack_fp = 0;
  Hash128 id{};
};

struct CkptHeader {
  uint32_t magic = CKPT_MAGIC;
  uint32_t version = FORMAT_VER;
  uint32_t flags = 0; // bit 0: speculative, bit 1: has_logits, bit 2: has_mtp, bit 3: lz4_body
  uint32_t n_tokens = 0;
  uint32_t n_imm_pages = 0;
  uint32_t tail_tokens = 0;
  uint32_t mtp_pos = 0;
  uint32_t pending = 0;
  uint32_t adapter = 0;
  uint32_t page_size = PAGE_TOKENS;
  uint64_t pack_fp = 0;
  uint64_t gdp_bytes = 0;
  uint64_t tail_kv_bytes = 0;
  uint64_t stored_body_bytes = 0;
  uint64_t payload_hash = 0;
  uint64_t index_hash = 0;

  uint64_t checksum(Hash128 id, const std::vector<Hash128>& pages) const {
    // The checkpoint ID already covers the token sequence. Bind the page
    // references, flags, lengths and body digest to it as well.
    uint64_t h = fnv1a_64(this, offsetof(CkptHeader, index_hash));
    h = fnv1a_64(&id, sizeof(id), h);
    return fnv1a_64(pages.data(), pages.size() * sizeof(Hash128), h);
  }

  bool valid_layout(uint64_t fp, uint64_t file_bytes) const {
    if (magic != CKPT_MAGIC || version != FORMAT_VER || pack_fp != fp || page_size != PAGE_TOKENS ||
        (flags & ~15u) || !n_tokens || n_tokens > (1u << 20) || pending > n_tokens || pending > 16) return false;
    const bool draft = (flags & 5u) == 5u;
    if (draft && (!pending || mtp_pos != n_tokens - pending)) return false;
    if (n_imm_pages != (draft ? mtp_pos : n_tokens) / PAGE_TOKENS ||
        tail_tokens != n_tokens - n_imm_pages * PAGE_TOKENS ||
        tail_kv_bytes != tail_raw_bytes(tail_tokens, flags & 4u)) return false;
    const uint64_t header = sizeof(*this) + n_tokens * sizeof(uint32_t) + n_imm_pages * sizeof(Hash128);
    if (header > file_bytes || stored_body_bytes != file_bytes - header ||
        gdp_bytes > UINT64_MAX - tail_kv_bytes) return false;
    const uint64_t raw = gdp_bytes + tail_kv_bytes;
    return flags & 8u ? stored_body_bytes && stored_body_bytes < raw : stored_body_bytes == raw;
  }
};

struct LayerPlanes {
  void* k = nullptr;
  void* v = nullptr;
  void* sk = nullptr;
  void* sv = nullptr;
  void* index = nullptr;
  void* scale = nullptr;
};

struct KvBuffers {
  std::array<LayerPlanes, TRUNK_LAYERS> trunk{};
  LayerPlanes draft{};
  bool has_mtp = false;
};

// Pack one full physical 256-token page into Play-2-ready layer-major + 16-token sub-block layout.
inline void pack_full_page(const KvBuffers& kv, uint32_t pid, std::vector<uint8_t>& out) {
  out.resize(page_raw_bytes(kv.has_mtp));
  uint8_t* dst = out.data();
  const size_t base_tok = size_t(pid) * PAGE_TOKENS;

  // 1. Trunk Index Plane (layer-major, 256 tokens contiguous per layer)
  for (uint32_t l = 0; l < TRUNK_LAYERS; ++l) {
    const auto& lp = kv.trunk[l];
    std::memcpy(dst, static_cast<const uint8_t*>(lp.index) + base_tok * TRUNK_IDX_STRIDE,
                PAGE_TOKENS * TRUNK_IDX_STRIDE);
    dst += PAGE_TOKENS * TRUNK_IDX_STRIDE;
    std::memcpy(dst, static_cast<const uint8_t*>(lp.scale) + base_tok * TRUNK_ISC_STRIDE,
                PAGE_TOKENS * TRUNK_ISC_STRIDE);
    dst += PAGE_TOKENS * TRUNK_ISC_STRIDE;
  }

  // 2. Trunk K/V Payload Plane (layer-major, 16-token sub-blocks for Play 2 pread compatibility)
  for (uint32_t l = 0; l < TRUNK_LAYERS; ++l) {
    const auto& lp = kv.trunk[l];
    for (uint32_t sb = 0; sb < SUBBLOCKS_PER_PAGE; ++sb) {
      const size_t tok = base_tok + size_t(sb) * SUBBLOCK_TOKENS;
      std::memcpy(dst, static_cast<const uint8_t*>(lp.k) + tok * TRUNK_K_STRIDE, SUBBLOCK_TOKENS * TRUNK_K_STRIDE);
      dst += SUBBLOCK_TOKENS * TRUNK_K_STRIDE;
      std::memcpy(dst, static_cast<const uint8_t*>(lp.v) + tok * TRUNK_V_STRIDE, SUBBLOCK_TOKENS * TRUNK_V_STRIDE);
      dst += SUBBLOCK_TOKENS * TRUNK_V_STRIDE;
      std::memcpy(dst, static_cast<const uint8_t*>(lp.sk) + tok * TRUNK_SK_STRIDE, SUBBLOCK_TOKENS * TRUNK_SK_STRIDE);
      dst += SUBBLOCK_TOKENS * TRUNK_SK_STRIDE;
      std::memcpy(dst, static_cast<const uint8_t*>(lp.sv) + tok * TRUNK_SV_STRIDE, SUBBLOCK_TOKENS * TRUNK_SV_STRIDE);
      dst += SUBBLOCK_TOKENS * TRUNK_SV_STRIDE;
    }
  }

  // 3. Optional MTP Draft Plane
  if (kv.has_mtp) {
    const auto& dp = kv.draft;
    std::memcpy(dst, static_cast<const uint8_t*>(dp.k) + base_tok * DRAFT_K_STRIDE, PAGE_TOKENS * DRAFT_K_STRIDE);
    dst += PAGE_TOKENS * DRAFT_K_STRIDE;
    std::memcpy(dst, static_cast<const uint8_t*>(dp.v) + base_tok * DRAFT_V_STRIDE, PAGE_TOKENS * DRAFT_V_STRIDE);
    dst += PAGE_TOKENS * DRAFT_V_STRIDE;
    std::memcpy(dst, static_cast<const uint8_t*>(dp.index) + base_tok * DRAFT_IDX_STRIDE,
                PAGE_TOKENS * DRAFT_IDX_STRIDE);
    dst += PAGE_TOKENS * DRAFT_IDX_STRIDE;
    std::memcpy(dst, static_cast<const uint8_t*>(dp.scale) + base_tok * DRAFT_ISC_STRIDE,
                PAGE_TOKENS * DRAFT_ISC_STRIDE);
    dst += PAGE_TOKENS * DRAFT_ISC_STRIDE;
  }
}

inline bool unpack_full_page(const uint8_t* src, size_t len, const KvBuffers& kv, uint32_t pid) {
  if (len != page_raw_bytes(kv.has_mtp)) return false;
  const size_t base_tok = size_t(pid) * PAGE_TOKENS;

  for (uint32_t l = 0; l < TRUNK_LAYERS; ++l) {
    const auto& lp = kv.trunk[l];
    std::memcpy(static_cast<uint8_t*>(lp.index) + base_tok * TRUNK_IDX_STRIDE, src, PAGE_TOKENS * TRUNK_IDX_STRIDE);
    src += PAGE_TOKENS * TRUNK_IDX_STRIDE;
    std::memcpy(static_cast<uint8_t*>(lp.scale) + base_tok * TRUNK_ISC_STRIDE, src, PAGE_TOKENS * TRUNK_ISC_STRIDE);
    src += PAGE_TOKENS * TRUNK_ISC_STRIDE;
  }

  for (uint32_t l = 0; l < TRUNK_LAYERS; ++l) {
    const auto& lp = kv.trunk[l];
    for (uint32_t sb = 0; sb < SUBBLOCKS_PER_PAGE; ++sb) {
      const size_t tok = base_tok + size_t(sb) * SUBBLOCK_TOKENS;
      std::memcpy(static_cast<uint8_t*>(lp.k) + tok * TRUNK_K_STRIDE, src, SUBBLOCK_TOKENS * TRUNK_K_STRIDE);
      src += SUBBLOCK_TOKENS * TRUNK_K_STRIDE;
      std::memcpy(static_cast<uint8_t*>(lp.v) + tok * TRUNK_V_STRIDE, src, SUBBLOCK_TOKENS * TRUNK_V_STRIDE);
      src += SUBBLOCK_TOKENS * TRUNK_V_STRIDE;
      std::memcpy(static_cast<uint8_t*>(lp.sk) + tok * TRUNK_SK_STRIDE, src, SUBBLOCK_TOKENS * TRUNK_SK_STRIDE);
      src += SUBBLOCK_TOKENS * TRUNK_SK_STRIDE;
      std::memcpy(static_cast<uint8_t*>(lp.sv) + tok * TRUNK_SV_STRIDE, src, SUBBLOCK_TOKENS * TRUNK_SV_STRIDE);
      src += SUBBLOCK_TOKENS * TRUNK_SV_STRIDE;
    }
  }

  if (kv.has_mtp) {
    const auto& dp = kv.draft;
    std::memcpy(static_cast<uint8_t*>(dp.k) + base_tok * DRAFT_K_STRIDE, src, PAGE_TOKENS * DRAFT_K_STRIDE);
    src += PAGE_TOKENS * DRAFT_K_STRIDE;
    std::memcpy(static_cast<uint8_t*>(dp.v) + base_tok * DRAFT_V_STRIDE, src, PAGE_TOKENS * DRAFT_V_STRIDE);
    src += PAGE_TOKENS * DRAFT_V_STRIDE;
    std::memcpy(static_cast<uint8_t*>(dp.index) + base_tok * DRAFT_IDX_STRIDE, src, PAGE_TOKENS * DRAFT_IDX_STRIDE);
    src += PAGE_TOKENS * DRAFT_IDX_STRIDE;
    std::memcpy(static_cast<uint8_t*>(dp.scale) + base_tok * DRAFT_ISC_STRIDE, src, PAGE_TOKENS * DRAFT_ISC_STRIDE);
    src += PAGE_TOKENS * DRAFT_ISC_STRIDE;
  }
  return true;
}

// Pack 0..512 tail tokens spanning 1..2 physical pages (used for partial last page or MTP writable tail).
inline void pack_tail_tokens(const KvBuffers& kv, const uint32_t* tail_pids, uint32_t n_tail_pages,
                             uint32_t tail_tokens, std::vector<uint8_t>& out) {
  out.resize(tail_raw_bytes(tail_tokens, kv.has_mtp));
  uint8_t* dst = out.data();
  uint32_t rem = tail_tokens;
  for (uint32_t p = 0; p < n_tail_pages && rem > 0; ++p) {
    const uint32_t cnt = std::min(rem, PAGE_TOKENS);
    const size_t base_tok = size_t(tail_pids[p]) * PAGE_TOKENS;
    for (uint32_t l = 0; l < TRUNK_LAYERS; ++l) {
      const auto& lp = kv.trunk[l];
      std::memcpy(dst, static_cast<const uint8_t*>(lp.k) + base_tok * TRUNK_K_STRIDE, cnt * TRUNK_K_STRIDE);
      dst += cnt * TRUNK_K_STRIDE;
      std::memcpy(dst, static_cast<const uint8_t*>(lp.v) + base_tok * TRUNK_V_STRIDE, cnt * TRUNK_V_STRIDE);
      dst += cnt * TRUNK_V_STRIDE;
      std::memcpy(dst, static_cast<const uint8_t*>(lp.sk) + base_tok * TRUNK_SK_STRIDE, cnt * TRUNK_SK_STRIDE);
      dst += cnt * TRUNK_SK_STRIDE;
      std::memcpy(dst, static_cast<const uint8_t*>(lp.sv) + base_tok * TRUNK_SV_STRIDE, cnt * TRUNK_SV_STRIDE);
      dst += cnt * TRUNK_SV_STRIDE;
      std::memcpy(dst, static_cast<const uint8_t*>(lp.index) + base_tok * TRUNK_IDX_STRIDE, cnt * TRUNK_IDX_STRIDE);
      dst += cnt * TRUNK_IDX_STRIDE;
      std::memcpy(dst, static_cast<const uint8_t*>(lp.scale) + base_tok * TRUNK_ISC_STRIDE, cnt * TRUNK_ISC_STRIDE);
      dst += cnt * TRUNK_ISC_STRIDE;
    }
    if (kv.has_mtp) {
      const auto& dp = kv.draft;
      std::memcpy(dst, static_cast<const uint8_t*>(dp.k) + base_tok * DRAFT_K_STRIDE, cnt * DRAFT_K_STRIDE);
      dst += cnt * DRAFT_K_STRIDE;
      std::memcpy(dst, static_cast<const uint8_t*>(dp.v) + base_tok * DRAFT_V_STRIDE, cnt * DRAFT_V_STRIDE);
      dst += cnt * DRAFT_V_STRIDE;
      std::memcpy(dst, static_cast<const uint8_t*>(dp.index) + base_tok * DRAFT_IDX_STRIDE, cnt * DRAFT_IDX_STRIDE);
      dst += cnt * DRAFT_IDX_STRIDE;
      std::memcpy(dst, static_cast<const uint8_t*>(dp.scale) + base_tok * DRAFT_ISC_STRIDE, cnt * DRAFT_ISC_STRIDE);
      dst += cnt * DRAFT_ISC_STRIDE;
    }
    rem -= cnt;
  }
}

inline bool unpack_tail_tokens(const uint8_t* src, size_t len, const KvBuffers& kv,
                               const uint32_t* tail_pids, uint32_t n_tail_pages, uint32_t tail_tokens) {
  if (len != tail_raw_bytes(tail_tokens, kv.has_mtp)) return false;
  uint32_t rem = tail_tokens;
  for (uint32_t p = 0; p < n_tail_pages && rem > 0; ++p) {
    const uint32_t cnt = std::min(rem, PAGE_TOKENS);
    const size_t base_tok = size_t(tail_pids[p]) * PAGE_TOKENS;
    for (uint32_t l = 0; l < TRUNK_LAYERS; ++l) {
      const auto& lp = kv.trunk[l];
      std::memcpy(static_cast<uint8_t*>(lp.k) + base_tok * TRUNK_K_STRIDE, src, cnt * TRUNK_K_STRIDE);
      src += cnt * TRUNK_K_STRIDE;
      std::memcpy(static_cast<uint8_t*>(lp.v) + base_tok * TRUNK_V_STRIDE, src, cnt * TRUNK_V_STRIDE);
      src += cnt * TRUNK_V_STRIDE;
      std::memcpy(static_cast<uint8_t*>(lp.sk) + base_tok * TRUNK_SK_STRIDE, src, cnt * TRUNK_SK_STRIDE);
      src += cnt * TRUNK_SK_STRIDE;
      std::memcpy(static_cast<uint8_t*>(lp.sv) + base_tok * TRUNK_SV_STRIDE, src, cnt * TRUNK_SV_STRIDE);
      src += cnt * TRUNK_SV_STRIDE;
      std::memcpy(static_cast<uint8_t*>(lp.index) + base_tok * TRUNK_IDX_STRIDE, src, cnt * TRUNK_IDX_STRIDE);
      src += cnt * TRUNK_IDX_STRIDE;
      std::memcpy(static_cast<uint8_t*>(lp.scale) + base_tok * TRUNK_ISC_STRIDE, src, cnt * TRUNK_ISC_STRIDE);
      src += cnt * TRUNK_ISC_STRIDE;
    }
    if (kv.has_mtp) {
      const auto& dp = kv.draft;
      std::memcpy(static_cast<uint8_t*>(dp.k) + base_tok * DRAFT_K_STRIDE, src, cnt * DRAFT_K_STRIDE);
      src += cnt * DRAFT_K_STRIDE;
      std::memcpy(static_cast<uint8_t*>(dp.v) + base_tok * DRAFT_V_STRIDE, src, cnt * DRAFT_V_STRIDE);
      src += cnt * DRAFT_V_STRIDE;
      std::memcpy(static_cast<uint8_t*>(dp.index) + base_tok * DRAFT_IDX_STRIDE, src, cnt * DRAFT_IDX_STRIDE);
      src += cnt * DRAFT_IDX_STRIDE;
      std::memcpy(static_cast<uint8_t*>(dp.scale) + base_tok * DRAFT_ISC_STRIDE, src, cnt * DRAFT_ISC_STRIDE);
      src += cnt * DRAFT_ISC_STRIDE;
    }
    rem -= cnt;
  }
  return true;
}

inline bool maybe_lz4_compress(const uint8_t* src, size_t src_len, bool allow_lz4,
                               std::vector<uint8_t>& out, bool& used_lz4) {
  used_lz4 = false;
#ifdef __APPLE__
  if (allow_lz4 && src_len >= 4096) {
    out.resize(src_len);
    size_t n = compression_encode_buffer(out.data(), out.size(), src, src_len, nullptr, COMPRESSION_LZ4);
    if (n > 0 && n < (src_len * 92) / 100) {
      out.resize(n);
      used_lz4 = true;
      return true;
    }
  }
#else
  (void)src; (void)src_len; (void)allow_lz4; (void)out;
#endif
  return false;
}

inline bool maybe_lz4_decompress(const uint8_t* src, size_t src_len, size_t raw_len, bool is_lz4,
                                 std::vector<uint8_t>& out) {
  if (!is_lz4) {
    if (src_len != raw_len) return false;
    out.assign(src, src + src_len);
    return true;
  }
#ifdef __APPLE__
  out.resize(raw_len);
  size_t n = compression_decode_buffer(out.data(), out.size(), src, src_len, nullptr, COMPRESSION_LZ4);
  return n == raw_len;
#else
  (void)src; (void)src_len; (void)raw_len; (void)out;
  return false;
#endif
}

struct DiskCkptMeta {
  Hash128 id;
  std::filesystem::path path;
  std::vector<uint32_t> ids;
  std::vector<Hash128> page_hashes;
  uint32_t n_imm_pages = 0;
  uint32_t tail_tokens = 0;
  uint32_t mtp_pos = 0;
  uint32_t pending = 0;
  uint32_t adapter = 0;
  bool speculative = false;
  bool has_logits = false;
  bool has_mtp = false;
  mutable uint64_t last_used = 0;
  mutable bool invalid = false;
  uint64_t file_bytes = 0;
  uint64_t payload_hash = 0, gdp_bytes = 0;
  Hash128 live_source{}; // Process-local identity of an immutable Radix snapshot. Never persisted.
};

struct StoreStats {
  uint64_t saves = 0;
  uint64_t clean_skips = 0;
  uint64_t pages_written = 0;
  uint64_t pages_deduped = 0;
  uint64_t restores = 0;
  uint64_t restore_failures = 0;
  uint64_t bytes_written = 0;
  uint64_t bytes_read = 0;
  uint64_t evictions = 0;
  double last_restore_ms = 0.0;
  double last_save_ms = 0.0;
};

class CheckpointStore {
public:
  std::filesystem::path root, pages_dir, ckpts_dir, tmp_dir;
  uint64_t pack_fp = 0;
  uint64_t quota_bytes = 64ull << 30;
  uint32_t min_tokens = 1024;
  bool use_lz4 = true;
  bool enabled = false;
  uint64_t clock = 0;
  uint64_t total_bytes = 0;
  std::vector<DiskCkptMeta> ckpts;
  std::unordered_map<Hash128, uint64_t, Hash128Hasher> page_sizes;
  StoreStats stats;

  bool init(const std::string& dir, uint64_t fingerprint, uint64_t quota_gib = 64,
            uint32_t min_toks = 1024, bool lz4 = true) {
    if (dir.empty()) return false;
    namespace fs = std::filesystem;
    // Quota collection operates on one pack's files. A different pack or
    // format in the same cache directory must not lose its backing pages.
    root = fs::path(dir) / ("v" + std::to_string(FORMAT_VER) + "-" + std::to_string(fingerprint));
    pages_dir = root / "pages";
    ckpts_dir = root / "ckpts";
    tmp_dir = root / "tmp";
    pack_fp = fingerprint;
    quota_bytes = std::max<uint64_t>(1, quota_gib) << 30;
    min_tokens = min_toks;
    use_lz4 = lz4;
    std::error_code ec;
    fs::create_directories(pages_dir, ec);
    if (ec) return false;
    fs::create_directories(ckpts_dir, ec);
    if (ec) return false;
    fs::create_directories(tmp_dir, ec);
    if (ec) return false;
    // Clean any interrupted staging files.
    for (auto& e : fs::directory_iterator(tmp_dir, ec)) fs::remove(e.path(), ec);
    enabled = true;
    scan_disk();
    return true;
  }

  std::filesystem::path page_path(const Hash128& h) const {
    return pages_dir / (h.hex() + ".ncp");
  }
  std::filesystem::path ckpt_path(const Hash128& h) const {
    return ckpts_dir / (h.hex() + ".ncc");
  }

  void touch(const DiskCkptMeta& c) {
    if (c.last_used == clock) return;
    c.last_used = ++clock;
    // Persist just the recency order, without rewriting a checkpoint.
    std::error_code ec;
    std::filesystem::last_write_time(c.path, std::filesystem::file_time_type::clock::now(), ec);
  }

  void scan_disk() {
    namespace fs = std::filesystem;
    ckpts.clear();
    page_sizes.clear();
    live_pages.clear();
    total_bytes = 0;
    clock = 0;
    std::vector<std::pair<fs::file_time_type, size_t>> recency;
    std::error_code ec;

    for (auto& e : fs::directory_iterator(pages_dir, ec)) {
      if (!e.is_regular_file() || e.path().extension() != ".ncp") continue;
      Hash128 h{};
      if (!parse_hex128(e.path().stem().string(), h)) continue;
      uint64_t sz = e.file_size(ec);
      if (!ec && sz > sizeof(PageHeader) && sz <= sizeof(PageHeader) + page_raw_bytes(true)) {
        page_sizes[h] = sz;
        total_bytes += sz;
      }
    }

    for (auto& e : fs::directory_iterator(ckpts_dir, ec)) {
      if (!e.is_regular_file() || e.path().extension() != ".ncc") continue;
      Hash128 id{};
      if (!parse_hex128(e.path().stem().string(), id)) continue;
      std::ifstream in(e.path(), std::ios::binary);
      if (!in) continue;
      CkptHeader hdr{};
      if (!in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) continue;
      const uint64_t bytes = e.file_size(ec);
      if (ec || !hdr.valid_layout(pack_fp, bytes)) continue;
      DiskCkptMeta m;
      m.id = id;
      m.path = e.path();
      m.n_imm_pages = hdr.n_imm_pages;
      m.tail_tokens = hdr.tail_tokens;
      m.mtp_pos = hdr.mtp_pos;
      m.pending = hdr.pending;
      m.adapter = hdr.adapter;
      m.speculative = (hdr.flags & 1u) != 0;
      m.has_logits = (hdr.flags & 2u) != 0;
      m.has_mtp = (hdr.flags & 4u) != 0;
      m.file_bytes = bytes;
      m.payload_hash = hdr.payload_hash;
      m.gdp_bytes = hdr.gdp_bytes;
      m.ids.resize(hdr.n_tokens);
      m.page_hashes.resize(hdr.n_imm_pages);
      if (!in.read(reinterpret_cast<char*>(m.ids.data()), size_t(hdr.n_tokens) * sizeof(uint32_t))) continue;
      if (hdr.n_imm_pages &&
          !in.read(reinterpret_cast<char*>(m.page_hashes.data()), size_t(hdr.n_imm_pages) * sizeof(Hash128)))
        continue;
      if (hdr.index_hash != hdr.checksum(id, m.page_hashes) ||
          id != checkpoint_hash(pack_fp, m.ids.data(), m.ids.size(), m.mtp_pos, m.pending, m.speculative,
                                m.has_logits, m.adapter, m.has_mtp)) continue;
      bool all_pages_present = true;
      for (const auto& ph : m.page_hashes) {
        if (!page_sizes.count(ph)) { all_pages_present = false; break; }
      }
      if (!all_pages_present) continue;
      recency.emplace_back(e.last_write_time(ec), ckpts.size());
      total_bytes += m.file_bytes;
      ckpts.push_back(std::move(m));
    }
    std::sort(recency.begin(), recency.end());
    for (const auto& entry : recency) ckpts[entry.second].last_used = ++clock;
  }

  // Find longest disk checkpoint compatible with ids[0..len) and speculative flag.
  const DiskCkptMeta* match(const uint32_t* ids, size_t len, bool speculative, bool has_mtp,
                            uint32_t adapter = 0) const {
    if (!enabled || !len) return nullptr;
    const DiskCkptMeta* best = nullptr;
    for (const auto& c : ckpts) {
      const size_t n = c.ids.size();
      if (c.invalid || !n || n > len) continue;
      if (n == len && !c.has_logits) continue;
      // A draft-capable worker can also mount a target-only checkpoint.
      // As in the RAM cache, that continuation runs without drafting.
      if (c.adapter != adapter || (c.has_mtp && !has_mtp)) continue;
      if (c.speculative && c.has_mtp != has_mtp) continue;
      if (c.speculative && has_mtp && c.mtp_pos + c.pending != n) continue;
      if (!std::equal(c.ids.begin(), c.ids.end(), ids)) continue;
      if (!best || n > best->ids.size() ||
          (n == best->ids.size() && c.speculative && !best->speculative && speculative)) {
        best = &c;
      }
    }
    return best;
  }

  // Called only after a successful load. The checked page IDs are already
  // known for these new allocations, even though the copy changed their PIDs.
  void remember_restored(const DiskCkptMeta& meta, std::span<const uint32_t> pids,
                         std::span<const uint64_t> generations) {
    if (meta.invalid || (meta.has_mtp && !meta.speculative) ||
        meta.n_imm_pages > pids.size() || meta.n_imm_pages > generations.size()) return;
    const auto prefixes = chain_page_prefixes(pack_fp, meta.ids.data(), meta.n_imm_pages,
                                              meta.adapter, meta.has_mtp, meta.speculative);
    for (uint32_t p = 0; p < meta.n_imm_pages; ++p)
      if (generations[p]) live_pages[pids[p]] = {generations[p], prefixes[p], meta.page_hashes[p]};
  }

  // Optional in-process hints from the Radix pool. A nonzero generation
  // identifies a physical allocation until it is recycled. A nonzero snapshot
  // ID identifies one immutable GDP + tail capture. Neither is a disk key.
  bool save_checkpoint(const uint32_t* ids, size_t n_tokens,
                       const uint32_t* phys_pids, uint32_t n_pages,
                       const KvBuffers& kv,
                       const void* gdp_data, size_t gdp_bytes,
                       uint32_t mtp_pos, uint32_t pending,
                       bool speculative, bool has_logits,
                       bool force = false, uint32_t adapter = 0,
                       std::span<const uint64_t> page_gens = {}, uint64_t snapshot_id = 0) {
    if (!enabled || !n_tokens || (!force && n_tokens < min_tokens) || n_tokens > (1u << 20) ||
        n_pages < (n_tokens + PAGE_TOKENS - 1) / PAGE_TOKENS || pending > n_tokens || pending > 16 ||
        (!page_gens.empty() && page_gens.size() < n_pages) ||
        (speculative && kv.has_mtp && (!pending || mtp_pos != n_tokens - pending))) return false;
    const auto t0 = std::chrono::steady_clock::now();

    Hash128 source{};
    if (snapshot_id && !page_gens.empty() &&
        std::all_of(page_gens.begin(), page_gens.end(), [](uint64_t g) { return g != 0; })) {
      const uint64_t layout = fnv1a_64(phys_pids, n_pages * sizeof(uint32_t));
      source = {snapshot_id, fnv1a_64(page_gens.data(), n_pages * sizeof(uint64_t), layout)};
    }
    // A failed load leaves a tombstone until the next successful save. Do
    // not invalidate pointers into ckpts while a reader is using a match.
    DiskCkptMeta* replacing = nullptr;
    std::error_code ec;
    // The live snapshot can be compared directly. Only hash the prompt
    // when looking for an equivalent capture from a different allocation.
    if (source.h0) {
      for (auto& c : ckpts) {
        if (c.live_source == source && c.adapter == adapter && c.has_mtp == kv.has_mtp &&
            c.mtp_pos == mtp_pos && c.pending == pending && c.speculative == speculative &&
            c.has_logits == has_logits && c.ids.size() == n_tokens && std::equal(c.ids.begin(), c.ids.end(), ids)) {
          replacing = &c;
          break;
        }
      }
    }
    const auto cid = replacing ? replacing->id : checkpoint_hash(pack_fp, ids, n_tokens, mtp_pos, pending,
                                                                speculative, has_logits, adapter, kv.has_mtp);
    if (!replacing) {
      for (auto& c : ckpts)
        if (c.id == cid) { replacing = &c; break; }
    }
    const bool valid = replacing && !replacing->invalid && replacing->gdp_bytes == gdp_bytes &&
        std::filesystem::file_size(replacing->path, ec) == replacing->file_bytes && !ec;
    auto clean_skip = [&] {
      replacing->live_source = source;
      touch(*replacing);
      ++stats.clean_skips;
      return true;
    };
    // An unchanged live snapshot needs no page scan. A failed restore
    // invalidates every manifest sharing the bad page, including this one.
    if (valid && source.h0 && replacing->live_source == source) return clean_skip();

    // Immutable full pages: strictly before min(n_tokens, mtp_pos when speculative+mtp).
    const uint32_t imm_limit = (speculative && kv.has_mtp) ? std::min<uint32_t>(uint32_t(n_tokens), mtp_pos)
                                                           : uint32_t(n_tokens);
    const uint32_t n_imm_pages = imm_limit / PAGE_TOKENS;
    const uint32_t tail_tokens = uint32_t(n_tokens) - n_imm_pages * PAGE_TOKENS;
    if (n_imm_pages > n_pages) return false;
    const uint32_t n_tail_pages = n_pages - n_imm_pages;

    auto page_hashes = chain_page_prefixes(pack_fp, ids, n_imm_pages, adapter, kv.has_mtp, speculative);

    // Reuse a live digest only for a complete immutable page with the same
    // scoped prefix, including adapter, draft mode and successor. An AR
    // borrower may still share its last draft row with a speculative writer.
    const bool memoize = !page_gens.empty() && (!kv.has_mtp || speculative);
    auto page_present = [&](Hash128 h) {
      auto it = page_sizes.find(h);
      return it != page_sizes.end() && std::filesystem::file_size(page_path(h), ec) == it->second && !ec;
    };
    uint32_t deduped = 0;
    std::vector<uint8_t> raw_page, comp_page;
    for (uint32_t p = 0; p < n_imm_pages; ++p) {
      const uint32_t pid = phys_pids[p];
      const Hash128 prefix = page_hashes[p];
      auto& ph = page_hashes[p];
      LivePage* live = memoize && page_gens[p] ? &live_pages[pid] : nullptr;
      if (live && live->generation == page_gens[p] && live->prefix == prefix &&
          page_present(live->id)) {
        ph = live->id;
        ++deduped;
        continue;
      }
      pack_full_page(kv, pid, raw_page);
      const auto digest = fnv1a_64(raw_page.data(), raw_page.size());
      ph = page_id(pack_fp, prefix, digest);
      if (live) *live = {page_gens[p], prefix, ph};
      if (page_present(ph)) {
        ++deduped;
        continue;
      }
      bool used_lz4 = false;
      const bool compressed = maybe_lz4_compress(raw_page.data(), raw_page.size(), use_lz4, comp_page, used_lz4);
      const uint8_t* payload_ptr = compressed ? comp_page.data() : raw_page.data();
      const size_t payload_sz = compressed ? comp_page.size() : raw_page.size();

      PageHeader phdr{};
      phdr.flags = (kv.has_mtp ? 1u : 0u) | (used_lz4 ? 2u : 0u);
      phdr.raw_bytes = raw_page.size();
      phdr.stored_bytes = payload_sz;
      phdr.payload_hash = digest;
      phdr.pack_fp = pack_fp;
      phdr.id = ph;

      const auto dst = page_path(ph);
      if (!atomic_write_two(dst, &phdr, sizeof(phdr), payload_ptr, payload_sz)) return false;
      const uint64_t fsz = sizeof(phdr) + payload_sz;
      if (auto existing = page_sizes.find(ph); existing != page_sizes.end()) total_bytes -= existing->second;
      page_sizes[ph] = fsz;
      total_bytes += fsz;
      stats.bytes_written += fsz;
      ++stats.pages_written;
    }

    // 2. Build checkpoint body (GDP + optional tail KV) and write atomically.
    std::vector<uint8_t> tail_kv;
    if (tail_tokens > 0) {
      pack_tail_tokens(kv, phys_pids + n_imm_pages, n_tail_pages, tail_tokens, tail_kv);
    }
    std::vector<uint8_t> raw_body(gdp_bytes + tail_kv.size());
    if (gdp_bytes) std::memcpy(raw_body.data(), gdp_data, gdp_bytes);
    if (!tail_kv.empty()) std::memcpy(raw_body.data() + gdp_bytes, tail_kv.data(), tail_kv.size());

    const auto body_hash = fnv1a_64(raw_body.data(), raw_body.size());
    if (valid && deduped == n_imm_pages && replacing->page_hashes == page_hashes &&
        replacing->payload_hash == body_hash)
      return clean_skip();

    std::vector<uint8_t> comp_body;
    bool body_lz4 = false;
    const bool body_comp = maybe_lz4_compress(raw_body.data(), raw_body.size(), use_lz4, comp_body, body_lz4);
    const uint8_t* body_ptr = body_comp ? comp_body.data() : raw_body.data();
    const size_t body_sz = body_comp ? comp_body.size() : raw_body.size();

    CkptHeader chdr{};
    chdr.flags = (speculative ? 1u : 0u) | (has_logits ? 2u : 0u) | (kv.has_mtp ? 4u : 0u) | (body_lz4 ? 8u : 0u);
    chdr.n_tokens = uint32_t(n_tokens);
    chdr.n_imm_pages = n_imm_pages;
    chdr.tail_tokens = tail_tokens;
    chdr.mtp_pos = mtp_pos;
    chdr.pending = pending;
    chdr.adapter = adapter;
    chdr.pack_fp = pack_fp;
    chdr.gdp_bytes = gdp_bytes;
    chdr.tail_kv_bytes = tail_kv.size();
    chdr.stored_body_bytes = body_sz;
    chdr.payload_hash = body_hash;
    chdr.index_hash = chdr.checksum(cid, page_hashes);

    const auto cdst = ckpt_path(cid);
    const auto ctmp = tmp_dir / (cid.hex() + ".ncc.tmp");
    {
      std::ofstream out(ctmp, std::ios::binary | std::ios::trunc);
      if (!out) return false;
      out.write(reinterpret_cast<const char*>(&chdr), sizeof(chdr));
      out.write(reinterpret_cast<const char*>(ids), size_t(n_tokens) * sizeof(uint32_t));
      if (n_imm_pages)
        out.write(reinterpret_cast<const char*>(page_hashes.data()), size_t(n_imm_pages) * sizeof(Hash128));
      out.write(reinterpret_cast<const char*>(body_ptr), body_sz);
      out.flush();
      if (!out) { std::error_code ec; std::filesystem::remove(ctmp, ec); return false; }
    }
    std::filesystem::rename(ctmp, cdst, ec);
    if (ec) { std::filesystem::remove(ctmp, ec); return false; }

    const uint64_t csz = sizeof(chdr) + size_t(n_tokens) * sizeof(uint32_t) +
                         size_t(n_imm_pages) * sizeof(Hash128) + body_sz;
    total_bytes += csz;
    stats.bytes_written += csz;
    ++stats.saves;
    stats.pages_deduped += deduped;

    DiskCkptMeta meta;
    meta.id = cid;
    meta.path = cdst;
    meta.ids.assign(ids, ids + n_tokens);
    meta.page_hashes = std::move(page_hashes);
    meta.n_imm_pages = n_imm_pages;
    meta.tail_tokens = tail_tokens;
    meta.mtp_pos = mtp_pos;
    meta.pending = pending;
    meta.adapter = adapter;
    meta.speculative = speculative;
    meta.has_logits = has_logits;
    meta.has_mtp = kv.has_mtp;
    meta.last_used = ++clock;
    meta.file_bytes = csz;
    meta.gdp_bytes = gdp_bytes;
    meta.payload_hash = body_hash;
    meta.live_source = source;
    if (replacing) {
      const bool changed_pages = replacing->page_hashes != meta.page_hashes;
      total_bytes -= replacing->file_bytes;
      *replacing = std::move(meta);
      if (changed_pages) gc_unreferenced_pages();
    } else {
      ckpts.push_back(std::move(meta));
    }

    stats.last_save_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    prune_to_quota();
    return true;
  }

  bool load_checkpoint(const DiskCkptMeta& meta,
                       const uint32_t* dst_pids, uint32_t n_pages,
                       const KvBuffers& kv,
                       std::vector<uint8_t>& gdp_out, size_t expected_gdp_bytes = 0) {
    if (!enabled) return false;
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t need_pages = (uint32_t(meta.ids.size()) + PAGE_TOKENS - 1u) / PAGE_TOKENS;
    if (meta.invalid || n_pages < need_pages || meta.n_imm_pages > n_pages || meta.has_mtp != kv.has_mtp) {
      ++stats.restore_failures;
      return false;
    }
    auto failed = [&](const Hash128* bad_page = nullptr) {
      ++stats.restore_failures;
      meta.invalid = true;
      if (bad_page) {
        // No later clean skip or deduplication may keep this page alive.
        auto page = page_sizes.find(*bad_page);
        if (page != page_sizes.end()) {
          total_bytes -= page->second;
          page_sizes.erase(page);
        }
        for (auto& c : ckpts) {
          if (std::find(c.page_hashes.begin(), c.page_hashes.end(), *bad_page) != c.page_hashes.end())
            c.invalid = true;
        }
      }
      return false;
    };

    // 1. Read and verify checkpoint manifest + GDP + tail KV.
    std::ifstream in(meta.path, std::ios::binary);
    if (!in) return failed();
    CkptHeader chdr{};
    if (!in.read(reinterpret_cast<char*>(&chdr), sizeof(chdr)) ||
        !chdr.valid_layout(pack_fp, meta.file_bytes) ||
        chdr.index_hash != chdr.checksum(meta.id, meta.page_hashes) ||
        chdr.n_tokens != meta.ids.size() || chdr.n_imm_pages != meta.n_imm_pages ||
        chdr.adapter != meta.adapter || (expected_gdp_bytes && chdr.gdp_bytes != expected_gdp_bytes))
      return failed();
    const size_t skip_bytes = size_t(chdr.n_tokens) * sizeof(uint32_t) + size_t(chdr.n_imm_pages) * sizeof(Hash128);
    in.seekg(std::streamoff(sizeof(chdr) + skip_bytes), std::ios::beg);
    std::vector<uint8_t> stored_body(chdr.stored_body_bytes);
    if (!in.read(reinterpret_cast<char*>(stored_body.data()), stored_body.size())) return failed();
    stats.bytes_read += sizeof(chdr) + skip_bytes + stored_body.size();

    std::vector<uint8_t> raw_body;
    const bool body_lz4 = (chdr.flags & 8u) != 0;
    if (!body_lz4) raw_body.swap(stored_body);
    else if (!maybe_lz4_decompress(stored_body.data(), stored_body.size(),
                                   size_t(chdr.gdp_bytes + chdr.tail_kv_bytes), true, raw_body)) return failed();
    if (fnv1a_64(raw_body.data(), raw_body.size()) != chdr.payload_hash) return failed();

    // 2. Read and verify all immutable 256-token pages directly into destination physical pages.
    const auto prefixes = chain_page_prefixes(pack_fp, meta.ids.data(), meta.n_imm_pages,
                                              meta.adapter, meta.has_mtp, meta.speculative);
    std::vector<uint8_t> stored_page, raw_page;
    for (uint32_t p = 0; p < meta.n_imm_pages; ++p) {
      const auto& id = meta.page_hashes[p];
      const auto ppath = page_path(id);
      std::ifstream pin(ppath, std::ios::binary);
      if (!pin) return failed(&id);
      PageHeader phdr{};
      if (!pin.read(reinterpret_cast<char*>(&phdr), sizeof(phdr)) ||
          phdr.magic != PAGE_MAGIC || phdr.version != FORMAT_VER || phdr.pack_fp != pack_fp ||
          phdr.id != id || page_id(pack_fp, prefixes[p], phdr.payload_hash) != id ||
          phdr.n_dsa != TRUNK_LAYERS || phdr.page_size != PAGE_TOKENS ||
          phdr.subblock_size != SUBBLOCK_TOKENS || (phdr.flags & ~3u) ||
          bool(phdr.flags & 1u) != kv.has_mtp || phdr.raw_bytes != page_raw_bytes(kv.has_mtp) ||
          !phdr.stored_bytes || phdr.stored_bytes > phdr.raw_bytes) return failed(&id);
      stored_page.resize(phdr.stored_bytes);
      if (!pin.read(reinterpret_cast<char*>(stored_page.data()), stored_page.size())) return failed(&id);
      stats.bytes_read += sizeof(phdr) + stored_page.size();
      const auto* data = &stored_page;
      if (phdr.flags & 2u) {
        if (!maybe_lz4_decompress(stored_page.data(), stored_page.size(), size_t(phdr.raw_bytes), true, raw_page))
          return failed(&id);
        data = &raw_page;
      }
      if (data->size() != phdr.raw_bytes || fnv1a_64(data->data(), data->size()) != phdr.payload_hash ||
          !unpack_full_page(data->data(), data->size(), kv, dst_pids[p])) return failed(&id);
    }

    // 3. Unpack optional partial tail KV + GDP snapshot.
    if (chdr.tail_tokens > 0) {
      const uint32_t n_tail_pages = need_pages - meta.n_imm_pages;
      if (!unpack_tail_tokens(raw_body.data() + chdr.gdp_bytes, size_t(chdr.tail_kv_bytes),
                              kv, dst_pids + meta.n_imm_pages, n_tail_pages, chdr.tail_tokens)) return failed();
    }
    raw_body.resize(chdr.gdp_bytes);
    gdp_out.swap(raw_body);
    touch(meta);
    ++stats.restores;
    stats.last_restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
  }

  void prune_to_quota() {
    if (!enabled || total_bytes <= quota_bytes || ckpts.size() <= 1) return;
    std::error_code ec;
    // Evict oldest checkpoints until under quota (keeping the newest one).
    while (total_bytes > quota_bytes && ckpts.size() > 1) {
      auto oldest = std::min_element(ckpts.begin(), ckpts.end(), [](const auto& a, const auto& b) {
        if (a.invalid != b.invalid) return a.invalid;
        return a.last_used < b.last_used;
      });
      std::filesystem::remove(oldest->path, ec);
      if (total_bytes >= oldest->file_bytes) total_bytes -= oldest->file_bytes;
      else total_bytes = 0;
      ckpts.erase(oldest);
      ++stats.evictions;
      gc_unreferenced_pages();
    }
  }

  void gc_unreferenced_pages() {
    std::unordered_set<Hash128, Hash128Hasher> live;
    for (const auto& c : ckpts)
      for (const auto& ph : c.page_hashes) live.insert(ph);
    std::error_code ec;
    for (auto it = page_sizes.begin(); it != page_sizes.end();) {
      if (!live.count(it->first)) {
        std::filesystem::remove(page_path(it->first), ec);
        if (total_bytes >= it->second) total_bytes -= it->second;
        else total_bytes = 0;
        it = page_sizes.erase(it);
      } else {
        ++it;
      }
    }
  }

  void report(const char* tag = "stats") const {
    if (!enabled) return;
    fprintf(stderr,
            "nc_kv_store[%s] ckpts=%zu pages=%zu disk=%.1f MiB saves=%llu skips=%llu "
            "pg_wr=%llu pg_dedup=%llu restores=%llu fail=%llu wr=%.1f MiB rd=%.1f MiB "
            "last_save=%.1fms last_restore=%.1fms\n",
            tag, ckpts.size(), page_sizes.size(), total_bytes / 1048576.0,
            (unsigned long long)stats.saves, (unsigned long long)stats.clean_skips,
            (unsigned long long)stats.pages_written, (unsigned long long)stats.pages_deduped,
            (unsigned long long)stats.restores, (unsigned long long)stats.restore_failures,
            stats.bytes_written / 1048576.0, stats.bytes_read / 1048576.0,
            stats.last_save_ms, stats.last_restore_ms);
  }

private:
  struct LivePage {
    uint64_t generation = 0;
    Hash128 prefix{}, id{};
  };
  std::unordered_map<uint32_t, LivePage> live_pages;

  bool atomic_write_two(const std::filesystem::path& dst, const void* a, size_t alen,
                        const void* b, size_t blen) const {
    const auto tmp = tmp_dir / (dst.filename().string() + ".tmp");
    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      if (!out) return false;
      if (alen) out.write(reinterpret_cast<const char*>(a), alen);
      if (blen) out.write(reinterpret_cast<const char*>(b), blen);
      out.flush();
      if (!out) { std::error_code ec; std::filesystem::remove(tmp, ec); return false; }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, dst, ec);
    if (ec) { std::filesystem::remove(tmp, ec); return false; }
    return true;
  }

  static bool parse_hex128(const std::string& s, Hash128& out) {
    if (s.size() != 33 || s[16] != '_') return false;
    unsigned long long a = 0, b = 0;
    if (std::sscanf(s.c_str(), "%16llx_%16llx", &a, &b) != 2) return false;
    out = {uint64_t(a), uint64_t(b)};
    return true;
  }
};

} // namespace nemochonk::kvstore
