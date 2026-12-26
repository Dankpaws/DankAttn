// Portable CPU unit test mirroring attn_rows_pf4_tg_mma's 20-bit block-ID
// pack/unpack, parallel & serial 4-way merge, and tail-block deduplication.
#include "../bench/pf4_compare.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <vector>

namespace {

void verify_comparison() {
  constexpr uint32_t rows = 5, heads = 2, dim = 32;
  constexpr uint16_t one = 0x3f80;
  std::vector<uint16_t> pf4(16 * heads * dim, one), pf2 = pf4;
  std::vector<double> ref(rows * heads * dim, 1.0);
  auto pass = [&] { return pf4_test::compare(pf4.data(), pf2.data(), ref.data(), rows, heads, dim).passed(); };
  // Padding after the last row is intentionally unwritten.
  pf4[pf4_test::frag_off(rows, 0, heads * dim)] = 0xffff;
  assert(pass());
  const auto last = pf4_test::frag_off(rows - 1, heads * dim - 1, heads * dim);
  for (auto* out : {&pf4, &pf2}) {
    for (uint16_t bad : {0x7fc0, 0xffff, 0x7f80, 0xff80, 0x4000}) {
      (*out)[last] = bad;
      assert(!pass());
      (*out)[last] = one;
    }
  }
  ref.back() = NAN;
  assert(!pass());
}

// Exact TG memory budget check for attn_rows_pf4_tg_mma (Metal limit = 32768 B).
constexpr size_t kTgBytes =
    32 * 272 * 1 +          // KV_tg[32][272]
    32 * 8 * 2 +            // KVsc_tg[32][8]
    2 * 4 * 16 * 32 * 4 +   // Sp[2][4][16][32]
    2048 * 2 +              // ublk_id[2048]
    1024 * 1 +              // ublk_hi[1024]
    1024 * 1 +              // ublk_msk[1024]
    8 * 4 +                 // utail_tok[8]
    8 * 2 +                 // utail_msk[8]
    32 * 2 +                // tok_msk[32]
    2 * 4;                  // sh_meta[2]
static_assert(kTgBytes == 31864, "unexpected TG byte total");
static_assert(kTgBytes <= 32768, "TG memory exceeds 32 KiB Metal limit");

inline uint32_t ublk_load(const uint16_t* lo, const uint8_t* hi, uint32_t idx) {
  return uint32_t(lo[idx]) | (((uint32_t(hi[idx >> 1]) >> ((idx & 1u) << 2)) & 0xFu) << 16);
}

inline uint8_t ublk_mask_load(const uint8_t* msk, uint32_t idx) {
  return uint8_t((uint32_t(msk[idx >> 1]) >> ((idx & 1u) << 2)) & 0xFu);
}

// Mirrors the parallel pack in attn_rows_pf4_tg_mma (32 lanes in SG 0).
void pack_parallel(const std::vector<uint32_t>& blocks,
                   uint16_t ublk_id[2048], uint8_t ublk_hi[1024], uint8_t ublk_msk[1024]) {
  const uint32_t u = uint32_t(blocks.size());
  for (uint32_t l = 0; l < 32u; l++) {
    for (uint32_t i = l; i < u; i += 32u) ublk_id[i] = uint16_t(blocks[i] >> 4);
    for (uint32_t i = 2u * l; i < u; i += 64u) {
      const uint32_t high_msk = i + 1u < u ? (blocks[i + 1u] & 15u) << 4 : 0u;
      ublk_msk[i >> 1] = uint8_t((blocks[i] & 15u) | high_msk);
      const uint32_t high_hi = i + 1u < u ? ((blocks[i + 1u] >> 20) & 0xFu) << 4 : 0u;
      ublk_hi[i >> 1] = uint8_t(((blocks[i] >> 20) & 0xFu) | high_hi);
    }
  }
}

// Mirrors the serial 4-way merge in attn_rows_pf4_tg_mma.
uint32_t merge_serial(const std::array<std::vector<uint32_t>, 4>& sel,
                      uint16_t ublk_id[2048], uint8_t ublk_hi[1024], uint8_t ublk_msk[1024]) {
  uint32_t idx[4] = {0, 0, 0, 0};
  uint32_t u = 0;
  for (;;) {
    uint32_t mn = 0xFFFFFFFFu;
    uint32_t bv[4];
    for (int r = 0; r < 4; r++) {
      bv[r] = (idx[r] < sel[r].size()) ? sel[r][idx[r]] : 0xFFFFFFFFu;
      if (bv[r] < mn) mn = bv[r];
    }
    if (mn == 0xFFFFFFFFu) break;
    uint32_t msk = 0;
    for (int r = 0; r < 4; r++) {
      if (bv[r] == mn) { msk |= (1u << r); idx[r]++; }
    }
    ublk_id[u] = uint16_t(mn);
    if ((u & 1u) == 0u) {
      ublk_msk[u >> 1] = uint8_t(msk);
      ublk_hi[u >> 1] = uint8_t((mn >> 16) & 0xFu);
    } else {
      ublk_msk[u >> 1] |= uint8_t(msk << 4);
      ublk_hi[u >> 1] |= uint8_t(((mn >> 16) & 0xFu) << 4);
    }
    u++;
  }
  return u;
}

// Mirrors the serial pf_merge_blocks<4> output (sorted unique (key << 4) | mask).
std::vector<uint32_t> merge_to_packed_blocks(const std::array<std::vector<uint32_t>, 4>& sel) {
  std::map<uint32_t, uint32_t> m;
  for (int r = 0; r < 4; r++)
    for (uint32_t b : sel[r]) m[b] |= (1u << r);
  std::vector<uint32_t> out;
  out.reserve(m.size());
  for (auto [b, msk] : m) out.push_back((b << 4) | msk);
  return out;
}

void verify_roundtrip_key_list() {
  const std::vector<uint32_t> keys = {
      0u, 1u, 2u, 65534u, 65535u, 65536u, 65537u,
      131071u, 131072u, 196608u, 250000u, 262143u, 262144u,
      524288u, 786431u, 1048574u, 1048575u};
  // Test both odd and even lengths and up to 2048 entries.
  for (uint32_t n : {1u, 2u, 3u, uint32_t(keys.size()), 63u, 64u, 65u, 2047u, 2048u}) {
    std::vector<uint32_t> blocks;
    blocks.reserve(n);
    for (uint32_t i = 0; i < n; i++) {
      const uint32_t k = (i < keys.size()) ? keys[i] : (65536u + i * 479u) & 0xFFFFFu;
      const uint32_t msk = (i % 15u) + 1u;
      blocks.push_back((k << 4) | msk);
    }
    uint16_t ublk_id[2048];
    uint8_t ublk_hi[1024];
    uint8_t ublk_msk[1024];
    memset(ublk_id, 0xA5, sizeof(ublk_id));
    memset(ublk_hi, 0xA5, sizeof(ublk_hi));
    memset(ublk_msk, 0xA5, sizeof(ublk_msk));
    pack_parallel(blocks, ublk_id, ublk_hi, ublk_msk);
    for (uint32_t i = 0; i < n; i++) {
      const uint32_t got_k = ublk_load(ublk_id, ublk_hi, i);
      const uint32_t got_m = ublk_mask_load(ublk_msk, i);
      assert(got_k == (blocks[i] >> 4));
      assert(got_m == (blocks[i] & 0xFu));
    }
  }
}

void verify_4row_merge_and_tail(uint32_t p0, uint32_t n_valid_rows, bool parallel, std::mt19937& rng) {
  assert(n_valid_rows >= 1 && n_valid_rows <= 4);
  bool has[4] = {true, n_valid_rows > 1, n_valid_rows > 2, n_valid_rows > 3};
  uint32_t pos[4];
  for (int r = 0; r < 4; r++) pos[r] = has[r] ? (p0 + uint32_t(r)) : p0;
  const uint32_t pos_max = pos[n_valid_rows - 1];

  // Build sorted unique block lists per row, including the boundary block right below tail0_r.
  std::array<std::vector<uint32_t>, 4> sel;
  for (int r = 0; r < 4; r++) {
    if (!has[r]) continue;
    const uint32_t n_complete = (pos[r] + 1u) >> 2;
    std::vector<uint32_t> cand;
    // Always include low, 64K-crossing, and near-tail blocks to exercise wrap & tail overlap.
    for (uint32_t b : {0u, 1u, 65535u, 65536u, 131072u, 250000u, 262143u}) {
      if (b < n_complete) cand.push_back(b);
    }
    if (n_complete > 0) cand.push_back(n_complete - 1u);
    if (n_complete > 1) cand.push_back(n_complete - 2u);
    std::uniform_int_distribution<uint32_t> dist(0, n_complete - 1u);
    for (int i = 0; i < 64; i++) cand.push_back(dist(rng));
    std::sort(cand.begin(), cand.end());
    cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
    if (cand.size() > 512) cand.resize(512);
    sel[r] = std::move(cand);
  }

  uint16_t ublk_id[2048] = {};
  uint8_t ublk_hi[1024] = {};
  uint8_t ublk_msk[1024] = {};
  uint32_t u = 0;
  if (parallel) {
    auto packed = merge_to_packed_blocks(sel);
    u = uint32_t(packed.size());
    pack_parallel(packed, ublk_id, ublk_hi, ublk_msk);
  } else {
    u = merge_serial(sel, ublk_id, ublk_hi, ublk_msk);
  }

  // Tail-block deduplication (mirrors attn.metal lines 1642-1668).
  const uint32_t tail0_0 = (pos[0] + 1u) & ~3u;
  const uint32_t b_start = tail0_0 >> 2;
  uint32_t b_msk = 0u;
  if (u > 0u && ublk_load(ublk_id, ublk_hi, u - 1u) == b_start) {
    u--;
    b_msk = ublk_mask_load(ublk_msk, u);
  }
  uint32_t utail_tok[8] = {};
  uint16_t utail_msk[8] = {};
  uint32_t nt = 0u;
  for (uint32_t t = tail0_0; t <= pos_max; t++) {
    uint32_t tm_val = 0u;
    for (int r = 0; r < 4; r++) {
      if (!has[r]) continue;
      const uint32_t tail0_r = (pos[r] + 1u) & ~3u;
      if (t < tail0_r) {
        if ((b_msk >> r) & 1u) tm_val |= (1u << r);
      } else if (t <= pos[r]) {
        tm_val |= (1u << r);
      }
    }
    if (tm_val != 0u) {
      utail_tok[nt] = t;
      utail_msk[nt] = uint16_t(tm_val);
      nt++;
    }
  }

  // Reconstruct token -> mask map from kernel arrays (mirrors attn.metal lines 1721-1729).
  const uint32_t nb_tok = u << 2;
  const uint32_t ntok = nb_tok + nt;
  std::map<uint32_t, uint32_t> got;
  for (uint32_t j = 0; j < ntok; j++) {
    uint32_t tt = 0, mk = 0;
    if (j < nb_tok) {
      const uint32_t bi = j >> 2;
      tt = (ublk_load(ublk_id, ublk_hi, bi) << 2) | (j & 3u);
      mk = ublk_mask_load(ublk_msk, bi);
    } else {
      const uint32_t ti = j - nb_tok;
      tt = utail_tok[ti];
      mk = utail_msk[ti];
    }
    // No duplicate tokens!
    assert(got.find(tt) == got.end());
    got[tt] = mk;
  }

  // Ground truth: union of each row's selected blocks (4 tokens each) + causal tail [tail0_r..pos[r]].
  std::map<uint32_t, uint32_t> ref;
  for (int r = 0; r < 4; r++) {
    if (!has[r]) continue;
    for (uint32_t b : sel[r]) {
      for (uint32_t o = 0; o < 4; o++) ref[(b << 2) | o] |= (1u << r);
    }
    const uint32_t tail0_r = (pos[r] + 1u) & ~3u;
    for (uint32_t t = tail0_r; t <= pos[r]; t++) ref[t] |= (1u << r);
  }

  assert(got == ref);
}

}  // namespace

int main() {
  verify_comparison();
  verify_roundtrip_key_list();
  std::mt19937 rng(20261217u);
  // Test across 256K boundary, 300K, 512K, 1M, and 4M-4 boundary, all 4 alignments (p0 % 4).
  for (uint32_t base : {262140u, 262144u, 300000u, 524288u, 1048568u, 4194292u}) {
    for (uint32_t off = 0; off < 4; off++) {
      for (uint32_t nr : {1u, 2u, 3u, 4u}) {
        verify_4row_merge_and_tail(base + off, nr, false, rng);
        verify_4row_merge_and_tail(base + off, nr, true, rng);
      }
    }
  }
  puts("ALL pf4 ublk 20-bit TESTS PASSED");
  return 0;
}
