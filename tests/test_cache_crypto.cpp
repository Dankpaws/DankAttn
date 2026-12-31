// Unit & no-plaintext canary tests for CNSA 2.0 SSD cache encryption
// (AES-256-GCM + HKDF-SHA384 / HMAC-SHA384) across CheckpointStore and KvPager.
//
// Linux build:
//   g++ -std=c++20 -O2 -Iengine tests/test_cache_crypto.cpp engine/core/cache_crypto_openssl.cpp -lcrypto -pthread -o /tmp/test_cache_crypto
// macOS build:
//   clang++ -std=c++20 -O2 -Iengine tests/test_cache_crypto.cpp build/libcache_crypto.a -framework Security -framework Foundation -lcompression -o /tmp/test_cache_crypto

#include "core/cache_crypto.h"
#include "core/kv_pager.h"
#include "nemochonk/checkpoint_store.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::vector<uint8_t> read_all(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), {});
}

static bool contains_bytes(const std::vector<uint8_t>& hay, const void* needle, size_t nlen) {
  if (nlen == 0 || hay.size() < nlen) return false;
  const auto* nd = static_cast<const uint8_t*>(needle);
  for (size_t i = 0; i + nlen <= hay.size(); ++i) {
    if (std::memcmp(hay.data() + i, nd, nlen) == 0) return true;
  }
  return false;
}

static void assert_no_canary_in_dir(const fs::path& dir, const void* needle, size_t nlen, const char* label) {
  for (auto& e : fs::recursive_directory_iterator(dir)) {
    if (!e.is_regular_file()) continue;
    auto data = read_all(e.path());
    if (contains_bytes(data, needle, nlen)) {
      std::fprintf(stderr, "FAIL: plaintext canary (%s) found in %s\n", label, e.path().c_str());
      std::abort();
    }
  }
}

struct MockKvArena {
  uint32_t max_pages;
  std::vector<uint8_t> k[nemochonk::kvstore::TRUNK_LAYERS];
  std::vector<uint8_t> v[nemochonk::kvstore::TRUNK_LAYERS];
  std::vector<uint8_t> sk[nemochonk::kvstore::TRUNK_LAYERS];
  std::vector<uint8_t> sv[nemochonk::kvstore::TRUNK_LAYERS];
  std::vector<uint8_t> idx[nemochonk::kvstore::TRUNK_LAYERS];
  std::vector<uint8_t> isc[nemochonk::kvstore::TRUNK_LAYERS];
  nemochonk::kvstore::KvBuffers view{};

  explicit MockKvArena(uint32_t pages) : max_pages(pages) {
    const size_t toks = size_t(pages) * nemochonk::kvstore::PAGE_TOKENS;
    view.has_mtp = false;
    for (uint32_t l = 0; l < nemochonk::kvstore::TRUNK_LAYERS; ++l) {
      k[l].assign(toks * nemochonk::kvstore::TRUNK_K_STRIDE, 0);
      v[l].assign(toks * nemochonk::kvstore::TRUNK_V_STRIDE, 0);
      sk[l].assign(toks * nemochonk::kvstore::TRUNK_SK_STRIDE, 0);
      sv[l].assign(toks * nemochonk::kvstore::TRUNK_SV_STRIDE, 0);
      idx[l].assign(toks * nemochonk::kvstore::TRUNK_IDX_STRIDE, 0);
      isc[l].assign(toks * nemochonk::kvstore::TRUNK_ISC_STRIDE, 0);
      view.trunk[l] = {k[l].data(), v[l].data(), sk[l].data(), sv[l].data(), idx[l].data(), isc[l].data()};
    }
  }

  void fill_deterministic(uint32_t n_pages, const char* canary) {
    const size_t clen = std::strlen(canary);
    for (uint32_t l = 0; l < nemochonk::kvstore::TRUNK_LAYERS; ++l) {
      for (size_t i = 0; i < k[l].size(); ++i) k[l][i] = uint8_t((i * 131 + l * 17) & 0xff);
      for (size_t i = 0; i < v[l].size(); ++i) v[l][i] = uint8_t((i * 73 + l * 29) & 0xff);
      // Plant canary string inside K plane of every page
      for (uint32_t p = 0; p < n_pages; ++p) {
        size_t off = size_t(p) * nemochonk::kvstore::PAGE_TOKENS * nemochonk::kvstore::TRUNK_K_STRIDE + 64;
        std::memcpy(k[l].data() + off, canary, clen);
      }
    }
  }

  bool equals(const MockKvArena& o, uint32_t n_tokens) const {
    for (uint32_t l = 0; l < nemochonk::kvstore::TRUNK_LAYERS; ++l) {
      if (std::memcmp(k[l].data(), o.k[l].data(), size_t(n_tokens) * nemochonk::kvstore::TRUNK_K_STRIDE) != 0) return false;
      if (std::memcmp(v[l].data(), o.v[l].data(), size_t(n_tokens) * nemochonk::kvstore::TRUNK_V_STRIDE) != 0) return false;
      if (std::memcmp(sk[l].data(), o.sk[l].data(), size_t(n_tokens) * nemochonk::kvstore::TRUNK_SK_STRIDE) != 0) return false;
      if (std::memcmp(sv[l].data(), o.sv[l].data(), size_t(n_tokens) * nemochonk::kvstore::TRUNK_SV_STRIDE) != 0) return false;
      if (std::memcmp(idx[l].data(), o.idx[l].data(), size_t(n_tokens) * nemochonk::kvstore::TRUNK_IDX_STRIDE) != 0) return false;
      if (std::memcmp(isc[l].data(), o.isc[l].data(), size_t(n_tokens) * nemochonk::kvstore::TRUNK_ISC_STRIDE) != 0) return false;
    }
    return true;
  }
};

static void test_checkpoint_store_encrypted_and_canary(const fs::path& tmp_root) {
  const char* key_a = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
  const char* key_b = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
  setenv("DANKATTN_CACHE_KEY_HEX", key_a, 1);
  setenv("DANKATTN_CACHE_ENCRYPT", "1", 1);

  const fs::path dir = tmp_root / "nc_enc";
  const uint64_t fp = 0x1122334455667788ull;

  // 6 full pages (1536 tokens) + 42 tail tokens = 1578 tokens -> triggers parallel 6-page restore.
  const uint32_t n_imm = 6;
  const uint32_t n_pages = 7;
  const uint32_t n_tokens = n_imm * nemochonk::kvstore::PAGE_TOKENS + 42;
  std::vector<uint32_t> ids(n_tokens);
  for (uint32_t i = 0; i < n_tokens; ++i) ids[i] = 100000u + i;
  // Plant a recognizable 8-token canary sequence in prompt IDs
  const uint32_t tok_canary[8] = {0xDEADBEEFu, 0xCAFEBABEu, 0x1337C0DEu, 0x42424242u,
                                  0x55AA55AAu, 0x99887766u, 0x12345678u, 0x87654321u};
  std::memcpy(ids.data() + 100, tok_canary, sizeof(tok_canary));

  const char* kv_canary = "DANKATTN_SECRET_KV_CANARY_9f8e7d6c";
  const char* gdp_canary = "DANKATTN_SECRET_GDP_CANARY_1a2b3c4d";

  MockKvArena src_kv(n_pages);
  src_kv.fill_deterministic(n_pages, kv_canary);
  std::vector<uint32_t> pids(n_pages);
  for (uint32_t i = 0; i < n_pages; ++i) pids[i] = i;

  std::vector<uint8_t> gdp(4096, 0x33);
  std::memcpy(gdp.data() + 128, gdp_canary, std::strlen(gdp_canary));

  nemochonk::kvstore::CheckpointStore writer;
  assert(writer.init(dir.string(), fp, 4, 256, true));
  assert(writer.encrypt);
  assert(writer.root.filename().string().find("-enc-") != std::string::npos);
  assert(writer.save_checkpoint(ids.data(), ids.size(), pids.data(), n_pages, src_kv.view,
                                gdp.data(), gdp.size(), 0, 0, false, true, true));
  assert(writer.stats.pages_written == n_imm);

  // Verify NO plaintext canary anywhere on disk (token IDs, KV pages, GDP).
  assert_no_canary_in_dir(dir, tok_canary, sizeof(tok_canary), "prompt_token_ids");
  assert_no_canary_in_dir(dir, kv_canary, std::strlen(kv_canary), "kv_page_bytes");
  assert_no_canary_in_dir(dir, gdp_canary, std::strlen(gdp_canary), "gdp_bytes");

  // Reopen with same key (simulating server restart) and restore bit-exact.
  nemochonk::kvstore::CheckpointStore reader;
  assert(reader.init(dir.string(), fp, 4, 256, true));
  assert(reader.ckpts.size() == 1);
  const auto* m = reader.match(ids.data(), ids.size(), false, false, 0);
  assert(m != nullptr);

  MockKvArena dst_kv(n_pages);
  std::vector<uint8_t> gdp_out;
  assert(reader.load_checkpoint(*m, pids.data(), n_pages, dst_kv.view, gdp_out, gdp.size()));
  assert(gdp_out == gdp);
  assert(src_kv.equals(dst_kv, n_tokens));

  // Dedup check: second save with identical content should dedup all 6 pages.
  assert(reader.save_checkpoint(ids.data(), ids.size(), pids.data(), n_pages, dst_kv.view,
                                gdp.data(), gdp.size(), 0, 0, false, true, true));
  assert(reader.stats.clean_skips >= 1 || reader.stats.pages_deduped == n_imm);

  // Wrong key: isolated dir, zero matches.
  setenv("DANKATTN_CACHE_KEY_HEX", key_b, 1);
  nemochonk::kvstore::CheckpointStore wrong_key;
  assert(wrong_key.init(dir.string(), fp, 4, 256, true));
  assert(wrong_key.root != reader.root);
  assert(wrong_key.ckpts.empty());

  // Tamper test: flip 1 bit in one encrypted .ncp page -> restore MUST fail gracefully (cache miss).
  setenv("DANKATTN_CACHE_KEY_HEX", key_a, 1);
  fs::path victim_page;
  for (auto& e : fs::directory_iterator(reader.pages_dir)) {
    if (e.path().extension() == ".ncp") { victim_page = e.path(); break; }
  }
  assert(!victim_page.empty());
  {
    auto bytes = read_all(victim_page);
    bytes.back() ^= 0x01; // flip 1 bit in GCM tag
    std::ofstream out(victim_page, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  }
  nemochonk::kvstore::CheckpointStore tamper_reader;
  assert(tamper_reader.init(dir.string(), fp, 4, 256, true));
  const auto* tm = tamper_reader.match(ids.data(), ids.size(), false, false, 0);
  assert(tm != nullptr);
  MockKvArena dst_tamper(n_pages);
  std::vector<uint8_t> gdp_tamper;
  assert(!tamper_reader.load_checkpoint(*tm, pids.data(), n_pages, dst_tamper.view, gdp_tamper, gdp.size()));
  assert(tm->invalid);

  // Fail-closed test: invalid hex key must refuse init, not silently write plaintext.
  setenv("DANKATTN_CACHE_KEY_HEX", "not-valid-hex", 1);
  nemochonk::kvstore::CheckpointStore bad_cfg;
  assert(!bad_cfg.init((tmp_root / "nc_fail_closed").string(), fp, 4, 256, true));
  assert(!fs::exists(tmp_root / "nc_fail_closed"));

  // Opt-out plaintext test: encrypt_opt = 0 works without any key.
  unsetenv("DANKATTN_CACHE_KEY_HEX");
  setenv("DANKATTN_CACHE_ENCRYPT", "0", 1);
  nemochonk::kvstore::CheckpointStore plain_store;
  assert(plain_store.init((tmp_root / "nc_plain").string(), fp, 4, 256, true));
  assert(!plain_store.encrypt);
  assert(plain_store.save_checkpoint(ids.data(), ids.size(), pids.data(), n_pages, src_kv.view,
                                     gdp.data(), gdp.size(), 0, 0, false, true, true));
  std::printf("PASS: CheckpointStore encrypted round-trip, canary, dedup, tamper, fail-closed, opt-out\n");
}

static void test_kv_pager_ephemeral_encryption() {
  setenv("DANKATTN_CACHE_ENCRYPT", "1", 1);
  const uint32_t n_layers = 2, page_shift = 4, pool_pages = 2, ovf_pages = 1, num_cold_blocks = 2;
  const size_t row_bytes = 64;
  const size_t page_bytes = (size_t(1) << page_shift) * row_bytes; // 1024 B
  std::vector<uint8_t> arena(dankattn::KvPager::arena_bytes_for(n_layers, pool_pages, ovf_pages, page_bytes), 0);

  dankattn::KvPager pager;
  assert(pager.init(n_layers, page_shift, pool_pages, ovf_pages, num_cold_blocks, row_bytes, arena.data()));

  auto run_io = [](std::vector<dankattn::KvPager::IoOp>& ops) {
    for (const auto& op : ops) {
      if (!dankattn::KvPager::run_one(op)) return false;
    }
    return true;
  };

  // Write 4 distinct cold pages into a 2-page pool -> forces encrypted eviction to unlinked spill file.
  std::vector<std::vector<uint8_t>> expected(4, std::vector<uint8_t>(page_bytes));
  for (uint32_t c = 0; c < 4; ++c) {
    for (size_t i = 0; i < page_bytes; ++i) expected[c][i] = uint8_t((c * 53 + i * 7) & 0xff);
    uint32_t slot = dankattn::KvPager::INVALID;
    assert(pager.ensure(0, &c, 1, /*mark_dirty=*/true, /*allow_overflow=*/false, &slot, run_io));
    assert(slot != dankattn::KvPager::INVALID);
    std::memcpy(arena.data() + size_t(slot) * page_bytes, expected[c].data(), page_bytes);
    pager.unpin_all();
  }
  assert(pager.stats().pwrite_pages >= 2);

  // Fault back evicted pages (coalesced multi-page read) and verify bit-exactness.
  uint32_t read_colds[2] = {0, 1};
  uint32_t slots[2] = {dankattn::KvPager::INVALID, dankattn::KvPager::INVALID};
  assert(pager.ensure(0, read_colds, 2, /*mark_dirty=*/false, /*allow_overflow=*/false, slots, run_io));
  for (int i = 0; i < 2; ++i) {
    assert(slots[i] != dankattn::KvPager::INVALID);
    assert(std::memcmp(arena.data() + size_t(slots[i]) * page_bytes, expected[i].data(), page_bytes) == 0);
  }
  pager.unpin_all();

  // Partial tail read_block_bytes / write_block_bytes on encrypted backing file.
  std::vector<uint8_t> blk_in(page_bytes * 2 + 123);
  for (size_t i = 0; i < blk_in.size(); ++i) blk_in[i] = uint8_t((i * 19 + 3) & 0xff);
  assert(pager.write_block_bytes(1, 0, blk_in.data(), blk_in.size()));
  std::vector<uint8_t> blk_out(blk_in.size(), 0);
  assert(pager.read_block_bytes(1, 0, blk_out.data(), blk_out.size()));
  assert(blk_out == blk_in);

  std::printf("PASS: KvPager ephemeral AES-256-GCM spill, coalesced fault, and partial block R/W\n");
}

int main() {
  const fs::path tmp_root = fs::temp_directory_path() / "dankattn_cache_crypto_test";
  std::error_code ec;
  fs::remove_all(tmp_root, ec);
  fs::create_directories(tmp_root, ec);

  test_checkpoint_store_encrypted_and_canary(tmp_root);
  test_kv_pager_ephemeral_encryption();

  fs::remove_all(tmp_root, ec);
  return 0;
}
