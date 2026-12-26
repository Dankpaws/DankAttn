#include "nemochonk/checkpoint_store.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <unistd.h>

using namespace nemochonk::kvstore;

struct FakePool {
  uint32_t npages;
  bool has_mtp;
  std::array<std::vector<uint8_t>, TRUNK_LAYERS> tk, tv, tsk, tsv, tidx, tisc;
  std::vector<uint8_t> dk, dv, didx, disc;

  FakePool(uint32_t n, bool mtp) : npages(n), has_mtp(mtp) {
    const size_t toks = size_t(n) * PAGE_TOKENS;
    for (uint32_t l = 0; l < TRUNK_LAYERS; ++l) {
      tk[l].resize(toks * TRUNK_K_STRIDE);
      tv[l].resize(toks * TRUNK_V_STRIDE);
      tsk[l].resize(toks * TRUNK_SK_STRIDE);
      tsv[l].resize(toks * TRUNK_SV_STRIDE);
      tidx[l].resize(toks * TRUNK_IDX_STRIDE);
      tisc[l].resize(toks * TRUNK_ISC_STRIDE);
    }
    if (mtp) {
      dk.resize(toks * DRAFT_K_STRIDE);
      dv.resize(toks * DRAFT_V_STRIDE);
      didx.resize(toks * DRAFT_IDX_STRIDE);
      disc.resize(toks * DRAFT_ISC_STRIDE);
    }
  }

  KvBuffers view() {
    KvBuffers b{};
    b.has_mtp = has_mtp;
    for (uint32_t l = 0; l < TRUNK_LAYERS; ++l) {
      b.trunk[l] = {tk[l].data(), tv[l].data(), tsk[l].data(), tsv[l].data(), tidx[l].data(), tisc[l].data()};
    }
    if (has_mtp) b.draft = {dk.data(), dv.data(), nullptr, nullptr, didx.data(), disc.data()};
    return b;
  }

  void fill_pattern(uint32_t pid, uint8_t seed) {
    const size_t base = size_t(pid) * PAGE_TOKENS;
    auto fill = [&](std::vector<uint8_t>& buf, size_t stride, uint8_t salt) {
      for (size_t t = 0; t < PAGE_TOKENS; ++t) {
        uint8_t* p = buf.data() + (base + t) * stride;
        for (size_t i = 0; i < stride; ++i) p[i] = uint8_t((seed * 31 + salt * 17 + t * 7 + i) & 0xFF);
      }
    };
    for (uint32_t l = 0; l < TRUNK_LAYERS; ++l) {
      fill(tk[l], TRUNK_K_STRIDE, uint8_t(l * 6 + 1));
      fill(tv[l], TRUNK_V_STRIDE, uint8_t(l * 6 + 2));
      fill(tsk[l], TRUNK_SK_STRIDE, uint8_t(l * 6 + 3));
      fill(tsv[l], TRUNK_SV_STRIDE, uint8_t(l * 6 + 4));
      fill(tidx[l], TRUNK_IDX_STRIDE, uint8_t(l * 6 + 5));
      fill(tisc[l], TRUNK_ISC_STRIDE, uint8_t(l * 6 + 6));
    }
    if (has_mtp) {
      fill(dk, DRAFT_K_STRIDE, 91);
      fill(dv, DRAFT_V_STRIDE, 92);
      fill(didx, DRAFT_IDX_STRIDE, 93);
      fill(disc, DRAFT_ISC_STRIDE, 94);
    }
  }
};

// Token IDs through the first draft successor are identical. A cold wide
// prefill and a 250 + 8 + ... continuation can still disagree at row 250.
// Stand in for that numerical difference with a single changed KV byte.
static void test_page_state(const std::filesystem::path& dir, bool mtp, bool spec) {
  FakePool src(3, mtp), dst(3, mtp);
  for (uint32_t i = 0; i < 3; ++i) src.fill_pattern(i, 3 + i);
  const uint32_t pages[] = {0, 1, 2};
  const uint32_t other[] = {2, 1, 0};
  std::vector<uint64_t> generations{4, 5, 6};
  std::vector<uint32_t> ids(529);
  std::iota(ids.begin(), ids.end(), 125);
  auto branch = ids;
  ++branch.back();
  uint8_t gdp = 1;
  CheckpointStore db;
  assert(db.init(dir.string(), 78, 1, 1, false));
  auto save = [&](const auto& tokens, uint64_t snapshot) {
    return db.save_checkpoint(tokens.data(), tokens.size(), pages, 3, src.view(), &gdp, sizeof(gdp),
                              spec ? 528 : 0, 1, spec, true, false, 0, generations, snapshot);
  };
  auto lookup = [&](const auto& tokens) {
    auto* hit = db.match(tokens.data(), tokens.size(), spec, mtp);
    assert(hit && hit->ids == tokens);
    return hit;
  };
  auto restore = [&](const auto& tokens, uint8_t expected_gdp, uint8_t expected_k) {
    std::vector<uint8_t> state;
    assert(db.load_checkpoint(*lookup(tokens), other, 3, dst.view(), state));
    assert(state == std::vector<uint8_t>{expected_gdp});
    assert(dst.tk[2][(other[0] * PAGE_TOKENS + 250) * TRUNK_K_STRIDE] == expected_k);
  };

  auto& k = src.tk[2][250 * TRUNK_K_STRIDE];
  const uint8_t first = k;
  assert(save(ids, 1) && save(ids, 1));
  assert(db.stats.clean_skips == 1 && db.stats.pages_written == 2);
  ++generations[0];
  ++k;
  gdp = 2;
  assert(save(branch, 2));
  assert(lookup(ids)->page_hashes[0] != lookup(branch)->page_hashes[0]);
  assert(lookup(ids)->page_hashes[1] == lookup(branch)->page_hashes[1]);
  assert(db.stats.pages_written == 3 && db.stats.pages_deduped == 1);
  db.scan_disk();
  restore(ids, 1, first);
  restore(branch, 2, k);

  // A restarted process can reuse all local generation and snapshot IDs.
  // Identical logical checkpoint keys must still take fresh page content.
  ++k;
  assert(save(branch, 2));
  assert(db.ckpts.size() == 2 && db.page_sizes.size() == 3);
  assert(db.stats.pages_written == 4);
  const auto bytes = db.total_bytes;
  db.scan_disk();
  assert(db.total_bytes == bytes);
  restore(branch, 2, k);
  restore(ids, 1, first);

  // A matching full-page set does not imply matching GDP or a matching tail.
  gdp = 3;
  assert(save(branch, 3));
  auto& tail = src.tv[1][520 * TRUNK_V_STRIDE];
  ++tail;
  assert(save(branch, 4));
  assert(db.stats.pages_written == 4 && db.stats.saves == 5);
  db.scan_disk();
  restore(branch, 3, k);
  assert(dst.tv[1][8 * TRUNK_V_STRIDE] == tail);

  // Newly assigned PIDs can reuse the page identities checked during load.
  const uint64_t mounted[] = {20, 21, 22};
  db.remember_restored(*lookup(branch), other, mounted);
  auto child = branch;
  ++child.back();
  assert(db.save_checkpoint(child.data(), child.size(), other, 3, dst.view(), &gdp, sizeof(gdp),
                            spec ? 528 : 0, 1, spec, true, false, 0, mounted, 5));
  assert(db.stats.pages_written == 4);
  assert(lookup(child)->page_hashes == lookup(branch)->page_hashes);
}

int main() {
  namespace fs = std::filesystem;
  auto name = (fs::temp_directory_path() / "nc-store.XXXXXX").string();
  if (!mkdtemp(name.data())) return 1;
  const fs::path dir(name);
  std::error_code ec;

  test_page_state(dir / "target-only", false, false);
  test_page_state(dir / "prefill", true, false);
  test_page_state(dir / "shifted", true, true);

  // 1. Save a non-page-aligned speculative checkpoint (529 tokens = 2 full + 17 tail, mtp_pos=526, pending=3).
  FakePool src(4, true), dst(4, true);
  src.fill_pattern(0, 11);
  src.fill_pattern(1, 22);
  src.fill_pattern(2, 33);
  std::vector<uint32_t> ids(529);
  std::iota(ids.begin(), ids.end(), 100);
  uint32_t src_pids[3] = {0, 1, 2};
  std::vector<uint8_t> gdp(4096);
  for (size_t i = 0; i < gdp.size(); ++i) gdp[i] = uint8_t((i * 13 + 7) & 0xFF);

  CheckpointStore st;
  assert(st.init(dir.string(), 0xCAFEBABE12345678ull, 1, 256, true));
  assert(st.save_checkpoint(ids.data(), ids.size(), src_pids, 3, src.view(), gdp.data(), gdp.size(),
                            526, 3, true, true));
  assert(st.stats.saves == 1);
  assert(st.stats.pages_written == 2); // pages 0 and 1 are immutable (< 526/256 = 2)
  assert(st.stats.clean_skips == 0);

  // 2. Dirty-tracked zero-wear skip on identical save.
  const uint64_t wr_before = st.stats.bytes_written;
  assert(st.save_checkpoint(ids.data(), ids.size(), src_pids, 3, src.view(), gdp.data(), gdp.size(),
                            526, 3, true, true));
  assert(st.stats.clean_skips == 1);
  assert(st.stats.bytes_written == wr_before);

  // 3. Branch deduplication: child shares 512 tokens and their draft successors.
  auto ids2 = ids;
  ids2[513] = 99999;
  assert(st.save_checkpoint(ids2.data(), ids2.size(), src_pids, 3, src.view(), gdp.data(), gdp.size(),
                            526, 3, true, true));
  assert(st.stats.saves == 2);
  assert(st.stats.pages_deduped == 2); // Both full pages deduplicated!
  assert(st.stats.pages_written == 2); // No new .ncp files written!

  // 4. Restart simulation: fresh CheckpointStore scans disk and restores into different physical pages.
  CheckpointStore st2;
  assert(st2.init(dir.string(), 0xCAFEBABE12345678ull, 1, 256, true));
  assert(st2.ckpts.size() == 2);
  const auto* m = st2.match(ids.data(), ids.size(), true, true);
  assert(m != nullptr && m->ids.size() == 529);
  uint32_t dst_pids[3] = {3, 1, 0}; // intentionally scrambled physical IDs
  std::vector<uint8_t> gdp_out;
  assert(st2.load_checkpoint(*m, dst_pids, 3, dst.view(), gdp_out));
  assert(gdp_out == gdp);

  // Verify every single byte of trunk + draft across full pages and the 17-token tail!
  for (uint32_t p = 0; p < 3; ++p) {
    const uint32_t cnt = (p < 2) ? PAGE_TOKENS : 17u;
    const size_t sb = size_t(src_pids[p]) * PAGE_TOKENS;
    const size_t db = size_t(dst_pids[p]) * PAGE_TOKENS;
    for (uint32_t l = 0; l < TRUNK_LAYERS; ++l) {
      assert(std::memcmp(src.tk[l].data() + sb * TRUNK_K_STRIDE, dst.tk[l].data() + db * TRUNK_K_STRIDE, cnt * TRUNK_K_STRIDE) == 0);
      assert(std::memcmp(src.tv[l].data() + sb * TRUNK_V_STRIDE, dst.tv[l].data() + db * TRUNK_V_STRIDE, cnt * TRUNK_V_STRIDE) == 0);
      assert(std::memcmp(src.tsk[l].data() + sb * TRUNK_SK_STRIDE, dst.tsk[l].data() + db * TRUNK_SK_STRIDE, cnt * TRUNK_SK_STRIDE) == 0);
      assert(std::memcmp(src.tsv[l].data() + sb * TRUNK_SV_STRIDE, dst.tsv[l].data() + db * TRUNK_SV_STRIDE, cnt * TRUNK_SV_STRIDE) == 0);
      assert(std::memcmp(src.tidx[l].data() + sb * TRUNK_IDX_STRIDE, dst.tidx[l].data() + db * TRUNK_IDX_STRIDE, cnt * TRUNK_IDX_STRIDE) == 0);
      assert(std::memcmp(src.tisc[l].data() + sb * TRUNK_ISC_STRIDE, dst.tisc[l].data() + db * TRUNK_ISC_STRIDE, cnt * TRUNK_ISC_STRIDE) == 0);
    }
    assert(std::memcmp(src.dk.data() + sb * DRAFT_K_STRIDE, dst.dk.data() + db * DRAFT_K_STRIDE, cnt * DRAFT_K_STRIDE) == 0);
    assert(std::memcmp(src.dv.data() + sb * DRAFT_V_STRIDE, dst.dv.data() + db * DRAFT_V_STRIDE, cnt * DRAFT_V_STRIDE) == 0);
  }

  // 5. Pack fingerprint mismatch rejects stale checkpoints.
  CheckpointStore st_wrong;
  assert(st_wrong.init(dir.string(), 0xDEADBEEF00000000ull, 1, 256, true));
  assert(st_wrong.ckpts.empty());

  // A target-only capture in a draft-capable pool can keep deduplicating
  // immutable trunk pages while another lane changes the final draft row.
  {
    CheckpointStore ar;
    assert(ar.init((dir / "trunk").string(), 32, 1, 1, false));
    auto trunk = src.view();
    trunk.has_mtp = false;
    const uint64_t generations[] = {11, 12, 13};
    auto save = [&](const auto& tokens) {
      return ar.save_checkpoint(tokens.data(), tokens.size(), src_pids, 3, trunk, gdp.data(), gdp.size(),
                                0, 1, false, true, false, 0, generations);
    };
    assert(save(ids));
    src.dk[511 * DRAFT_K_STRIDE] ^= 1;
    assert(save(ids2));
    assert(ar.stats.pages_written == 2 && ar.stats.pages_deduped == 2);
    ar.scan_disk();
    auto hit = ar.match(ids.data(), ids.size(), true, true);
    assert(hit && !hit->has_mtp && !hit->speculative);
    auto out = dst.view();
    out.has_mtp = hit->has_mtp;
    const auto draft = dst.dk;
    assert(ar.load_checkpoint(*hit, dst_pids, 3, out, gdp_out));
    assert(gdp_out == gdp && dst.dk == draft);
    assert(!st2.match(ids.data(), ids.size(), true, false));
  }

  // A single pack can serve multiple adapters. Reopening the store must
  // distinguish both the lookup key and every deduplicated page.
  {
    assert(!st.match(ids.data(), ids.size(), true, true, 2));
    const auto original = src.tk[0][0];
    src.tk[0][0] ^= 1;
    assert(st.save_checkpoint(ids.data(), ids.size(), src_pids, 3, src.view(), gdp.data(), gdp.size(),
                              526, 3, true, true, false, 2));
    CheckpointStore reopened;
    assert(reopened.init(dir.string(), st.pack_fp, 1, 256, true));
    auto alt = reopened.match(ids.data(), ids.size(), true, true, 2);
    auto base = reopened.match(ids.data(), ids.size(), true, true, 0);
    assert(alt && base && alt->id != base->id && alt->page_hashes[0] != base->page_hashes[0]);
    assert(reopened.load_checkpoint(*alt, dst_pids, 3, dst.view(), gdp_out));
    assert(dst.tk[0][dst_pids[0] * PAGE_TOKENS * TRUNK_K_STRIDE] == src.tk[0][0]);
    assert(reopened.load_checkpoint(*base, dst_pids, 3, dst.view(), gdp_out));
    assert(dst.tk[0][dst_pids[0] * PAGE_TOKENS * TRUNK_K_STRIDE] == original);
    src.tk[0][0] = original;
  }

  // A draft consumes the next token. Changing ID 512 changes row 511,
  // so only the first of two complete pages remains shareable.
  {
    CheckpointStore mixed;
    assert(mixed.init((dir / "mixed").string(), 23, 1, 1, false));
    const uint64_t generations[] = {1, 2, 3};
    auto save = [&](const auto& tokens, bool spec) {
      return mixed.save_checkpoint(tokens.data(), tokens.size(), src_pids, 3, src.view(), gdp.data(), gdp.size(),
                                   spec ? 526 : 0, spec ? 3 : 1, spec, true, false, 0, generations);
    };
    assert(save(ids, false));
    const size_t row = 511 * DRAFT_K_STRIDE;
    src.dk[row] = 42;
    assert(save(ids, true));
    assert(mixed.stats.pages_written == 4 && mixed.stats.pages_deduped == 0);
    auto fork = ids;
    fork[512]++;
    src.dk[row] = 99;
    assert(save(fork, true));
    assert(mixed.stats.pages_written == 5 && mixed.stats.pages_deduped == 1);
    CheckpointStore reload;
    assert(reload.init((dir / "mixed").string(), 23, 1, 1, false));
    for (const auto* tokens : {&ids, &fork}) {
      auto hit = reload.match(tokens->data(), tokens->size(), true, true);
      assert(hit && hit->speculative && reload.load_checkpoint(*hit, dst_pids, 3, dst.view(), gdp_out));
      const size_t target = (dst_pids[1] * PAGE_TOKENS + 255) * DRAFT_K_STRIDE;
      assert(dst.dk[target] == (tokens == &ids ? 42 : 99));
    }
  }

  // With two deferred labels, row 255 is still writable even though the
  // first target page is full. Its draft state must be captured separately.
  {
    CheckpointStore deferred;
    assert(deferred.init((dir / "pending").string(), 40, 1, 1, false));
    const uint64_t generations[] = {2, 2};
    const size_t last = 255 * DRAFT_K_STRIDE;
    for (uint32_t n : {257u, 258u}) {
      const uint32_t pending = n == 257 ? 2 : 1;
      src.dk[last] = uint8_t(n - 256);
      assert(deferred.save_checkpoint(ids.data(), n, src_pids, 2, src.view(), gdp.data(), gdp.size(),
                                      n - pending, pending, true, true, false, 0, generations, n));
    }
    deferred.scan_disk();
    for (uint32_t n : {257u, 258u}) {
      auto* hit = deferred.match(ids.data(), n, true, true);
      assert(hit && hit->n_imm_pages == n - 257);
      assert(deferred.load_checkpoint(*hit, dst_pids, 2, dst.view(), gdp_out));
      assert(dst.dk[dst_pids[0] * PAGE_TOKENS * DRAFT_K_STRIDE + last] == n - 256);
    }
  }

  // 6. Corruption detection: flip 1 byte in a page file and verify load_checkpoint rejects it.
  {
    const auto pp = st2.page_path(m->page_hashes[0]);
    std::fstream f(pp, std::ios::binary | std::ios::in | std::ios::out);
    f.seekg(sizeof(PageHeader) + 8);
    char c = 0;
    f.read(&c, 1);
    c ^= 0x55;
    f.seekp(sizeof(PageHeader) + 8);
    f.write(&c, 1);
  }
  assert(!st2.load_checkpoint(*m, dst_pids, 3, dst.view(), gdp_out));
  assert(st2.stats.restore_failures == 1);
  assert(!st2.match(ids.data(), ids.size(), true, true));

  // Repair a bad or missing shared page without treating its manifest as a
  // clean hit. Include a length-preserving payload error and a short read.
  for (int damage = 0; damage != 3; ++damage) {
    CheckpointStore store;
    auto root = (dir / ("repair-" + std::to_string(damage))).string();
    assert(store.init(root, 89, 1, 1, false));
    auto save = [&] {
      return store.save_checkpoint(ids.data(), ids.size(), src_pids, 3, src.view(), gdp.data(), gdp.size(),
                                   526, 3, true, true);
    };
    assert(save());
    const auto bytes = store.total_bytes;
    auto first = store.match(ids.data(), ids.size(), true, true);
    assert(first);
    const auto file = store.page_path(first->page_hashes[1]);
    if (!damage) fs::remove(file);
    if (damage == 1) fs::resize_file(file, sizeof(PageHeader));
    if (damage == 2) fs::copy_file(store.page_path(first->page_hashes[0]), file, fs::copy_options::overwrite_existing);
    assert(!store.load_checkpoint(*first, dst_pids, 3, dst.view(), gdp_out));
    assert(!store.match(ids.data(), ids.size(), true, true));
    assert(save() && store.stats.clean_skips == 0 && store.total_bytes == bytes);
    assert(store.ckpts.size() == 1);
    store.scan_disk();
    auto repaired = store.match(ids.data(), ids.size(), true, true);
    assert(repaired && store.load_checkpoint(*repaired, dst_pids, 3, dst.view(), gdp_out));
    assert(gdp_out == gdp && store.total_bytes == bytes);

    // Neither a changed first token nor a modified page reference may
    // associate an unrelated prompt with a valid body after reopening.
    std::fstream f(repaired->path, std::ios::binary | std::ios::in | std::ios::out);
    const auto offset = damage == 0 ? sizeof(CkptHeader) : damage == 1
        ? sizeof(CkptHeader) + ids.size() * sizeof(uint32_t) : offsetof(CkptHeader, tail_tokens);
    char value;
    f.seekg(offset);
    f.read(&value, 1);
    value ^= 1;
    f.seekp(offset);
    f.write(&value, 1);
    f.close();
    assert(f);
    store.scan_disk();
    assert(store.ckpts.empty());
  }

  // A successful read renews recency before the next quota eviction.
  {
    CheckpointStore lru;
    assert(lru.init((dir / "lru").string(), 32, 1, 1, false));
    auto save = [&](uint32_t token) {
      return lru.save_checkpoint(&token, 1, src_pids, 1, src.view(), gdp.data(), gdp.size(), 0, 1, false, true);
    };
    auto lookup = [&](uint32_t token) { return lru.match(&token, 1, false, true); };
    assert(save(1) && save(2));
    // Avoid tied write times on coarse file systems.
    const auto now = fs::file_time_type::clock::now();
    fs::last_write_time(lookup(1)->path, now - std::chrono::minutes(2));
    fs::last_write_time(lookup(2)->path, now - std::chrono::minutes(1));
    const auto hot = lookup(1);
    assert(hot && lru.load_checkpoint(*hot, dst_pids, 1, dst.view(), gdp_out));
    assert(lookup(1)->last_used > lookup(2)->last_used);
    lru.scan_disk();
    assert(lookup(1)->last_used > lookup(2)->last_used);
    lru.quota_bytes = lru.total_bytes;
    assert(save(3) && lookup(1) && !lookup(2) && lookup(3));
  }

  fs::remove_all(dir, ec);
  std::puts("test_nc_checkpoint_store PASS");
  return 0;
}
