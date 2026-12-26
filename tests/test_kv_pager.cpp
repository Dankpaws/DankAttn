// CPU checks for cold prefix restores, failed I/O and retry with a real backing file.
#include "core/kv_pager.h"
#include <cassert>
#include <numeric>
#include <random>

using dankattn::KvPager;
using Bytes = std::vector<uint8_t>;
using Ops = std::vector<KvPager::IoOp>;

static bool run(Ops& ops) {
  for (const auto& op : ops) if (!KvPager::run_one(op)) return false;
  return true;
}

static void partial_restore() {
  constexpr size_t row = 8, block = 128 * row;
  for (unsigned shift = 3; shift <= 7; ++shift) {
    const size_t page = row << shift;
    KvPager p;
    Bytes arena(page, 0xcc), data(block, 0x31), out(block);
    assert(p.init(1, shift, 1, 0, 1, row, arena.data()));
    for (size_t n = row; n <= block; n += row) {
      p.invalidate_block(0);
      // Increasing lengths cover a partial page at EOF and recycled pages.
      assert(p.write_block_bytes(0, 0, data.data(), n));
      assert(p.read_block_bytes(0, 0, out.data(), block));
      assert(std::equal(out.begin(), out.begin() + n, data.begin()));
      assert(std::all_of(out.begin() + n, out.end(), [](uint8_t v) { return v == 0; }));
      uint32_t last = uint32_t((n - 1) / page), slot;
      assert(p.ensure(0, &last, 1, true, false, &slot, run));
      assert(slot == 0 && std::equal(arena.begin(), arena.end(), out.begin() + last * page));
      p.unpin_all();
    }
    // A partial overwrite of a valid page must preserve its tail.
    Bytes patch(row, 0x49);
    assert(p.write_block_bytes(0, 0, patch.data(), row));
    assert(p.read_block_bytes(0, 0, out.data(), block));
    assert(std::equal(patch.begin(), patch.end(), out.begin()));
    assert(std::equal(out.begin() + row, out.end(), data.begin() + row));
    p.invalidate_block(0);
    assert(p.write_block_bytes(0, 0, patch.data(), row));
    assert(p.read_block_bytes(0, 0, out.data(), block));
    assert(std::all_of(out.begin() + row, out.end(), [](uint8_t v) { return v == 0; }));
  }
}

static void io_retry() {
  constexpr size_t page = 16;
  KvPager p;
  Bytes arena(3 * page, 0xcc), data(8 * page), out(data.size());
  std::iota(data.begin(), data.end(), 0);
  assert(p.init(1, 4, 2, 1, 1, 1, arena.data()));
  assert(p.write_block_bytes(0, 0, data.data(), data.size()));
  uint32_t first[] = {0, 1}, next[] = {6, 4, 2, 6}, slots[4];
  // A failed fill into a free frame must be a miss on retry.
  assert(!p.ensure(0, first, 1, false, false, slots, [](Ops&) { return false; }));
  assert(p.hot_slot_of(0, 0) == KvPager::INVALID);
  assert(p.ensure(0, first, 2, true, false, slots, run));
  assert(std::equal(arena.begin(), arena.begin() + 2 * page, data.begin()));
  for (size_t i = 0; i < 2 * page; ++i) data[i] = arena[i] = uint8_t(211 - i);
  p.unpin_all();
  p.begin_resolve();
  // Only one of two dirty writes reaches disk. Both originals must stay hot.
  assert(!p.ensure(0, next, 4, false, true, slots, [](Ops& ops) {
    assert(ops.size() == 2 && ops[0].is_write && KvPager::run_one(ops[0]));
    return false;
  }));
  assert(p.hot_slot_of(0, 0) == 0 && p.hot_slot_of(0, 1) == 1);
  assert(p.read_block_bytes(0, 0, out.data(), out.size()) && out == data);
  // Flush both victims, then fail after overwriting a frame. Retry within
  // the same resolve to catch stale overflow stamps as well as stale hits.
  assert(!p.ensure(0, next, 4, false, true, slots, [](Ops& ops) {
    if (ops[0].is_write) return run(ops);
    assert(ops.size() == 3 && KvPager::run_one(ops.back()));
    return false;
  }));
  assert(p.read_block_bytes(0, 0, out.data(), out.size()) && out == data);
  p.reset_stats();
  assert(p.ensure(0, next, 4, false, true, slots, run));
  assert(slots[0] == slots[3] && slots[2] == 2);
  assert(p.stats().hits == 0 && p.stats().pread_bytes == 3 * page);
  for (unsigned i = 0; i < 4; ++i)
    assert(!std::memcmp(arena.data() + slots[i] * page, data.data() + next[i] * page, page));
  assert(!p.ensure(0, next + 2, 1, true, true, slots, run));  // cannot dirty an overflow page
  p.unpin_all();
}

static void overflow_reuse() {
  constexpr size_t page = 16;
  KvPager p;
  Bytes arena(5 * page, 0xcc), data(page, 0x31), patch(1, 0x49);
  assert(p.init(2, 4, 1, 3, 2, 1, arena.data()));
  assert(p.write_block_bytes(0, 1, data.data(), page));
  uint32_t ids[] = {0, 8}, slots[2];
  p.begin_resolve();
  assert(p.ensure(0, ids, 2, false, true, slots, run));
  assert(slots[0] == 0 && slots[1] == 2);
  assert(p.write_block_bytes(1, 1, patch.data(), 1));
  assert(p.ensure(0, ids + 1, 1, false, true, slots, run) && slots[0] == 2);

  // Overflow stays readable by its original users until the next resolve.
  // New lookups after a partial write need the new prefix and original tail.
  assert(p.write_block_bytes(0, 1, patch.data(), 1));
  assert(p.ensure(0, ids + 1, 1, false, true, slots, run) && slots[0] == 3);
  assert(arena[3 * page] == 0x49 && arena[3 * page + 1] == 0x31);
  p.invalidate_block(1);
  assert(p.ensure(0, ids + 1, 1, false, true, slots, run) && slots[0] == 4);
  assert(std::all_of(arena.begin() + 4 * page, arena.end(), [](uint8_t v) { return v == 0; }));
  assert(arena[2 * page] == 0x31 && arena[3 * page] == 0x49);
  p.unpin_all();

  // Promoting a read-only overflow page and writing it also retires the
  // old lookup, even if the hot copy is evicted within this resolve.
  p.begin_resolve();
  assert(p.ensure(0, ids, 2, false, true, slots, run) && slots[1] == 2);
  p.unpin_all();
  assert(p.ensure(0, ids + 1, 1, true, false, slots, run) && slots[0] == 0);
  arena[0] = 0xab;
  p.unpin_all();
  assert(p.ensure(0, ids, 1, true, false, slots, run) && slots[0] == 0);
  assert(p.ensure(0, ids + 1, 1, false, true, slots, run) && slots[0] == 3);
  assert(arena[3 * page] == 0xab && arena[2 * page] == 0);
  p.unpin_all();
}

static void coalesced_reads() {
  constexpr uint32_t count = 512;
  KvPager p;
  Bytes arena(count), data(count);
  for (size_t i = 0; i < count; ++i) data[i] = uint8_t(i * 7 + i / 11);
  assert(p.init(1, 0, count, 0, count / 128, 1, arena.data()));
  for (unsigned b = 0; b < count / 128; ++b)
    assert(p.write_block_bytes(0, b, data.data() + 128 * b, 128));
  std::vector<uint32_t> ids(count), slots(count);
  std::iota(ids.begin(), ids.end(), 0u);
  std::mt19937 rng(123);
  std::shuffle(ids.begin(), ids.end(), rng);
  assert(p.ensure(0, ids.data(), ids.size(), false, false, slots.data(), run));
  assert(p.stats().pread_ops == 2 && p.stats().pread_pages == count);
  for (unsigned i = 0; i < count; ++i) assert(arena[slots[i]] == data[ids[i]]);
}

int main() {
  partial_restore();
  io_retry();
  overflow_reuse();
  coalesced_reads();
  puts("KV pager restore, retry and coalescing checks passed");
}
