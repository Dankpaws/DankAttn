// Indexer-driven on-demand KV page pager (one wired arena <-> NVMe backing store).
//
// Decouples the sparse layers' latent KV (`lat`) residency from wired memory:
//   - Indexer keys (`bk`) stay wired in KvRadixPool, so idx_score / idx_topk run at full speed.
//   - `lat` lives in ONE wired arena: a bounded LRU pool per sparse layer, then a shared overflow region.
//     Slots handed to the GPU are global arena page indices (row = slot << page_shift | t & page_mask).
//   - Pages are 2^page_shift tokens (16 by default), so a miss reads 16 rows, not a whole 128-token block.
//     Cold page id = KvRadixPool physical block * pages_per_block + sub-page, so lanes that share a radix
//     prefix share both hot pages and backing pages.
//   - A synchronized resolve (GPU idle until the caller acks) may spill pages it cannot keep in the layer's
//     pool into the overflow region. Overflow pages are valid only until the next synchronized resolve: the
//     caller guarantees the previous layer's attention has finished by then. Encode-time callers (drafter)
//     never use overflow.
//   - Every eviction of a dirty page writes its exact bytes; every miss reads them back (bit-exact).
//   - Thread safety: the engine thread owns ensure / unpin / invalidate. read_block_bytes / write_block_bytes
//     may run on a prefix-cache thread at the same time (for an idle slot). All state is under `mu_`;
//     ensure() keeps it through its own I/O (no half-loaded page is ever visible), and read_block_bytes
//     reads the backing file outside it (an idle slot's on-disk pages do not change).
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <sys/uio.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace dankattn {

class KvPager {
 public:
  static constexpr uint32_t INVALID = 0xFFFFFFFFu;
  static constexpr uint32_t BLOCK_TOKENS = 128;

  struct Stats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t overflow = 0;       // misses placed in the overflow region
    uint64_t evictions = 0;
    uint64_t pwrite_pages = 0;
    uint64_t pread_pages = 0;
    uint64_t pread_ops = 0;      // after coalescing adjacent pages
    uint64_t pwrite_bytes = 0;
    uint64_t pread_bytes = 0;
    uint32_t overflow_peak = 0;  // most overflow pages one resolve used
  };

  // One positioned read or write of one or more pages that are contiguous on disk.
  struct IoOp {
    int fd = -1;
    off_t offset = 0;
    bool is_write = false;
    std::vector<iovec> iov;
    size_t bytes() const {
      size_t n = 0;
      for (const auto& v : iov) n += v.iov_len;
      return n;
    }
  };

  // Executes one IoOp exactly (handles short transfers). Usable from any thread.
  static bool run_one(const IoOp& op) {
    std::vector<iovec> v = op.iov;
    size_t idx = 0;
    off_t off = op.offset;
    while (idx < v.size()) {
      const int cnt = int(std::min<size_t>(v.size() - idx, 1024));
      const ssize_t n = op.is_write ? ::pwritev(op.fd, v.data() + idx, cnt, off) : ::preadv(op.fd, v.data() + idx, cnt, off);
      if (n <= 0) return false;
      off += off_t(n);
      size_t left = size_t(n);
      while (left > 0 && idx < v.size()) {
        if (left >= v[idx].iov_len) {
          left -= v[idx].iov_len;
          idx++;
        } else {
          v[idx].iov_base = static_cast<uint8_t*>(v[idx].iov_base) + left;
          v[idx].iov_len -= left;
          left = 0;
        }
      }
    }
    return true;
  }

 private:
  struct LayerState {
    std::vector<uint32_t> cold_to_hot;  // [num_cold] -> local pool page or INVALID
    std::vector<uint8_t> cold_on_disk;  // [num_cold] -> 1 if the backing file holds its bytes
    std::vector<uint32_t> hot_to_cold;  // [pool]     -> cold page or INVALID
    std::vector<uint8_t> hot_dirty;     // [pool]     -> 1 if modified since the last write-back
    std::vector<uint8_t> hot_pin;       // [pool]     -> 1 if used by the current step
    std::vector<uint32_t> prev, next;   // [pool]     LRU list (head = least recently used)
    uint32_t head = INVALID, tail = INVALID;
    std::vector<uint32_t> free_hot;     // pool pages holding nothing
    std::vector<uint32_t> pinned;       // pool pages pinned this step (for a cheap unpin)
  };

  uint32_t n_layers_ = 0;
  uint32_t page_shift_ = 4;
  uint32_t ppb_ = 8;                 // pages per 128-token block
  uint32_t pool_ = 0;                // pool pages per layer
  uint32_t ovf_ = 0;                 // overflow pages
  uint32_t num_cold_ = 0;            // cold pages per layer
  size_t page_bytes_ = 0;
  uint8_t* arena_ = nullptr;
  int fd_ = -1;
  Stats stats_{};
  std::vector<LayerState> layers_;
  mutable std::mutex mu_;

  // per-resolve scratch (engine thread only)
  uint32_t ovf_used_ = 0;
  uint32_t ovf_epoch_ = 1;
  std::vector<uint32_t> ovf_stamp_;  // [num_cold] -> epoch it was placed in overflow (per layer: keyed by s, see ovf_layer_)
  std::vector<uint32_t> ovf_slot_;   // [num_cold] -> overflow page
  uint32_t ovf_layer_ = INVALID;
  uint32_t call_epoch_ = 1;
  std::vector<uint32_t> call_stamp_;  // [num_cold] dedupe of misses within one ensure call

  off_t disk_off(uint32_t s, uint32_t cold) const {
    return off_t((uint64_t(s) * num_cold_ + cold) * page_bytes_);
  }
  uint8_t* pool_ptr(uint32_t s, uint32_t h) const { return arena_ + (size_t(s) * pool_ + h) * page_bytes_; }
  uint8_t* ovf_ptr(uint32_t o) const { return arena_ + (size_t(n_layers_) * pool_ + o) * page_bytes_; }

  void lru_unlink(LayerState& ls, uint32_t h) {
    const uint32_t p = ls.prev[h], n = ls.next[h];
    if (p != INVALID) ls.next[p] = n; else if (ls.head == h) ls.head = n;
    if (n != INVALID) ls.prev[n] = p; else if (ls.tail == h) ls.tail = p;
    ls.prev[h] = ls.next[h] = INVALID;
  }
  void lru_push_tail(LayerState& ls, uint32_t h) {
    ls.prev[h] = ls.tail;
    ls.next[h] = INVALID;
    if (ls.tail != INVALID) ls.next[ls.tail] = h; else ls.head = h;
    ls.tail = h;
  }
  // Pin + most-recently-used. Pinned pages always sit at the LRU tail (only pinning moves a page), so the
  // head is unpinned unless every resident page is pinned.
  void pin(LayerState& ls, uint32_t h) {
    if (ls.hot_pin[h]) return;
    ls.hot_pin[h] = 1;
    ls.pinned.push_back(h);
    lru_unlink(ls, h);
    lru_push_tail(ls, h);
  }

  // Merge read ops whose disk ranges are adjacent into vectored reads (ops sorted by offset).
  static void coalesce(std::vector<IoOp>& ops) {
    if (ops.size() < 2) return;
    std::sort(ops.begin(), ops.end(), [](const IoOp& a, const IoOp& b) { return a.offset < b.offset; });
    std::vector<IoOp> out;
    out.reserve(ops.size());
    for (auto& op : ops) {
      if (!out.empty()) {
        IoOp& last = out.back();
        if (last.offset + off_t(last.bytes()) == op.offset && last.iov.size() < 256) {
          last.iov.insert(last.iov.end(), op.iov.begin(), op.iov.end());
          continue;
        }
      }
      out.push_back(std::move(op));
    }
    ops.swap(out);
  }

 public:
  KvPager() = default;
  ~KvPager() { close_backing(); }
  KvPager(const KvPager&) = delete;
  KvPager& operator=(const KvPager&) = delete;

  void close_backing() {
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

  bool active() const { return fd_ >= 0 && n_layers_ > 0 && pool_ > 0; }
  uint32_t page_shift() const { return page_shift_; }
  uint32_t pages_per_block() const { return ppb_; }
  uint32_t pool_pages() const { return pool_; }
  uint32_t overflow_pages() const { return ovf_; }
  uint32_t num_cold() const { return num_cold_; }
  size_t page_bytes() const { return page_bytes_; }
  size_t arena_bytes() const { return (size_t(n_layers_) * pool_ + ovf_) * page_bytes_; }
  static size_t arena_bytes_for(uint32_t n_layers, uint32_t pool, uint32_t ovf, size_t page_bytes) {
    return (size_t(n_layers) * pool + ovf) * page_bytes;
  }
  Stats stats() const {
    std::lock_guard<std::mutex> g(mu_);
    return stats_;
  }
  void reset_stats() {
    std::lock_guard<std::mutex> g(mu_);
    stats_ = {};
  }
  uint32_t cold_page(uint32_t block, uint32_t sub) const { return block * ppb_ + sub; }
  // Global arena page of a layer-local pool page (what lat_tab entries hold).
  uint32_t global_of(uint32_t s, uint32_t h) const { return s * pool_ + h; }

  // `arena` is the CPU view of one shared MTLBuffer of arena_bytes_for(...) bytes.
  bool init(uint32_t n_layers, uint32_t page_shift, uint32_t pool_pages, uint32_t ovf_pages, uint32_t num_cold_blocks,
            size_t row_bytes, uint8_t* arena, const std::string& backing_dir = "") {
    std::lock_guard<std::mutex> g(mu_);
    close_backing();
    if (n_layers == 0 || page_shift > 7 || pool_pages == 0 || num_cold_blocks == 0 || row_bytes == 0 || !arena)
      return false;
    n_layers_ = n_layers;
    page_shift_ = page_shift;
    ppb_ = BLOCK_TOKENS >> page_shift;
    pool_ = pool_pages;
    ovf_ = ovf_pages;
    num_cold_ = num_cold_blocks * ppb_;
    page_bytes_ = (size_t(1) << page_shift) * row_bytes;
    arena_ = arena;
    stats_ = {};

    std::string dir = backing_dir;
    if (dir.empty()) {
      const char* tmp = getenv("TMPDIR");
      dir = (tmp && *tmp) ? std::string(tmp) : std::string("/tmp");
    }
    while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
    std::string tmpl = dir + "/dankattn-kvpager-XXXXXX";
    std::vector<char> path(tmpl.begin(), tmpl.end());
    path.push_back('\0');
    fd_ = ::mkstemp(path.data());
    if (fd_ < 0) return false;
    ::unlink(path.data());  // a crash or SIGKILL never leaks the backing file
#ifdef F_NOCACHE
    ::fcntl(fd_, F_NOCACHE, 1);  // cold KV I/O must not push model weights or Engram out of the page cache
#endif
    layers_.clear();
    layers_.resize(n_layers_);
    for (auto& ls : layers_) {
      ls.cold_to_hot.assign(num_cold_, INVALID);
      ls.cold_on_disk.assign(num_cold_, 0);
      ls.hot_to_cold.assign(pool_, INVALID);
      ls.hot_dirty.assign(pool_, 0);
      ls.hot_pin.assign(pool_, 0);
      ls.prev.assign(pool_, INVALID);
      ls.next.assign(pool_, INVALID);
      ls.head = ls.tail = INVALID;
      ls.free_hot.resize(pool_);
      for (uint32_t h = 0; h < pool_; h++) ls.free_hot[h] = pool_ - 1u - h;
      ls.pinned.clear();
    }
    ovf_stamp_.assign(num_cold_, 0);
    ovf_slot_.assign(num_cold_, 0);
    call_stamp_.assign(num_cold_, 0);
    ovf_used_ = 0;
    ovf_layer_ = INVALID;
    return true;
  }

  // Start a synchronized resolve: the GPU waits for the caller, and every earlier layer's attention is done,
  // so the overflow region can be reused.
  void begin_resolve() {
    ovf_used_ = 0;
    ovf_layer_ = INVALID;
    if (++ovf_epoch_ == 0) {
      std::fill(ovf_stamp_.begin(), ovf_stamp_.end(), 0u);
      ovf_epoch_ = 1;
    }
  }

  // Discard a recycled radix block's pages in every layer (its old bytes must not come back).
  void invalidate_block(uint32_t block) {
    std::lock_guard<std::mutex> g(mu_);
    if (!active()) return;
    for (uint32_t sub = 0; sub < ppb_; sub++) {
      const uint32_t c = block * ppb_ + sub;
      if (c >= num_cold_) return;
      for (auto& ls : layers_) {
        const uint32_t h = ls.cold_to_hot[c];
        if (h != INVALID) {
          lru_unlink(ls, h);
          ls.cold_to_hot[c] = INVALID;
          ls.hot_to_cold[h] = INVALID;
          ls.hot_dirty[h] = 0;
          // a pinned page stays pinned (unpin_all clears the flag); it just holds nothing
          if (!ls.hot_pin[h]) ls.free_hot.push_back(h);
        }
        ls.cold_on_disk[c] = 0;
      }
    }
  }

  void unpin_all() {
    std::lock_guard<std::mutex> g(mu_);
    for (auto& ls : layers_) {
      for (uint32_t h : ls.pinned) {
        ls.hot_pin[h] = 0;
        if (ls.hot_to_cold[h] == INVALID) {
          // invalidated while pinned: back to the free list
          if (std::find(ls.free_hot.begin(), ls.free_hot.end(), h) == ls.free_hot.end()) ls.free_hot.push_back(h);
        }
      }
      ls.pinned.clear();
    }
  }

  uint32_t hot_slot_of(uint32_t s, uint32_t cold) const {
    std::lock_guard<std::mutex> g(mu_);
    if (s >= n_layers_ || cold >= num_cold_) return INVALID;
    const uint32_t h = layers_[s].cold_to_hot[cold];
    return h == INVALID ? INVALID : global_of(s, h);
  }

  // Make every page in `colds` readable by the GPU for layer `s`; out[i] = its global arena page, or INVALID
  // when it got no place (only possible with allow_overflow == false: the caller decides what that means).
  // mark_dirty: the GPU will write these pages (KV rows of new tokens). Dirty pages never go to overflow.
  // run_io(std::vector<IoOp>&) executes a batch of independent ops; returns false on an I/O error.
  template <typename RunIo>
  bool ensure(uint32_t s, const uint32_t* colds, size_t n, bool mark_dirty, bool allow_overflow, uint32_t* out,
              RunIo&& run_io) {
    std::unique_lock<std::mutex> g(mu_);
    if (s >= n_layers_) return false;
    LayerState& ls = layers_[s];
    if (allow_overflow && ovf_layer_ != s) {
      // overflow pages of another layer from this resolve window are still in flight only if the caller
      // broke the contract; keep them apart anyway by starting a fresh epoch for this layer's lookups
      if (ovf_layer_ != INVALID && ++ovf_epoch_ == 0) {
        std::fill(ovf_stamp_.begin(), ovf_stamp_.end(), 0u);
        ovf_epoch_ = 1;
      }
      ovf_layer_ = s;
    }
    if (++call_epoch_ == 0) {
      std::fill(call_stamp_.begin(), call_stamp_.end(), 0u);
      call_epoch_ = 1;
    }
    // Validate all cold page IDs up front before mutating any hit pins or dirty flags.
    for (size_t i = 0; i < n; i++) {
      if (colds[i] >= num_cold_) return false;
    }
    // 1) hits (pin them first so nothing below evicts a page this call needs)
    std::vector<uint32_t> miss;
    for (size_t i = 0; i < n; i++) {
      const uint32_t c = colds[i];
      const uint32_t h = ls.cold_to_hot[c];
      if (h != INVALID) {
        pin(ls, h);
        if (mark_dirty) ls.hot_dirty[h] = 1;
        out[i] = global_of(s, h);
        stats_.hits++;
      } else if (allow_overflow && !mark_dirty && ovf_layer_ == s && ovf_stamp_[c] == ovf_epoch_) {
        out[i] = n_layers_ * pool_ + ovf_slot_[c];
        stats_.hits++;
      } else {
        out[i] = INVALID;
        if (call_stamp_[c] != call_epoch_) {
          call_stamp_[c] = call_epoch_;
          miss.push_back(c);
        }
      }
    }
    if (miss.empty()) return true;
    // 2) plan miss placements without mutating residency metadata yet: free pool page, else the LRU page if
    //    unpinned (written back first if dirty), else (synchronized read-only resolves only) the overflow region
    struct Plan {
      uint32_t cold = INVALID;
      uint32_t h = INVALID;
      uint32_t victim = INVALID;
      bool victim_dirty = false;
      bool from_free = false;
      uint32_t ovf = INVALID;
    };
    std::vector<Plan> plans;
    plans.reserve(miss.size());
    std::vector<IoOp> writes, reads;
    size_t free_idx = ls.free_hot.size();
    uint32_t lru_cur = ls.head;
    uint32_t ovf_next = ovf_used_;
    bool short_of_room = false;
    for (uint32_t c : miss) {
      Plan p;
      p.cold = c;
      if (free_idx > 0) {
        p.h = ls.free_hot[--free_idx];
        p.from_free = true;
      } else if (lru_cur != INVALID && !ls.hot_pin[lru_cur]) {
        p.h = lru_cur;
        lru_cur = ls.next[lru_cur];
        p.victim = ls.hot_to_cold[p.h];
        p.victim_dirty = (p.victim != INVALID) && (ls.hot_dirty[p.h] != 0);
      } else if (allow_overflow && !mark_dirty && ovf_next < ovf_) {
        p.ovf = ovf_next++;
      } else {
        short_of_room = true;
        continue;
      }
      if (p.victim_dirty) {
        IoOp w;
        w.fd = fd_;
        w.offset = disk_off(s, p.victim);
        w.is_write = true;
        w.iov.push_back({pool_ptr(s, p.h), page_bytes_});
        writes.push_back(std::move(w));
      }
      if (ls.cold_on_disk[c]) {
        uint8_t* dst = (p.h != INVALID) ? pool_ptr(s, p.h) : ovf_ptr(p.ovf);
        IoOp r;
        r.fd = fd_;
        r.offset = disk_off(s, c);
        r.is_write = false;
        r.iov.push_back({dst, page_bytes_});
        reads.push_back(std::move(r));
      }
      plans.push_back(p);
    }
    if (short_of_room && (mark_dirty || allow_overflow)) return false;
    coalesce(reads);
    // 3) write dirty victims back BEFORE their pages are refilled, then read the misses. The lock stays held:
    // a prefix-cache thread must not see a mapping whose bytes are still in flight (radix-shared pages).
    // Residency metadata is committed only after I/O succeeds so a failure never leaves stale mappings.
    if (!writes.empty() && !run_io(writes)) return false;
    for (const Plan& p : plans) {
      if (p.victim_dirty) {
        ls.cold_on_disk[p.victim] = 1;
        ls.hot_dirty[p.h] = 0;
        stats_.pwrite_pages++;
        stats_.pwrite_bytes += page_bytes_;
      }
    }
    if (!reads.empty() && !run_io(reads)) {
      // Reads may have partially overwritten target pool slots; evict targeted victims (dirty victims are
      // already persisted above) and return their slots to free_hot without mapping any failed misses.
      for (const Plan& p : plans) {
        if (p.h != INVALID && !p.from_free) {
          if (p.victim != INVALID) {
            ls.cold_to_hot[p.victim] = INVALID;
            stats_.evictions++;
          }
          lru_unlink(ls, p.h);
          ls.hot_to_cold[p.h] = INVALID;
          ls.hot_dirty[p.h] = 0;
          ls.free_hot.push_back(p.h);
        }
      }
      return false;
    }
    // 4) I/O succeeded: commit residency metadata and stats.
    ls.free_hot.resize(free_idx);
    ovf_used_ = ovf_next;
    stats_.pread_ops += reads.size();
    for (const Plan& p : plans) {
      if (p.h != INVALID) {
        if (!p.from_free) {
          if (p.victim != INVALID) {
            ls.cold_to_hot[p.victim] = INVALID;
            stats_.evictions++;
          }
          lru_unlink(ls, p.h);
          ls.hot_to_cold[p.h] = INVALID;
          ls.hot_dirty[p.h] = 0;
        }
        ls.cold_to_hot[p.cold] = p.h;
        ls.hot_to_cold[p.h] = p.cold;
        ls.hot_dirty[p.h] = mark_dirty ? 1 : 0;
        lru_push_tail(ls, p.h);
        ls.hot_pin[p.h] = 1;
        ls.pinned.push_back(p.h);
        if (ovf_layer_ == s && ovf_stamp_[p.cold] == ovf_epoch_) ovf_stamp_[p.cold] = 0;
      } else {
        ovf_stamp_[p.cold] = ovf_epoch_;
        ovf_slot_[p.cold] = p.ovf;
        stats_.overflow++;
        stats_.overflow_peak = std::max(stats_.overflow_peak, ovf_used_);
      }
      stats_.misses++;
      if (ls.cold_on_disk[p.cold]) {
        stats_.pread_pages++;
        stats_.pread_bytes += page_bytes_;
      }
    }
    for (size_t i = 0; i < n; i++) {
      if (out[i] != INVALID) continue;
      const uint32_t c = colds[i];
      const uint32_t h = ls.cold_to_hot[c];
      if (h != INVALID) out[i] = global_of(s, h);
      else if (allow_overflow && !mark_dirty && ovf_layer_ == s && ovf_stamp_[c] == ovf_epoch_)
        out[i] = n_layers_ * pool_ + ovf_slot_[c];
    }
    return true;
  }

  // Lossless block read for SSD prefix-cache snapshots (from the arena if resident, else from the backing file).
  // `nbytes` <= BLOCK_TOKENS rows; a never-written page reads as zeros.
  bool read_block_bytes(uint32_t s, uint32_t block, void* dst, size_t nbytes) const {
    uint8_t* d = static_cast<uint8_t*>(dst);
    for (uint32_t sub = 0; sub < ppb_; sub++) {
      const size_t o = size_t(sub) * page_bytes_;
      if (o >= nbytes) break;
      const size_t len = std::min(page_bytes_, nbytes - o);
      off_t disk = -1;
      {
        std::lock_guard<std::mutex> g(mu_);
        if (s >= n_layers_) return false;
        const uint32_t c = block * ppb_ + sub;
        if (c >= num_cold_) return false;
        const auto& ls = layers_[s];
        const uint32_t h = ls.cold_to_hot[c];
        if (h != INVALID) {
          std::memcpy(d + o, pool_ptr(s, h), len);
          continue;
        }
        if (!ls.cold_on_disk[c]) {
          std::memset(d + o, 0, len);
          continue;
        }
        disk = disk_off(s, c);
      }
      IoOp r;
      r.fd = fd_;
      r.offset = disk;
      r.iov.push_back({d + o, len});
      if (!run_one(r)) return false;
    }
    return true;
  }

  // Lossless block write for SSD prefix-cache restores (to the arena if resident, else to the backing file).
  bool write_block_bytes(uint32_t s, uint32_t block, const void* src, size_t nbytes) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    for (uint32_t sub = 0; sub < ppb_; sub++) {
      const size_t o = size_t(sub) * page_bytes_;
      if (o >= nbytes) break;
      const size_t len = std::min(page_bytes_, nbytes - o);
      std::lock_guard<std::mutex> g(mu_);
      if (s >= n_layers_) return false;
      const uint32_t c = block * ppb_ + sub;
      if (c >= num_cold_) return false;
      auto& ls = layers_[s];
      const uint32_t h = ls.cold_to_hot[c];
      if (h != INVALID) {
        std::memcpy(pool_ptr(s, h), p + o, len);
        ls.hot_dirty[h] = 1;
        continue;
      }
      // Ensure a newly published backing page always has a full page_bytes_ extent on disk
      // so subsequent full-page reads in ensure() never hit a short-read EOF.
      // When cold_on_disk[c] is already 1, the full page already exists on disk and trailing bytes stay intact.
      std::vector<uint8_t> zero_pad;
      IoOp w;
      w.fd = fd_;
      w.offset = disk_off(s, c);
      w.is_write = true;
      w.iov.push_back({const_cast<uint8_t*>(p + o), len});
      size_t wrote_bytes = len;
      if (len < page_bytes_ && !ls.cold_on_disk[c]) {
        zero_pad.assign(page_bytes_ - len, 0u);
        w.iov.push_back({zero_pad.data(), zero_pad.size()});
        wrote_bytes = page_bytes_;
      }
      if (!run_one(w)) return false;
      ls.cold_on_disk[c] = 1;
      stats_.pwrite_pages++;
      stats_.pwrite_bytes += wrote_bytes;
    }
    return true;
  }
};

}  // namespace dankattn
