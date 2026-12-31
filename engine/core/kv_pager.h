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
#include "cache_crypto.h"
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
    uint64_t staged = 0;         // cold pages read before GPU selection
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
    const dankattn::crypto::Context* crypto = nullptr;
    size_t page_bytes = 0;
    std::vector<iovec> iov;
    size_t bytes() const {
      size_t n = 0;
      for (const auto& v : iov) n += v.iov_len;
      return n;
    }
    size_t disk_bytes() const {
      if (!crypto || !page_bytes) return bytes();
      return iov.size() * (page_bytes + dankattn::crypto::AEAD_OVERHEAD);
    }
  };

  static bool xfer_all(int fd, void* buf, size_t len, off_t off, bool is_write) {
    auto* p = static_cast<uint8_t*>(buf);
    size_t left = len;
    while (left > 0) {
      const ssize_t n = is_write ? ::pwrite(fd, p, left, off) : ::pread(fd, p, left, off);
      if (n <= 0) return false;
      p += size_t(n);
      off += off_t(n);
      left -= size_t(n);
    }
    return true;
  }

  // Executes one IoOp exactly (handles short transfers and optional per-page AES-256-GCM). Usable from any thread.
  static bool run_one(const IoOp& op) {
    if (op.crypto && op.page_bytes > 0) {
      const size_t stride = op.page_bytes + dankattn::crypto::AEAD_OVERHEAD;
      if (op.is_write) {
        const size_t total_plain = op.bytes();
        if (total_plain == 0 || (total_plain % op.page_bytes) != 0) return false;
        const size_t n_pages = total_plain / op.page_bytes;
        std::vector<uint8_t> sealed(n_pages * stride);
        std::vector<uint8_t> page_buf;
        size_t iv_idx = 0, iv_off = 0;
        for (size_t p = 0; p < n_pages; ++p) {
          const uint8_t* src_ptr = nullptr;
          if (iv_off == 0 && op.iov[iv_idx].iov_len >= op.page_bytes) {
            src_ptr = static_cast<const uint8_t*>(op.iov[iv_idx].iov_base);
            if (op.iov[iv_idx].iov_len == op.page_bytes) {
              ++iv_idx;
            } else {
              iv_off += op.page_bytes;
            }
          } else {
            page_buf.resize(op.page_bytes);
            size_t copied = 0;
            while (copied < op.page_bytes && iv_idx < op.iov.size()) {
              const size_t avail = op.iov[iv_idx].iov_len - iv_off;
              const size_t take = std::min(op.page_bytes - copied, avail);
              std::memcpy(page_buf.data() + copied,
                          static_cast<const uint8_t*>(op.iov[iv_idx].iov_base) + iv_off, take);
              copied += take;
              iv_off += take;
              if (iv_off == op.iov[iv_idx].iov_len) {
                ++iv_idx;
                iv_off = 0;
              }
            }
            if (copied != op.page_bytes) return false;
            src_ptr = page_buf.data();
          }
          const uint64_t aad_off = uint64_t(op.offset) + uint64_t(p) * stride;
          if (!op.crypto->seal_into("dankattn/v1/kv-pager", &aad_off, sizeof(aad_off),
                                    src_ptr, op.page_bytes, sealed.data() + p * stride, stride))
            return false;
        }
        return xfer_all(op.fd, sealed.data(), sealed.size(), op.offset, true);
      } else {
        const size_t n_pages = op.iov.size();
        if (n_pages == 0) return true;
        std::vector<uint8_t> sealed(n_pages * stride);
        if (!xfer_all(op.fd, sealed.data(), sealed.size(), op.offset, false)) return false;
        std::vector<uint8_t> plain;
        for (size_t i = 0; i < n_pages; ++i) {
          const uint64_t aad_off = uint64_t(op.offset) + uint64_t(i) * stride;
          if (op.iov[i].iov_len == op.page_bytes) {
            if (!op.crypto->open_into("dankattn/v1/kv-pager", &aad_off, sizeof(aad_off),
                                      sealed.data() + i * stride, stride,
                                      static_cast<uint8_t*>(op.iov[i].iov_base), op.page_bytes))
              return false;
          } else if (op.iov[i].iov_len < op.page_bytes) {
            plain.resize(op.page_bytes);
            if (!op.crypto->open_into("dankattn/v1/kv-pager", &aad_off, sizeof(aad_off),
                                      sealed.data() + i * stride, stride,
                                      plain.data(), op.page_bytes))
              return false;
            std::memcpy(op.iov[i].iov_base, plain.data(), op.iov[i].iov_len);
          } else {
            return false;
          }
        }
        return true;
      }
    }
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
    uint64_t unmapped = 0;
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
  size_t disk_page_bytes_ = 0;
  bool encrypt_ = false;
  dankattn::crypto::Context crypto_;
  uint8_t* arena_ = nullptr;
  int fd_ = -1;
  Stats stats_{};
  std::vector<LayerState> layers_;
  mutable std::mutex mu_;

  // Per-resolve scratch. The engine owns the cursors. A prefix writer can
  // retire a lookup under mu_ without recycling its in-flight arena slot.
  uint32_t ovf_base_ = 0;
  uint32_t ovf_used_ = 0;
  uint32_t ovf_epoch_ = 1;
  uint32_t batch_io_ = 0;
  std::vector<uint32_t> ovf_stamp_;  // [num_cold] -> epoch it was placed in overflow (per layer: keyed by s, see ovf_layer_)
  std::vector<uint32_t> ovf_slot_;   // [num_cold] -> overflow page
  uint32_t ovf_layer_ = INVALID;
  uint32_t call_epoch_ = 1;
  std::vector<uint32_t> call_stamp_;  // [num_cold] dedupe of misses within one ensure call

  struct Page {
    off_t offset;
    uint8_t* ptr;
  };

  std::vector<IoOp> transfers(std::vector<Page>& pages, bool write) const {
    std::vector<IoOp> jobs;
    if (pages.empty()) return jobs;
    const bool merge = !write || (batch_io_ & 1);
    const auto less = [](const Page& a, const Page& b) { return a.offset < b.offset; };
    if (merge && !std::is_sorted(pages.begin(), pages.end(), less))
      std::sort(pages.begin(), pages.end(), less);
    size_t cap = merge ? 256 : 1;
    if (batch_io_ & 4) cap = std::min(cap, std::max<size_t>(1, 524288u / page_bytes_));
    size_t i = 0;
    while (i < pages.size()) {
      const size_t start = i;
      auto& job = jobs.emplace_back();
      job.fd = fd_;
      job.is_write = write;
      job.offset = pages[i].offset;
      job.crypto = io_crypto();
      job.page_bytes = page_bytes_;
      job.iov.push_back({pages[i++].ptr, page_bytes_});
      while (i < pages.size() && i - start < cap && pages[i].offset == pages[i - 1].offset + off_t(disk_page_bytes_)) {
        auto& prev = job.iov.back();
        auto* dst = pages[i++].ptr;
        if (!encrypt_ && (batch_io_ & 2) && static_cast<uint8_t*>(prev.iov_base) + prev.iov_len == dst)
          prev.iov_len += page_bytes_;
        else
          job.iov.push_back({dst, page_bytes_});
      }
    }
    return jobs;
  }

  off_t disk_off(uint32_t s, uint32_t cold) const {
    return off_t((uint64_t(s) * num_cold_ + cold) * disk_page_bytes_);
  }
  const dankattn::crypto::Context* io_crypto() const { return encrypt_ ? &crypto_ : nullptr; }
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
    auto by_offset = [](const IoOp& a, const IoOp& b) { return a.offset < b.offset; };
    if (!std::is_sorted(ops.begin(), ops.end(), by_offset))
      std::sort(ops.begin(), ops.end(), by_offset);
    // Compact in place. Remember the end of the run instead of rescanning
    // all its iovecs each time another consecutive page arrives.
    size_t count = 0;
    off_t end = 0;
    for (size_t i = 0; i < ops.size(); ++i) {
      auto& op = ops[i];
      const off_t next = op.offset + off_t(op.disk_bytes());
      if (count && end == op.offset && ops[count - 1].iov.size() < 256) {
        auto& last = ops[count - 1].iov;
        last.insert(last.end(), op.iov.begin(), op.iov.end());
      } else {
        if (count != i) ops[count] = std::move(op);
        ++count;
      }
      end = next;
    }
    ops.resize(count);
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
  // encrypt_opt: <0 reads DANKATTN_CACHE_ENCRYPT (default on), 0 = plaintext opt-out, >0 = ephemeral AES-256-GCM.
  bool init(uint32_t n_layers, uint32_t page_shift, uint32_t pool_pages, uint32_t ovf_pages, uint32_t num_cold_blocks,
            size_t row_bytes, uint8_t* arena, const std::string& backing_dir = "", uint32_t batch_io = 0,
            int encrypt_opt = -1) {
    std::lock_guard<std::mutex> g(mu_);
    close_backing();
    crypto_.reset();
    encrypt_ = false;
    if (n_layers == 0 || page_shift > 7 || pool_pages == 0 || num_cold_blocks == 0 || row_bytes == 0 || !arena)
      return false;
    n_layers_ = n_layers;
    batch_io_ = batch_io;
    page_shift_ = page_shift;
    ppb_ = BLOCK_TOKENS >> page_shift;
    pool_ = pool_pages;
    ovf_ = ovf_pages;
    num_cold_ = num_cold_blocks * ppb_;
    page_bytes_ = (size_t(1) << page_shift) * row_bytes;
    const bool want_enc = (encrypt_opt < 0) ? dankattn::crypto::cache_encrypt_enabled() : (encrypt_opt != 0);
    if (want_enc) {
      std::string err;
      if (!crypto_.init_ephemeral(&err)) {
        std::fprintf(stderr, "kv_pager: ephemeral encryption init failed: %s\n", err.c_str());
        return false;
      }
      encrypt_ = true;
      disk_page_bytes_ = page_bytes_ + dankattn::crypto::AEAD_OVERHEAD;
    } else {
      disk_page_bytes_ = page_bytes_;
    }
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
    ovf_base_ = 0;
    ovf_used_ = 0;
    ovf_layer_ = INVALID;
    return true;
  }

  // Start a synchronized resolve: the GPU waits for the caller, and every earlier layer's attention is done,
  // so the overflow region can be reused.
  void begin_resolve() {
    ovf_base_ = 0;
    ovf_used_ = 0;
    ovf_layer_ = INVALID;
    if (++ovf_epoch_ == 0) {
      std::lock_guard<std::mutex> g(mu_);
      std::fill(ovf_stamp_.begin(), ovf_stamp_.end(), 0u);
      ovf_epoch_ = 1;
    }
  }

  template <typename RunIo>
  bool stage_prefix(uint32_t s, const std::vector<uint32_t>& blocks, uint32_t tokens,
                    size_t budget, RunIo&& run_io) {
    std::lock_guard<std::mutex> g(mu_);
    if (s >= n_layers_ || tokens > uint64_t(blocks.size()) * BLOCK_TOKENS) return false;
    const uint32_t free = ovf_ - ovf_used_;
    const uint32_t start = ovf_ ? (ovf_base_ + ovf_used_) % ovf_ : 0;
    ovf_base_ = start;
    ovf_used_ = 0;
    ovf_layer_ = s;
    if (++ovf_epoch_ == 0) {
      std::fill(ovf_stamp_.begin(), ovf_stamp_.end(), 0u);
      ovf_epoch_ = 1;
    }
    const size_t limit = std::min<size_t>(free, budget / page_bytes_);
    if (!limit) return true;
    const auto& ls = layers_[s];
    std::vector<Page> pending;
    const uint32_t pages = tokens >> page_shift_;
    for (uint32_t pg = 0; pg < pages && ovf_used_ < limit; ++pg) {
      const uint32_t b = blocks[pg / ppb_];
      if (b >= num_cold_ / ppb_) return false;
      const uint32_t c = cold_page(b, pg % ppb_);
      if (ls.cold_to_hot[c] != INVALID || !ls.cold_on_disk[c] || ovf_stamp_[c] == ovf_epoch_) continue;
      const uint32_t o = (ovf_base_ + ovf_used_++) % ovf_;
      ovf_stamp_[c] = ovf_epoch_;
      ovf_slot_[c] = o;
      pending.push_back({disk_off(s, c), ovf_ptr(o)});
    }
    if (pending.empty()) return true;
    stats_.staged += pending.size();
    stats_.pread_pages += pending.size();
    stats_.pread_bytes += pending.size() * page_bytes_;
    stats_.overflow_peak = std::max(stats_.overflow_peak, ovf_used_);
    auto reads = transfers(pending, false);
    stats_.pread_ops += reads.size();
    return run_io(reads);
  }

  // Discard a recycled radix block's pages in every layer (its old bytes must not come back).
  void invalidate_block(uint32_t block) {
    std::lock_guard<std::mutex> g(mu_);
    if (!active()) return;
    for (uint32_t sub = 0; sub < ppb_; sub++) {
      const uint32_t c = block * ppb_ + sub;
      if (c >= num_cold_) return;
      ovf_stamp_[c] = 0;
      for (auto& ls : layers_) {
        const uint32_t h = ls.cold_to_hot[c];
        if (h != INVALID) {
          lru_unlink(ls, h);
          ls.cold_to_hot[c] = INVALID;
          ++ls.unmapped;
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

  struct PrefixBinding {
    uint64_t unmapped = 0;
    const uint32_t* table = nullptr;
    uint32_t layer = INVALID, pages = 0;
  };

  bool map_resident_prefix(uint32_t s, const std::vector<uint32_t>& blocks, uint32_t tokens,
                           uint32_t* table, PrefixBinding* bound = nullptr) const {
    std::lock_guard<std::mutex> g(mu_);
    if (s >= n_layers_ || !table || !tokens || tokens > uint64_t(blocks.size()) * BLOCK_TOKENS)
      return false;
    const uint32_t pages = 1u + ((tokens - 1u) >> page_shift_);
    if (pages > pool_) return false;
    const auto& ls = layers_[s];
    uint32_t page = 0;
    if (bound && bound->layer == s && bound->table == table && bound->unmapped == ls.unmapped) {
      if (pages <= bound->pages) return true;
      page = bound->pages;
    }
    while (page < pages) {
      const uint32_t block = blocks[page / ppb_];
      if (block >= num_cold_ / ppb_) return false;
      const uint32_t start = block * ppb_;
      for (uint32_t sub = page % ppb_; sub < ppb_ && page < pages; ++sub, ++page) {
        const uint32_t h = ls.cold_to_hot[start + sub];
        if (h == INVALID) return false;
        const uint32_t address = global_of(s, h);
        if (table[page] != address) table[page] = address;
      }
    }
    if (bound) *bound = {ls.unmapped, table, s, pages};
    return true;
  }

  // Make every page in `colds` readable by the GPU for layer `s`; out[i] = its global arena page, or INVALID
  // when the available pool and any allowed overflow pages have run out.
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
      if (ovf_used_ && ++ovf_epoch_ == 0) {
        std::fill(ovf_stamp_.begin(), ovf_stamp_.end(), 0u);
        ovf_epoch_ = 1;
      }
      ovf_layer_ = s;
    }
    if (++call_epoch_ == 0) {
      std::fill(call_stamp_.begin(), call_stamp_.end(), 0u);
      call_epoch_ = 1;
    }
    // 1) hits (pin them first so nothing below evicts a page this call needs)
    std::vector<uint32_t> miss;
    for (size_t i = 0; i < n; i++) {
      const uint32_t c = colds[i];
      if (c >= num_cold_) return false;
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
    // 2) Reserve destinations in free-list, LRU and then overflow order.
    // Hold the lock and leave the mappings intact until writeback succeeds.
    // Replaying that order below needs no per-miss journal or page copies.
    std::vector<Page> dirty, pending;
    size_t free_left = ls.free_hot.size(), in_pool = 0;
    uint32_t victim = ls.head, overflow_end = ovf_used_;
    for (uint32_t c : miss) {
      uint32_t h = INVALID;
      if (free_left) {
        h = ls.free_hot[--free_left];
      } else if (victim != INVALID && !ls.hot_pin[victim]) {
        h = victim;
        victim = ls.next[h];
        if (ls.hot_dirty[h]) {
          dirty.push_back({disk_off(s, ls.hot_to_cold[h]), pool_ptr(s, h)});
        }
      }
      uint8_t* dst;
      if (h != INVALID) {
        dst = pool_ptr(s, h);
        in_pool++;
      } else if (allow_overflow && !mark_dirty && overflow_end < ovf_) {
        dst = ovf_ptr((ovf_base_ + overflow_end++) % ovf_);
      } else {
        // Read-only callers accept an unmapped suffix. A write needs every page.
        if (mark_dirty) return false;
        break;
      }
      if (ls.cold_on_disk[c]) {
        pending.push_back({disk_off(s, c), dst});
      }
    }
    // A failed write can be retried from the original, still-dirty hot pages.
    const size_t write_pages = dirty.size(), read_pages = pending.size();
    auto writes = transfers(dirty, true);
    auto reads = transfers(pending, false);
    if (!writes.empty() && !run_io(writes)) return false;
    stats_.pwrite_pages += write_pages;
    stats_.pwrite_bytes += write_pages * page_bytes_;
    auto evict = [&] {
      const uint32_t h = ls.head, old = ls.hot_to_cold[h];
      if (ls.hot_dirty[h]) ls.cold_on_disk[old] = 1;
      ls.cold_to_hot[old] = INVALID;
      ++ls.unmapped;
      lru_unlink(ls, h);
      stats_.evictions++;
      return h;
    };
    if (!reads.empty() && !run_io(reads)) {
      // Even a failed batch may have overwritten some victims. They are
      // recoverable from disk. Never publish a partially filled destination.
      for (size_t i = ls.free_hot.size(); i < in_pool; ++i) {
        const uint32_t h = evict();
        ls.hot_to_cold[h] = INVALID;
        ls.hot_dirty[h] = 0;
        ls.free_hot.push_back(h);
      }
      return false;
    }

    // 3) Publish the completed batch. Recycled frames can contain bytes from
    // another block, so a first access without disk backing starts at zero.
    stats_.pread_ops += reads.size();
    stats_.pread_pages += read_pages;
    stats_.pread_bytes += read_pages * page_bytes_;
    stats_.misses += in_pool + (overflow_end - ovf_used_);
    for (size_t i = 0; i < in_pool; ++i) {
      const uint32_t c = miss[i];
      uint32_t h;
      if (!ls.free_hot.empty()) {
        h = ls.free_hot.back();
        ls.free_hot.pop_back();
      } else {
        h = evict();
      }
      if (!ls.cold_on_disk[c]) std::memset(pool_ptr(s, h), 0, page_bytes_);
      if (ovf_used_ && ovf_layer_ == s) ovf_stamp_[c] = 0;
      ls.cold_to_hot[c] = h;
      ls.hot_to_cold[h] = c;
      ls.hot_dirty[h] = mark_dirty;
      lru_push_tail(ls, h);
      ls.hot_pin[h] = 1;
      ls.pinned.push_back(h);
    }
    stats_.overflow += overflow_end - ovf_used_;
    stats_.overflow_peak = std::max(stats_.overflow_peak, overflow_end);
    for (size_t i = in_pool; ovf_used_ < overflow_end; ++i) {
      const uint32_t c = miss[i];
      const uint32_t o = (ovf_base_ + ovf_used_++) % ovf_;
      if (!ls.cold_on_disk[c]) std::memset(ovf_ptr(o), 0, page_bytes_);
      ovf_stamp_[c] = ovf_epoch_;
      ovf_slot_[c] = o;
    }
    for (size_t i = 0; i < n; i++) {
      if (out[i] != INVALID) continue;
      const uint32_t c = colds[i];
      const uint32_t h = ls.cold_to_hot[c];
      if (h != INVALID) out[i] = global_of(s, h);
      else if (allow_overflow && !mark_dirty && ovf_layer_ == s && ovf_stamp_[c] == ovf_epoch_) out[i] = n_layers_ * pool_ + ovf_slot_[c];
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
      r.crypto = io_crypto();
      r.page_bytes = page_bytes_;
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
      // Preserve an existing tail. A fresh or recycled page must be
      // readable in full even at EOF, with zeros in every unwritten row.
      IoOp w;
      w.fd = fd_;
      w.offset = disk_off(s, c);
      w.is_write = true;
      w.crypto = io_crypto();
      w.page_bytes = page_bytes_;
      std::vector<uint8_t> existing;
      if (len < page_bytes_ && ls.cold_on_disk[c] && encrypt_) {
        existing.resize(page_bytes_);
        IoOp r;
        r.fd = fd_;
        r.offset = disk_off(s, c);
        r.crypto = io_crypto();
        r.page_bytes = page_bytes_;
        r.iov.push_back({existing.data(), page_bytes_});
        if (!run_one(r)) return false;
        std::memcpy(existing.data(), p + o, len);
        w.iov.push_back({existing.data(), page_bytes_});
      } else {
        w.iov.push_back({const_cast<uint8_t*>(p + o), len});
        std::vector<uint8_t> zeros;
        if (len < page_bytes_ && (!ls.cold_on_disk[c] || encrypt_)) {
          zeros.resize(page_bytes_ - len);
          w.iov.push_back({zeros.data(), zeros.size()});
        }
        if (!run_one(w)) return false;
        if (ovf_layer_ == s) ovf_stamp_[c] = 0;
        ls.cold_on_disk[c] = 1;
        stats_.pwrite_pages++;
        stats_.pwrite_bytes += len + zeros.size();
        continue;
      }
      if (!run_one(w)) return false;
      if (ovf_layer_ == s) ovf_stamp_[c] = 0;
      ls.cold_on_disk[c] = 1;
      stats_.pwrite_pages++;
      stats_.pwrite_bytes += page_bytes_;
    }
    return true;
  }
};

}  // namespace dankattn
