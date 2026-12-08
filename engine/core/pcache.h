// Shared SSD prefix-cache filesystem, LRU eviction, sub-prefix pruning, and async save/load driver.
#pragma once
#include "proto.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <dirent.h>
#include <mutex>
#include <string>
#include <sys/mount.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace dankattn::pcache {

inline size_t free_disk_bytes(const std::string& dir) {
  struct statfs f{};
  return statfs(dir.c_str(), &f) == 0 ? size_t(f.f_bavail) * f.f_bsize : 0;
}

// Scan `dir` for files ending in `ext` (unlinking stale `.tmp` files). Calls `load_fn(full_path, entry)`
// which returns true if valid; invalid/mismatched files are unlinked. Returns entries sorted oldest-first.
template <typename Entry, typename LoadFn>
inline bool scan_dir(const std::string& dir, const std::string& ext,
                     std::vector<Entry>& ents, uint64_t& clock, size_t& out_total, LoadFn&& load_fn) {
  mkdir(dir.c_str(), 0700);
  chmod(dir.c_str(), 0700);
  DIR* d = opendir(dir.c_str());
  if (!d) return false;
  std::vector<std::pair<double, Entry>> found;
  while (dirent* de = readdir(d)) {
    const std::string n = de->d_name;
    if (n.size() <= ext.size() || n.substr(n.size() - ext.size()) != ext) {
      if (n.size() > 4 && n.substr(n.size() - 4) == ".tmp") unlink((dir + "/" + n).c_str());
      continue;
    }
    Entry en;
    en.path = dir + "/" + n;
    struct stat st{};
    if (!load_fn(en.path, en) || stat(en.path.c_str(), &st) != 0) {
      unlink(en.path.c_str());
      continue;
    }
    found.push_back({double(st.st_mtimespec.tv_sec) + st.st_mtimespec.tv_nsec * 1e-9, std::move(en)});
  }
  closedir(d);
  std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  out_total = 0;
  for (auto& [t, en] : found) {
    en.used = ++clock;
    out_total += en.bytes;
    ents.push_back(std::move(en));
  }
  return true;
}

template <typename Entry>
inline size_t total_bytes(const std::vector<Entry>& ents) {
  size_t t = 0;
  for (const auto& e : ents) t += e.bytes;
  return t;
}

// Evict least-recently-used entries (excluding `protect`) until `need` fits within `budget` and `reserve`.
template <typename Entry>
inline bool make_room(std::vector<Entry>& ents, const std::string& dir,
                      size_t need, size_t budget, size_t reserve, const std::string& protect) {
  auto drop_oldest = [&]() -> bool {
    long o = -1;
    for (size_t i = 0; i < ents.size(); i++)
      if (ents[i].path != protect && (o < 0 || ents[i].used < ents[size_t(o)].used)) o = long(i);
    if (o < 0) return false;
    unlink(ents[size_t(o)].path.c_str());
    ents.erase(ents.begin() + o);
    return true;
  };
  while ((total_bytes(ents) + need > budget || free_disk_bytes(dir) < reserve + need) && drop_oldest()) {}
  return total_bytes(ents) + need <= budget && free_disk_bytes(dir) >= reserve + need;
}

// Unlink and erase any existing entry whose token sequence is a strict prefix of `newest.toks`.
template <typename Entry>
inline void prune_subprefixes(std::vector<Entry>& ents, const Entry& newest) {
  for (size_t i = 0; i < ents.size();) {
    if (ents[i].path != newest.path && ents[i].toks.size() <= newest.toks.size() &&
        proto::common_prefix(ents[i].toks, newest.toks, ents[i].toks.size()) == ents[i].toks.size()) {
      unlink(ents[i].path.c_str());
      ents.erase(ents.begin() + long(i));
    } else {
      i++;
    }
  }
}

// Reusable sync/async SSD prefix-cache driver shared across engines (Hy4, Inkling2).
// Handles directory scanning, prefix matching, LRU eviction, atomic background saves,
// and background loads while active side lanes continue decoding.
struct AsyncCache {
  struct Entry {
    std::string path;
    std::vector<uint32_t> toks;
    size_t bytes = 0;
    uint64_t used = 0;
    uint32_t floor = 0;
  };

  std::string tag = "pcache";
  std::string ext = ".pcache";
  std::string dir;
  size_t budget = 0, reserve = 0;
  uint32_t pc_min = 4096, pc_gain = 1024;
  bool on = false;
  uint64_t clock = 0;
  std::vector<Entry> ents;
  mutable std::mutex pc_mu;
  std::atomic<bool> saving{false};
  std::thread save_th;
  std::atomic<bool> loading{false};
  std::thread load_th;
  std::string load_path;
  uint32_t load_rid = 0, load_c0 = 0;

  ~AsyncCache() {
    wait_save();
    wait_load();
  }

  void wait_save() {
    if (save_th.joinable()) save_th.join();
  }
  void wait_load() {
    if (load_th.joinable()) load_th.join();
  }
  bool busy() const { return saving.load() || loading.load(); }

  template <typename ScanFn>
  void init(std::string tag_, std::string ext_, std::string dir_,
            size_t budget_, size_t reserve_, uint32_t pc_min_, uint32_t pc_gain_, ScanFn&& scan_fn) {
    tag = std::move(tag_);
    ext = std::move(ext_);
    dir = std::move(dir_);
    budget = budget_;
    reserve = reserve_;
    pc_min = pc_min_;
    pc_gain = pc_gain_;
    on = !dir.empty() && dir != "0";
    if (!on) return;
    size_t tot = 0;
    if (!scan_dir(dir, ext, ents, clock, tot, std::forward<ScanFn>(scan_fn))) {
      on = false;
      fprintf(stderr, "%s: pcache: cannot open %s, off\n", tag.c_str(), dir.c_str());
      return;
    }
    fprintf(stderr, "%s: pcache %s: %zu files, %.2f GB, budget %.0f GB\n",
            tag.c_str(), dir.c_str(), ents.size(), tot / 1e9, budget / 1e9);
  }

  // Return index of best matching entry (common prefix >= entry.floor) and set `*keep` (and
  // optionally `*out_path` under `pc_mu`), or -1.
  int best(const std::vector<uint32_t>& ids, uint32_t* keep, std::string* out_path = nullptr) const {
    int bi = -1;
    *keep = 0;
    if (out_path) out_path->clear();
    if (!on || ids.size() <= 1) return -1;
    std::lock_guard<std::mutex> lg(pc_mu);
    for (int i = 0; i < int(ents.size()); i++) {
      const uint32_t c = proto::common_prefix(ents[i].toks, ids, ids.size() - 1);
      if (c >= ents[i].floor && c > *keep) {
        *keep = c;
        bi = i;
      }
    }
    if (out_path && bi >= 0) *out_path = ents[size_t(bi)].path;
    return bi;
  }

  // Save a prefix snapshot synchronously or on `save_th`. Returns true iff an async save was launched.
  // `write_fn(path, &ms, &out_bytes, &out_floor)` must return true on success.
  template <typename NotifyFn, typename WriteFn>
  bool start_save(uint32_t pos, std::vector<uint32_t> hist, size_t need_bytes,
                  const std::string& protect, bool async, NotifyFn&& notify_fn, WriteFn&& write_fn) {
    wait_save();
    if (!on || pos < pc_min || hist.size() < pos) return false;
    std::string path;
    {
      std::lock_guard<std::mutex> lg(pc_mu);
      for (auto& e : ents) {
        if (e.toks.size() == pos && proto::common_prefix(e.toks, hist, pos) == pos) {
          e.used = ++clock;
          return false;
        }
      }
      if (!make_room(ents, dir, need_bytes, budget, reserve, protect)) {
        fprintf(stderr, "%s: pcache: no room for %u tokens (%.1f GB free, reserve %.0f GB), not saved\n",
                tag.c_str(), pos, free_disk_bytes(dir) / 1e9, reserve / 1e9);
        return false;
      }
      const uint64_t h = proto::fnv1a_tokens(hist.data(), pos);
      char nm[96];
      snprintf(nm, sizeof nm, "/%016llx-%u%s", (unsigned long long)h, pos, ext.c_str());
      path = dir + nm;
    }
    hist.resize(pos);
    auto do_write = [this, pos, hist = std::move(hist), path = std::move(path),
                     notify = std::forward<NotifyFn>(notify_fn),
                     writer = std::forward<WriteFn>(write_fn)]() mutable {
      Entry en;
      en.path = path;
      en.floor = pos;
      double ms = 0.0;
      const bool ok = writer(en.path, &ms, &en.bytes, &en.floor);
      if (!ok) {
        fprintf(stderr, "%s: pcache: save of %u tokens failed\n", tag.c_str(), pos);
      } else {
        en.toks = std::move(hist);
        const size_t saved_bytes = en.bytes;
        size_t nfiles = 0, tot = 0;
        {
          std::lock_guard<std::mutex> lg(pc_mu);
          en.used = ++clock;
          prune_subprefixes(ents, en);
          ents.push_back(std::move(en));
          nfiles = ents.size();
          tot = total_bytes(ents);
        }
        const size_t fdsk = free_disk_bytes(dir);
        fprintf(stderr, "%s: pcache: saved %u tokens (%.2f GB) in %.0f ms; %zu files, %.2f GB, %.1f GB free\n",
                tag.c_str(), pos, saved_bytes / 1e9, ms, nfiles, tot / 1e9, fdsk / 1e9);
      }
      saving.store(false);
      notify();
    };
    if (async) {
      saving.store(true);
      save_th = std::thread(std::move(do_write));
      return true;
    }
    do_write();
    return false;
  }

  // Load a prefix file synchronously or on `load_th`. Returns true iff an async load was launched.
  // If synchronous, calls `finish_load(apply_fn)` before returning false.
  template <typename NotifyFn, typename ReadFn, typename ApplyFn>
  bool start_load(const std::string& path, uint32_t rid, uint32_t c0, bool async,
                  NotifyFn&& notify_fn, ReadFn&& read_fn, ApplyFn&& apply_fn) {
    wait_save();
    wait_load();
    load_path = path;
    load_rid = rid;
    load_c0 = c0;
    auto do_read = [this, path, notify = std::forward<NotifyFn>(notify_fn),
                    reader = std::forward<ReadFn>(read_fn)]() mutable {
      reader(path);
      loading.store(false);
      notify();
    };
    if (async) {
      loading.store(true);
      load_th = std::thread(std::move(do_read));
      return true;
    }
    do_read();
    finish_load(std::forward<ApplyFn>(apply_fn));
    return false;
  }

  template <typename ApplyFn>
  uint32_t finish_load(ApplyFn&& apply_fn) {
    wait_load();
    double ms = 0.0;
    const uint32_t got = apply_fn(&ms);
    if (got) {
      std::lock_guard<std::mutex> lg(pc_mu);
      for (auto& e : ents) {
        if (e.path == load_path) {
          e.used = ++clock;
          break;
        }
      }
    }
    fprintf(stderr, "%s: rid %u pcache: %s %u tokens in %.0f ms (slot kept %u)\n",
            tag.c_str(), load_rid, got ? "restored" : "restore failed", got, ms, load_c0);
    return got;
  }
};

}  // namespace dankattn::pcache
