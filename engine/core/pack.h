// Shared pack, weight-descriptor, mmap, JSON, and host-clock primitives for DankAttn engines.
#pragma once
#include "pack_identity.h"
#include "../mtl.h"
#import <Foundation/Foundation.h>
#include <cstdint>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <map>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace dankattn {

// Quantized register-direct matmul weight descriptor (shared across all DankAttn models).
struct Lin {
  id<MTLBuffer> w = nil, s = nil;
  size_t woff = 0, soff = 0;
  uint32_t N = 0, K = 0, bits = 0, gs = 0, experts = 1, ksplit = 1, sgs = 1;
  uint32_t pslot = 0;  // split-K scratch region for concurrent dispatches (e.g. Inkling2 qgrs || k || v)
  std::map<std::string, std::pair<uint32_t, uint32_t>> rows;  // optional named row slices (Hy4 / Flash-Next)
};

// Raw tensor slice inside a pack file buffer.
struct Raw {
  id<MTLBuffer> b = nil;
  size_t off = 0, bytes = 0;
};

// Load and parse a JSON file into an NSDictionary.
inline NSDictionary* jload(const std::string& p, PackIdentity* identity = nullptr) {
  NSData* d = [NSData dataWithContentsOfFile:@(p.c_str())];
  if (!d) mtl::die(("read " + p).c_str());
  if (identity) identity->manifest(d.bytes, d.length);
  NSError* e = nil;
  NSDictionary* j = [NSJSONSerialization JSONObjectWithData:d options:0 error:&e];
  if (!j) mtl::die(("parse " + p).c_str(), e);
  return j;
}

// Resolve a pack overlay manifest: prefers canonical `<pack>/overlays/<name>.manifest.json`
// (`dankattn-overlay-v1`), falling back to legacy `<pack>/<name>/manifest.json`.
// Returns empty string if neither exists.
inline std::string resolve_overlay_manifest(const std::string& pack_dir, const std::string& name) {
  struct stat st{};
  const std::string canon = pack_dir + "/overlays/" + name + ".manifest.json";
  if (stat(canon.c_str(), &st) == 0 && S_ISREG(st.st_mode)) return canon;
  const std::string legacy = pack_dir + "/" + name + "/manifest.json";
  if (stat(legacy.c_str(), &st) == 0 && S_ISREG(st.st_mode)) return legacy;
  return "";
}

// Parse an in-memory JSON string into an NSDictionary.
inline NSDictionary* parse_json(const std::string& s) {
  NSData* d = [NSData dataWithBytes:s.data() length:s.size()];
  NSError* e = nil;
  NSDictionary* j = [NSJSONSerialization JSONObjectWithData:d options:0 error:&e];
  if (!j) mtl::die("parse json", e);
  return j;
}

// Memory-map a pack file into a zero-copy MTLBuffer (page-aligned, munmap on dealloc).
inline id<MTLBuffer> mmap_file(id<MTLDevice> dev, const std::string& path, size_t& out_bytes,
                               int map_flags = MAP_PRIVATE, PackIdentity* identity = nullptr,
                               MTLResourceOptions options = MTLResourceStorageModeShared) {
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) mtl::die(("open " + path).c_str());
  struct stat st;
  if (fstat(fd, &st) != 0) {
    close(fd);
    mtl::die(("stat " + path).c_str());
  }
  if (identity) identity->shard(st);
  const size_t sz = size_t(st.st_size);
  if (sz == 0) {
    close(fd);
    mtl::die(("empty file " + path).c_str());
  }
  const size_t pg = size_t(getpagesize());
  const size_t msz = (sz + pg - 1) & ~(pg - 1);
  void* ptr = mmap(nullptr, msz, PROT_READ, map_flags, fd, 0);
  close(fd);
  if (ptr == MAP_FAILED) mtl::die(("mmap " + path).c_str());
  id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:ptr
                                             length:msz
                                            options:options
                                        deallocator:^(void* p, NSUInteger l) { munmap(p, l); }];
  if (!buf) {
    munmap(ptr, msz);
    mtl::die(("metal mmap buffer " + path).c_str());
  }
  out_bytes += sz;
  return buf;
}

// Host clock in seconds on the same timebase as MTLCommandBuffer GPUStartTime / GPUEndTime.
inline double host_now() {
  static mach_timebase_info_data_t tb;
  if (!tb.denom) mach_timebase_info(&tb);
  return double(mach_absolute_time()) * tb.numer / tb.denom / 1e9;
}

// Periodically refreshes Metal residency sets while the engine is recently active (mtl::keep_warm()).
// Always guards interval_ms > 0 and cancels timers cleanly on teardown.
struct ResidencyKeeper {
  std::vector<dispatch_source_t> timers;

  void start(std::vector<id<MTLResidencySet>> sets, int64_t interval_ms) {
    const int64_t iv = interval_ms * int64_t(NSEC_PER_MSEC);
    if (iv <= 0 || sets.empty()) return;
    std::vector<id<MTLResidencySet>> active;
    active.reserve(sets.size());
    for (id<MTLResidencySet> s : sets) if (s) active.push_back(s);
    if (active.empty()) return;
    NSArray<id<MTLResidencySet>>* ns_sets = [NSArray arrayWithObjects:active.data() count:active.size()];
    dispatch_source_t tm = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
    dispatch_source_set_timer(tm, dispatch_time(DISPATCH_TIME_NOW, iv), uint64_t(iv), uint64_t(iv / 10));
    dispatch_source_set_event_handler(tm, ^{
      if (mtl::keep_warm()) {
        for (id<MTLResidencySet> s in ns_sets) [s requestResidency];
      }
    });
    dispatch_resume(tm);
    timers.push_back(tm);
  }

  void stop() {
    for (dispatch_source_t tm : timers) dispatch_source_cancel(tm);
    timers.clear();
  }

  ~ResidencyKeeper() { stop(); }
};

}  // namespace dankattn
