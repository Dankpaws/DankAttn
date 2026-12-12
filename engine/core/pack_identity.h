#pragma once
#include <cstddef>
#include <cstdint>
#include <sys/stat.h>

namespace dankattn {
// Local cache key, captured at load time. Hash the actual metadata bytes and
// the identity of each open shard. Avoid faulting in the entire pack on startup.
struct PackIdentity {
  uint64_t value = 14695981039346656037ull;
  void mix(uint64_t n) { value = (value ^ n) * 1099511628211ull; }
  void manifest(const void* data, size_t size) {
    mix(size);
    auto bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) mix(bytes[i]);
  }
  void shard(const struct stat& st) {
    mix(st.st_dev); mix(st.st_ino); mix(st.st_size);
    mix(st.st_mtimespec.tv_sec); mix(st.st_mtimespec.tv_nsec);
    mix(st.st_ctimespec.tv_sec); mix(st.st_ctimespec.tv_nsec);
    mix(st.st_birthtimespec.tv_sec); mix(st.st_birthtimespec.tv_nsec);
  }
};
}  // namespace dankattn
