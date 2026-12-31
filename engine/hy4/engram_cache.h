// Direct-mapped cache of immutable RC1 table rows. Concurrent prefetch
// and decode can target the same slot. Writers and readers claim it
// before accessing either tag or payload. A busy slot is just a miss.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

namespace hy4 {
class EngramCache {
  enum : uint8_t { Empty, Busy, Ready };
  std::unique_ptr<std::atomic<uint8_t>[]> state_;
  std::unique_ptr<uint8_t[]> data_;
  size_t count_ = 0, stride_ = 0;

  size_t bucket(uint64_t row) const {
    uint64_t h = row * 0x9e3779b97f4a7c15ull;
    return size_t(h ^ (h >> 32)) & (count_ - 1);
  }

 public:
  // Initialize on the engine thread, before any readers start.
  void init(size_t budget, size_t row_bytes) {
    stride_ = sizeof(uint64_t) + row_bytes;
    const size_t limit = budget / (stride_ + sizeof(std::atomic<uint8_t>));
    count_ = limit ? 1 : 0;
    if (!count_) { state_.reset(); data_.reset(); return; }
    while (count_ <= limit / 2) count_ *= 2;
    state_.reset(new std::atomic<uint8_t>[count_]());
    data_.reset(new uint8_t[count_ * stride_]);
  }

  bool get(uint64_t row, uint8_t* dst) const {
    if (!count_) return false;
    const size_t i = bucket(row);
    auto& state = state_[i];
    uint8_t expected = Ready;
    if (!state.compare_exchange_strong(expected, Busy, std::memory_order_acquire, std::memory_order_relaxed))
      return false;
    const uint8_t* slot = data_.get() + i * stride_;
    uint64_t tag;
    std::memcpy(&tag, slot, sizeof(tag));
    if (tag == row) std::memcpy(dst, slot + sizeof(tag), stride_ - sizeof(tag));
    state.store(Ready, std::memory_order_release);
    return tag == row;
  }

  void put(uint64_t row, const uint8_t* src) {
    if (!count_) return;
    const size_t i = bucket(row);
    auto& state = state_[i];
    uint8_t prev = state.load(std::memory_order_relaxed);
    if (prev == Busy || !state.compare_exchange_strong(prev, Busy, std::memory_order_acquire, std::memory_order_relaxed))
      return;
    uint8_t* slot = data_.get() + i * stride_;
    std::memcpy(slot, &row, sizeof(row));
    std::memcpy(slot + sizeof(row), src, stride_ - sizeof(row));
    state.store(Ready, std::memory_order_release);
  }
};
}  // namespace hy4
