#pragma once
#include <cstdint>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace retention {

// Counters accumulate across calls. resolve_ms excludes verify_ms.
struct RamPagerStats {
    uint64_t ram_hits = 0;
    uint64_t ram_misses = 0;
    uint64_t evictions = 0;
    uint64_t ssd_ops = 0;
    uint64_t ssd_bytes = 0;
    double resolve_ms = 0.0;
    double verify_ms = 0.0;
};

// Single-owner pager. Serialize calls, including preload and close.
class RamTieredPager {
public:
    explicit RamTieredPager(size_t ram_bytes, size_t page_bytes);
    ~RamTieredPager();
    RamTieredPager(const RamTieredPager&) = delete;
    RamTieredPager& operator=(const RamTieredPager&) = delete;

    // Open immutable kv_pages.bin with one 32-byte SHA-256 digest per page.
    // Returns capsule_id >= 0, or -1 on error.
    int open_capsule(const std::string& kv_pages_path, uint32_t num_pages,
                     const std::vector<uint8_t>& sha256_table);
    void close_capsule(int capsule_id);

    // Returns false if the capsule cannot fit or a read or hash check fails.
    bool preload_capsule(int capsule_id, bool verify_sha256, RamPagerStats* stats);

    // Resolve sorted unique page IDs. Pointers remain valid until the next
    // resolve, preload, or close of this capsule.
    // verify_mode: 0 = none, 1 = on SSD load only, 2 = always.
    bool resolve(int capsule_id, const uint32_t* pages, uint32_t n,
                 int verify_mode, std::vector<const uint8_t*>& out_ptrs,
                 RamPagerStats* stats);

    size_t ram_capacity_pages() const;
    size_t ram_used_pages() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace retention
