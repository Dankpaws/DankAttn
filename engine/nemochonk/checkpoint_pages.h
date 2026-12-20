#pragma once
#include "dsa_args.h"
#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace nemochonk {

// Target and draft KV use one physical page table. The shifted draft labels
// can still change rows before the target cursor, even on a page boundary.
template<class Pool>
bool mount_checkpoint_pages(Pool& pool, std::vector<uint32_t>& pages,
                            std::span<const uint32_t> src, uint32_t n, uint32_t writable_from) {
  const uint32_t shared = writable_from / NC_PAGE_SIZE;
  pages.assign(src.begin(), src.end());
  // Protect every source from eviction until all copies have space. The
  // lane retains the immutable pins and takes ownership of the new ones.
  for (auto pid : src) ++pool.phys_pages[pid].pin;
  for (uint32_t i = shared; i < src.size(); ++i) {
    const uint32_t pid = pool.alloc_page();
    if (pid == UINT32_MAX) {
      for (auto source : src) --pool.phys_pages[source].pin;
      for (uint32_t j = shared; j < i; ++j) --pool.phys_pages[pages[j]].pin;
      pages.clear();
      return false;
    }
    ++pool.phys_pages[pid].pin;
    pages[i] = pid;
  }
  for (uint32_t i = shared; i < src.size(); ++i) {
    pool.copy_page_tokens(pages[i], src[i], std::min<uint32_t>(NC_PAGE_SIZE, n - i * NC_PAGE_SIZE));
    // A successful hit also used the original tail. Keep it recent for siblings
    // without pinning it for the lifetime of the private copy.
    pool.phys_pages[src[i]].last_used = ++pool.page_clock;
    --pool.phys_pages[src[i]].pin;
  }
  for (auto pid : pages) pool.phys_pages[pid].last_used = ++pool.page_clock;
  return true;
}
} // namespace nemochonk
