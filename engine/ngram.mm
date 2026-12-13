#include "ngram.h"
#include "core/env.h"
#import <Foundation/Foundation.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <map>
#include <thread>
#include <dispatch/dispatch.h>

namespace qwen {

static inline float bf2f(uint16_t v) { uint32_t u = uint32_t(v) << 16; float f; memcpy(&f, &u, 4); return f; }
static inline uint16_t f2bf(float f) {
  uint32_t u; memcpy(&u, &f, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

NgramTable::NgramTable(const std::string& p, uint32_t hidden) : H(hidden) {
  NSData* data = [NSData dataWithContentsOfFile:@(p.c_str())];
  pack_identity.manifest(data.bytes, data.length);
  NSDictionary* j = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
  if (!j) { fprintf(stderr, "fatal: ngram table %s\n", p.c_str()); exit(1); }
  ngram_size = [j[@"ngram_size"] unsignedIntValue];
  heads_per = [j[@"heads_per_ngram"] unsignedIntValue];
  dim = [j[@"dim"] unsignedIntValue];
  group = [j[@"group"] unsignedIntValue];
  eos = [j[@"eos"] unsignedIntValue];
  bits = j[@"bits"] ? [j[@"bits"] unsignedIntValue] : 4u;
  // A table this engine can't read must stop the load, not serve garbage (2026-12-08: an engine without
  // BF16 support read a bits=16 table as 4-bit and every reply was "!").
  if (bits != 4u && bits != 8u && bits != 16u) { fprintf(stderr, "fatal: ngram table %s: bits=%u unsupported\n", p.c_str(), bits); exit(1); }
  inl = [j[@"layout"] isEqual:@"inline"];
  if (bits == 8u && (group == 0 || dim % group || dim / group > 16)) { fprintf(stderr, "fatal: ngram table %s: 8-bit needs dim/group <= 16\n", p.c_str()); exit(1); }
  if (inl && bits != 8u) { fprintf(stderr, "fatal: ngram table %s: inline layout needs bits=8\n", p.c_str()); exit(1); }
  for (NSString* r in j[@"requires"]) {
    if (![r isEqualToString:@"ngram_bf16"] && ![r isEqualToString:@"ngram_q8"] && ![r isEqualToString:@"ngram_inline"]) {
      fprintf(stderr, "fatal: ngram table %s requires '%s', which this engine lacks (update DankAttn)\n", p.c_str(), [r UTF8String]);
      exit(1);
    }
  }
  for (NSNumber* n in j[@"head_sizes"]) head_size.push_back([n longLongValue]);
  for (NSNumber* n in j[@"head_offsets"]) head_off.push_back([n longLongValue]);
  for (NSNumber* n in j[@"mult"]) mult.push_back([n longLongValue]);
  std::map<std::string, const uint8_t*> maps;
  for (NSDictionary* s in j[@"shards"]) {
    std::string f = [s[@"file"] UTF8String];
    if (!f.empty() && f[0] != '/') {  // relative names live beside ngram.json
      const size_t sl = p.rfind('/');
      f = (sl == std::string::npos ? std::string(".") : p.substr(0, sl)) + "/" + f;
    }
    if (!maps.count(f)) {
      int fd = open(f.c_str(), O_RDONLY);
      struct stat st;
      if (fd < 0 || fstat(fd, &st)) { perror(f.c_str()); exit(1); }
      pack_identity.shard(st);
      void* m = mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
      close(fd);
      if (m == MAP_FAILED) { fprintf(stderr, "fatal: mmap %s\n", f.c_str()); exit(1); }
      maps[f] = (const uint8_t*)m;
      // Rows are read at hashed (random) offsets: fault one page, not a read-ahead cluster. DANKATTN_NG_MADV=0 skips it.
      static const bool madv = !(getenv("DANKATTN_NG_MADV") && atoi(getenv("DANKATTN_NG_MADV")) == 0);
      if (madv) madvise(m, st.st_size, MADV_RANDOM);
    }
    const uint8_t* base = maps[f];
    const bool sep = bits != 16 && !inl;  // scales and biases in their own regions
    Shard sh{base + [s[@"w"] unsignedLongLongValue],
             sep ? base + [s[@"s"] unsignedLongLongValue] : nullptr,
             sep ? base + [s[@"b"] unsignedLongLongValue] : nullptr,
             [s[@"rows"] unsignedLongLongValue]};
    shards.push_back(sh);
  }
  rows_per_shard = shards[0].rows;
  files = uint32_t(maps.size());
  const size_t cache_mb = getenv("DANKATTN_NG_CACHE_MB") ? size_t(atoll(getenv("DANKATTN_NG_CACHE_MB"))) : 128u;
  if (cache_mb > 0 && dim > 0) {
    // slot layout: [uint32_t seq][uint32_t pad][uint64_t row][uint16_t bf16[dim]]
    cache_stride = ((16u + size_t(dim) * 2u) + 15u) & ~size_t(15u);
    const size_t max_bytes = cache_mb * 1024u * 1024u;
    size_t slots = 1024u;
    while (slots * 2u * cache_stride <= max_bytes) slots *= 2u;
    cache_mask = slots - 1u;
    cache_buf.reset(new uint8_t[slots * cache_stride]());
  }
}

static inline size_t ng_bucket(uint64_t row, size_t mask) {
  uint64_t h = row * 0x9e3779b97f4a7c15ull;
  h ^= h >> 32;
  return size_t(h) & mask;
}

bool NgramTable::cache_get(uint64_t row, uint16_t* dst) const {
  if (!cache_mask) return false;
  uint8_t* slot = cache_buf.get() + ng_bucket(row, cache_mask) * cache_stride;
  // Background slices can fill a colliding bucket while decode copies it.
  // Claim it with the writer's busy bit. Contention is an ordinary cache miss.
  static const bool ahead = dankattn::env_b("DANKATTN_PF_AHEAD", false);
  if (ahead) {
    auto* lock = reinterpret_cast<std::atomic<uint32_t>*>(slot);
    uint32_t s = lock->load(std::memory_order_relaxed);
    if (!s || (s & 1u) || !lock->compare_exchange_strong(s, s + 1u, std::memory_order_acquire)) return false;
    uint64_t tag;
    memcpy(&tag, slot + 8, 8);
    if (tag == row) memcpy(dst, slot + 16, size_t(dim) * 2u);
    lock->store(s, std::memory_order_release);
    return tag == row;
  }
  auto* seq = reinterpret_cast<const std::atomic<uint32_t>*>(slot);
  const uint32_t s1 = seq->load(std::memory_order_acquire);
  if ((s1 & 1u) || s1 == 0u) return false;
  uint64_t tag = 0;
  memcpy(&tag, slot + 8, 8);
  if (tag != row) return false;
  memcpy(dst, slot + 16, size_t(dim) * 2u);
  std::atomic_thread_fence(std::memory_order_acquire);
  return seq->load(std::memory_order_relaxed) == s1;
}

void NgramTable::cache_put(uint64_t row, const uint16_t* src) const {
  if (!cache_mask) return;
  uint8_t* slot = cache_buf.get() + ng_bucket(row, cache_mask) * cache_stride;
  auto* seq = reinterpret_cast<std::atomic<uint32_t>*>(slot);
  uint32_t s = seq->load(std::memory_order_relaxed);
  if (s & 1u) return;
  if (!seq->compare_exchange_strong(s, s + 1u, std::memory_order_acquire, std::memory_order_relaxed)) return;
  memcpy(slot + 8, &row, 8);
  memcpy(slot + 16, src, size_t(dim) * 2u);
  uint32_t next = s + 2u;
  if (next == 0u) next = 2u;
  seq->store(next, std::memory_order_release);
}

void NgramTable::rows_bf16(const std::vector<uint32_t>& hist, uint32_t M, uint16_t* out, bool exclusive) const {
  const uint32_t heads = (ngram_size - 1) * heads_per, words = dim / 8, groups = dim / group;
  const size_t n = hist.size();
  // hash every (row, head) first, then fetch the rows concurrently: each fetch is a random
  // read from an SSD-resident table, so overlapping them hides the latency
  std::vector<uint64_t> rowid(size_t(M) * heads);
  for (uint32_t r = 0; r < M; r++) {
    const size_t t = n - M + r;
    int64_t sh[8];
    for (uint32_t s = 0; s < ngram_size; s++) {
      bool ok = true;
      for (uint32_t q = 1; q <= s; q++) {
        if (t < q || hist[t - q] == eos) { ok = false; break; }
      }
      sh[s] = (s == 0) ? int64_t(hist[t]) : (ok ? int64_t(hist[t - s]) : int64_t(eos));
    }
    for (uint32_t g = 2; g <= ngram_size; g++) {
      uint64_t mixed = uint64_t(sh[0]) * uint64_t(mult[0]);  // int64 wrap-around
      for (uint32_t q = 1; q < g; q++) mixed ^= uint64_t(sh[q]) * uint64_t(mult[q]);
      const int64_t sm = int64_t(mixed);
      for (uint32_t hh = 0; hh < heads_per; hh++) {
        const uint32_t head = (g - 2) * heads_per + hh;
        int64_t rem = sm % head_size[head];
        if (rem < 0) rem += head_size[head];  // torch.remainder
        rowid[size_t(r) * heads + head] = uint64_t(rem + head_off[head]);
      }
    }
  }
  const size_t NR = rowid.size();
  // the lock-free RAM row cache first (in parallel blocks); only misses go to the table
  std::vector<uint8_t> miss(NR, 0);
  constexpr size_t BLK = 512;
  const size_t nblk = (NR + BLK - 1) / BLK;
  uint8_t* missp = miss.data();
  const uint64_t* rid = rowid.data();
  if (cache_mask) {
    dispatch_apply(nblk, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t b) {
      for (size_t i = b * BLK, e = std::min(NR, i + BLK); i < e; i++)
        if (!cache_get(rid[i], out + i * dim)) missp[i] = 1;
    });
  } else {
    memset(missp, 1, NR);
  }
  std::vector<size_t> misses;
  misses.reserve(NR);
  for (size_t i = 0; i < NR; i++)
    if (missp[i]) misses.push_back(i);
  if (misses.empty()) return;
  // bytes per row in S.w: bf16 rows; 8-bit inline records (scales, biases, codes); 8-bit codes; 4-bit packed words
  const size_t row_bytes = (bits == 16) ? (size_t(dim) * 2u)
                         : (bits == 8) ? (inl ? size_t(groups) * 4u + dim : size_t(dim))
                                       : (size_t(words) * 4u);
  const bool sep = bits != 16 && !inl;
  // Are the missed rows already in the page cache? A mincore probe of up to 64 of them (>= 90% resident = warm).
  int warm_memo = -1;
  auto warm = [&]() -> bool {
    if (warm_memo >= 0) return warm_memo != 0;
    const uintptr_t pg = uintptr_t(getpagesize());
    const size_t step = std::max<size_t>(1, misses.size() / 64);
    unsigned probed = 0, resident = 0;
    for (size_t k = 0; k < misses.size() && probed < 64; k += step, probed++) {
      const uint64_t row = rowid[misses[k]];
      const Shard& S = shards[row / rows_per_shard];
      char v = 0;
      if (mincore((void*)(uintptr_t(S.w + (row % rows_per_shard) * row_bytes) & ~(pg - 1)), pg, &v) == 0 && (v & MINCORE_INCORE))
        resident++;
    }
    warm_memo = resident * 10 >= probed * 9 ? 1 : 0;
    return warm_memo != 0;
  };
  // MADV_WILLNEED for every page the missed rows touch, before reading any. Unset (default): adaptive below 1024
  // missed rows (skipped when warm), off above. For a decode round's few rows the advice starts every read at once
  // (without it the host gap grows ~0.06 ms/round, W4 2026-12-09); at prefill scale the sorted, adjacent advice
  // loses to plain random-order faults (cold 8K prefill host time W4 6.8 -> 1.4 s with the fault cap below, fp16d
  // 1.3 -> 0.4 s). Warm, it only costs syscalls (8K prefill first-chunk fetch 30-40 ms with it, 4 ms without,
  // 2026-12-04). DANKATTN_NG_WILLNEED=0/1/2 forces off / adaptive / always (2 = the pre-2026-12-04 behaviour).
  static const int willneed_env = getenv("DANKATTN_NG_WILLNEED") ? atoi(getenv("DANKATTN_NG_WILLNEED")) : -1;
  const int willneed_mode = willneed_env >= 0 ? willneed_env : (misses.size() < 1024 ? 1 : 0);
  bool willneed = willneed_mode != 0;
  if (willneed_mode == 1) willneed = !warm();
  if (willneed) {
    const uintptr_t pg = uintptr_t(getpagesize());
    const size_t NM = misses.size();
    constexpr size_t MB = 1024;
    const Shard* sh = shards.data();
    const uint64_t rps = rows_per_shard;
    const size_t* mq = misses.data();
    const bool nb_sep = sep;
    auto advise = ^(size_t b) {
      std::vector<uintptr_t> pages;
      pages.reserve(MB * (nb_sep ? 3 : 2));
      for (size_t k = b * MB, e = std::min(NM, k + MB); k < e; k++) {
        const uint64_t row = rid[mq[k]];
        const Shard& S = sh[row / rps];
        const uint64_t o = row % rps;
        pages.push_back(uintptr_t(S.w + o * row_bytes) & ~(pg - 1));
        const uintptr_t last = (uintptr_t(S.w + (o + 1) * row_bytes) - 1) & ~(pg - 1);  // a row can straddle a page
        if (last != pages.back()) pages.push_back(last);
        if (nb_sep) {
          pages.push_back(uintptr_t(S.s + o * groups * 2) & ~(pg - 1));
          pages.push_back(uintptr_t(S.b + o * groups * 2) & ~(pg - 1));
        }
      }
      std::sort(pages.begin(), pages.end());
      uintptr_t last = 0;
      for (const uintptr_t a : pages)
        if (a != last) { madvise((void*)a, pg, MADV_WILLNEED); last = a; }
    };
    const size_t nb = (NM + MB - 1) / MB;
    if (nb <= 1) advise(0);
    else dispatch_apply(nb, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), advise);
  }
  // DANKATTN_NG_SERIAL=n: fetch serially when there are at most n rows
  static const size_t serial_max = getenv("DANKATTN_NG_SERIAL") ? size_t(atoll(getenv("DANKATTN_NG_SERIAL"))) : 0;
  const size_t* mp = misses.data();
  auto fetch = ^(size_t mi) {
    const size_t i = mp[mi];
    const uint64_t row = rid[i];
    const Shard& S = shards[row / rows_per_shard];
    const uint64_t o = row % rows_per_shard;
    uint16_t* dst = out + i * dim;
    if (bits == 16) {
      memcpy(dst, S.w + o * row_bytes, row_bytes);
    } else if (bits == 8) {
      const uint8_t* rec = S.w + o * row_bytes;
      const uint8_t* code = inl ? rec + groups * 4u : rec;
      uint16_t sc[16], bi[16];  // groups <= 16 (dim <= 512)
      memcpy(sc, inl ? rec : S.s + o * groups * 2, groups * 2u);
      memcpy(bi, inl ? rec + groups * 2u : S.b + o * groups * 2, groups * 2u);
      for (uint32_t k = 0; k < dim; k++) {
        // two statements: no fused multiply-add, so the rounding is torch's bf16(scale * q + bias) exactly
        const float p = bf2f(sc[k / group]) * float(code[k]);
        const float v = p + bf2f(bi[k / group]);
        dst[k] = f2bf(v);
      }
    } else {
      const uint32_t* w = (const uint32_t*)(S.w + o * words * 4);
      const uint16_t* sc = (const uint16_t*)(S.s + o * groups * 2);
      const uint16_t* bi = (const uint16_t*)(S.b + o * groups * 2);
      for (uint32_t k = 0; k < dim; k++) {
        const uint32_t qv = (w[k / 8] >> (4 * (k % 8))) & 15u;
        dst[k] = f2bf(bf2f(sc[k / group]) * float(qv) + bf2f(bi[k / group]));
      }
    }
    if (cache_mask) cache_put(row, dst);
  };
  if (misses.size() <= serial_max * heads) {
    for (size_t mi = 0; mi < misses.size(); mi++) fetch(mi);
  } else {
    // macOS serializes part of every page fault on the file's VM object, so concurrent faults on one file stop
    // scaling and then collapse: past ~16 per file, kernel time explodes (W4 table, one 12.8 GB file: cold 8K fetch
    // 1.1 s at 16 threads, 5 s at 32, 7 s at 64; the same bytes split into 128 files scale flat to 128 threads,
    // M5 Ultra 2026-12-09). Prefill fetches two chunks at once (this one, and the next behind the GPU), so a large
    // fetch gets 8 threads per file. Many-file tables exceed the core count and keep dispatch_apply; so do small
    // (decode) fetches, where starting threads costs more than the fetch, and warm fetches, where nothing faults
    // and the cap only slows the copy (W4 warm 8K: 48 ms uncapped vs 58 capped). DANKATTN_NG_THREADS=n overrides.
    static const unsigned env_t = getenv("DANKATTN_NG_THREADS") ? unsigned(atoi(getenv("DANKATTN_NG_THREADS"))) : 0u;
    static const unsigned ncpu = std::max(1u, std::thread::hardware_concurrency());
    // A fetch with no competing tile can use the whole fault budget.
    const unsigned nt = env_t ? env_t : (exclusive ? 16u : 8u) * std::max(1u, files);
    const size_t NMf = misses.size();
    if (nt < ncpu && NMf >= 1024 && (env_t || !warm())) {
      std::atomic<size_t> next{0};
      std::vector<std::thread> pool;
      pool.reserve(nt);
      for (unsigned t = 0; t < nt; t++)
        pool.emplace_back([&] { for (size_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < NMf;) fetch(k); });
      for (auto& th : pool) th.join();
    } else {
      dispatch_apply(NMf, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), fetch);
    }
  }
}

void NgramTable::rows_f32(const std::vector<uint32_t>& hist, uint32_t M, float* out) const {
  const size_t n = size_t(M) * (ngram_size - 1) * heads_per * dim;
  std::vector<uint16_t> rows(n);
  rows_bf16(hist, M, rows.data());
  for (size_t i = 0; i < n; i++) out[i] = bf2f(rows[i]);
}

static inline uint16_t bf2fp16(uint16_t v) {
  __fp16 h = (__fp16)bf2f(v);
  uint16_t out;
  memcpy(&out, &h, 2);
  return out;
}

// rows [M][K] bf16 -> the matmul left-operand fragment layout at rows row0.. (16-row tiles, in parallel)
static void scatter_frag(const uint16_t* rows, uint32_t M, uint32_t K, uint32_t row0, uint16_t* frag, bool fp16) {
  const uint32_t t0 = row0 >> 4, t1 = (row0 + M + 15) >> 4;
  dispatch_apply(t1 - t0, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t ti) {
    const uint32_t mt = t0 + uint32_t(ti);
    const uint32_t ma = std::max(row0, mt << 4), mb = std::min(row0 + M, (mt + 1) << 4);
    for (uint32_t m = ma; m < mb; m++) {
      const uint16_t* src = rows + size_t(m - row0) * K;
      const uint32_t mm = m & 15;
      for (uint32_t k = 0; k < K; k++) {
        const uint32_t kk = k & 31;
        const uint32_t l = ((kk >> 2) & 1) | ((mm & 3) << 1) | (((kk >> 3) & 1) << 3) | (((mm >> 2) & 1) << 4);
        const uint32_t i = (kk & 3) | ((mm >> 3) << 2) | ((kk >> 4) << 3);
        frag[(size_t(m >> 4) * (K >> 5) + (k >> 5)) * 512 + l * 16 + i] = fp16 ? bf2fp16(src[k]) : src[k];
      }
    }
  });
}

void NgramTable::rows_frag(const std::vector<uint32_t>& hist, uint32_t M, uint16_t* frag, bool exclusive) const {
  const uint32_t K = (ngram_size - 1) * heads_per * dim;
  std::vector<uint16_t> rows(size_t(M) * K);
  rows_bf16(hist, M, rows.data(), exclusive);
  // the padding rows of the last 16-row tile stay zero
  if (M % 16) memset(frag + size_t(M / 16) * 16 * K, 0, size_t(16) * K * 2);
  scatter_frag(rows.data(), M, K, 0, frag, fp16);
}

void NgramTable::rows_frag_at(const std::vector<uint32_t>& hist, uint32_t M, uint32_t row0, uint16_t* frag) const {
  const uint32_t K = (ngram_size - 1) * heads_per * dim;
  std::vector<uint16_t> rows(size_t(M) * K);
  rows_bf16(hist, M, rows.data());
  scatter_frag(rows.data(), M, K, row0, frag, fp16);
}

}  // namespace qwen
