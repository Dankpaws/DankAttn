// Head-to-head benchmark: fixed 3-gram Lookup (engine/lookup.h) vs Suffix Automaton (engine/core/sam_lookup.h).
// Measures match length, exact next-token hit rate, and lookup latency on a real token sequence (or synthetic code).
// Build: clang++ -std=c++20 -O2 bench/sam_vs_3gram.mm -o build/sam_vs_3gram
#include "../engine/lookup.h"
#include "../engine/core/sam_lookup.h"
#include <chrono>
#include <cstdio>
#include <vector>

int main(int argc, char** argv) {
  std::vector<uint32_t> toks;
  if (argc > 1) {
    FILE* f = fopen(argv[1], "rb");
    if (f) {
      fseek(f, 0, SEEK_END);
      long sz = ftell(f);
      fseek(f, 0, SEEK_SET);
      toks.resize(size_t(sz) / 4);
      fread(toks.data(), 4, toks.size(), f);
      fclose(f);
    }
  }
  if (toks.size() < 512) {
    // Fallback synthetic repetitive code-like stream
    toks.clear();
    for (uint32_t r = 0; r < 60; r++) {
      for (uint32_t j = 0; j < 40; j++) toks.push_back(100 + j);
      toks.push_back(500 + (r % 7));
      for (uint32_t j = 0; j < 20; j++) toks.push_back(200 + (j % 12));
    }
  }
  const size_t N = std::min<size_t>(toks.size(), 4096);
  const size_t split = N * 3 / 4;

  dankattn::lookup::Lookup lk3;
  dankattn::SamLookup sam;

  std::vector<uint32_t> hist(toks.begin(), toks.begin() + split);
  auto t0 = std::chrono::steady_clock::now();
  lk3.sync(hist, false);
  auto t1 = std::chrono::steady_clock::now();
  sam.sync(hist, false);
  auto t2 = std::chrono::steady_clock::now();

  uint64_t lk3_hits = 0, lk3_mlen = 0, lk3_acc = 0;
  uint64_t sam_hits = 0, sam_mlen = 0, sam_acc = 0;
  double lk3_us = 0, sam_us = 0;

  for (size_t i = split; i + 8 < N; i++) {
    uint32_t len3 = 0, lens = 0;
    auto a0 = std::chrono::steady_clock::now();
    uint32_t p3 = lk3.find(hist, hist, &len3);
    auto a1 = std::chrono::steady_clock::now();
    uint32_t ps = sam.find(hist, hist, &lens);
    auto a2 = std::chrono::steady_clock::now();
    lk3_us += std::chrono::duration<double, std::micro>(a1 - a0).count();
    sam_us += std::chrono::duration<double, std::micro>(a2 - a1).count();

    if (p3 != dankattn::lookup::Lookup::NONE) {
      lk3_hits++; lk3_mlen += len3;
      for (size_t k = 0; k < 8 && p3 + k < hist.size() && hist[p3 + k] == toks[i + k]; k++) lk3_acc++;
    }
    if (ps != dankattn::SamLookup::NONE) {
      sam_hits++; sam_mlen += lens;
      for (size_t k = 0; k < 8 && ps + k < hist.size() && hist[ps + k] == toks[i + k]; k++) sam_acc++;
    }
    hist.push_back(toks[i]);
    lk3.sync(hist, false);
    sam.sync(hist, false);
  }
  const size_t Q = N - 8 - split;
  printf("SAM vs 3-gram Lookup (%zu prefill, %zu queries):\n", split, Q);
  printf("  3-gram: build=%.2f ms  query=%.2f us/q  hits=%llu/%zu  avg_match=%.2f  accepted_toks=%llu (%.2f/q)\n",
         std::chrono::duration<double, std::milli>(t1 - t0).count(), lk3_us / Q,
         (unsigned long long)lk3_hits, Q, lk3_hits ? double(lk3_mlen) / lk3_hits : 0.0,
         (unsigned long long)lk3_acc, double(lk3_acc) / Q);
  printf("  SAM   : build=%.2f ms  query=%.2f us/q  hits=%llu/%zu  avg_match=%.2f  accepted_toks=%llu (%.2f/q)\n",
         std::chrono::duration<double, std::milli>(t2 - t1).count(), sam_us / Q,
         (unsigned long long)sam_hits, Q, sam_hits ? double(sam_mlen) / sam_hits : 0.0,
         (unsigned long long)sam_acc, double(sam_acc) / Q);
  return 0;
}
