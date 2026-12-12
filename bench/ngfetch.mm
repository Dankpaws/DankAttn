// PLE n-gram row fetch, as prefill does it: ngfetch <ngram.json> <ids.bin> [ntok] [chunk] [hidden]
// Fetches the rows of the first ntok ids in chunks (prefill's MP), timing each chunk, and prints the major/minor faults
// of the run and an FNV-1a hash of every fetched row, so fetch modes (DANKATTN_NG_FETCH, _THREADS, _WILLNEED, _MADV)
// can be compared on time and proven byte-identical. Build: clang++ -std=c++20 -fobjc-arc -O2 -framework Foundation
//   bench/ngfetch.mm engine/ngram.mm -Iengine -o build/ngfetch
#include "ngram.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sys/resource.h>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: ngfetch <ngram.json> <ids.bin> [ntok] [chunk] [hidden]\n"); return 2; }
  FILE* f = fopen(argv[2], "rb");
  if (!f) { perror(argv[2]); return 2; }
  std::vector<uint32_t> ids;
  for (uint32_t v; fread(&v, 4, 1, f) == 1;) ids.push_back(v);
  fclose(f);
  const size_t ntok = argc > 3 ? std::min<size_t>(atoll(argv[3]), ids.size()) : ids.size();
  const size_t chunk = argc > 4 ? atoll(argv[4]) : 4096;
  const uint32_t hidden = argc > 5 ? atoi(argv[5]) : 2048;
  auto tl0 = std::chrono::steady_clock::now();
  qwen::NgramTable tab(argv[1], hidden);
  const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
  const size_t K = size_t(tab.ngram_size - 1) * tab.heads_per * tab.dim;
  rusage r0, r1;
  getrusage(RUSAGE_SELF, &r0);
  uint64_t h = 1469598103934665603ull;
  double tot = 0;
  std::vector<double> per;
  std::vector<uint16_t> out;
  for (size_t i = 0; i < ntok; i += chunk) {
    const size_t m = std::min(chunk, ntok - i);
    std::vector<uint32_t> hist(ids.begin() + (i > 4 ? i - 4 : 0), ids.begin() + i + m);
    out.assign(m * K, 0);
    auto t0 = std::chrono::steady_clock::now();
    tab.rows_bf16(hist, uint32_t(m), out.data());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    tot += ms;
    per.push_back(ms);
    const uint8_t* p = (const uint8_t*)out.data();
    for (size_t b = 0; b < out.size() * 2; b++) h = (h ^ p[b]) * 1099511628211ull;
  }
  getrusage(RUSAGE_SELF, &r1);
  const double sys = (r1.ru_stime.tv_sec - r0.ru_stime.tv_sec) * 1e3 + (r1.ru_stime.tv_usec - r0.ru_stime.tv_usec) / 1e3;
  printf("ngfetch ntok %zu rows %zu: fetch %.1f ms [", ntok, ntok * (tab.ngram_size - 1) * tab.heads_per, tot);
  for (size_t c = 0; c < per.size(); c++) printf("%s%.1f", c ? " " : "", per[c]);
  printf("] load %.0f ms | majflt %ld minflt %ld sys %.0f ms nivcsw %ld | hash %016llx\n", load_ms, r1.ru_majflt - r0.ru_majflt,
         r1.ru_minflt - r0.ru_minflt, sys, r1.ru_nivcsw - r0.ru_nivcsw, (unsigned long long)h);
  return 0;
}
