// Compare complete last-row logits and sampled continuations, with and without
// interleaving. Use the same -DDANKATTN_MP value as the serving build.
// build/qwen_slices PACK IDS.bin [--legacy]    (8197 or more raw uint32 token IDs)
#include "../engine/model.h"
#include "../engine/core/qwen_prefill.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 3 || argc > 4) return 2;
  const bool legacy = argc == 4 && !strcmp(argv[3], "--legacy");
  if (argc == 4 && !legacy) return 2;
  @autoreleasepool {
    std::vector<uint32_t> p(8197);
    std::ifstream source(argv[2], std::ios::binary);
    if (!source.read((char*)p.data(), p.size() * sizeof(p[0]))) return 3;
    qwen::Model m(argv[1], 16384);
    for (uint32_t id : p) if (id >= m.vocab) return 4;
    m.temp = 1; m.sample_seed = 15; m.top_k = 20; m.top_p = .95f;
    struct Case { uint32_t n, limit, start; };
    int failed = 0;
    printf("context,limit,reuse,parts,words,logit_diff,max_abs,first_id_diff,compared\n");
    for (Case t : {Case{127,64,0}, {129,64,0}, {511,128,0}, {512,128,0}, {575,256,0},
                   {2048,1024,0}, {2051,1024,0}, {2052,1024,0}, {2053,2048,0}, {2079,1024,0},
                   {2100,1024,0}, {2112,1024,0}, {2201,384,0}, {2341,1024,0}, {3077,1024,0},
                   {3360,256,0}, {4095,1024,0}, {4096,1024,0}, {4099,1024,0}, {5014,1024,0},
                   {8197,2048,0}, {8197,640,0}, {2341,512,129}, {2496,128,2047},
                   {5555,512,2049}, {8197,1024,4077}, {8197,257,4201}}) @autoreleasepool {
      std::vector<uint32_t> ids;
      std::vector<float> logits;
      for (int sliced : {0, 1}) @autoreleasepool {
        m.reset();
        m.lp_full = true;
        if (t.start) m.feed({p.begin(), p.begin() + t.start}, false);
        uint32_t x = 0, parts = 0;
        while (m.pos < t.n) {
          const auto s = dankattn::qwen_pf::slice(m.pos, t.n, t.limit, qwen::MP, t.start);
          const uint32_t n = !sliced ? t.n - m.pos : legacy ? std::min(t.n - m.pos, t.limit) : s.rows;
          m.unsplit_rows = sliced && !legacy ? s.full_rows : 0;
          x = m.feed({p.begin() + m.pos, p.begin() + m.pos + n}, false);
          parts++;
        }
        m.unsplit_rows = 0;
        const float* row = (const float*)m.logits.contents + size_t(m.last_feed_row) * m.vocab;
        if (!sliced) logits.assign(row, row + m.vocab);
        uint32_t diff = 0;
        float mx = 0;
        for (size_t k = 0; k < logits.size(); k++) {
          diff += bool(memcmp(row + k, logits.data() + k, sizeof(float)));
          mx = std::max(mx, std::abs(row[k] - logits[k]));
        }
        m.lp_full = false;
        int first = -1;
        uint32_t compared = 0;
        for (uint32_t i = 0; i < 12; i++) {
          if (!sliced) ids.push_back(x);
          compared++;
          if (x != ids[i]) { first = int(i); break; }
          if (i + 1 < 12) x = m.step({x})[0];
        }
        if (sliced) {
          printf("%u,%u,%u,%u,%zu,%u,%.7g,%d,%u\n", t.n, t.limit, t.start, parts, logits.size(), diff, mx, first, compared);
          fflush(stdout);
          failed += diff || first >= 0;
        }
      }
    }
    if (failed) fprintf(stderr, "mismatched cases: %d\n", failed);
    return failed ? 1 : 0;
  }
}
