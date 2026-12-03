// DankAttn ERNIE-5.5 CLI & binary server:
//   dankattn-ernie55 <pack_or_http_url> score <ids.bin> <logits.f16>
//   dankattn-ernie55 <pack_or_http_url> gen <ids.bin> <n_tokens>
//   dankattn-ernie55 <pack_or_http_url> bench <ids.bin>
//   dankattn-ernie55 <pack_or_http_url> suite <suite_dir>
//   dankattn-ernie55 <pack_or_http_url> serve
//   dankattn-ernie55 <pack> vtest <ids.bin> [K] | ctest <ids.bin> [n] | ptest <ids.bin> <file> [n] | ltest <idsA> <idsB> [K]
#include "ernie55.h"
#include "../core/cli.h"
#include "../core/scheduler.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <unordered_set>

using dankattn::cli::read_ids;

static uint32_t argmax(const float* p, uint32_t n) {
  float m0 = p[0], m1 = p[0], m2 = p[0], m3 = p[0];
  uint32_t i = 0;
  for (; i + 3 < n; i += 4) {
    if (p[i] > m0) m0 = p[i];
    if (p[i + 1] > m1) m1 = p[i + 1];
    if (p[i + 2] > m2) m2 = p[i + 2];
    if (p[i + 3] > m3) m3 = p[i + 3];
  }
  float bv = std::max(std::max(m0, m1), std::max(m2, m3));
  for (; i < n; i++) if (p[i] > bv) bv = p[i];
  for (uint32_t j = 0; j < n; j++) if (p[j] == bv) return j;
  return 0;
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
  uint64_t next_u64() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  float next_f32() { return float((next_u64() >> 40) * (1.0 / 16777216.0)); }
};

struct SampleCfg {
  float temp = 0.0f;
  float top_p = 1.0f;
  uint32_t top_k = 0;
  float min_p = 0.0f;
};

// Build filtered probability distribution (sparse or dense) and sample; also supports exact spec verify.
static void build_probs(const float* logits, uint32_t V, const SampleCfg& sc,
                        std::vector<std::pair<float, uint32_t>>& cand, float& p_sum) {
  cand.clear();
  float mx = logits[0];
  for (uint32_t i = 1; i < V; i++) if (logits[i] > mx) mx = logits[i];
  const float inv_t = 1.0f / sc.temp;
  // Fast threshold: anything with (logit - mx)/temp < -18 contributes < 1.5e-8
  const float cut = mx - 18.0f * sc.temp;
  for (uint32_t i = 0; i < V; i++) {
    if (logits[i] >= cut) cand.emplace_back(std::exp((logits[i] - mx) * inv_t), i);
  }
  std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  if (sc.top_k > 0 && cand.size() > sc.top_k) cand.resize(sc.top_k);
  if (sc.min_p > 0.0f && !cand.empty()) {
    const float mp = cand[0].first * sc.min_p;
    size_t keep = 1;
    while (keep < cand.size() && cand[keep].first >= mp) keep++;
    cand.resize(keep);
  }
  double sum = 0.0;
  for (const auto& c : cand) sum += c.first;
  if (sc.top_p < 1.0f && cand.size() > 1) {
    double cum = 0.0;
    const double lim = sc.top_p * sum;
    size_t keep = 0;
    for (; keep < cand.size(); keep++) {
      cum += cand[keep].first;
      if (cum >= lim) { keep++; break; }
    }
    cand.resize(std::max<size_t>(1, keep));
    sum = 0.0;
    for (const auto& c : cand) sum += c.first;
  }
  p_sum = float(sum);
}

static uint32_t sample_logits(const float* logits, uint32_t V, const SampleCfg& sc, Rng& rng,
                              std::vector<std::pair<float, uint32_t>>& cand, uint32_t exclude = 0xFFFFFFFFu) {
  if (sc.temp <= 0.0f) return argmax(logits, V);
  float p_sum = 0.0f;
  build_probs(logits, V, sc, cand, p_sum);
  if (exclude != 0xFFFFFFFFu) {
    float rem = 0.0f;
    for (auto& c : cand) {
      if (c.second == exclude) c.first = 0.0f;
      else rem += c.first;
    }
    if (rem > 0.0f) p_sum = rem;
    else return argmax(logits, V);
  }
  float r = rng.next_f32() * p_sum;
  float acc = 0.0f;
  for (const auto& c : cand) {
    acc += c.first;
    if (r <= acc) return c.second;
  }
  return cand.empty() ? argmax(logits, V) : cand.back().second;
}

static float prob_of(const std::vector<std::pair<float, uint32_t>>& cand, float p_sum, uint32_t tok) {
  for (const auto& c : cand) if (c.second == tok) return c.first / std::max(p_sum, 1e-30f);
  return 0.0f;
}

// 3-gram lookup drafter (prompt + output PLD)
struct NgramTable {
  std::unordered_map<uint64_t, uint32_t> tab;
  static inline uint64_t key3(uint32_t a, uint32_t b, uint32_t c) {
    return ((uint64_t(a) * 1000003ULL + b) * 1000003ULL) + c;
  }
  void clear() { tab.clear(); }
  // Index 3-grams ending at positions [start .. end_excl-1]
  void index_range(const std::vector<uint32_t>& h, size_t start, size_t end_excl) {
    size_t i0 = std::max<size_t>(2, start);
    for (size_t i = i0; i < end_excl; i++) {
      tab[key3(h[i - 2], h[i - 1], h[i])] = uint32_t(i);
    }
  }
  // Draft up to max_k tokens matching the 3-gram ending at h.back()
  void draft(const std::vector<uint32_t>& h, uint32_t max_k, std::vector<uint32_t>& out) const {
    out.clear();
    if (max_k == 0 || h.size() < 3) return;
    const size_t n = h.size();
    const uint32_t a = h[n - 3], b = h[n - 2], c = h[n - 1];
    auto it = tab.find(key3(a, b, c));
    if (it == tab.end()) return;
    const uint32_t idx = it->second;
    if (idx < 2 || idx + 1 >= n) return;
    if (h[idx - 2] != a || h[idx - 1] != b || h[idx] != c) return;
    for (uint32_t j = 0; j < max_k && idx + 1 + j < n; j++) {
      out.push_back(h[idx + 1 + j]);
    }
  }
};

// Fast chunked prefill of toks[start..end-1]; returns last token's logits [vocab] (or nullptr if cancelled).
static const float* prefill_fast(ernie55::Model& m, const std::vector<uint32_t>& toks, size_t start, double& pms,
                                 const std::atomic<bool>* cancel = nullptr) {
  static const size_t chunk_sz = []() -> size_t {
    if (const char* e = getenv("E5_CHUNK")) {
      size_t v = size_t(atoi(e));
      if (v > 0 && v <= ernie55::PREFILL_M) return v;
    }
    return size_t(ernie55::PREFILL_M);
  }();
  const float* lg = nullptr;
  for (size_t i = start; i < toks.size(); i += chunk_sz) {
    if (cancel && cancel->load(std::memory_order_relaxed)) return nullptr;
    const size_t e = std::min(toks.size(), i + chunk_sz);
    const bool is_last = (e == toks.size());
    std::vector<uint32_t> chunk(toks.begin() + i, toks.begin() + e);
    double gms = 0;
    lg = m.step(chunk, &gms, /*need_logits=*/is_last, /*last_only=*/true);
    pms += gms;
  }
  return lg;
}

// Binary framing helpers for serve mode (matches server/engine_frontend.py)
static void send_u32_pair(uint32_t a, uint32_t b) { dankattn::proto::put(a, b, true); }
static void send_error(uint32_t rid, const std::string& msg) { dankattn::proto::send_err(rid, msg); }

#include "serve.inc"

// ------------------------------------------------------------------ exactness tests (server stopped)
// logits rows -> bit-exact comparison
static size_t ndiff(const float* a, const float* b, size_t n, float* maxd = nullptr) {
  size_t d = 0;
  float mx = 0.0f;
  for (size_t i = 0; i < n; i++) {
    if (memcmp(&a[i], &b[i], 4) != 0) { d++; mx = std::max(mx, std::fabs(a[i] - b[i])); }
  }
  if (maxd) *maxd = mx;
  return d;
}

// vtest <ids> [K]: prefill ids[0..n-K), then the last K tokens as K one-row steps vs one K-row step
static int vtest(ernie55::Model& m, const std::vector<uint32_t>& ids, uint32_t K) {
  if (ids.size() <= K + 1 || K > ernie55::MAXM) { fprintf(stderr, "vtest: need > K+1 ids, K <= 16\n"); return 2; }
  std::vector<uint32_t> pre(ids.begin(), ids.end() - K), tail(ids.end() - K, ids.end());
  double pms = 0;
  prefill_fast(m, pre, 0, pms);
  const uint32_t p0 = m.pos;
  std::vector<float> one(size_t(K) * m.vocab);
  for (uint32_t k = 0; k < K; k++) {
    const float* lg = m.step({tail[k]}, nullptr, true, false);
    memcpy(one.data() + size_t(k) * m.vocab, lg, size_t(m.vocab) * 4);
  }
  m.truncate(p0);
  const float* lg = m.step(tail, nullptr, true, false);
  size_t tot = 0, amx = 0;
  float worst = 0.0f;
  for (uint32_t k = 0; k < K; k++) {
    float md = 0.0f;
    const size_t d = ndiff(one.data() + size_t(k) * m.vocab, lg + size_t(k) * m.vocab, m.vocab, &md);
    tot += d;
    worst = std::max(worst, md);
    if (argmax(one.data() + size_t(k) * m.vocab, m.vocab) != argmax(lg + size_t(k) * m.vocab, m.vocab)) amx++;
  }
  printf("vtest K=%u at pos %u: %zu differing logits (max |diff| %.4g), %zu argmax flips of %u rows\n", K, p0, tot, worst, amx, K);
  return 0;
}

// ctest <ids> [n]: prefill, checkpoint, decode n greedy tokens (one-row steps), then restore the checkpoint (via a
// rollback far past the rings) and decode the same tokens again: logits must match bit for bit
static int ctest(ernie55::Model& m, const std::vector<uint32_t>& ids, uint32_t n) {
  double pms = 0;
  const float* lg = prefill_fast(m, ids, 0, pms);
  m.history.assign(ids.begin(), ids.end());
  m.save_ckpt();
  const uint32_t c = m.pos;
  uint32_t t = argmax(lg, m.vocab);
  std::vector<uint32_t> gen;
  std::vector<float> ref(size_t(n) * m.vocab);
  for (uint32_t i = 0; i < n; i++) {
    gen.push_back(t);
    lg = m.step({t}, nullptr, true, false);
    memcpy(ref.data() + size_t(i) * m.vocab, lg, size_t(m.vocab) * 4);
    t = argmax(lg, m.vocab);
  }
  // a prompt that diverges right after the checkpoint and is long past the rings: resume() must use the checkpoint
  std::vector<uint32_t> prompt(ids.begin(), ids.end());
  prompt.insert(prompt.end(), gen.begin(), gen.end());
  prompt.push_back(0);
  const bool ring_ok = m.can_truncate(c);
  std::vector<uint32_t> alt = prompt;
  alt[c] = alt[c] == 1u ? 2u : 1u;  // diverge at the checkpoint
  const uint32_t kept = m.resume(alt);
  size_t tot = 0;
  for (uint32_t i = 0; i < n; i++) {
    lg = m.step({gen[i]}, nullptr, true, false);
    tot += ndiff(ref.data() + size_t(i) * m.vocab, lg, m.vocab);
  }
  printf("ctest: checkpoint at %u, %u decoded, rings %s, resume kept %u, %zu differing logits after restore\n",
         c, n, ring_ok ? "still valid (rollback alone would do)" : "overwritten (checkpoint needed)", kept, tot);
  return tot == 0 && kept == c ? 0 : 1;
}

// ptest <ids> <file> [n]: prefill, save a prefix file, decode n tokens, reset, load the file, decode again
static int ptest(ernie55::Model& m, const std::vector<uint32_t>& ids, const std::string& path, uint32_t n) {
  double pms = 0;
  const float* lg = prefill_fast(m, ids, 0, pms);
  m.history.assign(ids.begin(), ids.end());
  size_t bytes = 0;
  auto t0 = std::chrono::steady_clock::now();
  if (!m.save_prefix(path, &bytes)) { fprintf(stderr, "ptest: save failed\n"); return 1; }
  const double sms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
  uint32_t t = argmax(lg, m.vocab);
  std::vector<uint32_t> gen;
  std::vector<float> ref(size_t(n) * m.vocab);
  for (uint32_t i = 0; i < n; i++) {
    gen.push_back(t);
    lg = m.step({t}, nullptr, true, false);
    memcpy(ref.data() + size_t(i) * m.vocab, lg, size_t(m.vocab) * 4);
    t = argmax(lg, m.vocab);
  }
  m.reset();
  std::vector<uint32_t> prompt(ids.begin(), ids.end());
  prompt.insert(prompt.end(), gen.begin(), gen.end());
  t0 = std::chrono::steady_clock::now();
  const uint32_t got = m.load_prefix(path, prompt);
  const double lms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
  size_t tot = 0;
  for (uint32_t i = 0; i < n; i++) {
    lg = m.step({gen[i]}, nullptr, true, false);
    tot += ndiff(ref.data() + size_t(i) * m.vocab, lg, m.vocab);
  }
  printf("ptest: %u tokens, file %.1f MB, save %.0f ms, load %.0f ms, restored %u, %zu differing logits after load\n",
         uint32_t(ids.size()), bytes / 1e6, sms, lms, got, tot);
  return tot == 0 && got == ids.size() ? 0 : 1;
}

// rtest <ids> [chunk]: next-token logits after prefilling ids (<= 1024 tokens) as one chunk vs in `chunk`-token
// chunks (default 200: every chunk after the first starts inside a 128-token block and is 129..255 rows, the case
// whose compressor ring rows the old e5_hca_prep overwrote before e5_hca_compress read them)
static int rtest(ernie55::Model& m, const std::vector<uint32_t>& ids, uint32_t chunk) {
  if (ids.size() > ernie55::PREFILL_M || chunk == 0) { fprintf(stderr, "rtest: <= 1024 ids\n"); return 2; }
  std::vector<float> one(m.vocab);
  memcpy(one.data(), m.step(ids, nullptr, true, true), size_t(m.vocab) * 4);
  m.reset();
  const float* lg = nullptr;
  for (size_t i = 0; i < ids.size(); i += chunk) {
    const size_t e = std::min(ids.size(), i + chunk);
    lg = m.step(std::vector<uint32_t>(ids.begin() + long(i), ids.begin() + long(e)), nullptr, e == ids.size(), true);
  }
  float md = 0.0f;
  const size_t d = ndiff(one.data(), lg, m.vocab, &md);
  printf("rtest %zu tokens, chunks of %u: %zu differing logits (max |diff| %.4g), argmax %u vs %u\n", ids.size(), chunk,
         d, md, argmax(one.data(), m.vocab), argmax(lg, m.vocab));
  return d == 0 ? 0 : 1;
}

// ltest <idsA> <idsB> [K]: two slots; K-row steps on each slot alone vs one joint step_lanes() of both
static int ltest(ernie55::Model& m, const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, uint32_t K) {
  if (2 * K > ernie55::MAXM || a.size() <= K + 1 || b.size() <= K + 1) { fprintf(stderr, "ltest: 2K <= 16\n"); return 2; }
  const int s1 = m.add_slot(std::min<uint32_t>(m.slots_[0].cap, uint32_t(b.size() + 4096) / 128u * 128u + 128u));
  std::vector<uint32_t> ta(a.end() - K, a.end()), tb(b.end() - K, b.end());
  double pms = 0;
  m.use_slot(0);
  prefill_fast(m, std::vector<uint32_t>(a.begin(), a.end() - K), 0, pms);
  const uint32_t pa = m.pos;
  m.use_slot(s1);
  prefill_fast(m, std::vector<uint32_t>(b.begin(), b.end() - K), 0, pms);
  const uint32_t pb = m.pos;
  std::vector<float> ra(size_t(K) * m.vocab), rb(size_t(K) * m.vocab);
  m.use_slot(0);
  memcpy(ra.data(), m.step(ta, nullptr, true, false), ra.size() * 4);
  m.truncate(pa);
  m.use_slot(s1);
  memcpy(rb.data(), m.step(tb, nullptr, true, false), rb.size() * 4);
  m.truncate(pb);
  m.use_slot(0);
  const float* lg = m.step_lanes({{0, ta}, {s1, tb}}, nullptr);
  float da = 0, db = 0;
  const size_t na = ndiff(ra.data(), lg, ra.size(), &da);
  const size_t nb = ndiff(rb.data(), lg + ra.size(), rb.size(), &db);
  // and the rows of K = 1 each (2-row joint step vs 1-row steps go through different kernels; reported only)
  printf("ltest K=%u: slot0 at %u: %zu differing logits (max %.3g); slot%d at %u: %zu differing (max %.3g)\n",
         K, pa, na, da, s1, pb, nb, db);
  return na == 0 && nb == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
  @autoreleasepool {
    if (argc < 3) {
      fprintf(stderr, "usage: dankattn-ernie55 <pack|url> score|gen|bench|suite|serve [args]\n");
      return 2;
    }
    const std::string pack = argv[1];
    const std::string mode = argv[2];
    const uint32_t cap = getenv("E5_CAP") ? uint32_t(atoi(getenv("E5_CAP"))) : 262144u;
    ernie55::Model m(pack, cap);

    if (mode == "serve") {
      return serve::run(m);
    }

    if (argc < 4) {
      fprintf(stderr, "usage: dankattn-ernie55 <pack|url> score|gen|bench|suite <path> [arg]\n");
      return 2;
    }
    std::vector<uint32_t> ids;
    if (mode != "suite") ids = read_ids(argv[3]);

    if (mode == "vtest") return vtest(m, ids, argc > 4 ? uint32_t(atoi(argv[4])) : 8u);
    if (mode == "ctest") return ctest(m, ids, argc > 4 ? uint32_t(atoi(argv[4])) : 300u);
    if (mode == "rtest") return rtest(m, ids, argc > 4 ? uint32_t(atoi(argv[4])) : 200u);
    if (mode == "ptest") {
      if (argc < 5) mtl::die("ptest needs <file>");
      return ptest(m, ids, argv[4], argc > 5 ? uint32_t(atoi(argv[5])) : 64u);
    }
    if (mode == "ltest") {
      if (argc < 5) mtl::die("ltest needs <idsB>");
      return ltest(m, ids, read_ids(argv[4]), argc > 5 ? uint32_t(atoi(argv[5])) : 8u);
    }

    if (mode == "score") {
      if (argc < 5) mtl::die("score needs <out_logits.f16>");
      FILE* out = fopen(argv[4], "wb");
      if (!out) mtl::die("fopen out");
      double tot_ms = 0;
      std::vector<__fp16> row16(m.vocab);
      for (size_t i = 0; i < ids.size(); i += ernie55::MAXM) {
        std::vector<uint32_t> chunk(ids.begin() + i, ids.begin() + std::min(ids.size(), i + size_t(ernie55::MAXM)));
        double gms = 0;
        const float* lg = m.step(chunk, &gms, true, false);
        tot_ms += gms;
        for (size_t r = 0; r < chunk.size(); r++) {
          const float* src = lg + r * m.vocab;
          for (uint32_t v = 0; v < m.vocab; v++) row16[v] = __fp16(src[v]);
          fwrite(row16.data(), 2, m.vocab, out);
        }
      }
      fclose(out);
      fprintf(stderr, "score: %zu tokens in %.1f ms GPU (%.1f tok/s)\n",
              ids.size(), tot_ms, ids.size() / (tot_ms / 1e3));
      return 0;
    }

    if (mode == "gen") {
      const uint32_t ngen = argc > 4 ? uint32_t(atoi(argv[4])) : 64u;
      const bool use_spec = getenv("E5_SPEC") && atoi(getenv("E5_SPEC")) != 0;
      double pms = 0;
      const float* lg = prefill_fast(m, ids, 0, pms);
      uint32_t next_tok = argmax(lg, m.vocab);
      fprintf(stderr, "prefill %zu tok: %.1f ms GPU (%.1f tok/s)\n", ids.size(), pms, ids.size() / (pms / 1e3));

      std::vector<uint32_t> hist = ids;
      NgramTable ngram;
      if (use_spec && hist.size() >= 3) ngram.index_range(hist, 2, hist.size() - 1);
      std::vector<uint32_t> gen_ids = {next_tok};
      std::vector<uint32_t> draft_toks;
      double dms = 0;
      uint32_t rounds = 0, accepted = 0;
      auto w0 = std::chrono::steady_clock::now();
      while (gen_ids.size() < ngen && next_tok != m.eos) {
        const size_t hp = hist.size();
        hist.push_back(next_tok);
        draft_toks.clear();
        if (use_spec) {
          uint32_t avail = std::min<uint32_t>({7u, ngen - uint32_t(gen_ids.size())});
          ngram.draft(hist, avail, draft_toks);
          if (hp >= 2) ngram.index_range(hist, hp, hist.size());
        }
        if (draft_toks.empty()) {
          double gms = 0;
          lg = m.step({next_tok}, &gms, true, false);
          dms += gms; rounds++;
          next_tok = argmax(lg, m.vocab);
          gen_ids.push_back(next_tok);
        } else {
          uint32_t pos0 = m.pos;
          std::vector<uint32_t> vseq = {next_tok};
          vseq.insert(vseq.end(), draft_toks.begin(), draft_toks.end());
          double gms = 0;
          lg = m.step(vseq, &gms, true, false);
          dms += gms; rounds++;
          uint32_t n_acc = 0, bonus = 0;
          bool all_acc = true;
          for (uint32_t i = 0; i < draft_toks.size(); i++) {
            uint32_t t = argmax(lg + size_t(i) * m.vocab, m.vocab);
            if (t == draft_toks[i]) n_acc++;
            else { bonus = t; all_acc = false; break; }
          }
          if (all_acc) bonus = argmax(lg + size_t(draft_toks.size()) * m.vocab, m.vocab);
          accepted += n_acc;
          m.truncate(pos0 + 1u + n_acc);
          for (uint32_t i = 0; i < n_acc && gen_ids.size() < ngen; i++) {
            gen_ids.push_back(draft_toks[i]);
            hist.push_back(draft_toks[i]);
            if (hist.size() >= 3) ngram.index_range(hist, hist.size() - 1, hist.size());
            if (draft_toks[i] == m.eos) { next_tok = m.eos; break; }
          }
          if (next_tok != m.eos && gen_ids.size() < ngen) {
            next_tok = bonus;
            gen_ids.push_back(next_tok);
          }
        }
      }
      double wms = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() * 1e3;
      double dtoks = gen_ids.size() > 1 ? double(gen_ids.size() - 1) : 1.0;
      fprintf(stderr, "decode %zu tok (rounds=%u acc=%u): %.1f ms GPU (%.1f tok/s), wall %.1f ms (%.1f tok/s)\n",
              gen_ids.size(), rounds, accepted, dms, dtoks / (dms / 1e3), wms, dtoks / (wms / 1e3));
      for (size_t i = 0; i < gen_ids.size(); i++)
        printf("%u%s", gen_ids[i], (i + 1 < gen_ids.size()) ? " " : "\n");
      return 0;
    }

    if (mode == "bench") {
      double pms = 0;
      auto pw0 = std::chrono::steady_clock::now();
      prefill_fast(m, ids, 0, pms);
      double pw = std::chrono::duration<double>(std::chrono::steady_clock::now() - pw0).count() * 1e3;
      fprintf(stderr, "bench prefill %zu tok: GPU %.0f ms (%.1f tok/s), wall %.0f ms (%.1f tok/s)\n",
              ids.size(), pms, ids.size() / (pms / 1e3), pw, ids.size() / (pw / 1e3));
      uint32_t p = m.pos;
      std::vector<uint32_t> one = {ids.back()};
      for (int w = 0; w < 3; w++) { m.step(one, nullptr, true, false); m.truncate(p); }
      double gt = 0;
      auto dw0 = std::chrono::steady_clock::now();
      for (int w = 0; w < 10; w++) { double g = 0; m.step(one, &g, true, false); gt += g; m.truncate(p); }
      double dw = std::chrono::duration<double>(std::chrono::steady_clock::now() - dw0).count() * 1e3;
      fprintf(stderr, "bench decode (pos=%u): GPU %.2f ms/tok (%.1f tok/s), wall %.2f ms/tok (%.1f tok/s)\n",
              p, gt / 10.0, 10000.0 / gt, dw / 10.0, 10000.0 / dw);
      return 0;
    }

    if (mode == "suite") {
      const std::string sdir = argv[3];
      const bool use_spec = getenv("E5_SPEC") && atoi(getenv("E5_SPEC")) != 0;
      // 1. Score eval_144.bin
      {
        auto eids = read_ids((sdir + "/eval_144.bin").c_str());
        m.reset();
        FILE* out = fopen((sdir + "/full_logits.f16").c_str(), "wb");
        double tot_ms = 0;
        std::vector<__fp16> row16(m.vocab);
        for (size_t i = 0; i < eids.size(); i += ernie55::MAXM) {
          std::vector<uint32_t> chunk(eids.begin() + i, eids.begin() + std::min(eids.size(), i + size_t(ernie55::MAXM)));
          double gms = 0;
          const float* lg = m.step(chunk, &gms, true, false);
          tot_ms += gms;
          for (size_t r = 0; r < chunk.size(); r++) {
            const float* src = lg + r * m.vocab;
            for (uint32_t v = 0; v < m.vocab; v++) row16[v] = __fp16(src[v]);
            fwrite(row16.data(), 2, m.vocab, out);
          }
        }
        fclose(out);
        fprintf(stderr, "[suite] score eval_144: %.1f ms GPU (%.1f tok/s)\n", tot_ms, eids.size() / (tot_ms / 1e3));
      }

      // 2. Generation battery
      const std::vector<std::pair<std::string, uint32_t>> prompts = {
        {"p1_paris", 16},
        {"p2_math", 128},
        {"p3_code", 160},
        {"p4_moe", 128},
        {"p5_needle4k", 48},
        {"p6_needle16k", 48},
      };
      for (auto& [name, ngen] : prompts) {
        std::string ppath = sdir + "/" + name + ".bin";
        FILE* chk = fopen(ppath.c_str(), "rb");
        if (!chk) continue;
        fclose(chk);
        auto pids = read_ids(ppath.c_str());
        m.reset();
        double pms = 0;
        const float* lg = prefill_fast(m, pids, 0, pms);
        uint32_t next_tok = argmax(lg, m.vocab);
        std::vector<uint32_t> hist = pids;
        NgramTable ngram;
        if (use_spec && hist.size() >= 3) ngram.index_range(hist, 2, hist.size() - 1);
        std::vector<uint32_t> gids = {next_tok};
        std::vector<uint32_t> draft_toks;
        double dms = 0;
        uint32_t rounds = 0, accepted = 0;
        auto dw0 = std::chrono::steady_clock::now();
        while (gids.size() < ngen && next_tok != m.eos) {
          const size_t hp = hist.size();
          hist.push_back(next_tok);
          draft_toks.clear();
          if (use_spec) {
            uint32_t avail = std::min<uint32_t>({7u, ngen - uint32_t(gids.size())});
            ngram.draft(hist, avail, draft_toks);
            if (hp >= 2) ngram.index_range(hist, hp, hist.size());
          }
          if (draft_toks.empty()) {
            double gms = 0;
            lg = m.step({next_tok}, &gms, true, false);
            dms += gms; rounds++;
            next_tok = argmax(lg, m.vocab);
            gids.push_back(next_tok);
          } else {
            uint32_t pos0 = m.pos;
            std::vector<uint32_t> vseq = {next_tok};
            vseq.insert(vseq.end(), draft_toks.begin(), draft_toks.end());
            double gms = 0;
            lg = m.step(vseq, &gms, true, false);
            dms += gms; rounds++;
            uint32_t n_acc = 0, bonus = 0;
            bool all_acc = true;
            for (uint32_t i = 0; i < draft_toks.size(); i++) {
              uint32_t t = argmax(lg + size_t(i) * m.vocab, m.vocab);
              if (t == draft_toks[i]) n_acc++;
              else { bonus = t; all_acc = false; break; }
            }
            if (all_acc) bonus = argmax(lg + size_t(draft_toks.size()) * m.vocab, m.vocab);
            accepted += n_acc;
            m.truncate(pos0 + 1u + n_acc);
            for (uint32_t i = 0; i < n_acc && gids.size() < ngen; i++) {
              gids.push_back(draft_toks[i]);
              hist.push_back(draft_toks[i]);
              if (hist.size() >= 3) ngram.index_range(hist, hist.size() - 1, hist.size());
              if (draft_toks[i] == m.eos) { next_tok = m.eos; break; }
            }
            if (next_tok != m.eos && gids.size() < ngen) {
              next_tok = bonus;
              gids.push_back(next_tok);
            }
          }
        }
        double dw = std::chrono::duration<double>(std::chrono::steady_clock::now() - dw0).count() * 1e3;
        double dtoks = gids.size() > 1 ? double(gids.size() - 1) : 1.0;
        fprintf(stderr, "[suite] %-12s prompt=%zu tok prefill=%.1f tok/s (GPU %.0fms) | gen=%zu tok (r=%u acc=%u) decode=%.1f tok/s GPU (%.1f wall)\n",
                name.c_str(), pids.size(), pids.size() / (pms / 1e3), pms,
                gids.size(), rounds, accepted, dtoks / (dms / 1e3), dtoks / (dw / 1e3));
        printf("PROMPT %s:", name.c_str());
        for (uint32_t t : gids) printf(" %u", t);
        printf("\n");
        fflush(stdout);
      }
      return 0;
    }

    fprintf(stderr, "unknown mode: %s\n", mode.c_str());
    return 2;
  }
}
