// dankattn-hy4 CLI
//   dankattn-hy4 <pack> score <ids.bin> <logits.f16>   teacher-forced logits of every position (16-row steps)
//   dankattn-hy4 <pack> gen <ids.bin> <n>               prefill in 16-row steps, then greedy decode
//   dankattn-hy4 <pack> prof <ids.bin>                  per-op GPU ms of one decode step after the prompt
//   dankattn-hy4 <pack> vtest <ids.bin>                 rows of a 16-row step == the same tokens one at a time
#include "hy4.h"
#include "../core/cli.h"
#include <map>
#include <bit>
#include <tuple>
#include "spec.inc"
#include "serve.inc"
#include <algorithm>
#include <pthread/qos.h>
#include <chrono>
#include <cmath>

using dankattn::cli::read_ids;

static void prefill(hy4::Model& m, const std::vector<uint32_t>& ids, double* ms, uint32_t chunk = 0) {
  double t = 0;
  if (!chunk) chunk = m.MR;
  const bool want_async = hy4::env_b("HY4_PF_ASYNC", true);
  for (size_t i = 0, n; i < ids.size(); i += n) {
    n = hy4::prefill_count(ids.size(), ids.size() - i, chunk);
    const bool last = (i + n >= ids.size());
    std::vector<uint32_t> c(ids.begin() + i, ids.begin() + i + n);
    if (!last) m.next_hint.assign(ids.begin() + i + n, ids.begin() + std::min(ids.size(), i + n + chunk));
    double g = 0;
    const bool use_async = want_async && !last && !ms;
    m.step(c, ms ? &g : nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
           /*need_head=*/false, /*async_ok=*/use_async);
    t += g;
  }
  if (ms) *ms = t;
}

#include "forktest.inc"

#include "../core/cache_crypto.h"
int main(int argc, char** argv) {
  dankattn::crypto::disable_core_dumps();
  dankattn::adopt_legacy_env();  // OPUS_* -> DANKATTN_* before anything reads the environment
  // HY4_QOS=1 (default on): run the engine thread (it commits every command buffer) at user-interactive QoS
  // to avoid 16.7 / 33 ms 60 Hz frame-boundary GPU-queue stalls on short draft command buffers (100% bit-exact).
  if (hy4::env_b("HY4_QOS", true)) pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  @autoreleasepool {
    if (argc < 3) { fprintf(stderr, "usage: dankattn-hy4 <pack> serve | score|score-batch|gen|spec|prof|pprof|vtest|ptest <ids.bin> ...\n"); return 2; }
    const std::string mode = argv[2];
    if (mode == "serve") {  // dankattn-hy4 <pack> serve  (HY4_CAP tokens)
      hy4::Model m(argv[1], getenv("HY4_CAP") ? atoi(getenv("HY4_CAP")) : 262144);
      return serve::main(m);
    }
    if (mode == "vittest") {  // dankattn-hy4 <pack> vittest <golden.bin>
      hy4::Model m(argv[1], getenv("HY4_CAP") ? atoi(getenv("HY4_CAP")) : 4096);
      if (!m.has_vision) { fprintf(stderr, "vittest: pack has no vision tower\n"); return 2; }
      std::string raw = mtl::slurp(argv[3]);
      if (raw.size() < 16) mtl::die("vittest: truncated golden file");
      uint32_t hdr[4];
      memcpy(hdr, raw.data(), 16);
      const uint32_t T = hdr[0], h = hdr[1], w = hdr[2], n_out = hdr[3];
      const size_t n_pix = size_t(T) * h * w * 3 * m.v_ps * m.v_ps;
      const size_t n_emb = size_t(n_out) * m.H;
      const uint16_t* pix = (const uint16_t*)(raw.data() + 16);
      const float* ref_bf16 = (const float*)(raw.data() + 16 + n_pix * 2);
      const float* ref_w8 = ref_bf16 + n_emb;
      double gms = 0;
      auto t0 = std::chrono::steady_clock::now();
      auto got = m.encode_vision(pix, T, h, w, &gms);
      const double wms = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
      if (got.size() != n_emb) mtl::die("vittest: output size mismatch");
      auto cmp = [&](const char* tag, const float* ref) {
        double dot = 0, na = 0, nb = 0, err2 = 0, ma = 0;
        for (size_t i = 0; i < n_emb; i++) {
          double a = got[i], b = ref[i], d = std::abs(a - b);
          dot += a * b; na += a * a; nb += b * b; err2 += d * d;
          if (d > ma) ma = d;
        }
        fprintf(stderr, "vittest vs %s: cos=%.6f rel_L2=%.5f max_abs=%.5f\n",
                tag, dot / std::sqrt(na * nb), std::sqrt(err2 / nb), ma);
      };
      fprintf(stderr, "vittest: grid=(%u,%u,%u) -> %u tokens, GPU %.2f ms, wall %.2f ms\n", T, h, w, n_out, gms, wms);
      cmp("ref_bf16", ref_bf16);
      cmp("ref_w8  ", ref_w8);
      return 0;
    }
    if (mode == "score" && argc < 5) return 2;
    if (mode == "score-batch" && (argc < 5 || (argc - 3) % 2)) {
      fprintf(stderr, "score-batch expects pairs of <ids.bin> <logits.f16>\n");
      return 2;
    }
    auto ids = read_ids(argv[3]);
    const uint32_t cap = getenv("HY4_CAP") ? atoi(getenv("HY4_CAP")) : 32768;
    hy4::Model m(argv[1], cap);
    if (getenv("HY4_TEMP")) { m.temp = float(atof(getenv("HY4_TEMP"))); m.seed = getenv("HY4_SEED") ? strtoull(getenv("HY4_SEED"), nullptr, 10) : 1; }
    if (mode == "forktest") return fork_test(m, ids);
    const bool want_counts = hy4::env_b("HY4_ROUTE_HIST",false);
    // Attribute work on exactly the rows used for the route-count
    // measurement. Timed repetitions never enable per-kernel timestamps.
    auto report_ops = [](uint32_t rows, const std::map<std::string,double>& profile) {
      for (const auto& [name,ms] : profile)
        fprintf(stderr,"cost %u %s %.6f\n",rows,name.c_str(),ms);
    };
    auto route_counts = [&](uint32_t rows) {
      const auto* st = static_cast<const uint32_t*>(m.moestat.contents);
      uint32_t experts = 0, routes = 0, groups[5] = {}, shapes[7] = {};
      uint64_t bytes[6] = {};
      for (uint32_t li = 0; li < m.nL; li++) {
        const auto& layer = m.L[li];
        if (layer.dense) continue;
        const uint64_t cost = layer.expert_bytes();
        experts += st[li];
        bytes[0] += cost * st[li];
        if (rows <= hy4::MAXM) continue;
        uint32_t active = 0, sum = 0;
        for (uint32_t i=0; i<m.E; ++i) {
          const uint32_t n = st[m.nL+li*m.E+i];
          if (!n) continue;
          sum += n;
          ++active;
          ++shapes[n <= 4 ? 0 : n <= 8 ? 1 : n<=16 ? 2 : n<=32 ? 3 : n<=64 ? 4 : n<=128 ? 5 : 6];
          for (uint32_t j=0; j<5; ++j) {
            const uint32_t tile = j == 4 ? 128u : 16u*(j+1);
            const uint32_t count = (n + tile-1)/tile;
            groups[j] += count;
            bytes[j+1] += cost*count;
          }
        }
        if (active != st[li] || sum != rows*m.topk) mtl::die("route count mismatch");
        routes += sum;
      }
      fprintf(stderr,"routes %u active %u total %u tiles",rows,experts,routes);
      for (auto g : groups) fprintf(stderr," %u",g);
      fprintf(stderr," bytes");
      for (auto b : bytes) fprintf(stderr," %llu",(unsigned long long)b);
      fprintf(stderr," sizes");
      for (auto t : shapes) fprintf(stderr," %u",t);
      fprintf(stderr,"\n");
    };
    if (mode == "suffix") {
      // Compare the last FP32 row and sixteen subsequent decode rows
      // with the same input evaluated as a single prefill. Rewind over
      // the suffix and those rows before each alternative partition.
      const uint32_t n = argc>4 ? uint32_t(atoi(argv[4])) : 1024;
      if (n < 64 || ids.size() < n+16 || m.MR < n) return 2;
      std::vector<uint32_t> prefix(ids.begin(),ids.begin()+n);
      std::vector<uint32_t> tail(ids.begin()+n,ids.begin()+n+16);
      std::vector<float> next, got;
      m.step(prefix);
      const size_t bytes = size_t(m.vocab)*sizeof(float);
      std::vector<uint8_t> ref(bytes);
      memcpy(ref.data(),m.logits.contents,bytes);
      m.step(tail,nullptr,&next);
      for (uint32_t k : {1u,2u,3u,4u,5u,6u,7u,8u,9u,10u,11u,12u,13u,14u,15u,16u,17u,32u}) {
        if (!m.can_truncate(n-k)) return 3;
        m.truncate(n-k);
        const auto t0 = std::chrono::steady_clock::now();
        m.step({ids.begin()+n-k,ids.begin()+n},nullptr,nullptr,nullptr,
               nullptr,0,nullptr,nullptr,true,false,k<=hy4::MAXM);
        const auto ms = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()*1e3;
        const bool match = !memcmp(ref.data(),m.logits.contents,bytes);
        m.step(tail,nullptr,&got);
        const bool future = got.size()==next.size() && !memcmp(got.data(),next.data(),next.size()*sizeof(float));
        fprintf(stderr,"suffix %u of %u %.3f ms current %d next %d\n",k,n,ms,int(match),int(future));
        if (!match || !future) return 1;
      }
      return 0;
    }
    if (mode == "pfsweep") {
      // Independent fresh prefixes. A profiled warm-up precedes three
      // unprofiled measurements; reset and fingerprinting are excluded.
      const std::string rl = argc > 4 ? argv[4] : "17,48,96,192,256,512,1024";
      for (size_t s=0; s<rl.size();) {
        const size_t end=std::min(rl.size(),rl.find(',',s));
        const uint32_t count=uint32_t(atoi(rl.substr(s,end-s).c_str()));
        if (count <= hy4::MAXM || count > m.MR || count > ids.size())
          mtl::die("pfsweep: input must fit in a single prefill chunk");
        s=end+1;
        std::vector<uint32_t> rows(ids.begin(),ids.begin()+count);
        std::map<std::string,double> pr;
        uint64_t ref=0;
        double elapsed[3]={};
        for (int rep=-1;rep<3;++rep) {
          m.reset();
          const auto t0=std::chrono::steady_clock::now();
          double gpu=0;
          if (want_counts && rep<0) m.moe_probe = 16;
          m.step(rows,&gpu,nullptr,rep<0?&pr:nullptr);
          if (want_counts && rep<0) {
            route_counts(count);
            report_ops(count,pr);
            m.moe_probe = 0;
          }
          const double dt=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()*1e3;
          const auto* p=static_cast<const unsigned char*>(m.logits.contents);
          uint64_t hash=14695981039346656037ull;
          for (size_t j=0;j<m.vocab*sizeof(float);++j) { hash^=p[j]; hash*=1099511628211ull; }
          if (rep<0) ref=hash;
          else {
            if (hash!=ref) mtl::die("pfsweep: repeated logits differ");
            elapsed[rep]=dt;
          }
        }
        std::sort(elapsed,elapsed+3);
        fprintf(stderr,"pfsweep %u rows wall %.3f %.3f %.3f gu %.3f dn %.3f attn %.3f logits %016llx\n",
                count,elapsed[0],elapsed[1],elapsed[2],pr["mm.moe_gu"],pr["mm.moe_dn"],pr["attn"],
                (unsigned long long)ref);
      }
      return 0;
    }
    if (mode == "bench") {
      // dankattn-hy4 <pack> bench <ids.bin> [rows,...]: prefill the prompt in MR-row chunks (GPU tok/s), then the
      // mean GPU and wall ms of an R-row step after it (verify-sized steps, truncated back), 3 warm + 10 timed
      double pms;
      std::vector<uint32_t> pre(ids.begin(), ids.end() - 16);
      auto w0 = std::chrono::steady_clock::now();
      prefill(m, pre, &pms);
      const double pw = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() * 1e3;
      fprintf(stderr, "bench: prefill %zu tok: GPU %.0f ms (%.0f tok/s), wall %.0f ms (%.0f tok/s)\n", pre.size(), pms,
              pre.size() / (pms / 1e3), pw, pre.size() / (pw / 1e3));
      std::string rl = argc > 4 ? argv[4] : "1,4,6";
      const uint32_t p = m.pos;
      for (size_t s = 0; s < rl.size();) {
        size_t e = rl.find(',', s);
        if (e == std::string::npos) e = rl.size();
        const uint32_t R = atoi(rl.substr(s, e - s).c_str());
        s = e + 1;
        std::vector<uint32_t> rows(ids.end() - 16, ids.end() - 16 + R);
        if (want_counts) {
          m.moe_probe = 16;
          m.step(rows);
          route_counts(R);
          m.truncate(p);
          m.moe_probe = 0;
          std::map<std::string,double> pr;
          double prof_ms=0.;
          m.step(rows,&prof_ms,nullptr,&pr);
          report_ops(R,pr);
          m.truncate(p);
        }
        for (int w = 0; w < 3; w++) { m.step(rows); m.truncate(p); }
        double g = 0, gt = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (int w = 0; w < 10; w++) { m.step(rows, &g); gt += g; m.truncate(p); }
        const double wt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
        fprintf(stderr, "bench: %u rows at %u: GPU %.2f ms, wall %.2f ms\n", R, p, gt / 10, wt / 10);
      }
      return 0;
    }
    if (mode == "score" || mode == "score-batch") {
      // Independent chunks share the model load, never their sequence state.
      for (int a = 3; a < (mode == "score" ? 5 : argc); a += 2) {
        if (a > 3) {
          m.reset();
          ids = read_ids(argv[a]);
        }
        if (ids.empty() || ids.size() > m.cap) mtl::die("score: invalid chunk length");
        // HY4_SCORE_PREFILL=N: positions < N go through the prefill path (MR-row chunks); their logits are
        // written as zeros, so the file keeps one row per position
        const size_t np = getenv("HY4_SCORE_PREFILL") ? std::min<size_t>(atoi(getenv("HY4_SCORE_PREFILL")), ids.size()) / 16 * 16 : 0;
        std::vector<float> lg;
        const auto res = dankattn::cli::run_score(
            argv[a+1], ids, size_t(m.vocab), np, hy4::MAXM,
            [&](size_t npre, double*) {
              prefill(m, std::vector<uint32_t>(ids.begin(), ids.begin() + npre), nullptr);
            },
            [&](const std::vector<uint32_t>& c, double* ms, const float** out_p, size_t* out_n) {
              m.step(c, ms, &lg);
              *out_p = lg.data();
              *out_n = lg.size();
            });
        fprintf(stderr, "scored %zu tokens, GPU %.1f ms, logits hash %016llx\n",
                ids.size(), res.gpu_ms, (unsigned long long)res.hash);
      }
    } else if (mode == "gen") {
      const uint32_t n = argc > 4 ? atoi(argv[4]) : 64;
      double pms;
      std::vector<uint32_t> pre(ids.begin(), ids.end() - 1);
      prefill(m, pre, &pms);
      uint32_t t = ids.back();
      std::vector<uint32_t> out;
      double dms = 0;
      auto w0 = std::chrono::steady_clock::now();
      for (uint32_t i = 0; i < n; i++) {
        double g;
        t = m.step({t}, &g)[0];
        dms += g;
        out.push_back(t);
        if (t == m.eos) break;
      }
      const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() * 1e3;
      fprintf(stderr, "prefill %zu tok %.0f ms GPU (%.0f tok/s); decode %zu tok %.2f ms/tok GPU, %.2f ms/tok wall (%.1f tok/s wall)\n",
              pre.size(), pms, pre.size() / (pms / 1e3), out.size(), dms / out.size(), wall / out.size(), out.size() / (wall / 1e3));
      for (auto x : out) printf("%u ", x);
      printf("\n");
    } else if (mode == "prof") {
      prefill(m, ids, nullptr);
      std::map<std::string, double> pr;
      // HY4_PROF_ROWS rows per profiled step (a verify step), default 1
      const uint32_t R = getenv("HY4_PROF_ROWS") ? atoi(getenv("HY4_PROF_ROWS")) : 1;
      const std::vector<uint32_t> rows(ids.end() - R, ids.end());
      const uint32_t p = m.pos;
      for (int w = 0; w < 3; w++) { m.step(rows); m.truncate(p); }
      double g;
      m.step(rows, &g, nullptr, &pr);
      std::vector<std::pair<double, std::string>> v;
      double tot = 0;
      for (auto& [k, ms] : pr) { v.push_back({ms, k}); tot += ms; }
      std::sort(v.rbegin(), v.rend());
      for (auto& [ms, k] : v) fprintf(stderr, "%-16s %8.3f ms  %5.1f%%\n", k.c_str(), ms, 100 * ms / tot);
      fprintf(stderr, "sum of ops %.3f ms (profiled step)\n", tot);
    } else if (mode == "opgap") {
      // dankattn-hy4 <pack> opgap <ids.bin> [rows,...] [rounds]: every op of a verify step, ranked by what removing it
      // saves (unprofiled GPU ms, interleaved with the base). At 1 row the cost is value-independent (always 16
      // experts / layer); at more rows a skip perturbs routing, so the delta is also given corrected for the change in
      // routed experts at the measured MoE slope (gu + dn = 3.95 us per expert per layer, 2026-11-28).
      std::vector<uint32_t> pre(ids.begin(), ids.end() - 16);
      prefill(m, pre, nullptr);
      const std::string rl = argc > 4 ? argv[4] : "1,8";
      const int rounds = argc > 5 ? atoi(argv[5]) : 4;
      const uint32_t p = m.pos;
      for (size_t s = 0; s < rl.size();) {
        size_t e = rl.find(',', s);
        if (e == std::string::npos) e = rl.size();
        const uint32_t R = atoi(rl.substr(s, e - s).c_str());
        s = e + 1;
        const std::vector<uint32_t> rows(ids.end() - 16, ids.end() - 16 + R);
        std::map<std::string, double> pr;
        double g0 = 0;
        m.step(rows, &g0, nullptr, &pr);
        m.truncate(p);
        {
          const uint64_t c0 = hy4::ops_encoded();
          m.step(rows);
          m.truncate(p);
          fprintf(stderr, "opgap rows %u ops encoded per step %llu\n", R, (unsigned long long)(hy4::ops_encoded() - c0));
        }
        if (dankattn::audit::on()) {
          dankattn::audit::log().clear();
          dankattn::audit::recording() = true;
          m.step(rows);
          dankattn::audit::recording() = false;
          m.truncate(p);
          dankattn::audit::report(stderr, ("rows " + std::to_string(R)).c_str());
        }
        if (rounds == 0) continue;  // counts only
        std::vector<std::string> ops{""};
        for (auto& [k, ms] : pr) if (k.rfind("probe.", 0) != 0) ops.push_back(k);
        m.moe_probe = 16;
        auto experts = [&]() { double t = 0; const uint32_t* st = (const uint32_t*)m.moestat.contents;
                               for (uint32_t li = 0; li < m.nL; li++) if (!m.L[li].dense) t += st[li]; return t; };
        std::vector<std::vector<double>> smp(ops.size());
        std::vector<double> ex(ops.size(), 0);
        for (int r = -1; r < rounds; r++)
          for (size_t j = 0; j < ops.size(); j++) {
            const size_t c = (r & 1) ? ops.size() - 1 - j : j;
            hy4::skip_override() = ops[c].empty() ? std::string() : "," + ops[c] + ",";
            for (int k = 0; k < 2; k++) {
              double g = 0;
              memset(m.moestat.contents, 0, m.moestat.length);
              m.step(rows, &g);
              m.truncate(p);
              if (r >= 0) { smp[c].push_back(g); ex[c] += experts(); }
            }
          }
        hy4::skip_override().clear();
        m.moe_probe = 0;
        auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        const double b = med(smp[0]), eb = ex[0] / smp[0].size();
        fprintf(stderr, "opgap rows %u base %.3f ms GPU, %.0f routed experts summed over layers\n", R, b, eb);
        std::vector<std::tuple<double, double, double, double, std::string>> v;
        for (size_t c = 1; c < ops.size(); c++) {
          const double d = b - med(smp[c]), de = ex[c] / smp[c].size() - eb, corr = d + 3.95e-3 * de;
          v.push_back({corr, d, de, pr[ops[c]], ops[c]});
        }
        std::sort(v.rbegin(), v.rend());
        double tot = 0;
        for (auto& [corr, d, de, pms, name] : v) {
          tot += corr;
          fprintf(stderr, "opgap rows %u %-16s saves %7.3f ms (raw %7.3f, routed experts %+6.0f)  profiled %6.3f ms\n", R,
                  name.c_str(), corr, d, de, pms);
        }
        fprintf(stderr, "opgap rows %u sum of savings %.3f ms of %.3f\n", R, tot, b);
      }
    } else if (mode == "moegap") {
      // dankattn-hy4 <pack> moegap <ids.bin> [rows,...] [rounds]: MoE gap probe (Model::moe_probe). Per row count:
      // routed experts per layer, then unprofiled GPU ms of a verify step with a duplicate gu / dn encoded before
      // the real one (cold = another layer's weights, hot = the same, nop = same grid, nslots 0), interleaved.
      std::vector<uint32_t> pre(ids.begin(), ids.end() - 16);
      prefill(m, pre, nullptr);
      const std::string rl = argc > 4 ? argv[4] : "1,2,4,8,16";
      const int rounds = argc > 5 ? atoi(argv[5]) : 6;
      const uint32_t p = m.pos;
      const std::vector<std::pair<const char*, uint32_t>> cf = {
          {"base", 0}, {"gu.cold", 1 | 4}, {"gu.hot", 1}, {"gu.nop", 1 | 8}, {"dn.cold", 2 | 4},
          {"dn.hot", 2}, {"dn.nop", 2 | 8}, {"gudn.cold", 3 | 4}, {"gudn.conc", 131072 | 4}, {"gudn.nop", 3 | 8},
          {"route", 64}, {"route.topk", 2048}, {"route.lat", 4096}, {"route.sact", 8192}, {"route.frags", 16384}, {"route.stage1", 32768}, {"route.stage2", 65536}, {"plan", 128}, {"combine", 256}, {"moe_in", 512}, {"moe_out", 1024}, {"hcfin", 1u << 18}};
      // HY4_MOEGAP_CF="base,gu.cold,...": run only these configs (base always first)
      std::vector<std::pair<const char*, uint32_t>> cfs;
      const std::string cfsel = getenv("HY4_MOEGAP_CF") ? "," + std::string(getenv("HY4_MOEGAP_CF")) + "," : "";
      for (auto& c : cf)
        if (cfsel.empty() || c.second == 0 || cfsel.find("," + std::string(c.first) + ",") != std::string::npos) cfs.push_back(c);
      for (size_t s = 0; s < rl.size();) {
        size_t e = rl.find(',', s);
        if (e == std::string::npos) e = rl.size();
        const uint32_t R = atoi(rl.substr(s, e - s).c_str());
        s = e + 1;
        const std::vector<uint32_t> rows(ids.end() - 16, ids.end() - 16 + R);
        m.moe_probe = 16;
        std::vector<float> lg;
        const std::vector<uint32_t> ref = m.step(rows, nullptr, &lg);
        m.truncate(p);
        uint64_t lh = 1469598103934665603ull;
        for (unsigned char c : std::string((const char*)lg.data(), lg.size() * sizeof(float))) { lh ^= c; lh *= 1099511628211ull; }
        fprintf(stderr, "moegap rows %u logits hash %016llx (%zu floats)\n", R, (unsigned long long)lh, lg.size());
        const uint32_t* st = (const uint32_t*)m.moestat.contents;
        uint32_t mn = ~0u, mx = 0, nmoe = 0;
        double sum = 0;
        std::string per;
        for (uint32_t li = 0; li < m.nL; li++) {
          if (m.L[li].dense) continue;
          mn = std::min(mn, st[li]); mx = std::max(mx, st[li]); sum += st[li]; nmoe++;
          per += " " + std::to_string(st[li]);
        }
        fprintf(stderr, "moegap rows %u: routed experts per layer mean %.1f min %u max %u over %u MoE layers (sum %.0f):%s\n",
                R, sum / nmoe, mn, mx, nmoe, sum, per.c_str());
        std::vector<std::vector<double>> smp(cfs.size());
        bool same = true;
        for (int r = -1; r < rounds; r++)
          for (size_t j = 0; j < cfs.size(); j++) {
            const size_t c = (r & 1) ? cfs.size() - 1 - j : j;
            m.moe_probe = cfs[c].second;
            for (int k = 0; k < 3; k++) {
              double g = 0;
              const std::vector<uint32_t> t = m.step(rows, &g);
              m.truncate(p);
              if (t != ref) same = false;
              if (r >= 0) smp[c].push_back(g);
            }
          }
        m.moe_probe = 0;
        auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        const double b = med(smp[0]);
        for (size_t c = 0; c < cfs.size(); c++) {
          const double md = med(smp[c]), lo = *std::min_element(smp[c].begin(), smp[c].end());
          fprintf(stderr, "moegap rows %u %-10s med %7.3f ms  min %7.3f  delta %+7.3f ms  (%+.1f us/MoE layer)\n", R,
                  cfs[c].first, md, lo, md - b, 1e3 * (md - b) / nmoe);
        }
        fprintf(stderr, "moegap rows %u tokens %s\n", R, same ? "identical under every probe" : "DIFFER");
      }
    } else if (mode == "spec") {
      // DFly2 speculation vs plain greedy decoding from the same prompt: tokens must be identical
      const uint32_t n = argc > 4 ? atoi(argv[4]) : 128;
      // reference: the same prefill (the whole prompt in MR-row chunks), then plain decoding
      std::vector<uint32_t> ref;
      uint32_t t = 0;
      for (size_t i = 0, step; i < ids.size(); i += step) {
        step = hy4::prefill_count(ids.size(), ids.size() - i, m.MR);
        if (i + step < ids.size()) m.next_hint.assign(ids.begin() + i + step, ids.begin() + std::min(ids.size(), i + step + m.MR));
        t = m.step(std::vector<uint32_t>(ids.begin() + i, ids.begin() + std::min(ids.size(), i + step))).back();
      }
      double plain = 0;
      ref.push_back(t);
      for (uint32_t i = 1; i < n; i++) { double g; t = m.step({t}, &g)[0]; plain += g; ref.push_back(t); }
      m.reset();
      // prefill the whole prompt; its last chunk leaves the source row for the first draft
      uint32_t b = 0, sx = 0, ss = 0;
      for (size_t i = 0, step; i < ids.size(); i += step) {
        step = hy4::prefill_count(ids.size(), ids.size() - i, m.MR);
        std::vector<uint32_t> c(ids.begin() + i, ids.begin() + std::min(ids.size(), i + step));
        if (i + step < ids.size()) m.next_hint.assign(ids.begin() + i + step, ids.begin() + std::min(ids.size(), i + step + m.MR));
        auto o = m.step(c);
        b = o.back();
        sx = ss = c.size() > hy4::MAXM ? 0 : uint32_t(c.size()) - 1;
      }
      std::vector<uint32_t> out;
      hy4spec::Spec sp;
      sp.begin(m);
      const double ew0 = m.eng_wait_ms, er0 = m.eng_rest_ms;
      auto t0 = std::chrono::steady_clock::now();
      // per-round wall minus GPU: the host's share of each round; the worst rounds are printed below
      struct RoundT { double at, wall, host, eng; uint32_t i; hy4::Model::StepLat v, d; };
      std::vector<RoundT> rt;
      while (out.size() < n) {
        const auto r0 = std::chrono::steady_clock::now();
        const double g0 = sp.st.draft_ms + sp.st.verify_ms, e0 = m.eng_wait_ms;
        sp.round(m, b, sx, ss, out, [&](uint32_t t) { return t == m.eos; },
                 nullptr, n - uint32_t(out.size()));
        const auto r1 = std::chrono::steady_clock::now();
        const double w = std::chrono::duration<double>(r1 - r0).count() * 1e3;
        rt.push_back({std::chrono::duration<double>(r0 - t0).count() * 1e3, w, w - (sp.st.draft_ms + sp.st.verify_ms - g0),
                      m.eng_wait_ms - e0, uint32_t(rt.size()), m.last_lat, m.last_dlat});
      }
      const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
      {
        std::vector<RoundT> s = rt;
        std::sort(s.begin(), s.end(), [](const RoundT& a, const RoundT& b) { return a.host > b.host; });
        std::vector<double> h;
        for (auto& r : rt) h.push_back(r.host);
        std::sort(h.begin(), h.end());
        auto med = [&](auto f) { std::vector<double> v; for (auto& r : rt) v.push_back(f(r)); std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        fprintf(stderr, "spec: verify median enc %.2f/%.2f queue %.2f wake %.2f ms\n", med([](const RoundT& r) { return r.v.first_commit; }),
                med([](const RoundT& r) { return r.v.last_commit; }), med([](const RoundT& r) { return r.v.queue; }),
                med([](const RoundT& r) { return r.v.wake; }));
        fprintf(stderr, "spec: host ms / round median %.2f p90 %.2f max %.2f; worst:", h[h.size() / 2], h[h.size() * 9 / 10], h.back());
        for (size_t k = 0; k < std::min<size_t>(5, s.size()); k++)
          fprintf(stderr, " #%u@%.0fms host %.1f (wall %.1f, eng %.1f; verify enc %.1f/%.1f queue %.1f wake %.1f; draft enc %.1f queue %.1f wake %.1f)",
                  s[k].i, s[k].at, s[k].host, s[k].wall, s[k].eng, s[k].v.first_commit, s[k].v.last_commit, s[k].v.queue, s[k].v.wake,
                  s[k].d.first_commit, s[k].d.queue, s[k].d.wake);
        fprintf(stderr, "\n");
      }
      const auto& st = sp.st;
      const uint32_t rounds = st.rounds, acc = st.accepted;
      fprintf(stderr, "spec: engram wait %.2f ms / round (%.2f of it before the second Engram layer)\n", (m.eng_wait_ms - ew0) / rounds,
              (m.eng_rest_ms - er0) / rounds);
      fprintf(stderr, "spec: lookup %s: %.2f rows / round, %u drafter calls, %u lookup-only rounds, lookup proposed %u, tested %u, accepted %u\n",
              sp.on ? "on" : "off", double(st.rows) / rounds, st.drafts, st.lk_only, st.lk_proposed, st.lk_tested, st.lk_accepted);
      // both start with the prompt's next token
      size_t same = 0;
      while (same < out.size() && same < ref.size() && out[same] == ref[same]) same++;
      fprintf(stderr, "spec: %u rounds, %.2f drafts accepted / round (%.2f tokens / round); draft %.2f ms, verify %.2f ms per round; "
              "%.1f tok/s wall vs plain %.1f tok/s (GPU); %zu / %zu tokens match plain greedy\n",
              rounds, double(acc) / rounds, double(acc + rounds) / rounds, st.draft_ms / rounds, st.verify_ms / rounds,
              (acc + rounds) / (wall / 1e3), (n - 1) / (plain / 1e3), same, std::min<size_t>(ref.size(), out.size()));
      fprintf(stderr, "spec: tol %.3f, near-tie substitutions %u (cumulative incl. reference pass: 0 there, plain steps are 1 row)\n",
              hy4::cfg().tol, m.tol_subs());
      if (const char* so = getenv("HY4_SPEC_OUT")) {  // EXPERIMENT: both token streams for side-by-side text
        if (FILE* f = fopen(so, "a")) {
          fprintf(f, "{\"tol\": %.3f, \"subs\": %u, \"ref\": [", hy4::cfg().tol, m.tol_subs());
          for (size_t i = 0; i < ref.size(); i++) fprintf(f, "%s%u", i ? "," : "", ref[i]);
          fprintf(f, "], \"out\": [");
          for (size_t i = 0; i < out.size(); i++) fprintf(f, "%s%u", i ? "," : "", out[i]);
          fprintf(f, "]}\n");
          fclose(f);
        }
      }
      fprintf(stderr, "spec: wall %.2f ms / round (other %.2f); all-candidates-accepted %u rounds; accepted hist", wall / rounds,
              wall / rounds - (st.draft_ms + st.verify_ms) / rounds, st.full);
      for (uint32_t i = 0; i <= hy4::MAXM; i++) fprintf(stderr, " %u", st.acc_hist[i]);
      fprintf(stderr, "; candidates hist");
      for (uint32_t i = 0; i <= hy4::MAXM; i++) fprintf(stderr, " %u", st.cand_hist[i]);
      fprintf(stderr, "\n");
    } else if (mode == "dtest") {
      // drafts after the prompt and a given anchor token (default: the model's own next token)
      uint32_t b = 0, sx = 0, ss = 0;
      for (size_t i = 0; i < ids.size(); i += m.MR) {
        std::vector<uint32_t> c(ids.begin() + i, ids.begin() + std::min(ids.size(), i + m.MR));
        b = m.step(c).back();
        sx = ss = c.size() > hy4::MAXM ? 0 : uint32_t(c.size()) - 1;
      }
      const uint32_t anchor = argc > 4 ? atoi(argv[4]) : b;
      auto d = m.draft(anchor, sx, ss);
      fprintf(stderr, "dtest: model's next %u, anchor %u, drafts", b, anchor);
      for (auto t : d) fprintf(stderr, " %u", t);
      fprintf(stderr, "\n");
    } else if (mode == "dprof") {
      // per-op GPU ms of one draft call after the prompt
      uint32_t b = 0, sx = 0, ss = 0;
      for (size_t i = 0; i < ids.size(); i += m.MR) {
        std::vector<uint32_t> c(ids.begin() + i, ids.begin() + std::min(ids.size(), i + m.MR));
        b = m.step(c).back();
        sx = ss = c.size() > hy4::MAXM ? 0 : uint32_t(c.size()) - 1;
      }
      for (int w = 0; w < 3; w++) m.draft(b, sx, ss);
      double g = 0;
      std::map<std::string, double> pr;
      m.draft(b, sx, ss, &g, &pr);
      double g2 = 0;
      for (int w = 0; w < 10; w++) { double x; m.draft(b, sx, ss, &x); g2 += x; }
      std::vector<std::pair<double, std::string>> v;
      double tot = 0;
      for (auto& [k, ms] : pr) { v.push_back({ms, k}); tot += ms; }
      std::sort(v.rbegin(), v.rend());
      for (auto& [ms, k] : v) fprintf(stderr, "%-16s %8.3f ms  %5.1f%%\n", k.c_str(), ms, 100 * ms / tot);
      fprintf(stderr, "draft: sum of ops %.3f ms (profiled), unprofiled GPU %.3f ms\n", tot, g2 / 10);
    } else if (mode == "pprof") {
      // per-op GPU ms of the last MR-row prefill chunk of the prompt
      const size_t n = ids.size() / m.MR * m.MR;
      std::vector<uint32_t> pre(ids.begin(), ids.begin() + n - m.MR), last(ids.begin() + n - m.MR, ids.begin() + n);
      prefill(m, pre, nullptr);
      std::map<std::string, double> pr;
      double g;
      m.step(last, &g, nullptr, &pr);
      std::vector<std::pair<double, std::string>> v;
      double tot = 0;
      for (auto& [k, ms] : pr) { v.push_back({ms, k}); tot += ms; }
      std::sort(v.rbegin(), v.rend());
      for (auto& [ms, k] : v) fprintf(stderr, "%-16s %8.3f ms  %5.1f%%\n", k.c_str(), ms, 100 * ms / tot);
      fprintf(stderr, "chunk of %u rows at %zu: sum of ops %.2f ms\n", m.MR, pre.size(), tot);
    } else if (mode == "ptest") {
      // prefill in MR-row chunks (mmp / mmpg, one attention split) vs 16-row steps: next-step logits
      std::vector<uint32_t> pre(ids.begin(), ids.end() - 1);
      std::vector<float> a, b;
      double ta, tb;
      prefill(m, pre, &ta);
      m.step({ids.back()}, nullptr, &a);
      m.reset();
      prefill(m, pre, &tb, hy4::MAXM);
      m.step({ids.back()}, nullptr, &b);
      double mx = 0, ref = 0;
      size_t ia = 0, ib = 0;
      for (size_t i = 0; i < a.size(); i++) {
        mx = std::max(mx, (double)std::fabs(a[i] - b[i])); ref = std::max(ref, (double)std::fabs(b[i]));
        if (a[i] > a[ia]) ia = i;
        if (b[i] > b[ib]) ib = i;
      }
      fprintf(stderr, "ptest: %zu tokens, chunked %.0f ms vs 16-row %.0f ms; next-token logits max |diff| %.3g (max |logit| %.3g), argmax %zu / %zu\n",
              pre.size(), ta, tb, mx, ref, ia, ib);
    } else if (mode == "ctest") {
      // prefix-cache file round trip: logits of 16-row steps after a restore (at the saved length, and after a
      // truncation 300 tokens below it) == the same steps on the live state; bit for bit
      const size_t n = ids.size() - 16;
      std::vector<uint32_t> pre(ids.begin(), ids.begin() + n), tail(ids.end() - 16, ids.end());
      prefill(m, pre, nullptr);
      const char* path = "/tmp/hy4-ctest.hy4p";
      double sms = 0, lms = 0;
      if (!m.save_prefix(path, &sms)) { fprintf(stderr, "ctest: save failed\n"); return 1; }
      const uint32_t p = m.pos, back = std::min<uint32_t>(p, 300);
      std::vector<float> a, b, a2, b2;
      m.step(tail, nullptr, &a);
      m.truncate(p - back);
      m.step(tail, nullptr, &a2);
      m.reset();
      for (auto& l : m.L) {  // no stale rows can help
        for (id<MTLBuffer> b : {l.lat, l.tokring}) if (b) memset(b.contents, 0x5A, b.length);
        if (!m.bk_slab && l.bk) memset(l.bk.contents, 0x5A, l.bk.length);
      }
      for (auto& chunks : m.bk_chunks)
        for (id<MTLBuffer> b : chunks) if (b) memset(b.contents, 0x5A, b.length);
      if (m.load_prefix(path, &lms) != p) { fprintf(stderr, "ctest: load failed\n"); return 1; }
      m.step(tail, nullptr, &b);
      m.truncate(p - back);
      m.step(tail, nullptr, &b2);
      size_t d1 = 0, d2 = 0;
      for (size_t i = 0; i < a.size(); i++) d1 += a[i] != b[i];
      for (size_t i = 0; i < a2.size(); i++) d2 += a2[i] != b2[i];
      fprintf(stderr, "ctest: %u tokens, save %.0f ms, load %.0f ms (floor %u); differing logits at the length %zu, %u below it %zu (%s)\n", p,
              sms, lms, m.ring_floor, d1, back, d2, d1 + d2 ? "FAIL" : "bit-identical");
      unlink(path);
      return d1 + d2 ? 1 : 0;
    } else if (mode == "ntest") {
      // multi-lane bit-identity test: K lanes with distinct prompts & lengths (spanning < dense_max and > dense_max),
      // running both 1-row/lane decode and multi-row joint-verify steps vs single-lane m.step()
      const uint32_t K = argc > 4 ? std::min<uint32_t>(hy4::MAXM, atoi(argv[4])) : 4;
      for (uint32_t k = 1; k < K; k++) m.add_slot(cap);
      std::vector<uint32_t> p0(K);
      std::vector<std::vector<uint32_t>> tails(K);
      const size_t ntail = 4;
      for (uint32_t k = 0; k < K; k++) {
        m.use_slot(int(k));
        // vary length across lanes (some > 2048 sparse, some < 2048 dense) and rotate tokens
        const size_t base = ids.size() > ntail + 64 ? ids.size() - ntail : ids.size() / 2;
        const size_t len = (k % 2 == 0) ? (base - (k * 37) % std::min<size_t>(base / 4, 200))
                                        : std::min<size_t>(base, 500 + k * 211);
        std::vector<uint32_t> pre(ids.begin(), ids.begin() + len);
        if (k > 0 && pre.size() > 8) pre[0] = ids[(k * 13) % ids.size()];
        prefill(m, pre, nullptr);
        p0[k] = m.pos;
        tails[k].assign(ids.end() - ntail, ids.end());
        if (k > 0) std::rotate(tails[k].begin(), tails[k].begin() + (k % ntail), tails[k].end());
      }
      // 1) 1 token per lane (4 steps, mixed greedy & sampled)
      std::vector<std::vector<float>> lg_lane(K);
      std::vector<std::vector<uint32_t>> tok_lane(K);
      for (size_t s = 0; s < ntail; s++) {
        std::vector<hy4::Model::LaneBatch> bs;
        for (uint32_t k = 0; k < K; k++) {
          hy4::Model::LaneBatch b;
          b.slot = int(k);
          b.toks = {tails[k][s]};
          b.temp = (k % 2 == 1) ? 0.9f : 0.0f;
          b.min_p = 0.02f;
          b.top_p = (k % 3 == 1) ? 0.85f : 1.0f;
          b.top_k = (k % 3 == 2) ? 40u : 0u;
          b.seed = 100 + k;
          bs.push_back(std::move(b));
        }
        std::vector<float> lg;
        auto out = m.step_lanes(bs, nullptr, &lg);
        for (uint32_t k = 0; k < K; k++) {
          tok_lane[k].push_back(out[k]);
          lg_lane[k].insert(lg_lane[k].end(), lg.begin() + size_t(k) * m.vocab, lg.begin() + size_t(k + 1) * m.vocab);
        }
      }
      size_t diff_lg = 0, diff_tok = 0;
      for (uint32_t k = 0; k < K; k++) {
        m.use_slot(int(k));
        m.truncate(p0[k]);
        m.temp = (k % 2 == 1) ? 0.9f : 0.0f;
        m.min_p = 0.02f;
        m.top_p = (k % 3 == 1) ? 0.85f : 1.0f;
        m.top_k = (k % 3 == 2) ? 40u : 0u;
        m.seed = 100 + k;
        std::vector<float> ref_lg, one;
        for (size_t s = 0; s < ntail; s++) {
          auto o = m.step({tails[k][s]}, nullptr, &one);
          diff_tok += (o[0] != tok_lane[k][s]);
          ref_lg.insert(ref_lg.end(), one.begin(), one.end());
        }
        for (size_t i = 0; i < ref_lg.size(); i++) diff_lg += (ref_lg[i] != lg_lane[k][i]);
        m.truncate(p0[k]);
      }
      // 2) multi-row joint verify (up to 16 total rows across K lanes)
      size_t diff_jlg = 0;
      {
        const uint32_t per = std::max<uint32_t>(1, std::min<uint32_t>(ntail, hy4::MAXM / K));
        std::vector<hy4::Model::LaneBatch> bs;
        for (uint32_t k = 0; k < K; k++) {
          hy4::Model::LaneBatch b;
          b.slot = int(k);
          b.toks.assign(tails[k].begin(), tails[k].begin() + per);
          bs.push_back(std::move(b));
        }
        std::vector<float> jlg;
        m.step_lanes(bs, nullptr, &jlg);
        for (uint32_t k = 0; k < K; k++) {
          m.use_slot(int(k));
          m.truncate(p0[k]);
          m.temp = 0.0f;
          std::vector<float> ref;
          m.step(std::vector<uint32_t>(tails[k].begin(), tails[k].begin() + per), nullptr, &ref);
          const float* got = jlg.data() + size_t(k) * per * m.vocab;
          for (size_t i = 0; i < ref.size(); i++) diff_jlg += (ref[i] != got[i]);
        }
      }
      fprintf(stderr, "ntest: %u lanes (1-row x %zu + joint %u-row/lane): %zu diff logits, %zu diff tokens, %zu diff joint logits (%s)\n",
              K, ntail, std::max<uint32_t>(1, std::min<uint32_t>(ntail, hy4::MAXM / K)), diff_lg, diff_tok, diff_jlg,
              (diff_lg + diff_tok + diff_jlg) ? "FAIL" : "bit-identical");
      return (diff_lg + diff_tok + diff_jlg) ? 1 : 0;
    } else if (mode == "jtest") {
      // joint speculation: jtest <ids.bin> <n> [more ids.bin ...], one lane per prompt (HY4_TEMP: lane k samples
      // with seed + k). Each lane's n tokens from joint rounds must equal the lane decoded alone (plain one-row
      // steps); wall tok/s against plain one-row lane steps over the same lanes. HY4_JS_ROWS: the row budget.
      const uint32_t n = argc > 4 ? atoi(argv[4]) : 200;
      std::vector<std::vector<uint32_t>> P{ids};
      for (int i = 5; i < argc; i++) P.push_back(read_ids(argv[i]));
      const uint32_t K = std::min<uint32_t>(hy4::MAXM, uint32_t(P.size()));
      const uint32_t rows = hy4::cfg().js_rows;
      for (uint32_t k = 1; k < K; k++) m.add_slot(cap);
      const float temp = m.temp;
      const uint64_t seed = m.seed;
      std::vector<hy4::Model::LaneBatch> samp(K);
      for (uint32_t k = 0; k < K; k++) { samp[k].temp = temp; samp[k].min_p = m.default_min_p; samp[k].seed = seed + k; }
      auto use = [&](uint32_t k) {
        m.use_slot(int(k));
        m.temp = samp[k].temp; m.min_p = samp[k].min_p; m.top_p = 1.0f; m.top_k = 0; m.seed = samp[k].seed;
      };
      std::vector<uint32_t> p0(K), first(K);
      std::vector<std::vector<uint32_t>> ref(K);
      for (uint32_t k = 0; k < K; k++) {
        use(k);
        uint32_t t = 0;
        for (size_t i = 0; i < P[k].size(); i += m.MR) {
          if (i + m.MR < P[k].size()) m.next_hint.assign(P[k].begin() + i + m.MR, P[k].begin() + std::min(P[k].size(), i + 2 * m.MR));
          t = m.step(std::vector<uint32_t>(P[k].begin() + i, P[k].begin() + std::min(P[k].size(), i + m.MR))).back();
        }
        p0[k] = m.pos;
        first[k] = t;
        ref[k].push_back(t);
        for (uint32_t i = 1; i < n; i++) { t = m.step({t})[0]; ref[k].push_back(t); }
      }
      // joint rounds (the lanes start without drafter sources: the prefills ran one after another)
      hy4spec::Spec sp;
      std::vector<hy4spec::Lane> ln(K);
      std::vector<std::vector<uint32_t>> got(K);
      for (uint32_t k = 0; k < K; k++) {
        use(k);
        m.truncate(p0[k]);
        sp.begin(m);
        ln[k].slot = int(k);
        ln[k].b = first[k];
        ln[k].samp = samp[k];
        ln[k].is_stop = [&m](uint32_t t) { return t == m.eos; };
      }
      uint32_t jrounds = 0;
      double jgpu = 0;
      auto t0 = std::chrono::steady_clock::now();
      for (;;) {
        std::vector<hy4spec::Lane*> lp;
        for (uint32_t k = 0; k < K; k++) if (got[k].size() < n) lp.push_back(&ln[k]);
        if (lp.empty()) break;
        double g = 0;
        sp.joint(m, lp, rows, &g);
        jgpu += g;
        jrounds++;
        for (uint32_t k = 0; k < K; k++)
          if (got[k].size() < n) got[k].insert(got[k].end(), ln[k].out.begin(), ln[k].out.end());
      }
      const double jwall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
      size_t jdiff = 0, jtok = 0;
      for (uint32_t k = 0; k < K; k++) {
        got[k].resize(std::min<size_t>(got[k].size(), n));
        for (uint32_t i = 0; i < n; i++) jdiff += i >= got[k].size() || got[k][i] != ref[k][i];
        jtok += got[k].size();
      }
      // plain one-row lane steps from the same states
      for (uint32_t k = 0; k < K; k++) { use(k); m.truncate(p0[k]); }
      std::vector<std::vector<uint32_t>> pl(K);
      std::vector<uint32_t> cur(first);
      t0 = std::chrono::steady_clock::now();
      for (uint32_t i = 1; i < n; i++) {
        std::vector<hy4::Model::LaneBatch> bs(samp);
        for (uint32_t k = 0; k < K; k++) { bs[k].slot = int(k); bs[k].toks = {cur[k]}; pl[k].push_back(cur[k]); }
        auto o = m.step_lanes(bs);
        for (uint32_t k = 0; k < K; k++) cur[k] = o[k];
      }
      const double pwall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
      size_t pdiff = 0;
      for (uint32_t k = 0; k < K; k++) {
        pl[k].push_back(cur[k]);
        for (uint32_t i = 0; i < n; i++) pdiff += pl[k][i] != ref[k][i];
        const auto& st = ln[k].st;
        fprintf(stderr, "jtest: lane %u (prompt %zu): %u rounds, %.2f accepted / round, %.2f rows / round, %u drafter calls, %u lookup-only, lookup %u/%u\n",
                k, P[k].size(), st.rounds, double(st.accepted) / std::max(1u, st.rounds), double(st.rows) / std::max(1u, st.rounds), st.drafts,
                st.lk_only, st.lk_accepted, st.lk_tested);
      }
      fprintf(stderr, "jtest: %u lanes, %u tokens each, rows %u, temp %.2f: joint %u rounds, %.1f ms GPU + %.1f ms other / round, %.1f tok/s wall; "
              "plain lanes %.1f tok/s wall (%.2fx); %zu joint / %zu plain tokens differ from single-lane decoding (%s)\n",
              K, n, rows, temp, jrounds, jgpu / jrounds, (jwall - jgpu) / jrounds, jtok / (jwall / 1e3), double(K) * (n - 1) / (pwall / 1e3),
              (jtok / (jwall / 1e3)) / (double(K) * (n - 1) / (pwall / 1e3)), jdiff, pdiff, jdiff + pdiff ? "FAIL" : "exact");
      return jdiff + pdiff ? 1 : 0;
    } else if (mode == "btest") {
      // multi-lane decode throughput benchmark: btest <ids.bin> [lanes,...]
      std::string ll = argc > 4 ? argv[4] : "1,2,4,8,16";
      std::vector<uint32_t> ks;
      uint32_t kmax = 1;
      for (size_t s = 0; s < ll.size();) {
        size_t e = ll.find(',', s);
        if (e == std::string::npos) e = ll.size();
        uint32_t k = std::min<uint32_t>(hy4::MAXM, atoi(ll.substr(s, e - s).c_str()));
        ks.push_back(k); kmax = std::max(kmax, k);
        s = e + 1;
      }
      for (uint32_t k = 1; k < kmax; k++) m.add_slot(cap);
      std::vector<uint32_t> pre(ids.begin(), ids.end() - 16);
      // prefill slot 0 once, then copy its KV/indexer state to slots 1..kmax-1 so setup is instant
      prefill(m, pre, nullptr);
      const uint32_t p = m.pos;
      for (uint32_t k = 1; k < kmax; k++) {
        m.slots_[k].pos = p;
        m.slots_[k].history = m.history;
        for (size_t li = 0; li < m.L.size(); li++) {
          if (m.slots_[k].lat[li]) memcpy(m.slots_[k].lat[li].contents, m.slots_[0].lat[li].contents, m.slots_[0].lat[li].length);
          if (m.slots_[k].tokring[li]) memcpy(m.slots_[k].tokring[li].contents, m.slots_[0].tokring[li].contents, m.slots_[0].tokring[li].length);
          if (m.slots_[k].bk[li]) memcpy(m.slots_[k].bk[li].contents, m.slots_[0].bk[li].contents, m.slots_[0].bk[li].length);
        }
      }
      for (uint32_t K : ks) {
        std::vector<hy4::Model::LaneBatch> bs;
        for (uint32_t k = 0; k < K; k++) bs.push_back({int(k), {ids[ids.size() - 16 + k]}});
        auto reset_lanes = [&] {
          for (uint32_t k = 0; k < K; k++) { m.use_slot(int(k)); m.truncate(p); }
        };
        for (int w = 0; w < 3; w++) { m.step_lanes(bs); reset_lanes(); }
        double gt = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (int w = 0; w < 10; w++) { double g = 0; m.step_lanes(bs, &g); gt += g; reset_lanes(); }
        const double wt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3;
        fprintf(stderr, "btest: %2u lanes at %u: GPU %.2f ms/step (%.1f tok/s), wall %.2f ms/step (%.1f tok/s)\n",
                K, p, gt / 10, K / (gt / 10 / 1e3), wt / 10, K / (wt / 10 / 1e3));
      }
      return 0;
    } else if (mode == "vtest") {
      const size_t n = std::min<size_t>(ids.size(), 16);
      std::vector<uint32_t> pre(ids.begin(), ids.end() - n), tail(ids.end() - n, ids.end());
      prefill(m, pre, nullptr);
      const uint32_t p = m.pos;
      std::vector<float> a, b, one;
      m.step(tail, nullptr, &a);
      m.truncate(p);
      for (auto t : tail) { m.step({t}, nullptr, &one); b.insert(b.end(), one.begin(), one.end()); }
      size_t diff = 0;
      for (size_t i = 0; i < a.size(); i++) diff += a[i] != b[i];
      fprintf(stderr, "vtest: %zu rows, %zu differing logits (%s)\n", n, diff, diff ? "FAIL" : "bit-identical");
      return diff ? 1 : 0;
    }
  }
  return 0;
}
