#include <unistd.h>
// DankAttn Qwen engine CLI (build/dankattn): scoring, generation, exactness tests and serving on a Qwen pack.
//   dankattn <pack> score <ids.bin> <logits_out.f16>   all-position logits (f16) for fidelity checks
//   dankattn <pack> gen <ids.bin> <n>                    prefill in 16-row steps, then greedy decode
//   dankattn <pack> minds <ids.bin> [options]           prefix-shared seeded generation
#include "model.h"
#include "qvision.h"
#include "core/cli.h"
#include "core/runtime.h"
#include <chrono>
#include <memory>
#include <cmath>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <string_view>
#include <thread>

using dankattn::cli::read_ids;

#include "thousand_minds.inc"
#include "serve.inc"

namespace minds_cli {
using namespace dankattn::minds;
constexpr uint32_t max_seeds = 4096;  // Same limit as the OPUS extension.

template<class T>
static T number(const std::string& option, std::string_view s, T minimum = 0, T maximum = T(-1)) {
  T value = 0;
  auto r = std::from_chars(s.data(), s.data() + s.size(), value);
  if (r.ec != std::errc{} || r.ptr != s.data() + s.size() || value < minimum || value > maximum)
    throw std::invalid_argument("invalid " + option + " value '" + std::string(s) + "'");
  return value;
}

static float real(const std::string& option, const char* s) {
  char* end;
  errno = 0;
  const float value = std::strtof(s, &end);
  if (errno || end == s || *end || !std::isfinite(value) || value < 0 || (option != "--temperature" && value > 1))
    throw std::invalid_argument("invalid " + option + " value '" + s + "'");
  return value;
}

static std::vector<uint64_t> read_seeds(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::invalid_argument("cannot open seeds file " + path);
  std::vector<uint64_t> seeds;
  std::string line;
  while (std::getline(in, line)) {
    const size_t first = line.find_first_not_of(" \t\r");
    if (first == std::string::npos) continue;
    if (seeds.size() == max_seeds) throw std::invalid_argument("too many seeds in " + path);
    const size_t last = line.find_last_not_of(" \t\r");
    seeds.push_back(number<uint64_t>("seed", std::string_view(line).substr(first, last - first + 1)));
  }
  if (!in.eof() || seeds.empty()) throw std::invalid_argument("invalid or empty seeds file " + path);
  return seeds;
}

template<class T>
static void array(const std::vector<T>& ids) {
  std::cout << '[';
  for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
  std::cout << ']';
}

static void print_result(const char* name, const MindResult& result, bool json) {
  const auto& s = result.stats;
  if (json) {
    std::cout << ",\"" << name << "\":{\"stats\":{"
              << "\"num_seeds\":" << s.num_seeds
              << ",\"independent_evals\":" << s.independent_evals
              << ",\"shared_evals\":" << s.shared_evals
              << ",\"replay_evals\":" << s.replay_evals
              << ",\"reduction_factor\":" << s.reduction_factor
              << ",\"max_active_branches\":" << s.max_active_branches
              << ",\"distinct_leaves\":" << s.distinct_leaves
              << ",\"state_copies\":" << s.state_copies
              << ",\"pool_slots_used\":" << s.pool_slots_used
              << ",\"prefill_ms\":" << s.prefill_ms
              << ",\"decode_ms\":" << s.decode_ms
              << ",\"sample_ms\":" << s.sample_ms
              << ",\"copy_ms\":" << s.copy_ms
              << ",\"wall_ms\":" << s.wall_ms
              << ",\"effective_tok_s\":" << s.effective_tok_s
              << ",\"root_entropy\":" << s.root_entropy
              << ",\"root_top1_prob\":" << s.root_top1_prob
              << ",\"pruned_branches\":" << s.pruned_branches
              << ",\"early_exited\":" << s.early_exited << "},\"seed_to_leaf\":";
    array(result.seed_to_leaf);
    std::cout << ",\"leaves\":[";
  } else {
    std::cout << name << "  " << s.num_seeds << " seeds, " << s.distinct_leaves << " leaves, "
              << s.shared_evals << " forward evaluations (" << s.replay_evals << " replayed), "
              << s.reduction_factor << "x reduction, " << s.wall_ms << " ms, "
              << s.effective_tok_s << " effective tok/s\n";
  }
  bool first = true;
  for (const auto& leaf : result.leaves) {
    if (json) {
      std::cout << (first ? "" : ",") << "{\"leaf_id\":" << leaf.leaf_id
                << ",\"finish_reason\":" << unsigned(leaf.finish_reason)
                << ",\"sum_logprob\":" << leaf.sum_logprob
                << ",\"mean_logprob\":" << leaf.mean_logprob << ",\"seed_indices\":";
    } else {
      std::cout << "  leaf " << leaf.leaf_id << " ("
                << (leaf.finish_reason == 0 ? "stop" : leaf.finish_reason == 1 ? "length" : "cancelled")
                << ") seed indices ";
    }
    first = false;
    array(leaf.seed_indices);
    std::cout << (json ? ",\"tokens\":" : " tokens ");
    array(leaf.tokens);
    std::cout << (json ? "}" : "\n");
  }
  if (json) std::cout << "]}";
}

static int run(int argc, char** argv) {
  if (argc < 4 || !strcmp(argv[3], "--help")) {
    fprintf(stderr, "usage: dankattn <pack> minds <prompt.bin> [--mode tree|solo|both]\n"
                    "       [--n N] [--seed U64] [--seeds-file PATH] [--max-new N]\n"
                    "       [--temperature F] [--top-p F] [--top-k N] [--min-p F] [--sampler native|cpu]\n"
                    "       [--grammar FILE.tmg] [--pool-slots N] [--batch-width 1..16] [--prune-beam K]\n"
                    "       [--prune-mode multiplicity|logprob|mean_logprob] [--confidence-threshold F]\n"
                    "       [--check-solo] [--check-solo-n K] [--json]\n"
                    "Use 1..4096 seeds. A seeds file replaces --n and --seed. --check-solo-n checks the first K seeds.\n"
                    "Beam pruning defaults to multiplicity. Without a grammar, a threshold in (0, 1] switches the tree\n"
                    "to one greedy path when the root top-1 probability reaches it. Zero disables this (default).\n");
    return argc < 4 ? 2 : 0;
  }
  MindRequest req;
  std::string mode = "tree", seed_path;
  uint32_t n = 64, check_n = 0;
  uint64_t seed = 42;
  bool json = false, check = false;
  for (int i = 4; i < argc; ++i) {
    const std::string opt = argv[i];
    if (opt == "--json") { json = true; continue; }
    if (opt == "--check-solo") { check = true; continue; }
    if (++i == argc || !*argv[i]) throw std::invalid_argument("missing value for " + opt);
    const char* value = argv[i];
    if (opt == "--mode") {
      mode = value;
      if (mode != "tree" && mode != "solo" && mode != "both")
        throw std::invalid_argument("--mode requires tree, solo or both");
    } else if (opt == "--n") n = number<uint32_t>(opt, value, 1, max_seeds);
    else if (opt == "--seed") seed = number<uint64_t>(opt, value);
    else if (opt == "--seeds-file") seed_path = value;
    else if (opt == "--max-new") req.max_new = number<uint32_t>(opt, value, 1);
    else if (opt == "--temperature") req.policy.temperature = real(opt, value);
    else if (opt == "--top-p") req.policy.top_p = real(opt, value);
    else if (opt == "--top-k") req.policy.top_k = number<uint32_t>(opt, value);
    else if (opt == "--min-p") req.policy.min_p = real(opt, value);
    else if (opt == "--sampler") {
      if (!strcmp(value, "native")) req.policy.backend = SamplerBackend::NativeQwen;
      else if (!strcmp(value, "cpu")) req.policy.backend = SamplerBackend::CpuFull;
      else throw std::invalid_argument("--sampler requires native or cpu");
    } else if (opt == "--grammar") req.tmg_path = value;
    else if (opt == "--pool-slots") req.pool_slots = number<uint32_t>(opt, value, 1);
    else if (opt == "--batch-width") req.batch_width = number<uint32_t>(opt, value, 1, 16);
    else if (opt == "--prune-beam") req.prune_beam = number<uint32_t>(opt, value);
    else if (opt == "--prune-mode") {
      if (!strcmp(value, "multiplicity")) req.prune_mode = PruneMode::Multiplicity;
      else if (!strcmp(value, "logprob")) req.prune_mode = PruneMode::Logprob;
      else if (!strcmp(value, "mean_logprob")) req.prune_mode = PruneMode::MeanLogprob;
      else throw std::invalid_argument("--prune-mode requires multiplicity, logprob or mean_logprob");
    } else if (opt == "--confidence-threshold") req.confidence_threshold = real(opt, value);
    else if (opt == "--check-solo-n") { check_n = number<uint32_t>(opt, value, 1); check = true; }
    else throw std::invalid_argument("unknown option " + opt);
  }
  if (!seed_path.empty()) req.seeds = read_seeds(seed_path);
  else {
    if (seed > UINT64_MAX - (n - 1)) throw std::invalid_argument("seed range exceeds uint64");
    req.seeds.reserve(n);
    for (uint32_t i = 0; i < n; ++i) req.seeds.push_back(seed + i);
  }
  if (check_n > req.seeds.size()) throw std::invalid_argument("--check-solo-n exceeds the number of seeds");

  std::ifstream prompt(argv[3], std::ios::binary | std::ios::ate);
  if (!prompt) throw std::invalid_argument(std::string("cannot open prompt ") + argv[3]);
  const std::streamoff bytes = prompt.tellg();
  if (bytes <= 0 || bytes % 4) throw std::invalid_argument("expected a nonempty binary prompt of uint32 token IDs");
  const uint64_t capacity = uint64_t(bytes / 4) + req.max_new + 64;
  if (capacity > UINT32_MAX) throw std::invalid_argument("prompt and output exceed model capacity");
  req.prompt_ids.resize(bytes / 4);
  if (!prompt.seekg(0).read(reinterpret_cast<char*>(req.prompt_ids.data()), bytes))
    throw std::invalid_argument("failed to read prompt");

  qwen::kv8_force = 1;
  // Every row is sampled from the full head. Skip the unused pruning
  // shadow and drafter allocations in this standalone process.
  setenv("DANKATTN_LM_PRUNE", "0", 1);
  setenv("DANKATTN_DRAFTER", "none", 1);
  qwen::Model model(argv[1], uint32_t(capacity));
  req.policy.eos_id = model.eos;
  const bool want_tree = mode != "solo" || check, want_solo = mode != "tree" || check;
  MindResult tree, solo;
  if (want_tree) {
    tree = run_thousand_minds(model, req);
    if (!tree.error.empty()) throw std::runtime_error(tree.error);
  }
  if (want_solo) {
    MindRequest ref = req;
    ref.prune_beam = 0;
    if (check_n) ref.seeds.resize(check_n);
    solo = run_solo_baseline(model, ref);
    if (!solo.error.empty()) throw std::runtime_error(solo.error);
  }

  const size_t checked = want_tree && want_solo ? (check_n ? check_n : req.seeds.size()) : 0;
  size_t mismatches = 0;
  for (size_t i = 0; i < checked; ++i) {
    const auto& a = tree.leaves.at(tree.seed_to_leaf.at(i));
    const auto& b = solo.leaves.at(solo.seed_to_leaf.at(i));
    if (a.tokens == b.tokens && a.finish_reason == b.finish_reason) continue;
    if (++mismatches == 1) {
      const auto diff = std::mismatch(a.tokens.begin(), a.tokens.end(), b.tokens.begin(), b.tokens.end());
      std::cerr << "minds: first mismatch at seed index " << i << " (seed " << req.seeds[i]
                << ") after " << diff.first - a.tokens.begin() << " matching tokens\n";
    }
  }
  if (json) {
    std::cout.precision(17);
    std::cout << "{\"mode\":\"" << mode << "\",\"seeds\":";
    array(req.seeds);
  }
  if (want_tree) print_result("tree", tree, json);
  if (want_solo) print_result("solo", solo, json);
  if (json) {
    if (checked) std::cout << ",\"checked_seeds\":" << checked << ",\"mismatches\":" << mismatches
                           << ",\"parity_ok\":" << (mismatches ? "false" : "true");
    std::cout << "}\n";
  } else if (checked) {
    std::cout << "solo check  " << checked - mismatches << '/' << checked << " seeds matched\n";
  }
  return check && mismatches ? 1 : 0;
}
}  // namespace minds_cli

#ifdef DANKATTN_RETENTION_BENCH
int run_retention_bench(int argc, char** argv);
int run_query_first_bench(int argc, char** argv);
int run_swarm_bench(int argc, char** argv);
int run_spec_bench(int argc, char** argv);
int run_capsule_build(int argc, char** argv);
int run_capsule_query(int argc, char** argv);
#endif
#include "core/cache_crypto.h"
int main(int argc, char** argv) {
  dankattn::crypto::disable_core_dumps();
  dankattn::adopt_legacy_env();  // OPUS_* -> DANKATTN_* before anything reads the environment
  @autoreleasepool {
    if (argc < 3) { fprintf(stderr, "usage: dankattn <pack> score|gen|minds|spec|vtest|prof|serve ...\n"); return 2; }
    std::string mode = argv[2];
#ifdef DANKATTN_RETENTION_BENCH
    if (mode == "retain") return run_retention_bench(argc, argv);
    if (mode == "retain-qf") return run_query_first_bench(argc, argv);
    if (mode == "retain-swarm") return run_swarm_bench(argc, argv);
    if (mode == "retain-spec") return run_spec_bench(argc, argv);
    if (mode == "capsule-build") return run_capsule_build(argc, argv);
    if (mode == "capsule-query") return run_capsule_query(argc, argv);
#endif
    if (mode == "minds") {
      try { return minds_cli::run(argc, argv); }
      catch (const std::exception& e) { fprintf(stderr, "minds: %s\n", e.what()); return 2; }
    }
    if (mode == "serve") {
      auto device = MTLCreateSystemDefaultDevice();
      if (!device) { fprintf(stderr, "DankAttn requires a visible Metal device.\n"); return 2; }
      if ([device.name isEqualToString:@"Apple M4 Max"] &&
          (!getenv("DANKATTN_ALLOW_UNVERIFIED_M4_MAX") || strcmp(getenv("DANKATTN_ALLOW_UNVERIFIED_M4_MAX"), "1"))) {
        fprintf(stderr, "Qwen serving disabled on M4 Max due to incorrect output (#11). "
                        "Set DANKATTN_ALLOW_UNVERIFIED_M4_MAX=1 only for validation.\n");
        return 2;
      }
      return serve::main(argc, argv);
    }
    if (mode == "vtower") {
      // dankattn <vision dir> vtower <golden.bin> [reps]: the Metal vision tower alone (no text pack) against
      // qwen4/ref/vision_golden.py's f32 BF16 reference and its W8 arm (the pack's own weights)
      mtl::Ctx C;
      qwen::QVision v;
      if (!v.load(C, argv[1])) { fprintf(stderr, "no vision sub-pack in %s\n", argv[1]); return 1; }
      std::string g = mtl::slurp(argv[3]);
      if (g.size() < 20 || g.compare(0, 4, "QVG1")) { fprintf(stderr, "bad golden\n"); return 1; }
      uint32_t hd4[4];
      memcpy(hd4, g.data() + 4, 16);
      const uint32_t T = hd4[0], h = hd4[1], w = hd4[2], oh = hd4[3];
      const size_t n = size_t(T) * h * w, mo = n / 4;
      if (oh != v.out_H || g.size() != 20 + n * v.patch_dim() * 2 + 2 * mo * oh * 4) { fprintf(stderr, "golden size mismatch\n"); return 1; }
      const uint16_t* pix = (const uint16_t*)(g.data() + 20);
      const float* ref = (const float*)(g.data() + 20 + n * v.patch_dim() * 2);
      const float* w8 = ref + mo * oh;
      const int reps = argc > 4 ? atoi(argv[4]) : 3;
      std::vector<float> out;
      double best = 1e30;
      for (int r = 0; r < reps; r++) {
        double ms = 0;
        auto o = v.encode(pix, T, h, w, &ms);
        if (r && o != out) { fprintf(stderr, "vtower: run %d differs from run 0 (nondeterministic)\n", r); return 1; }
        out = std::move(o);
        best = std::min(best, ms);
      }
      if (T == 1 && v.patch_dim() == 768u * v.tps) {
        // verify still_frame GPU temporal duplication is bit-identical to full 1536-wide input
        std::vector<uint16_t> p768(n * 768u);
        for (size_t r = 0; r < n; r++)
          for (uint32_t c = 0; c < 3; c++)
            memcpy(&p768[r * 768u + c * 256u], &pix[r * v.patch_dim() + (c * v.tps) * 256u], 256u * 2u);
        std::string serr;
        auto os = v.encode(p768.data(), 1, h, w, nullptr, /*still_frame=*/true, &serr);
        if (!serr.empty() || os != out) { fprintf(stderr, "vtower: still_frame kernel mismatch (%s)\n", serr.c_str()); return 1; }
      }
      auto cmp = [&](const char* name, const float* b) {
        double dd = 0, bb = 0, cmin = 1, csum = 0, mx = 0;
        for (size_t i = 0; i < mo; i++) {
          double d2 = 0, a2 = 0, b2 = 0, ab = 0;
          for (uint32_t c = 0; c < oh; c++) {
            const double a = out[i * oh + c], x = b[i * oh + c];
            d2 += (a - x) * (a - x); a2 += a * a; b2 += x * x; ab += a * x;
            mx = std::max(mx, std::fabs(a - x));
          }
          dd += d2; bb += b2;
          const double cs = ab / std::sqrt(a2 * b2 + 1e-30);
          cmin = std::min(cmin, cs); csum += cs;
        }
        printf("vs %-14s rel_err %.3e  cos mean %.6f min %.6f  max|d| %.3e\n", name, std::sqrt(dd / bb), csum / mo, cmin, mx);
      };
      printf("vtower: grid %ux%ux%u -> %zu tokens, %.2f ms GPU (best of %d), deterministic over %d runs\n", T, h, w, mo, best, reps, reps);
      cmp("f32 BF16 ref", ref);
      cmp("W8 ref arm", w8);
      return 0;
    }
    auto ids = read_ids(argv[3]);
    qwen::Model m(argv[1], getenv("DANKATTN_CLI_CAP") ? atoi(getenv("DANKATTN_CLI_CAP")) : 32768);
    // DANKATTN_VIS_SPAN=<pix.bin>:<tok_off>:<gh>:<gw> (fidelity tests): one image, bf16 [gh*gw][768]
    // merge-window patches, whose <|image_pad|> run starts at ids[tok_off]
    std::vector<uint16_t> vis_pix;
    if (const char* vs = getenv("DANKATTN_VIS_SPAN")) {
      char path[1024];
      unsigned off = 0, gh = 0, gw = 0;
      if (sscanf(vs, "%1023[^:]:%u:%u:%u", path, &off, &gh, &gw) != 4) { fprintf(stderr, "bad DANKATTN_VIS_SPAN\n"); return 2; }
      std::string b = mtl::slurp(path);
      if (b.size() != size_t(gh) * gw * 768 * 2) { fprintf(stderr, "DANKATTN_VIS_SPAN: pixel file size\n"); return 2; }
      vis_pix.resize(b.size() / 2);
      memcpy(vis_pix.data(), b.data(), b.size());
      const uint32_t n = gh * gw / 4;
      for (uint32_t i = 0; i < n; i++)
        if (off + i >= ids.size() || ids[off + i] != m.vision->image_token_id) { fprintf(stderr, "DANKATTN_VIS_SPAN: ids are not image pads there\n"); return 2; }
      m.set_vision({{off, n, gh / 2, gw / 2, 1, vis_pix.data(), nullptr}});
      fprintf(stderr, "vision span: %u tokens at %u, grid %ux%u\n", n, off, gh, gw);
    }
    if (mode == "score") {
      // dankattn <pack> score <ids.bin> <out.f16> [npre]: with npre, the first npre tokens go through the
      // prefill path (MP-row chunks, as served); rows 0 .. npre-1 are written as zeros (protocol quality
      // tier "pf256" layout), npre .. T-1 come from the decode/verify path on that cache
      const size_t i0 = (argc > 5 && atoi(argv[5]) > 0) ? size_t(atoi(argv[5])) : 0;
      std::vector<float> lg;
      const auto res = dankattn::cli::run_score(
          argv[4], ids, size_t(m.vocab), i0, qwen::VMAX,
          [&](size_t npre, double*) {
            for (size_t i = 0; i < npre; i += qwen::MP) {
              std::vector<uint32_t> chunk(ids.begin() + i, ids.begin() + std::min(npre, i + qwen::MP));
              m.forward(chunk, 0, nullptr, &lg);
            }
          },
          [&](const std::vector<uint32_t>& chunk, double* ms, const float** out_p, size_t* out_n) {
            m.step(chunk, ms, &lg);
            *out_p = lg.data();
            *out_n = lg.size();
          });
      fprintf(stderr, "scored %zu tokens, GPU %.1f ms, logits hash %016llx\n",
              ids.size(), res.gpu_ms, (unsigned long long)res.hash);
    } else if (mode == "nll") {
      // teacher-forced mean NLL of a token sequence: dankattn <pack> nll <ids.bin>
      // The quality number for any lossy path (tolerant accept, kv8, gdn8, low-bit weights):
      // same units as the golden NLL, so a change can be compared against a reorder.
      const size_t NV = m.lm_head.N;
      double s = 0;
      size_t cnt = 0;
      for (size_t i = 0; i + 1 < ids.size(); i += qwen::VMAX) {
        const size_t e = std::min(ids.size() - 1, i + qwen::VMAX);
        std::vector<uint32_t> chunk(ids.begin() + i, ids.begin() + e);
        std::vector<float> lg;
        double ms;
        m.step(chunk, &ms, &lg);
        for (size_t r = 0; r < chunk.size(); r++) {
          const float* row = lg.data() + r * NV;
          double mx = -1e30;
          for (size_t v = 0; v < NV; v++) mx = std::max(mx, double(row[v]));
          double z = 0;
          for (size_t v = 0; v < NV; v++) z += std::exp(double(row[v]) - mx);
          s -= double(row[ids[i + r + 1]]) - mx - std::log(z);
          cnt++;
        }
      }
      printf("nll %.4f over %zu tokens\n", cnt ? s / double(cnt) : 0.0, cnt);
    } else if (mode == "spec") {
      // speculative (MTP) vs plain greedy: dankattn <pack> spec <ids.bin> <n>
      int n = argc > 4 ? atoi(argv[4]) : 64;
      if (argc > 5) { m.temp = atof(argv[5]); m.top_p = 0.95f; m.top_k = 20; m.sample_seed = 0x1234ABCDull; }
      if (const char* pf = getenv("DANKATTN_PRED_FILE")) {
        FILE* f = fopen(pf, "rb");
        if (f) {
          fseek(f, 0, SEEK_END);
          const long sz = ftell(f);
          fseek(f, 0, SEEK_SET);
          if (sz > 0) {
            std::vector<uint32_t> pred(size_t(sz) / 4u);
            if (fread(pred.data(), 4, pred.size(), f) == pred.size()) {
              m.lk.set_prediction(pred);
              fprintf(stderr, "spec: loaded %zu prediction tokens from %s\n", pred.size(), pf);
            }
          }
          fclose(f);
        }
      }
      std::vector<uint32_t> prompt(ids.begin(), ids.end());
      auto t0 = std::chrono::steady_clock::now();
      qwen::SpecStats st;
      m.t_encode = m.t_host = 0;
      auto sp = m.generate_spec(prompt, n, &st);
      if (const char* p = getenv("DANKATTN_SPEC_IDS")) {
        if (FILE* g = fopen(p, "wb")) { fwrite(sp.data(), 4, sp.size(), g); fclose(g); }
      }
      fprintf(stderr, "spec CPU: encode %.1f ms, host prep %.1f ms\n", m.t_encode, m.t_host);
      auto t1 = std::chrono::steady_clock::now();
      // plain greedy
      m.reset();
      std::vector<uint32_t> last;
      for (size_t i = 0; i < prompt.size(); i += qwen::MP)
        last = m.step(std::vector<uint32_t>(prompt.begin() + i, prompt.begin() + std::min(prompt.size(), i + qwen::MP)));
      std::vector<uint32_t> pl{last.back()};
      double dec_ms = 0;
      auto t2 = std::chrono::steady_clock::now();
      while ((int)pl.size() < n) { double ms; pl.push_back(m.step({pl.back()}, &ms)[0]); dec_ms += ms; }
      auto t3 = std::chrono::steady_clock::now();
      size_t same = 0;
      while (same < pl.size() && sp[same] == pl[same]) same++;
      const double ws = std::chrono::duration<double>(t1 - t0).count(), wp = std::chrono::duration<double>(t3 - t2).count();
      printf("spec == plain for %zu/%zu tokens%s\n", same, pl.size(), same == pl.size() ? " (identical)" : "  MISMATCH");
      printf("plain: %.2f ms/tok GPU, %.1f tok/s wall (decode only)\n", dec_ms / (n - 1), (n - 1) / wp);
      printf("spec : %u rounds, %.2f drafts/round, %.2f accepted drafts/round, %.2f tok/round; verify %.2f ms/round, drafts %.2f ms/round; %.1f tok/s wall incl. prefill %.0f ms\n",
             st.rounds, double(st.drafted) / std::max(1u, st.rounds), double(st.accepted) / std::max(1u, st.rounds), double(n - 1) / std::max(1u, st.rounds),
             st.verify_ms / std::max(1u, st.rounds), st.draft_ms / std::max(1u, st.rounds), n / ws, st.prefill_ms);
      printf("chain: %.2f rows/round; lookup proposed %u, tested %u, accepted %u, overrides of MTP %u; decode-only %.1f tok/s (GPU verify+draft)\n",
             double(st.rows) / std::max(1u, st.rounds), st.lk_proposed, st.lk_tested, st.lk_accepted, st.lk_override,
             (n - 1) / ((st.verify_ms + st.draft_ms) * 1e-3));
      printf("wall : decode loop %.1f ms for %d tokens = %.1f tok/s wall; %.2f ms/round wall vs %.2f ms/round GPU\n", st.wall_ms, n - 1,
             (n - 1) / (st.wall_ms * 1e-3), st.wall_ms / std::max(1u, st.rounds), (st.verify_ms + st.draft_ms) / std::max(1u, st.rounds));
      printf("streak: %u chunks (%u rolled back), %u tokens, %.1f ms wall\n", st.streak_chunks, st.streak_fail, st.streak_tokens, st.streak_ms);
      printf("tol  : %u tokens accepted within tolerance\n", st.tol_accepted);
      printf("conf : %.2f drafts made/round, %u follow-up draft batches; calibration %.2f %.2f %.2f %.2f %.2f %.2f\n",
             double(st.drafts_made) / std::max(1u, st.rounds), st.ext_batches, m.conf_rate[0], m.conf_rate[1], m.conf_rate[2],
             m.conf_rate[3], m.conf_rate[4], m.conf_rate[5]);
      for (int i = 0; i < std::min(n, 24); i++) printf("%u ", sp[i]);
      printf("\n");
      {
        uint64_t hs = 1469598103934665603ull, hp = hs;
        for (auto t : sp) hs = (hs ^ t) * 1099511628211ull;
        for (auto t : pl) hp = (hp ^ t) * 1099511628211ull;
        printf("stream hash: spec %016llx plain %016llx (%zu / %zu tokens)\n", (unsigned long long)hs, (unsigned long long)hp,
               sp.size(), pl.size());
      }
      return same == pl.size() ? 0 : 1;
    } else if (mode == "ptest") {
      // prefill (one big chunk) vs decode-path chunks (16 rows): the next-token logits and the
      // continuation must be bit-identical. dankattn <pack> ptest <ids.bin> <T> <gen>
      const size_t T = std::min<size_t>(ids.size(), argc > 4 ? atoi(argv[4]) : 300);
      const int G = argc > 5 ? atoi(argv[5]) : 8;
      std::vector<uint32_t> p(ids.begin(), ids.begin() + T);
      auto run = [&](size_t chunk, std::vector<float>& lg) {
        m.reset();
        std::vector<uint32_t> last;
        auto t0 = std::chrono::steady_clock::now();
        double gpu = 0;
        m.t_host = m.t_encode = 0;
        for (size_t i = 0; i < T; i += chunk) {
          std::vector<uint32_t> c(p.begin() + i, p.begin() + std::min(T, i + chunk));
          double ms = 0;
          last = m.forward(c, 0, &ms, &lg);
          gpu += ms;
        }
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "  chunk %4zu: wall %.0f ms, GPU %.0f ms, host prep %.0f ms, encode %.0f ms\n", chunk, s * 1e3, gpu, m.t_host, m.t_encode);
        std::vector<float> keep(lg.end() - m.vocab, lg.end());
        lg = keep;
        std::vector<uint32_t> out{last.back()};
        for (int g = 1; g < G; g++) out.push_back(m.forward({out.back()}, 0)[0]);
        fprintf(stderr, "  chunk %4zu: prefill %.0f tok/s\n", chunk, T / s);
        return out;
      };
      std::vector<float> a, b;
      auto oa = run(qwen::VMAX, a), ob = run(qwen::MP, b);
      bool same = memcmp(a.data(), b.data(), a.size() * 4) == 0 && oa == ob;
      if (const char* dp = getenv("DANKATTN_PTEST_DUMP")) {  // debug: <dp>.a / <dp>.b final logits, continuations on stderr
        FILE* fa = fopen((std::string(dp) + ".a").c_str(), "wb"); fwrite(a.data(), 4, a.size(), fa); fclose(fa);
        FILE* fb = fopen((std::string(dp) + ".b").c_str(), "wb"); fwrite(b.data(), 4, b.size(), fb); fclose(fb);
        for (auto* o : {&oa, &ob}) { for (auto t : *o) fprintf(stderr, " %u", t); fprintf(stderr, "\n"); }
      }
      printf("ptest: %zu-token prompt, 16-row vs %u-row prefill: logits %s, continuation %s\n", T, qwen::MP,
             memcmp(a.data(), b.data(), a.size() * 4) == 0 ? "bit-identical" : "DIFFER", oa == ob ? "identical" : "DIFFERS");
      return same ? 0 : 1;
    } else if (mode == "pftest") {
      // serving-path prefill timing (feed(), with the background n-gram fetch):
      // dankattn <pack> pftest <ids.bin> <T> [reps] [spec 0|1]. Rep r prefills ids[r*T .. (r+1)*T) after a reset,
      // so each rep hashes fresh n-grams (cold row cache) unless the file is shorter (then it wraps to 0).
      // [chunk C]: feed the T tokens as consecutive C-token feed() calls, as the lane scheduler does while
      // other lanes decode (prefill_one_chunk), and report per-chunk GPU time by depth.
      const size_t T = argc > 4 ? size_t(atoi(argv[4])) : 8192;
      const int R = argc > 5 ? atoi(argv[5]) : 3;
      const bool sp = argc > 6 && atoi(argv[6]);
      const size_t CH = argc > 7 ? size_t(atoi(argv[7])) : 0;
      if (ids.size() < T) { fprintf(stderr, "pftest: ids file has %zu tokens < T\n", ids.size()); return 2; }
      unsigned long long hsum = 0;
      for (int r = 0; r < R; r++) {
        const size_t o = (size_t(r) * T + T <= ids.size()) ? size_t(r) * T : 0;
        std::vector<uint32_t> p(ids.begin() + o, ids.begin() + o + T);
        m.reset();
        m.t_host = m.t_encode = m.t_ngwait = 0;
        qwen::SpecStats st;
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t x = 0;
        if (CH == 0 || CH >= T) {
          x = m.feed(p, sp, &st);
        } else {
          std::vector<double> cms;
          double gsum = 0;
          for (size_t i = 0; i < T; i += CH) {
            std::vector<uint32_t> c(p.begin() + long(i), p.begin() + long(std::min(T, i + CH)));
            qwen::SpecStats cs;
            x = m.feed(c, sp, &cs, 0, nullptr, {}, i + c.size() < T ? p[i + c.size()] : UINT32_MAX);
            cms.push_back(cs.prefill_ms);
            gsum += cs.prefill_ms;
          }
          st.prefill_ms = gsum;
          const size_t n = cms.size(), q = std::max<size_t>(1, n / 4);
          double a = 0, b = 0;
          for (size_t i = 0; i < q; i++) { a += cms[i]; b += cms[n - 1 - i]; }
          fprintf(stderr, "pftest chunk %zu: %zu chunks, GPU ms/chunk first-quarter %.2f last-quarter %.2f mean %.2f\n", CH, n,
                  a / double(q), b / double(q), gsum / double(n));
        }
        const double w = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        hsum = hsum * 1099511628211ull + x;
        fprintf(stderr, "pftest rep %d (offset %zu): %zu tokens, wall %.1f ms (%.0f tok/s), GPU %.1f ms (%.0f tok/s), host prep %.1f ms, encode %.1f ms, ngram wait %.1f ms, next token %u\n",
                r, o, T, w, T / (w * 1e-3), st.prefill_ms, T / (st.prefill_ms * 1e-3), m.t_host, m.t_encode, m.t_ngwait, x);
      }
      printf("pftest: %zu tokens x %d reps, next-token chain %016llx, buffers %.2f GiB (MP %u)\n", T, R, hsum, m.C.allocated / 1073741824.0, qwen::MP);
    } else if (mode == "ctest") {
      // checkpoint resume: conversation A, then prompt B sharing only a prefix with A; the
      // continuation of B must equal a fresh run of B. dankattn <pack> ctest <ids.bin> <spec 0|1>
      const bool sp = argc > 4 && atoi(argv[4]);
      std::vector<uint32_t> A(ids.begin(), ids.begin() + 5000), B(ids.begin(), ids.begin() + 4500);
      B.insert(B.end(), ids.begin() + 6000, ids.begin() + 6500);
      auto run = [&](const std::vector<uint32_t>& p, qwen::SpecStats* st) {
        std::vector<uint32_t> o;
        m.generate(p, 24, sp, [&](uint32_t t) { o.push_back(t); return true; }, st);
        return o;
      };
      m.reset();
      run(A, nullptr);
      qwen::SpecStats st;
      auto b1 = run(B, &st);
      m.reset();
      auto b2 = run(B, nullptr);
      printf("ctest(spec=%d): resumed from %u of %zu shared tokens; continuation %s\n", sp, st.reused, size_t(4500),
             b1 == b2 ? "identical" : "DIFFERS");
      return b1 == b2 ? 0 : 1;
    } else if (mode == "btest") {
      // effective weight bandwidth of joint decode steps: dankattn <pack> btest <ids.bin> [T] [warm]
      // Independent lanes (lane k at ids[k * stride ..], warmed with `warm` tokens), T joint one-row steps per
      // lane count (BTEST_LANES, default 1,2,4,8,12,16). Bytes per step: every dense matmul's weights (counted
      // in mm, per op tag), distinct experts per layer x the expert gate|up / down bytes, the KV and block keys
      // attention reads; reported against GPU time. BTEST_PROF=1 adds a profiled pass per lane count: each op
      // tag's GPU time (per-op timestamps: an op's own duration, they do not sum to the step), bytes and GB/s.
      // DANKATTN_SKIP=<tag> (timing ablation) gives an op's in-chain cost as the drop in ms/step.
      const uint32_t T = argc > 4 ? atoi(argv[4]) : 24, WARM = argc > 5 ? atoi(argv[5]) : 1024;
      const qwen::Layer& l0 = m.L[0];
      auto lb = [](const qwen::Lin& w) { return double(w.N) * w.K * w.bits / 8 + double(w.N) * (w.K / w.gs) * 2; };
      const double gub = lb(l0.moe_gu), dnb = lb(l0.moe_dn), ebytes = gub + dnb;
      uint32_t nattn = 0;
      for (auto& l : m.L) nattn += l.attn;
      std::vector<uint32_t> counts;
      {
        std::string s = getenv("BTEST_LANES") ? getenv("BTEST_LANES") : "1,2,4,8,12,16";
        for (size_t i = 0; i < s.size();) { size_t j = s.find(',', i); if (j == std::string::npos) j = s.size(); counts.push_back(atoi(s.substr(i, j - i).c_str())); i = j + 1; }
      }
      const uint32_t NMAX = *std::max_element(counts.begin(), counts.end());
      if (NMAX > uint32_t(qwen::NSLOT) || NMAX > qwen::VMAX) mtl::die("btest: more lanes than NSLOT or VMAX");
      const size_t STR = (ids.size() - WARM - T - 1) / NMAX;
      std::vector<qwen::Model*> L{&m};
      for (uint32_t k = 1; k < NMAX; k++) L.push_back(new qwen::Model(argv[1], m.cap, &m));
      m.dump_nslots = m.C.buf(size_t(m.nL) * 4);
      const bool prof = getenv("BTEST_PROF") != nullptr;
      printf("btest: one expert %.2f MB (gate|up + down), %u attention layers, warm %u tokens%s%s\n", ebytes / 1e6, nattn, WARM,
             getenv("DANKATTN_SKIP") ? ", DANKATTN_SKIP=" : "", getenv("DANKATTN_SKIP") ? getenv("DANKATTN_SKIP") : "");
      for (uint32_t NL : counts) {
        for (uint32_t k = 0; k < NL; k++) {  // every lane count starts from the same warm state
          L[k]->reset();
          L[k]->feed(std::vector<uint32_t>(ids.begin() + k * STR, ids.begin() + k * STR + WARM), false, nullptr);
        }
        std::vector<qwen::Model*> act(L.begin(), L.begin() + NL);
        double gms = 0, dense = 0, experts = 0, kv = 0, ex_layers = 0;
        std::map<std::string, double> tag_bytes, tag_ms;
        for (uint32_t t = 0; t < T; t++) {
          std::vector<std::vector<uint32_t>> tk(NL);
          for (uint32_t k = 0; k < NL; k++) tk[k] = {ids[k * STR + act[k]->pos]};
          double kvs = 0;
          for (uint32_t k = 0; k < NL; k++)  // keys each lane's attention reads: all below the QSA budget, else the budget
            kvs += double(nattn) * (std::min<uint32_t>(act[k]->pos + 1, m.budget) * m.nkv * m.hd * 2 * 2 +
                                    double(act[k]->pos / m.ratio) * m.ihd * 4);
          kv += kvs;
          m.count_bytes = true;
          m.dense_bytes = 0;
          m.bytes_by_tag.clear();
          double ms = 0;
          m.forward_lanes(act, tk, 0, nullptr, &ms);
          m.count_bytes = false;
          gms += ms;
          dense += m.dense_bytes;
          for (auto& [k, b] : m.bytes_by_tag) tag_bytes[k] += b;
          double ns_sum = 0;
          const uint32_t* ns = (const uint32_t*)m.dump_nslots.contents;
          for (uint32_t li = 0; li < m.nL; li++) ns_sum += ns[li];
          experts += ns_sum * ebytes;
          ex_layers += ns_sum;
          tag_bytes["mm.moe.gu"] += ns_sum * gub;
          tag_bytes["mm.moe.dn"] += ns_sum * dnb;
          tag_bytes["attn (kv)"] += kvs;
        }
        const double bytes = (dense + experts + kv) / T, ms = gms / T;
        printf("btest %2u lanes: %6.2f ms/step GPU | %5.1f distinct experts/layer | GB/step: dense %.2f, experts %.2f, kv %.2f, total %.2f | %4.0f GB/s | %5.1f tok/s\n",
               NL, ms, ex_layers / T / m.nL, dense / T / 1e9, experts / T / 1e9, kv / T / 1e9, bytes / 1e9, bytes / ms / 1e6, NL * 1000.0 / ms);
        if (!prof) continue;
        // profiled pass: the same steps again from the same warm state, per-op timestamps
        for (uint32_t k = 0; k < NL; k++) {
          L[k]->reset();
          L[k]->feed(std::vector<uint32_t>(ids.begin() + k * STR, ids.begin() + k * STR + WARM), false, nullptr);
        }
        for (uint32_t t = 0; t < T; t++) {
          std::vector<std::vector<uint32_t>> tk(NL);
          for (uint32_t k = 0; k < NL; k++) tk[k] = {ids[k * STR + act[k]->pos]};
          m.forward_lanes(act, tk, 0, nullptr, nullptr, &tag_ms);
        }
        std::vector<std::pair<double, std::string>> v;
        double tot = 0;
        for (auto& [k, x] : tag_ms) { v.push_back({x / T, k}); tot += x / T; }
        std::sort(v.rbegin(), v.rend());
        printf("  %-18s %8s %6s %8s %7s\n", "op", "ms/step", "share", "GB/step", "GB/s");
        for (auto& [x, k] : v) {
          // attention ops share the KV bytes; they are reported once, on attn_rows
          const double b = k == "attn_rows" ? tag_bytes["attn (kv)"] / T : (tag_bytes.count(k) ? tag_bytes[k] / T : 0.0);
          if (b > 0) printf("  %-18s %8.3f %5.1f%% %8.3f %7.0f\n", k.c_str(), x, 100 * x / tot, b / 1e9, b / x / 1e6);
          else printf("  %-18s %8.3f %5.1f%%\n", k.c_str(), x, 100 * x / tot);
        }
        printf("  sum of profiled ops %.2f ms vs %.2f ms unprofiled step\n", tot, ms);
      }
      return 0;
    } else if (mode == "dtest") {
      // per-layer dump: dankattn <pack> dtest <ids.bin> <out> [P] [M]. Prefills ids[0:P], then one mode-0 step
      // of ids[P:P+M] writing every layer's residual streams and pending MoE output (f32) to <out>, then the
      // step's logits. Compare two builds (e.g. DANKATTN_MAXM 16 vs 32) layer by layer.
      const uint32_t P = argc > 5 ? atoi(argv[5]) : 300, M = argc > 6 ? atoi(argv[6]) : 32;
      const size_t W = size_t(m.H) * m.HC;
      m.dump_h = m.C.buf(size_t(m.nL) * M * W * 4);
      m.dump_moe = m.C.buf(size_t(m.nL) * M * m.H * 4);
      id<MTLBuffer> dh = m.dump_h, dm = m.dump_moe;
      if (m.mtl4 && m.mtl4->enabled) m.mtl4->add_unwired_buffers({dh, dm});
      m.dump_h = nil;
      m.feed(std::vector<uint32_t>(ids.begin(), ids.begin() + P), false, nullptr);
      m.dump_h = dh;
      m.want_all = true;
      std::vector<float> lg;
      m.forward(std::vector<uint32_t>(ids.begin() + P, ids.begin() + P + M), 0, nullptr, &lg);
      FILE* f = fopen(argv[4], "wb");
      fwrite(dh.contents, 1, dh.length, f);
      fwrite(dm.contents, 1, dm.length, f);
      fwrite(lg.data(), 4, lg.size(), f);
      fclose(f);
      printf("dtest: %u layers x %u rows, W %zu, H %u, logits rows %zu\n", m.nL, M, W, m.H, lg.size() / m.vocab);
      return 0;
    } else if (mode == "sctest") {
      // state-copy ordering: dankattn <pack> sctest <ids.bin> <P> <iters>
      //  A: prefill P; then iters x (snapshot, a 64-token forward that rewrites the recurrent state, rollback):
      //     the state must hash the same as before every round (a snapshot torn by the forward would not)
      //  B: prefill 2P (the checkpoint at P is copied while the second chunk runs), restore it, and compare with
      //     a fresh prefill of P (needs deterministic prefill)
      const uint32_t P = atoi(argv[4]), N = argc > 5 ? atoi(argv[5]) : 20;
      auto hs = [&](qwen::Model& x) {
        uint64_t h = 1469598103934665603ull;
        auto mix = [&](id<MTLBuffer> b, size_t n) { const uint64_t* q = (const uint64_t*)b.contents; for (size_t i = 0; i < n / 8; i++) { h ^= q[i]; h *= 1099511628211ull; } };
        for (auto& l : x.L) for (id<MTLBuffer> b : {l.S, l.convh, l.plehist}) if (b) mix(b, b.length);
        mix(x.h_last_row, size_t(x.H) * x.HC * 4);
        return h; };
      m.feed(std::vector<uint32_t>(ids.begin(), ids.begin() + P), false, nullptr);
      const uint64_t h0 = hs(m);
      int badA = 0;
      // SCTEST_BUSY=1: a 1 GB copy on the legacy queue ahead of each snapshot (another client keeping that queue busy)
      id<MTLBuffer> busy_a = nil, busy_b = nil;
      if (getenv("SCTEST_BUSY")) { busy_a = [m.C.dev newBufferWithLength:(size_t(1) << 30) options:MTLResourceStorageModePrivate];
                                   busy_b = [m.C.dev newBufferWithLength:(size_t(1) << 30) options:MTLResourceStorageModePrivate]; }
      for (uint32_t it = 0; it < N; it++) {
        if (busy_a) {
          id<MTLCommandBuffer> cb = [m.C.q commandBuffer];
          id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
          for (int k = 0; k < 4; k++) [bl copyFromBuffer:busy_a sourceOffset:0 toBuffer:busy_b destinationOffset:0 size:busy_a.length];
          [bl endEncoding];
          [cb commit];
        }
        qwen::Checkpoint s0 = m.snapshot();
        m.forward(std::vector<uint32_t>(ids.begin() + P, ids.begin() + P + 64), 0);
        m.rollback(s0);
        m.ckpt_pool.push_back(s0.blob);
        badA += hs(m) != h0;
      }
      int badB = 0;
      for (uint32_t it = 0; it < N; it++) {
        m.reset();
        m.feed(std::vector<uint32_t>(ids.begin(), ids.begin() + 2 * P), false, nullptr);
        if (!m.restore_ckpt(P)) mtl::die("sctest: no checkpoint at P");
        badB += hs(m) != h0;
        m.reset();  // back to P for the next round's comparison base: h0 is the fresh-prefill hash
      }
      printf("sctest P=%u: A snapshot/rollback %d/%u torn, B checkpoint restore %d/%u differ\n", P, badA, N, badB, N);
      return badA || badB;
    } else if (mode == "fstest") {
      // first step after a checkpoint: dankattn <pack> fstest <ids.bin> <P> <iters>. Each iteration: reset, prefill P
      // (its last chunk saves a checkpoint), then one 8-row step (timed, wall and GPU) and a second (control)
      const uint32_t P = atoi(argv[4]), N = argc > 5 ? atoi(argv[5]) : 20;
      std::vector<double> w1, g1, w2, g2;
      for (uint32_t it = 0; it < N; it++) {
        m.reset();
        m.feed(std::vector<uint32_t>(ids.begin(), ids.begin() + P), false, nullptr);
        for (int k = 0; k < 2; k++) {
          double g = 0;
          auto t0 = std::chrono::steady_clock::now();
          m.forward(std::vector<uint32_t>(ids.begin() + m.pos, ids.begin() + m.pos + 8), 0, &g);
          const double w = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
          (k ? w2 : w1).push_back(w); (k ? g2 : g1).push_back(g);
        }
      }
      auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
      printf("fstest P=%u: first step wall %.3f GPU %.3f ms | second step wall %.3f GPU %.3f ms (medians of %u)\n", P,
             med(w1), med(g1), med(w2), med(g2), N);
      return 0;
    } else if (mode == "ftest") {
      // fork: dankattn <pack> ftest <ids.bin> [T]. For several fork points f, slot A prefills ids[0:f], slot B
      // becomes its copy (fork_from); both then prefill ids[f:f+300] and decode T teacher-forced tokens.
      // B's logits must equal A's bit for bit at every position.
      const uint32_t T = argc > 4 ? atoi(argv[4]) : 32;
      qwen::Model B(argv[1], m.cap, &m);
      const uint32_t V = m.vocab;
      int bad = 0;
      for (size_t f : {size_t(1), size_t(700), size_t(1024), size_t(2049), size_t(4321)}) {
        if (f + 300 + T + 8 > m.cap || f + 300 + T > ids.size()) mtl::die("ftest: ids or cap too short");
        m.reset();
        B.reset();
        m.feed(std::vector<uint32_t>(ids.begin(), ids.begin() + f), false, nullptr);
        if (!getenv("DANKATTN_FTEST_NOFORK")) B.fork_from(m);  // negative control: B starts empty
        std::vector<uint32_t> tail(ids.begin() + f, ids.begin() + f + 300);
        m.feed(tail, false, nullptr);
        B.feed(tail, false, nullptr);
        size_t ok = 0;
        for (uint32_t i = 0; i < T; i++) {
          std::vector<float> la, lb;
          m.forward({ids[f + 300 + i]}, 0, nullptr, &la);
          B.forward({ids[f + 300 + i]}, 0, nullptr, &lb);
          ok += la.size() == V && memcmp(la.data(), lb.data(), size_t(V) * 4) == 0;
        }
        printf("ftest fork at %zu: %zu/%u positions bit-identical\n", f, ok, T);
        bad |= ok != T;
      }
      return bad;
    } else if (mode == "kvtest") {
      // kv8 fidelity: dankattn <pack> kvtest <ids.bin> [N] [every]. Two models on the same weights, A with bf16
      // K/V caches and B with kv8, read ids[0:N] teacher-forced in 16-row steps; on every `every`-th step,
      // per row KL(A || B) and top-1 agreement over the full vocabulary, by context depth.
      const size_t N = argc > 4 ? size_t(atol(argv[4])) : ids.size();
      const uint32_t every = argc > 5 ? uint32_t(atoi(argv[5])) : 4;
      if (N > ids.size() || N + 16 > m.cap) mtl::die("kvtest: N exceeds ids or DANKATTN_CLI_CAP");
      qwen::kv8_force = 0;
      qwen::Model A(argv[1], m.cap, &m);
      qwen::kv8_force = 1;
      qwen::Model B(argv[1], m.cap, &m);
      qwen::kv8_force = -1;
      if (A.kv8 || !B.kv8) mtl::die("kvtest: kv8 override did not take");
      const uint32_t V = m.vocab;
      const size_t edges[] = {2048, 8192, 32768, 131072, SIZE_MAX};
      double kl[5] = {0}, klmax[5] = {0};
      size_t rows[5] = {0}, agree[5] = {0};
      std::vector<double> la_(V), lb_(V);
      for (size_t i = 0, step = 0; i + 16 <= N; i += 16, step++) {
        std::vector<uint32_t> c(ids.begin() + i, ids.begin() + i + 16);
        if (step % every) { A.forward(c, 0); B.forward(c, 0); continue; }
        std::vector<float> la, lb;
        A.forward(c, 0, nullptr, &la);
        B.forward(c, 0, nullptr, &lb);
        for (uint32_t r = 0; r < 16; r++) {
          const float* pa = la.data() + size_t(r) * V;
          const float* pb = lb.data() + size_t(r) * V;
          double ma = -1e30, mb = -1e30;
          uint32_t ta = 0, tb = 0;
          for (uint32_t v = 0; v < V; v++) {
            if (pa[v] > ma) { ma = pa[v]; ta = v; }
            if (pb[v] > mb) { mb = pb[v]; tb = v; }
          }
          double za = 0, zb = 0;
          for (uint32_t v = 0; v < V; v++) { za += exp(double(pa[v]) - ma); zb += exp(double(pb[v]) - mb); }
          const double lza = log(za) + ma, lzb = log(zb) + mb;
          double d = 0;
          for (uint32_t v = 0; v < V; v++) {
            const double lpa = double(pa[v]) - lza, lpb = double(pb[v]) - lzb;
            d += exp(lpa) * (lpa - lpb);
          }
          size_t b = 0;
          while (i + r >= edges[b]) b++;
          kl[b] += d; klmax[b] = std::max(klmax[b], d); rows[b]++; agree[b] += ta == tb;
        }
      }
      const char* names[] = {"0-2k", "2k-8k", "8k-32k", "32k-128k", "128k+"};
      for (int b = 0; b < 5; b++)
        if (rows[b]) printf("kvtest %-9s %6zu rows: mean KL %.5f, max %.4f, top-1 agree %.2f%%\n", names[b], rows[b],
                            kl[b] / rows[b], klmax[b], 100.0 * agree[b] / rows[b]);
      return 0;
    } else if (mode == "kftest") {
      // fork from a checkpoint: dankattn <pack> kftest <ids.bin> [T]. For several prompt splits f, model A
      // prefills ids[0:f+1500] (it runs ahead of the fork point, as a busy donor lane does), B forks from
      // A's newest checkpoint at or below f (fork_prefix) and prefills the rest of ids[0:f+300]; reference
      // R prefills ids[0:f+300] from scratch. B and R then decode T teacher-forced tokens: logits must be
      // equal bit for bit at every position.
      const uint32_t T = argc > 4 ? atoi(argv[4]) : 32;
      qwen::Model B(argv[1], m.cap, &m), R(argv[1], m.cap, &m);
      const uint32_t V = m.vocab;
      int bad = 0;
      for (size_t f : {size_t(2100), size_t(3000), size_t(4500), size_t(5333)}) {
        if (f + 1500 + 8 > m.cap || f + 300 + T > ids.size()) mtl::die("kftest: ids or cap too short");
        m.reset(); B.reset(); R.reset();
        m.feed(std::vector<uint32_t>(ids.begin(), ids.begin() + f + 1500), false, nullptr);
        const size_t p = B.fork_prefix(m, f);
        if (!p) mtl::die("kftest: no checkpoint below the fork point");
        B.feed(std::vector<uint32_t>(ids.begin() + p, ids.begin() + f + 300), false, nullptr);
        R.feed(std::vector<uint32_t>(ids.begin(), ids.begin() + f + 300), false, nullptr);
        size_t ok = 0;
        for (uint32_t i = 0; i < T; i++) {
          std::vector<float> lb, lr;
          B.forward({ids[f + 300 + i]}, 0, nullptr, &lb);
          R.forward({ids[f + 300 + i]}, 0, nullptr, &lr);
          ok += lb.size() == V && memcmp(lb.data(), lr.data(), size_t(V) * 4) == 0;
        }
        printf("kftest split %zu, forked at %zu: %zu/%u positions bit-identical\n", f, p, ok, T);
        bad |= ok != T;
      }
      return bad;
    } else if (mode == "ntest") {
      // n lanes: dankattn <pack> ntest <idsA.bin> <idsB.bin> [NL] [T] [rows] [stride] [OFF]
      // Lane 0 reads idsA[i]; lane k>0 reads idsB[OFF + k*STR + i] after a solo warmup of OFF tokens, so the
      // lanes sit at unrelated positions. Each lane is first run ALONE (decode + RA-row verify blocks) to
      // record the reference logits at every position. Then all lanes run TOGETHER: joint decode, then joint
      // verify blocks with per-lane commits. Every joint position must equal the solo reference bit for bit.
      const uint32_t NL = argc > 5 ? atoi(argv[5]) : 2, T = argc > 6 ? atoi(argv[6]) : 32;
      const uint32_t RA = argc > 7 ? atoi(argv[7]) : 1, STR = argc > 8 ? atoi(argv[8]) : 32;
      const uint32_t OFF = argc > 9 ? atoi(argv[9]) : 5;
      auto idsB = read_ids(argv[4]);
      if (NL < 2 || NL > uint32_t(qwen::NSLOT)) mtl::die("ntest: 2..NSLOT lanes");
      if (uint64_t(NL) * RA > qwen::VMAX) mtl::die("ntest: NL * rows exceeds VMAX");
      const uint32_t V = m.vocab;
      auto tok_of = [&](uint32_t k, size_t i) -> uint32_t {
        if (k == 0) return ids[i];
        const size_t j = OFF + size_t(k) * STR + i;
        if (j >= idsB.size()) mtl::die("ntest: lane past the end of idsB");
        return idsB[j];
      };
      std::vector<qwen::Model*> L;
      for (uint32_t k = 0; k < NL; k++) L.push_back(k ? new qwen::Model(argv[1], m.cap, &m) : &m);
      // ---- solo reference: decode T positions, then verify the same positions in RA-row blocks
      std::vector<std::vector<std::vector<float>>> S(NL), SV(NL);
      for (uint32_t k = 0; k < NL; k++) { S[k].resize(T); SV[k].resize(T); }
      double solo_decode = 0;
      for (uint32_t k = 0; k < NL; k++) {
        L[k]->reset();
        for (size_t i = 0; i < OFF && k; i++) L[k]->forward({tok_of(k, i)}, 0);
        for (size_t i = 0; i < T; i++) {
          double one = 0;
          L[k]->forward({tok_of(k, i + (k ? OFF : 0))}, 0, &one, &S[k][i]);
          solo_decode += one;
        }
      }
      // verify reference: fresh lane, warmup, then RA-row verify blocks (state only advanced by commit of 1)
      for (uint32_t k = 0; k < NL; k++) {
        L[k]->reset();
        for (size_t i = 0; i < OFF && k; i++) L[k]->forward({tok_of(k, i)}, 0);
        for (size_t b = 0; b < T; b += RA) {
          const uint32_t nb = uint32_t(std::min<size_t>(RA, T - b));
          std::vector<uint32_t> t;
          for (uint32_t r = 0; r < nb; r++) t.push_back(tok_of(k, b + r + (k ? OFF : 0)));
          std::vector<float> lg;
          L[k]->forward(t, 1, nullptr, &lg);
          for (uint32_t r = 0; r < nb; r++)
            SV[k][b + r].assign(lg.begin() + size_t(r) * V, lg.begin() + size_t(r + 1) * V);
          L[k]->commit(nb);  // solo accepts every row
        }
      }
      const double solo_avg = solo_decode / NL / T;
      // ---- joint decode: every lane one row per joint step
      for (auto* pr : L) pr->reset();
      for (uint32_t k = 1; k < NL; k++)
        for (size_t i = 0; i < OFF; i++) L[k]->forward({tok_of(k, i)}, 0);
      size_t ok = 0, tot = 0;
      double jsum = 0, maxms = 0;
      for (size_t i = 0; i < T; i++) {
        std::vector<std::vector<uint32_t>> tk(NL);
        for (uint32_t k = 0; k < NL; k++) tk[k] = {tok_of(k, i + (k ? OFF : 0))};
        std::vector<std::vector<float>> lg;
        double one = 0;
        m.forward_lanes(L, tk, 0, &lg, &one);
        jsum += one;
        maxms = std::max(maxms, one);
        for (uint32_t k = 0; k < NL; k++) { ok += memcmp(S[k][i].data(), lg[k].data(), size_t(V) * 4) == 0; tot++; }
      }
      const double jdec = jsum / T;
      printf("ntest decode %2u lanes: %zu/%zu bit-identical | joint %6.2f ms/step vs %6.2f ms summed solo (%.2fx)\n",
             NL, ok, tot, jdec, solo_avg * NL, solo_avg * NL / jdec);
      // ---- joint verify with per-lane commits
      for (auto* pr : L) pr->reset();
      for (uint32_t k = 1; k < NL; k++)
        for (size_t i = 0; i < OFF; i++) L[k]->forward({tok_of(k, i)}, 0);
      std::vector<size_t> ptr(NL, 0);
      for (uint32_t k = 0; k < NL; k++) ptr[k] = k ? OFF : 0;
      size_t vok = 0, vtot = 0, vsteps = 0;
      double vsum = 0;
      uint32_t seedr = 777;
      while ([&] { for (uint32_t k = 0; k < NL; k++) if (ptr[k] < T) return true; return false; }()) {
        std::vector<qwen::Model*> ln;
        std::vector<std::vector<uint32_t>> tk;
        std::vector<uint32_t> nb(NL, 0), row0(NL, 0), lidx(NL, 0);
        uint32_t acc = 0;
        for (uint32_t k = 0; k < NL; k++) {
          if (ptr[k] >= T) continue;
          nb[k] = uint32_t(std::min<size_t>(RA, T - ptr[k]));
          std::vector<uint32_t> t;
          for (uint32_t r = 0; r < nb[k]; r++) t.push_back(tok_of(k, ptr[k] + r));
          row0[k] = acc; lidx[k] = uint32_t(ln.size()); acc += nb[k];
          ln.push_back(L[k]);
          tk.push_back(t);
        }
        std::vector<std::vector<float>> lg;
        double one = 0;
        m.forward_lanes(ln, tk, 1, &lg, &one);
        vsum += one; vsteps++;
        for (uint32_t k = 0; k < NL; k++) {
          if (ptr[k] >= T) continue;
          const size_t base = k ? ptr[k] - OFF : ptr[k];  // position index into S/SV
          for (uint32_t r = 0; r < nb[k]; r++)
            vok += memcmp(SV[k][base + r].data(), lg[lidx[k]].data() + size_t(r) * V, size_t(V) * 4) == 0;
          vtot += nb[k];
          const uint32_t j = 1 + (seedr = seedr * 1103515245u + 12345u, (seedr >> 16) % nb[k]);
          L[k]->commit_lane(m, row0[k], j);
          ptr[k] += j;
        }
      }
      printf("ntest verify %2u lanes x %u rows: %zu/%zu bit-identical | joint %6.2f ms/step  (%zu joint steps)\n",
             NL, RA, vok, vtot, vsum / std::max<size_t>(vsteps, 1), vsteps);
      return (vok == vtot && ok == tot) ? 0 : 1;
    } else if (mode == "laneprof") {
      // step-time curve: dankattn <pack> laneprof <idsA.bin> <idsB.bin> [rows per lane] [STR] [OFF] [throwoff]
      // Times a joint step at N = 1..NSLOT lanes with `rows` rows each, no correctness work, then the same
      // N lanes served one after another (N x solo step). throwoff=0 enumerates tl_list lanes properly.
      auto idsB = read_ids(argv[4]);
      const uint32_t R = argc > 5 ? atoi(argv[5]) : 1, STR = argc > 6 ? atoi(argv[6]) : 40;
      const uint32_t OFF = argc > 7 ? atoi(argv[7]) : 6;
      const size_t T = 64;
      std::vector<qwen::Model*> L;
      for (uint32_t k = 0; k < uint32_t(qwen::NSLOT); k++) L.push_back(k ? new qwen::Model(argv[1], m.cap, &m) : &m);
      auto tok_of = [&](uint32_t k, size_t i) -> uint32_t {
        if (k == 0) return ids[i];
        const size_t j = OFF + size_t(k) * STR + i;
        return j < idsB.size() ? idsB[j] : ids[i];
      };
      for (auto* p : L) p->reset();
      for (uint32_t k = 1; k < uint32_t(qwen::NSLOT); k++)
        for (size_t i = 0; i < OFF; i++) L[k]->forward({tok_of(k, i)}, 0);
      printf("laneprof: %u rows per lane, VMAX %u\n", R, qwen::VMAX);
      double prev = 0;
      for (uint32_t N = 1; N <= uint32_t(qwen::NSLOT); N++) {
        if (uint64_t(N) * R > qwen::VMAX) break;
        std::vector<qwen::Model*> ln(L.begin(), L.begin() + N);
        auto batch = [&](uint32_t base) {
          std::vector<std::vector<uint32_t>> tk(N);
          for (uint32_t k = 0; k < N; k++)
            for (uint32_t r = 0; r < R; r++) tk[k].push_back(tok_of(k, base + r));
          return tk;
        };
        std::vector<std::vector<float>> lg;
        double wms;
        m.forward_lanes(ln, batch(3), 1, &lg, &wms);  // warm
        double jsum = 0;
        const int REPS = 5;
        for (int rep = 0; rep < REPS; rep++) {
          m.forward_lanes(ln, batch(3), 1, &lg, &wms);
          jsum += wms;
        }
        const double joint = jsum / REPS;
        printf("N=%u rows=%u  joint %6.2f ms  per-lane %6.2f ms  aggregate %5.1f%%  marginal %+6.2f ms/lane\n",
               N, N * R, joint, joint / N, 100.0 * N * R / joint, N == 1 ? 0.0 : joint - prev);
        prev = joint;
      }
      return 0;
    } else if (mode == "jtest") {
      // joint speculation: dankattn <pack> jtest <ids.bin> <n> [NL] [spec 0|1] [temperature]
      // NL lanes each generate n tokens from a distinct slice of ids: first alone through generate()
      // (the reference), then together through generate_spec_lanes. Token streams must be identical.
      const uint32_t ntok = argc > 4 ? atoi(argv[4]) : 48;
      const uint32_t NL = argc > 5 ? atoi(argv[5]) : 2;
      const bool sp = argc > 6 ? atoi(argv[6]) : 1;
      const size_t SL = 48;  // prompt length per lane
      if (ids.size() < SL * NL) mtl::die("jtest: prompt file too short for NL lanes");
      std::vector<std::vector<uint32_t>> prompts(NL);
      for (uint32_t k = 0; k < NL; k++) prompts[k].assign(ids.begin() + k * SL, ids.begin() + k * SL + SL);
      std::vector<qwen::Model*> L;
      for (uint32_t k = 0; k < NL; k++) L.push_back(k ? new qwen::Model(argv[1], m.cap, &m) : &m);
      // Match the spec test sampler, with a distinct reproducible seed per lane.
      if (argc > 7) {
        for (uint32_t k = 0; k < NL; k++) {
          L[k]->temp = atof(argv[7]);
          L[k]->top_p = 0.95f;
          L[k]->top_k = 20;
          L[k]->sample_seed = 0x1234ABCDull + k;
        }
      }
      // reference: each lane alone, spec or plain
      std::vector<std::vector<uint32_t>> ref(NL);
      double solo_wall = 0;
      uint32_t solo_rounds = 0, solo_acc = 0;
      for (uint32_t k = 0; k < NL; k++) {
        qwen::SpecStats s1;
        L[k]->reset();
        const auto t0 = std::chrono::steady_clock::now();
        if (sp) ref[k] = L[k]->generate_spec(prompts[k], ntok, &s1);
        else {
          L[k]->generate(prompts[k], ntok, false, [&](uint32_t t) { ref[k].push_back(t); return true; }, &s1);
        }
        solo_wall += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        solo_rounds += s1.rounds;
        solo_acc += s1.accepted;
      }
      // joint decoding stops a lane at end-of-sequence; the reference runs on past it
      for (auto& r : ref)
        if (auto it = std::find(r.begin(), r.end(), m.eos); it != r.end()) r.erase(it + 1, r.end());
      // joint
      qwen::SpecStats sj;
      m.t_encode = m.t_host = 0;
      const auto j0 = std::chrono::steady_clock::now();
      auto got = m.generate_spec_lanes(m, L, prompts, ntok, &sj);
      const double joint_wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - j0).count();
      size_t ok = 0, tot = 0;
      for (uint32_t k = 0; k < NL; k++) {
        const size_t nn = std::min(ref[k].size(), got[k].size());
        for (size_t i = 0; i < nn; i++) { ok += ref[k][i] == got[k][i]; tot++; }
        ok += (ref[k].size() == got[k].size()) * 1;
        tot += 1;
      }
      for (uint32_t k = 0; k < NL; k++) {
        size_t i = 0;
        while (i < ref[k].size() && i < got[k].size() && ref[k][i] == got[k][i]) i++;
        if (i < ref[k].size() || i < got[k].size())
          fprintf(stderr, "LANE %u: ref %zu tokens, joint %zu, first difference at %zu (ref %d, joint %d, eos %u)\n", k, ref[k].size(),
                  got[k].size(), i, i < ref[k].size() ? int(ref[k][i]) : -1, i < got[k].size() ? int(got[k][i]) : -1, m.eos);
      }
      for (uint32_t k = 0; k < NL; k++) {
        fprintf(stderr, "OUT ref[%u] ", k);
        for (size_t i = 0; i < std::min<size_t>(ref[k].size(), 12); i++) fprintf(stderr, "%u ", ref[k][i]);
        fprintf(stderr, "\nOUT got[%u] ", k);
        for (size_t i = 0; i < std::min<size_t>(got[k].size(), 12); i++) fprintf(stderr, "%u ", got[k][i]);
        fprintf(stderr, "\n");
      }
      printf("jtest spec=%d %u lanes x %u tokens: %zu/%zu match | rounds %u, %.2f tok/round, %.2f drafts/round, %.2f accepted/round\n",
             int(sp), NL, ntok, ok, tot, sj.rounds, NL * ntok / double(std::max(1u, sj.rounds)),
             double(sj.drafted) / std::max(1u, sj.rounds), double(sj.accepted) / std::max(1u, sj.rounds));
      printf("jtest solo (slot path): %.2f accepted/round per lane over %u rounds\n", double(solo_acc) / std::max(1u, solo_rounds), solo_rounds);
      printf("jtest GPU per round: drafts %.2f ms, verify %.2f ms (%.1f rows), commit %.2f ms\n", sj.draft_ms / std::max(1u, sj.rounds),
             sj.verify_ms / std::max(1u, sj.rounds), double(sj.rows) / std::max(1u, sj.rounds), sj.commit_ms / std::max(1u, sj.rounds));
      printf("jtest wall: solo %.0f ms (%.1f tok/s/lane), joint %.0f ms (%.1f tok/s/lane, %.1f aggregate)\n",
             solo_wall, NL * ntok * 1000.0 / solo_wall / NL, joint_wall, NL * ntok * 1000.0 / joint_wall / NL,
             NL * ntok * 1000.0 / joint_wall);
      return ok == tot ? 0 : 1;
    } else if (mode == "ltest") {
      // lanes: dankattn <pack> ltest <idsA.bin> <idsB.bin> [T] [rowsA] [rowsB]
      // Two conversations, each run alone (one token per step), then together: (1) one token per lane
      // per joint step, (2) joint verify blocks of rowsA / rowsB rows with pseudo-random acceptance and
      // per-lane commits. Every position's logits must equal the solo run's bit for bit.
      auto idsB = read_ids(argv[4]);
      const size_t T = std::min<size_t>(std::min(ids.size(), idsB.size() - (argc > 8 ? atoi(argv[8]) : 5)), argc > 5 ? atoi(argv[5]) : 32);
      const uint32_t RA = argc > 6 ? atoi(argv[6]) : 3, RB = argc > 7 ? atoi(argv[7]) : 5, OFF = argc > 8 ? atoi(argv[8]) : 5;
      qwen::Model m2(argv[1], m.cap, &m);
      const uint32_t V = m.vocab;
      std::vector<std::vector<float>> SA(T), SB(T + OFF);
      double solo_ms = 0, ms = 0;
      m.reset();
      for (size_t i = 0; i < T; i++) { m.forward({ids[i]}, 0, &ms, &SA[i]); solo_ms += ms; }
      m2.reset();
      for (size_t i = 0; i < T + OFF; i++) { m2.forward({idsB[i]}, 0, &ms, &SB[i]); if (i >= OFF) solo_ms += ms; }
      auto same = [&](const std::vector<float>& a, const float* b) { return memcmp(a.data(), b, size_t(V) * 4) == 0; };
      // (1) joint decode, lane B five positions ahead of lane A
      m.reset(); m2.reset();
      for (size_t i = 0; i < OFF; i++) m2.forward({idsB[i]}, 0);
      size_t okA = 0, okB = 0;
      double joint_ms = 0;
      for (size_t i = 0; i < T; i++) {
        std::vector<std::vector<float>> lg;
        m.forward_lanes({&m, &m2}, {{ids[i]}, {idsB[OFF + i]}}, 0, &lg, &ms);
        joint_ms += ms;
        okA += same(SA[i], lg[0].data());
        okB += same(SB[OFF + i], lg[1].data());
      }
      printf("ltest decode: lane A %zu/%zu, lane B %zu/%zu bit-identical; %.2f ms per joint step vs %.2f ms for the two solo steps\n",
             okA, T, okB, T, joint_ms / T, solo_ms / T);
      // (2) joint verify + per-lane commit
      m.reset(); m2.reset();
      for (size_t i = 0; i < OFF; i++) m2.forward({idsB[i]}, 0);
      size_t iA = 0, iB = 0, vA = 0, vB = 0, steps = 0;
      uint32_t seedr = 12345;
      double vms = 0;
      while (iA < T || iB < T) {
        std::vector<qwen::Model*> ln;
        std::vector<std::vector<uint32_t>> tk;
        uint32_t nA = 0, nB = 0;
        if (iA < T) { nA = uint32_t(std::min<size_t>(RA, T - iA)); ln.push_back(&m); tk.emplace_back(ids.begin() + iA, ids.begin() + iA + nA); }
        if (iB < T) { nB = uint32_t(std::min<size_t>(RB, T - iB)); ln.push_back(&m2); tk.emplace_back(idsB.begin() + OFF + iB, idsB.begin() + OFF + iB + nB); }
        std::vector<std::vector<float>> lg;
        m.forward_lanes(ln, tk, 1, &lg, &ms);
        vms += ms;
        steps++;
        size_t k = 0;
        uint32_t row0 = 0;
        if (nA) {
          seedr = seedr * 1103515245u + 12345u;
          const uint32_t j = 1 + (seedr >> 16) % nA;
          for (uint32_t r = 0; r < j; r++) vA += same(SA[iA + r], lg[k].data() + size_t(r) * V);
          m.commit_lane(m, row0, j);
          iA += j; row0 += nA; k++;
        }
        if (nB) {
          seedr = seedr * 1103515245u + 12345u;
          const uint32_t j = 1 + (seedr >> 16) % nB;
          for (uint32_t r = 0; r < j; r++) vB += same(SB[OFF + iB + r], lg[k].data() + size_t(r) * V);
          m2.commit_lane(m, row0, j);
          iB += j;
        }
      }
      printf("ltest verify: lane A %zu/%zu, lane B %zu/%zu bit-identical over %zu joint verify steps (%u + %u rows), %.2f ms per step\n",
             vA, T, vB, T, steps, RA, RB, vms / steps);
      return okA == T && okB == T && vA == T && vB == T ? 0 : 1;
    } else if (mode == "vtest") {
      // verify/commit invariance: logits of every position fed one token at a time vs fed
      // through 4-row verify blocks with pseudo-random acceptance; must match bit for bit.
      const size_t T = std::min<size_t>(ids.size(), argc > 4 ? atoi(argv[4]) : 64);
      const uint32_t V = m.vocab;
      std::vector<std::vector<float>> A(T), B(T);
      m.reset();
      for (size_t i = 0; i < T; i++) { std::vector<float> lg; m.forward({ids[i]}, 0, nullptr, &lg); A[i] = lg; }
      m.reset();
      uint32_t seedr = 12345;
      size_t i = 0, blocks = 0;
      while (i < T) {
        const uint32_t BS = argc > 5 ? atoi(argv[5]) : 4;
        const uint32_t nb = uint32_t(std::min<size_t>(BS, T - i));
        std::vector<uint32_t> blk(ids.begin() + i, ids.begin() + i + nb);
        std::vector<float> lg;
        m.forward(blk, 1, nullptr, &lg);
        seedr = seedr * 1103515245u + 12345u;
        const uint32_t j = 1 + (seedr >> 16) % nb;
        for (uint32_t r = 0; r < j; r++) B[i + r].assign(lg.begin() + size_t(r) * V, lg.begin() + size_t(r + 1) * V);
        m.commit(j);
        i += j;
        blocks++;
      }
      size_t same = 0, worst = 0;
      double maxd = 0;
      for (size_t t = 0; t < T; t++) {
        bool eq = memcmp(A[t].data(), B[t].data(), size_t(V) * 4) == 0;
        same += eq;
        for (uint32_t v = 0; v < V; v++) {
          double d = fabs(double(A[t][v]) - double(B[t][v]));
          if (d > maxd) { maxd = d; worst = t; }
        }
      }
      printf("vtest: %zu positions, %zu verify blocks: %zu/%zu bit-identical, max |diff| %.3g (pos %zu)\n", T, blocks, same, T, maxd, worst);
      return same == T ? 0 : 1;
    } else if (mode == "rtest") {
      // expert sharing inside a block of M rows (last layer's routing): dankattn <pack> rtest <ids.bin> <M> <ctx>
      const uint32_t M = argc > 4 ? atoi(argv[4]) : 16, ctx = argc > 5 ? atoi(argv[5]) : 512;
      for (size_t i = 0; i < ctx; i += qwen::MP)
        m.step(std::vector<uint32_t>(ids.begin() + i, ids.begin() + std::min<size_t>(i + qwen::MP, ctx)));
      double sum = 0; uint32_t blocks = 0, mn = 1u << 30, mx = 0;
      for (size_t i = ctx; i + M <= ids.size() && blocks < 40; i += M, blocks++) {
        m.step(std::vector<uint32_t>(ids.begin() + i, ids.begin() + i + M));
        const uint32_t* t = (const uint32_t*)m.topi.contents;
        std::vector<uint32_t> v(t, t + M * m.topk);
        std::sort(v.begin(), v.end());
        const uint32_t d = uint32_t(std::unique(v.begin(), v.end()) - v.begin());
        sum += d; mn = std::min(mn, d); mx = std::max(mx, d);
      }
      printf("rtest M=%u: %u blocks, distinct experts per block mean %.1f (min %u, max %u) of %u slots -> %.0f%% of the slot path's expert bytes\n",
             M, blocks, sum / blocks, mn, mx, M * m.topk, 100.0 * sum / blocks / (M * m.topk));
    } else if (mode == "mprof") {
      // per-op GPU time of one single-row MTP draft call: dankattn <pack> mprof <ids.bin> [steps]
      const uint32_t steps = argc > 4 ? atoi(argv[4]) : 40;
      for (size_t i = 0; i < 256 && i < ids.size(); i += qwen::MP)
        m.step(std::vector<uint32_t>(ids.begin() + i, ids.begin() + std::min<size_t>(i + qwen::MP, 256)));
      std::map<std::string, double> prof;
      double plain = 0;
      for (uint32_t s = 0; s < steps; s++) {
        double ms;
        m.mtp_forward({ids[s]}, m.seed_h, 0, &ms);
        plain += ms;
        m.mtp_profile = &prof;
        m.mtp_forward({ids[s]}, m.seed_h, 0, nullptr);
        m.mtp_profile = nullptr;
      }
      double tot = 0;
      std::vector<std::pair<double, std::string>> v;
      for (auto& [k, ms] : prof) { v.push_back({ms / steps, k}); tot += ms / steps; }
      std::sort(v.rbegin(), v.rend());
      printf("MTP draft call %.3f ms (unprofiled)  sum of ops %.3f ms (profiled)\n", plain / steps, tot);
      for (auto& [ms, k] : v) printf("  %-22s %8.3f ms  %5.1f%%\n", k.c_str(), ms, 100 * ms / tot);
    } else if (mode == "sdump") {
      // per-dispatch stage descriptors of one decode step: DANKATTN_AUDIT=1 dankattn <pack> sdump <ids.bin> [M] [ctx]
      // CSV on stdout: one line per dispatch (op, function, barrier before it, grid, threads, declared weight bytes),
      // plus the router's distinct experts per layer. Analysis only; the step itself is encoded as in production.
      if (!dankattn::audit::on()) { fprintf(stderr, "sdump: set DANKATTN_AUDIT=1\n"); return 2; }
      const uint32_t M = argc > 4 ? atoi(argv[4]) : 1;
      const uint32_t ctx = uint32_t(std::min<size_t>(argc > 5 ? atoi(argv[5]) : 1024, ids.size() - M));
      for (size_t i = 0; i < ctx; i += qwen::MP)
        m.step(std::vector<uint32_t>(ids.begin() + i, ids.begin() + std::min<size_t>(i + qwen::MP, ctx)));
      m.dump_nslots = m.C.buf(size_t(m.nL) * 4);
      if (m.mtl4) m.mtl4->add_buffers({m.dump_nslots});
      memset(m.dump_nslots.contents, 0xff, size_t(m.nL) * 4);
      const std::vector<uint32_t> t(ids.begin() + ctx, ids.begin() + ctx + M);
      double plain = 0;
      const int NT = 20;
      for (int s = 0; s < NT + 3; s++) {  // timed steps at the same position (rolled back), the first 3 warm
        double ms = 0;
        m.step(t, &ms);
        if (s >= 3) plain += ms;
        m.pos -= M; m.history.resize(m.history.size() - M);
      }
      dankattn::audit::log().clear();
      dankattn::audit::cur_bytes() = 0;
      dankattn::audit::cur_grouped() = 0;
      dankattn::audit::recording() = true;
      m.step(t);
      dankattn::audit::recording() = false;
      m.pos -= M; m.history.resize(m.history.size() - M);
      printf("# sdump M=%u ctx=%u step_ms=%.4f nL=%u topk=%u E=%u\n", M, ctx, plain / NT, m.nL, m.topk, m.E);
      const uint32_t* ns = (const uint32_t*)m.dump_nslots.contents;
      printf("# nslots");
      for (uint32_t li = 0; li < m.nL; li++) printf(" %u", ns[li]);
      printf("\n");
      printf("idx,op,fn,barrier,forced,gx,gy,gz,tx,ty,tz,indirect,wbytes,grouped,nranges\n");
      const auto& v = dankattn::audit::log();
      for (size_t i = 0; i < v.size(); i++) {
        const auto& d = v[i];
        printf("%zu,%s,%s,%d,%d,%u,%u,%u,%u,%u,%u,%d,%.0f,%u,%zu\n", i, d.op.c_str(), d.fn.c_str(), int(d.barrier), int(d.forced),
               d.g[0], d.g[1], d.g[2], d.t[0], d.t[1], d.t[2], int(d.ind), d.wbytes, d.grouped, d.r.size());
      }
    } else if (mode == "prof") {
      // per-op GPU time of decode steps at M rows: dankattn <pack> prof <ids.bin> <M> <steps>
      uint32_t M = argc > 4 ? atoi(argv[4]) : 1, steps = argc > 5 ? atoi(argv[5]) : 20;
      const uint32_t warm = getenv("DANKATTN_PROF_CTX") ? atoi(getenv("DANKATTN_PROF_CTX")) : 256;
      // warm context: min(warm, ids) tokens (a file shorter than warm used to be read past its end)
      const size_t wn = std::min<size_t>(warm, ids.size());
      if (ids.size() < M) { fprintf(stderr, "prof: ids file has %zu tokens < M\n", ids.size()); return 2; }
      for (size_t i = 0; i < wn; i += qwen::MP)
        m.step(std::vector<uint32_t>(ids.begin() + i, ids.begin() + std::min<size_t>(i + qwen::MP, wn)));
      if (wn < warm) fprintf(stderr, "prof: context %zu tokens (ids file shorter than %u)\n", wn, warm);
      std::map<std::string, double> prof;
      double plain = 0;
      for (uint32_t s = 0; s < steps; s++) {
        std::vector<uint32_t> t(ids.begin(), ids.begin() + M);
        double ms;
        m.step(t, &ms);
        plain += ms;
        m.pos -= M; m.history.resize(m.history.size() - M);
        m.step(t, nullptr, nullptr, &prof);
        m.pos -= M; m.history.resize(m.history.size() - M);
      }
      double tot = 0;
      std::vector<std::pair<double, std::string>> v;
      for (auto& [k, ms] : prof) { v.push_back({ms / steps, k}); tot += ms / steps; }
      std::sort(v.rbegin(), v.rend());
      printf("M=%u  step %.3f ms (unprofiled)  sum of ops %.3f ms (profiled)\n", M, plain / steps, tot);
      for (auto& [ms, k] : v) printf("  %-22s %8.3f ms  %5.1f%%\n", k.c_str(), ms, 100 * ms / tot);
    } else if (mode == "qsatest") {
      // logits hash of decode/verify steps at long context: dankattn <pack> qsatest <ids.bin> <ctx>
      // Compare a run with DANKATTN_QSA_MT_NB=0 (one-threadgroup select) against the default (chunked select).
      const uint32_t N = atoi(argv[4]);
      if (ids.size() < N + 64) { fprintf(stderr, "qsatest: ids too short\n"); return 2; }
      for (size_t i = 0; i < N; i += qwen::MP)
        m.step(std::vector<uint32_t>(ids.begin() + i, ids.begin() + std::min<size_t>(N, i + qwen::MP)));
      uint64_t h = 1469598103934665603ull;
      size_t off = N;
      for (uint32_t M : {1u, 1u, 4u, 4u, 16u, 16u, 1u}) {
        auto toks = m.step(std::vector<uint32_t>(ids.begin() + off, ids.begin() + off + M));
        off += M;
        const uint8_t* p = (const uint8_t*)m.logits.contents;
        for (size_t b = 0; b < size_t(M) * m.lm_head.N * 4; b++) h = (h ^ p[b]) * 1099511628211ull;
        for (uint32_t t : toks) h = (h ^ t) * 1099511628211ull;
      }
      printf("qsatest ctx %u qmt_nb %u blocks %u hash %016llx\n", N, m.qmt_nb, N / m.ratio, (unsigned long long)h);
    } else if (mode == "pcachetest") {
      // SSD prefix cache as the server uses it: dankattn <pack> pcachetest <ids.bin> [n_prefill] [n_gen] [spec 0|1]
      // Turn 1 of conversation A (generate), save; turn 2 of A run straight on (the reference); then another
      // conversation takes the model, A's file is loaded and turn 2 runs again. Passes when turn 2 after the load
      // resumes from the whole saved prefix and matches the reference token for token. Rounds and accepted drafts
      // are printed for both: with the drafter state restored they match too.
      const uint32_t N = argc > 4 ? uint32_t(atoi(argv[4])) : std::min<uint32_t>(4096u, uint32_t(ids.size() / 2));
      const uint32_t G = argc > 5 ? uint32_t(atoi(argv[5])) : 32u;
      const bool sp = argc > 6 && atoi(argv[6]);
      const uint32_t EXT = 64;  // turn 2 adds the reply and EXT more prompt tokens
      if (ids.size() < size_t(N) * 2 + EXT + 1 || N < 2048) { fprintf(stderr, "pcachetest: ids too short (need 2*N+%u, N >= 2048)\n", EXT); return 2; }
      auto run = [&](const std::vector<uint32_t>& p, qwen::SpecStats* st) {
        std::vector<uint32_t> o;
        m.lk.set_prediction({});  // per request, as set_sampling does in the server
        m.generate(p, G, sp, [&](uint32_t t) { o.push_back(t); return true; }, st);
        return o;
      };
      std::vector<uint32_t> A(ids.begin(), ids.begin() + N);
      m.reset();
      const auto r1 = run(A, nullptr);
      std::vector<uint32_t> A2 = A;
      A2.insert(A2.end(), r1.begin(), r1.end());
      A2.insert(A2.end(), ids.begin() + N, ids.begin() + N + EXT);
      const std::string tmp = std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/dankattn_pcachetest.q4p";
      double sms = 0.0, lms = 0.0;
      size_t bytes = 0;
      if (!m.save_prefix(tmp, &sms, &bytes)) { fprintf(stderr, "pcachetest: save_prefix failed\n"); return 1; }
      const uint32_t saved = m.pos;
      qwen::SpecStats s_ref, s_got;
      const auto ref = run(A2, &s_ref);
      // another conversation on the same first 1,024 tokens (a shared system prompt) takes the model
      std::vector<uint32_t> B(ids.begin(), ids.begin() + 1024);
      B.insert(B.end(), ids.begin() + N + EXT, ids.begin() + N + EXT + (N - 1024));
      run(B, nullptr);
      if (!m.load_prefix(tmp, &lms)) { unlink(tmp.c_str()); fprintf(stderr, "pcachetest: load_prefix failed\n"); return 1; }
      unlink(tmp.c_str());
      const auto got = run(A2, &s_got);
      const bool eq = ref == got, full = s_got.reused == saved;
      printf("pcachetest(spec=%d) N=%u G=%u: %.1f MB, save %.1f ms, load %.1f ms; turn 2 reused %u of %u saved "
             "(reference %u), rounds %u/%u, accepted %u/%u — %s%s\n",
             sp, N, G, bytes / 1e6, sms, lms, s_got.reused, saved, s_ref.reused, s_got.rounds, s_ref.rounds,
             s_got.accepted, s_ref.accepted, eq ? "BIT-IDENTICAL" : "MISMATCH", full ? "" : " (PARTIAL REUSE)");
      return eq && full ? 0 : 1;
    } else if (mode == "ctxprof") {
      // decode step time vs context, one prefill: dankattn <pack> ctxprof <ids.bin> <ctx,ctx,...> [steps]
      // At each checkpoint: unprofiled M=1 / M=4 step time, greedy and sampled (T=1, top_p .95, top_k 20),
      // then one profiled M=4 step; the probe tokens are rolled back so the context keeps growing from ids.
      std::vector<uint32_t> cps;
      for (const char* s = argv[4]; *s;) { cps.push_back(uint32_t(strtoul(s, (char**)&s, 10))); if (*s == ',') s++; }
      const uint32_t steps = argc > 5 ? atoi(argv[5]) : 8;
      size_t fed = 0;
      for (uint32_t cp : cps) {
        if (cp > ids.size()) { fprintf(stderr, "ctxprof: ids has %zu tokens < %u\n", ids.size(), cp); break; }
        auto tp = std::chrono::steady_clock::now();
        for (; fed < cp; fed += std::min<size_t>(qwen::MP, cp - fed))
          m.step(std::vector<uint32_t>(ids.begin() + fed, ids.begin() + fed + std::min<size_t>(qwen::MP, cp - fed)));
        const double pf_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count();
        auto timed = [&](uint32_t M, float temp) {
          m.temp = temp; m.top_p = temp > 0 ? 0.95f : 1.0f; m.top_k = temp > 0 ? 20 : 0; m.sample_seed = 0x1234ABCDull;
          std::vector<uint32_t> t(ids.begin(), ids.begin() + M);
          double tot = 0;
          for (uint32_t s = 0; s < steps + 1; s++) {
            double ms;
            m.step(t, &ms);
            if (s) tot += ms;  // first step warms
            m.pos -= M; m.history.resize(m.history.size() - M);
          }
          return tot / steps;
        };
        const double g1 = timed(1, 0), g4 = timed(4, 0), s1 = timed(1, 1.0f), s4 = timed(4, 1.0f);
        m.temp = 0; m.top_p = 1.0f; m.top_k = 0;
        std::map<std::string, double> prof;
        { std::vector<uint32_t> t(ids.begin(), ids.begin() + 4);
          for (uint32_t s = 0; s < 3; s++) { m.step(t, nullptr, nullptr, &prof); m.pos -= 4; m.history.resize(m.history.size() - 4); } }
        printf("CTX %u  prefill+%.1fs  M1 %.3f ms  M4 %.3f ms  M1T1 %.3f ms  M4T1 %.3f ms  |", cp, pf_s, g1, g4, s1, s4);
        for (const char* k : {"qsa_sc", "qsa", "attn_rows", "attn_blocks", "attn_prep", "attn_merge", "sample", "argmax"})
          if (prof.count(k)) printf(" %s %.3f", k, prof[k] / 3);
        printf("\n");
        fflush(stdout);
      }
    } else if (mode == "walltest") {
      // host share of a decode step: dankattn <pack> walltest <ids.bin> [T=48] [warm=1024]
      // Wall clock vs GPU time and ops encoded per step, for a one-row slot step (m.step) and for joint one-row
      // lane steps (forward_lanes, WALLTEST_LANES, default 1,2,4,8). wall - GPU = encode + commit + wait + readback.
      const uint32_t T = argc > 4 ? atoi(argv[4]) : 48, WARM = argc > 5 ? atoi(argv[5]) : 1024;
      std::vector<uint32_t> counts;
      {
        std::string s = getenv("WALLTEST_LANES") ? getenv("WALLTEST_LANES") : "1,2,4,8";
        for (size_t i = 0; i < s.size();) { size_t j = s.find(',', i); if (j == std::string::npos) j = s.size(); counts.push_back(atoi(s.substr(i, j - i).c_str())); i = j + 1; }
      }
      const uint32_t NMAX = *std::max_element(counts.begin(), counts.end());
      if (NMAX > uint32_t(qwen::NSLOT) || NMAX > qwen::VMAX) mtl::die("walltest: more lanes than NSLOT or VMAX");
      if (ids.size() < size_t(WARM) * NMAX + T + 2) mtl::die("walltest: ids file too short");
      using clk = std::chrono::steady_clock;
      auto& ops = dankattn::Rec::op_count();
      {  // slot: one-row decode steps, the token fed back
        m.reset();
        m.feed(std::vector<uint32_t>(ids.begin(), ids.begin() + WARM), false, nullptr);
        uint32_t x = ids[WARM];
        for (int i = 0; i < 4; i++) x = m.step({x})[0];  // warm
        double g = 0, w = 0; uint64_t o0 = ops;
        for (uint32_t t = 0; t < T; t++) {
          double ms = 0;
          auto t0 = clk::now();
          x = m.step({x}, &ms)[0];
          w += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
          g += ms;
        }
        printf("walltest slot  1 row : wall %6.2f ms  GPU %6.2f ms  host %5.2f ms (%4.1f%%)  ops/step %llu\n", w / T, g / T,
               (w - g) / T, 100 * (w - g) / w, (unsigned long long)((ops - o0) / T));
      }
      std::vector<qwen::Model*> L{&m};
      for (uint32_t k = 1; k < NMAX; k++) L.push_back(new qwen::Model(argv[1], m.cap, &m));
      const size_t STR = (ids.size() - WARM - T - 1) / NMAX;
      for (uint32_t NL : counts) {
        for (uint32_t k = 0; k < NL; k++) {
          L[k]->reset();
          L[k]->feed(std::vector<uint32_t>(ids.begin() + k * STR, ids.begin() + k * STR + WARM), false, nullptr);
        }
        std::vector<qwen::Model*> act(L.begin(), L.begin() + NL);
        std::vector<std::vector<uint32_t>> tk(NL);
        for (uint32_t k = 0; k < NL; k++) tk[k] = {ids[k * STR + WARM]};
        for (int i = 0; i < 4; i++) {  // warm
          auto o = m.forward_lanes(act, tk, 0);
          for (uint32_t k = 0; k < NL; k++) tk[k] = {o[k].back()};
        }
        double g = 0, w = 0; uint64_t o0 = ops;
        for (uint32_t t = 0; t < T; t++) {
          double ms = 0;
          auto t0 = clk::now();
          auto o = m.forward_lanes(act, tk, 0, nullptr, &ms);
          w += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
          g += ms;
          for (uint32_t k = 0; k < NL; k++) tk[k] = {o[k].back()};
        }
        printf("walltest lanes %2u rows: wall %6.2f ms  GPU %6.2f ms  host %5.2f ms (%4.1f%%)  ops/step %llu  %5.1f tok/s\n", NL,
               w / T, g / T, (w - g) / T, 100 * (w - g) / w, (unsigned long long)((ops - o0) / T), NL * 1000.0 * T / w);
      }
      return 0;
    } else if (mode == "idletest") {
      // first-step latency after an idle gap: dankattn <pack> idletest <ids.bin> <idle seconds>
      const int idle = argc > 4 ? atoi(argv[4]) : 20;
      m.step(std::vector<uint32_t>(ids.begin(), ids.begin() + 64));
      auto timed = [&](const char* tag) {
        for (int i = 0; i < 4; i++) {
          auto t0 = std::chrono::steady_clock::now();
          m.step({ids[64 + i]});
          m.pos -= 1; m.history.resize(m.history.size() - 1);
          printf("%s step %d: %.1f ms wall\n", tag, i,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
      };
      timed("warm");
      sleep(idle);
      timed("after idle");
    } else if (mode == "gen") {
      int n = argc > 4 ? atoi(argv[4]) : 32;
      double pre_ms = 0;
      std::vector<uint32_t> last;
      auto t0 = std::chrono::steady_clock::now();
      for (size_t i = 0; i < ids.size(); i += qwen::MP) {
        std::vector<uint32_t> chunk(ids.begin() + i, ids.begin() + std::min(ids.size(), i + qwen::MP));
        double ms;
        last = m.step(chunk, &ms);
        pre_ms += ms;
      }
      auto t1 = std::chrono::steady_clock::now();
      uint32_t tok = last.back();
      std::vector<uint32_t> out{tok};
      qwen::SpecStats stats;
      if (n > 1) m.plain_decode(tok, uint32_t(n - 1), [&](uint32_t t) { out.push_back(t); return true; }, &stats);
      const double dec_ms = stats.verify_ms;
      auto t2 = std::chrono::steady_clock::now();
      for (auto t : out) printf("%u ", t);
      printf("\n");
      double wall_pre = std::chrono::duration<double>(t1 - t0).count(), wall_dec = std::chrono::duration<double>(t2 - t1).count();
      fprintf(stderr, "prefill %zu tok: %.0f ms GPU (%.0f tok/s wall)\ndecode %d tok: %.2f ms/tok GPU, %.1f tok/s wall\n",
              ids.size(), pre_ms, ids.size() / wall_pre, n - 1, dec_ms / std::max(1, n - 1), (n - 1) / wall_dec);
    }
  }
}
