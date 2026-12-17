// GPU unit test & latency benchmark for engine/core/gpu_sample.h (dank_sample_masked_lp)
// vs CPU reference engine/core/sample.h across V = 200,704 logits (greedy, masked OPMK,
// temperature+top_k+min_p, and logprobs + top-20 logprobs).
#define DANKATTN_MTL4_IMPL  // this program uses the Metal 4 runtime without engine/model.mm, which otherwise defines it
#include "../engine/core/gpu_sample.h"
#include "../engine/core/pack.h"
#include "../engine/core/sample.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
  mtl::Ctx C;
  dankattn::GpuSampler gs;

  constexpr uint32_t V = 200704;
  id<MTLBuffer> lg_buf = C.buf(size_t(V) * 4u);
  float* lg = (float*)lg_buf.contents;
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 3.0f);
  for (uint32_t i = 0; i < V; i++) lg[i] = nd(rng);
  // Plant distinct high logits + an exact tie to exercise tie-breaking
  lg[12345] = 18.5f;
  lg[54321] = 18.5f;
  lg[99999] = 17.2f;
  lg[77777] = 16.8f;

  std::vector<uint32_t> mask_ids;
  for (uint32_t i = 0; i < V; i += 17) mask_ids.push_back(i);
  mask_ids.push_back(54321);
  mask_ids.push_back(99999);

  auto check = [&](const char* name, const std::vector<uint32_t>* allowed,
                   float temp, float top_p, uint32_t top_k, float min_p,
                   uint64_t seed, uint32_t pos, bool want_lp, uint32_t n_top) {
    float cpu_lp = 0, gpu_lp = 0;
    std::vector<std::pair<uint32_t, float>> cpu_tops, gpu_tops;
    uint32_t ct = dankattn::sample::sample_and_logprobs(
        lg, V, allowed, temp, top_p, top_k, min_p, seed, pos, want_lp, n_top, cpu_lp, cpu_tops);
    uint32_t gt = gs.sample(
        C, lg_buf, 0, V, allowed, temp, top_p, top_k, min_p, seed, pos, want_lp, n_top, gpu_lp, gpu_tops);
    if (ct != gt) {
      fprintf(stderr, "FAIL %s: tok cpu=%u gpu=%u\n", name, ct, gt);
      exit(1);
    }
    if (want_lp) {
      const float lp_diff = std::fabs(cpu_lp - gpu_lp);
      if (lp_diff > 1e-4f) {
        fprintf(stderr, "FAIL %s: chosen_lp cpu=%.6f gpu=%.6f diff=%.6f\n", name, cpu_lp, gpu_lp, lp_diff);
        exit(1);
      }
      if (cpu_tops.size() != gpu_tops.size()) {
        fprintf(stderr, "FAIL %s: n_top cpu=%zu gpu=%zu\n", name, cpu_tops.size(), gpu_tops.size());
        exit(1);
      }
      for (size_t i = 0; i < cpu_tops.size(); i++) {
        if (cpu_tops[i].first != gpu_tops[i].first || std::fabs(cpu_tops[i].second - gpu_tops[i].second) > 1e-4f) {
          fprintf(stderr, "FAIL %s top[%zu]: cpu=(%u,%.6f) gpu=(%u,%.6f)\n", name, i,
                  cpu_tops[i].first, cpu_tops[i].second, gpu_tops[i].first, gpu_tops[i].second);
          exit(1);
        }
      }
    }
    printf("PASS %-24s tok=%u lp=%.4f tops=%zu\n", name, gt, gpu_lp, gpu_tops.size());
  };

  check("greedy_unmasked_lp20", nullptr, 0.0f, 1.0f, 0, 0.0f, 1, 10, true, 20);
  check("greedy_masked_lp10",   &mask_ids, 0.0f, 1.0f, 0, 0.0f, 1, 10, true, 10);
  check("temp_topk_unmasked",   nullptr, 0.8f, 1.0f, 40, 0.02f, 12345, 77, true, 5);
  check("temp_topk_masked",     &mask_ids, 0.8f, 1.0f, 40, 0.02f, 12345, 77, true, 5);
  check("temp_topp_masked",     &mask_ids, 0.7f, 0.9f, 0, 0.01f, 999, 42, true, 5);

  // Latency benchmark: CPU vs GPU (unmasked + logprobs top-20, and masked OPMK)
  constexpr int ITERS = 50;
  float lp = 0;
  std::vector<std::pair<uint32_t, float>> tops;
  double t0 = dankattn::host_now();
  for (int i = 0; i < ITERS; i++)
    dankattn::sample::sample_and_logprobs(lg, V, nullptr, 0.8f, 0.95f, 40, 0.02f, 42, uint32_t(i), true, 20, lp, tops);
  double cpu_lp_ms = (dankattn::host_now() - t0) * 1e3 / ITERS;

  t0 = dankattn::host_now();
  for (int i = 0; i < ITERS; i++)
    gs.sample(C, lg_buf, 0, V, nullptr, 0.8f, 0.95f, 40, 0.02f, 42, uint32_t(i), true, 20, lp, tops);
  double gpu_lp_ms = (dankattn::host_now() - t0) * 1e3 / ITERS;

  t0 = dankattn::host_now();
  for (int i = 0; i < ITERS; i++)
    dankattn::sample::sample_and_logprobs(lg, V, &mask_ids, 0.0f, 1.0f, 0, 0.0f, 42, uint32_t(i), false, 0, lp, tops);
  double cpu_mk_ms = (dankattn::host_now() - t0) * 1e3 / ITERS;

  t0 = dankattn::host_now();
  for (int i = 0; i < ITERS; i++)
    gs.sample(C, lg_buf, 0, V, &mask_ids, 0.0f, 1.0f, 0, 0.0f, 42, uint32_t(i), false, 0, lp, tops);
  double gpu_mk_ms = (dankattn::host_now() - t0) * 1e3 / ITERS;

  printf("BENCH V=%u (temp+top_p+lp20): CPU=%.3f ms  GPU=%.3f ms  (%.1fx faster)\n",
         V, cpu_lp_ms, gpu_lp_ms, cpu_lp_ms / std::max(gpu_lp_ms, 1e-6));
  printf("BENCH V=%u (OPMK masked greedy): CPU=%.3f ms  GPU=%.3f ms  (%.1fx faster)\n",
         V, cpu_mk_ms, gpu_mk_ms, cpu_mk_ms / std::max(gpu_mk_ms, 1e-6));

  // ------------------------------------------------------------------
  // Part 2: Batched GpuSampler::sample_batch parity & latency benchmark
  // ------------------------------------------------------------------
  {
    constexpr uint32_t BM = 8;
    id<MTLBuffer> blg_buf = C.buf(size_t(BM) * V * 4u);
    float* blg = (float*)blg_buf.contents;
    for (uint32_t r = 0; r < BM; r++) {
      float* row = blg + size_t(r) * V;
      for (uint32_t i = 0; i < V; i++) row[i] = nd(rng);
      row[10000 + r * 111] = 18.5f;
      row[50000 + r * 111] = 18.5f;  // exact tie per row
      row[90000 + r * 111] = 17.4f;
    }
    std::vector<std::vector<uint32_t>> row_masks(BM);
    std::vector<const std::vector<uint32_t>*> row_allow(BM);
    for (uint32_t r = 0; r < BM; r++) {
      for (uint32_t i = r; i < V; i += 17) row_masks[r].push_back(i);
      row_masks[r].push_back(50000 + r * 111);
      row_masks[r].push_back(90000 + r * 111);
      std::sort(row_masks[r].begin(), row_masks[r].end());
      row_masks[r].erase(std::unique(row_masks[r].begin(), row_masks[r].end()), row_masks[r].end());
      row_allow[r] = &row_masks[r];
    }
    std::vector<const std::vector<uint32_t>*> no_allow(BM, nullptr);

    auto check_batch = [&](const char* name, uint32_t nrows,
                           const std::vector<const std::vector<uint32_t>*>& allows,
                           float temp, float top_p, uint32_t top_k, float min_p,
                           uint64_t seed, uint32_t pos0, bool want_lp, uint32_t n_top) {
      std::vector<dankattn::GpuSampler::BatchRowOut> bout;
      gs.sample_batch(C, blg_buf, 0, V, V, nrows, allows, temp, top_p, top_k, min_p, seed, pos0, want_lp, n_top, bout);
      if (bout.size() != nrows) {
        fprintf(stderr, "FAIL batch %s: out_rows=%zu expected=%u\n", name, bout.size(), nrows);
        exit(1);
      }
      for (uint32_t r = 0; r < nrows; r++) {
        float clp = 0.0f, slp = 0.0f;
        std::vector<std::pair<uint32_t, float>> ctops, stops;
        const uint32_t ct = dankattn::sample::sample_and_logprobs(
            blg + size_t(r) * V, V, allows[r], temp, top_p, top_k, min_p, seed, pos0 + r, want_lp, n_top, clp, ctops);
        const uint32_t st = gs.sample(
            C, blg_buf, size_t(r) * V * 4u, V, allows[r], temp, top_p, top_k, min_p, seed, pos0 + r, want_lp, n_top, slp, stops);
        if (bout[r].chosen != ct || bout[r].chosen != st) {
          fprintf(stderr, "FAIL batch %s row %u: cpu=%u single=%u batch=%u\n", name, r, ct, st, bout[r].chosen);
          exit(1);
        }
        if (want_lp) {
          if (std::fabs(bout[r].chosen_lp - clp) > 1e-4f || bout[r].tops.size() != ctops.size()) {
            fprintf(stderr, "FAIL batch %s row %u lp: cpu=%.6f batch=%.6f tops=%zu/%zu\n",
                    name, r, clp, bout[r].chosen_lp, ctops.size(), bout[r].tops.size());
            exit(1);
          }
          for (size_t i = 0; i < ctops.size(); i++) {
            if (bout[r].tops[i].first != ctops[i].first || std::fabs(bout[r].tops[i].second - ctops[i].second) > 1e-4f) {
              fprintf(stderr, "FAIL batch %s row %u top[%zu]: cpu=(%u,%.6f) batch=(%u,%.6f)\n",
                      name, r, i, ctops[i].first, ctops[i].second, bout[r].tops[i].first, bout[r].tops[i].second);
              exit(1);
            }
          }
        }
      }
      printf("PASS batch_%-18s rows=%u\n", name, nrows);
    };

    check_batch("opmk_temp_lp5", 6, row_allow, 0.8f, 0.95f, 40, 0.02f, 12345, 77, true, 5);
    check_batch("unmasked_lp20", 8, no_allow, 0.8f, 0.95f, 40, 0.02f, 42, 100, true, 20);
    check_batch("opmk_greedy",   6, row_allow, 0.0f, 1.0f, 0, 0.0f, 1, 10, false, 0);

    // Benchmark serial vs batched GpuSampler for M = 6 (typical spec verify round)
    constexpr uint32_t BENCH_R = 6;
    std::vector<dankattn::GpuSampler::BatchRowOut> bout;
    // warmup
    gs.sample_batch(C, blg_buf, 0, V, V, BENCH_R, row_allow, 0.8f, 0.95f, 40, 0.02f, 42, 0, true, 5, bout);

    t0 = dankattn::host_now();
    for (int it = 0; it < ITERS; it++) {
      for (uint32_t r = 0; r < BENCH_R; r++) {
        gs.sample(C, blg_buf, size_t(r) * V * 4u, V, row_allow[r], 0.8f, 0.95f, 40, 0.02f, 42, uint32_t(it * 8 + r), true, 5, lp, tops);
      }
    }
    const double serial_ms = (dankattn::host_now() - t0) * 1e3 / ITERS;

    t0 = dankattn::host_now();
    for (int it = 0; it < ITERS; it++) {
      gs.sample_batch(C, blg_buf, 0, V, V, BENCH_R, row_allow, 0.8f, 0.95f, 40, 0.02f, 42, uint32_t(it * 8), true, 5, bout);
    }
    const double batch_ms = (dankattn::host_now() - t0) * 1e3 / ITERS;

    printf("BENCH GpuSampler M=%u V=%u (OPMK+temp+lp5): serial=%.3f ms (%.1f us/row)  batch=%.3f ms (%.1f us/row)  (%.2fx faster)\n",
           BENCH_R, V, serial_ms, serial_ms * 1e3 / BENCH_R, batch_ms, batch_ms * 1e3 / BENCH_R,
           serial_ms / std::max(batch_ms, 1e-6));
  }

  // ------------------------------------------------------------------
  // Part 3: ops.metal sample_rows & sample_chunk+sample_merge parity + GPU us/row
  // ------------------------------------------------------------------
  {
    struct OpsSampleArgs {
      uint32_t M, N;
      float temp, top_p;
      uint32_t top_k;
      uint32_t seed_lo, seed_hi;
      uint32_t pos0;
      uint32_t mapped;
      uint32_t per_row;
      float min_p;
    };

    auto mix64 = [](uint64_t v) -> uint64_t {
      v += 0x9E3779B97F4A7C15ull;
      v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
      v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
      return v ^ (v >> 31);
    };

    auto ops_cpu_ref = [&](const float* row, uint32_t N, float temp, float top_p, uint32_t top_k,
                           float min_p, uint64_t seed, uint32_t pos) -> uint32_t {
      const uint32_t K = std::min(top_k, 64u);
      std::vector<uint32_t> idx(N);
      for (uint32_t i = 0; i < N; i++) idx[i] = i;
      auto cmp = [&](uint32_t a, uint32_t b) {
        if (row[a] != row[b]) return row[a] > row[b];
        return a < b;
      };
      std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), cmp);
      uint32_t n = K;
      const float mx = row[idx[0]] / temp;
      if (min_p > 0.0f) {
        const float thr = mx + std::log(min_p);
        while (n > 1 && row[idx[n - 1]] / temp < thr) --n;
      }
      float den = 0.0f;
      for (uint32_t i = 0; i < n; i++) den += std::exp(row[idx[i]] / temp - mx);
      float cum = 0.0f;
      uint32_t keep = n;
      for (uint32_t i = 0; i < n; i++) {
        cum += std::exp(row[idx[i]] / temp - mx) / den;
        if (cum >= top_p) { keep = i + 1; break; }
      }
      float best = -INFINITY;
      uint32_t bi = idx[0];
      for (uint32_t i = 0; i < keep; i++) {
        const uint64_t h = mix64(seed ^ mix64(uint64_t(pos) * 0x9E3779B97F4A7C15ull ^ (uint64_t(idx[i]) << 1)));
        const float u = (float((h >> 41) & 0x7FFFFFull) + 0.5f) / 8388608.0f;
        const float sc = row[idx[i]] / temp + (-std::log(-std::log(u)));
        if (sc > best) { best = sc; bi = idx[i]; }
      }
      return bi;
    };

    const std::string ops_src = mtl::slurp(mtl::tree_root() + "/engine/kernels/ops.metal");
    id<MTLComputePipelineState> p_srows = C.pipe(ops_src, "sample_rows");
    id<MTLComputePipelineState> p_schunk = C.pipe(ops_src, "sample_chunk");
    id<MTLComputePipelineState> p_smerge = C.pipe(ops_src, "sample_merge");

    constexpr uint32_t MAX_N = 248320, MAX_M = 8;
    id<MTLBuffer> olg_buf = C.buf(size_t(MAX_M) * MAX_N * 4u);
    id<MTLBuffer> oout1 = C.buf(MAX_M * 4u);
    id<MTLBuffer> oout2 = C.buf(MAX_M * 4u);
    id<MTLBuffer> ocand = C.buf(size_t(MAX_M) * ((MAX_N + 8191u) / 8192u) * 64u * 4u);

    auto run_ops_case = [&](const char* name, uint32_t M, uint32_t N, uint32_t top_k,
                            float temp, float top_p, float min_p, uint64_t seed, uint32_t pos0,
                            int mode) {
      float* olg = (float*)olg_buf.contents;
      for (uint32_t r = 0; r < M; r++) {
        float* row = olg + size_t(r) * N;
        if (mode == 2) {
          // +0.0f / -0.0f ties filling top-K: fkey puts +0.0f ahead of -0.0f, while float sort orders by index asc
          for (uint32_t i = 0; i < N; i++) row[i] = -1.0f - std::fabs(nd(rng));
          for (uint32_t j = 0; j < top_k; j++) row[500 + j * 137] = (j & 1) ? +0.0f : -0.0f;
        } else {
          for (uint32_t i = 0; i < N; i++) row[i] = nd(rng);
          if (mode == 1) {
            // Plant 200 ties at exact K-th threshold + (K/2) strictly larger values
            for (uint32_t j = 0; j < top_k / 2; j++) row[100 + j * 13] = 25.0f - 0.1f * float(j);
            for (uint32_t j = 0; j < 200; j++) row[300 + j * 97] = 18.0f;
          }
        }
      }
      OpsSampleArgs sa{M, N, temp, top_p, top_k, uint32_t(seed & 0xFFFFFFFFu), uint32_t(seed >> 32), pos0, 0u, 0u, min_p};
      const uint32_t nch = (N + 8191u) / 8192u;
      {
        id<MTLCommandBuffer> cb = [C.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_srows];
        [e setBuffer:olg_buf offset:0 atIndex:0];
        [e setBuffer:oout1 offset:0 atIndex:1];
        [e setBytes:&sa length:sizeof(sa) atIndex:2];
        [e setBuffer:olg_buf offset:0 atIndex:3];
        [e setBytes:&sa length:sizeof(sa) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) mtl::die("sample_rows error", cb.error);
      }
      {
        id<MTLCommandBuffer> cb = [C.q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_schunk];
        [e setBuffer:olg_buf offset:0 atIndex:0];
        [e setBuffer:ocand offset:0 atIndex:1];
        [e setBytes:&sa length:sizeof(sa) atIndex:2];
        [e setBytes:&sa length:sizeof(sa) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(nch, M, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        [e endEncoding];
        e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_smerge];
        [e setBuffer:olg_buf offset:0 atIndex:0];
        [e setBuffer:oout2 offset:0 atIndex:1];
        [e setBytes:&sa length:sizeof(sa) atIndex:2];
        [e setBuffer:olg_buf offset:0 atIndex:3];
        [e setBytes:&sa length:sizeof(sa) atIndex:4];
        [e setBuffer:ocand offset:0 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) mtl::die("sample_chunk+merge error", cb.error);
      }
      const uint32_t* r1 = (const uint32_t*)oout1.contents;
      const uint32_t* r2 = (const uint32_t*)oout2.contents;
      for (uint32_t r = 0; r < M; r++) {
        const uint32_t ref = ops_cpu_ref(olg + size_t(r) * N, N, temp, top_p, top_k, min_p, seed, pos0 + r);
        if (r1[r] != ref || r2[r] != ref) {
          fprintf(stderr, "FAIL ops %s row %u: cpu=%u sample_rows=%u sample_merge=%u\n", name, r, ref, r1[r], r2[r]);
          exit(1);
        }
      }
      printf("PASS ops_%-20s M=%u N=%u K=%u\n", name, M, N, top_k);
    };

    run_ops_case("qwen152k_k20",   8, 151936, 20, 0.8f, 0.90f, 0.02f, 12345, 77, 0);
    run_ops_case("qwen152k_k40",   8, 151936, 40, 0.7f, 0.95f, 0.00f, 99999, 12, 0);
    run_ops_case("qwen248k_k64",   4, 248320, 64, 0.9f, 0.95f, 0.01f, 54321, 5,  0);
    run_ops_case("subhead32k_k20", 8, 32768,  20, 0.8f, 0.90f, 0.02f, 77777, 33, 0);
    run_ops_case("excess_ties",    4, 151936, 20, 0.8f, 0.95f, 0.00f, 42424, 9,  1);
    run_ops_case("signed_zero",    4, 32768,  16, 0.8f, 0.95f, 0.00f, 11111, 3,  2);

    // GPU microbenchmark (GPU timestamps, us/row) for ops.metal sampling kernels
    auto bench_ops = [&](uint32_t M, uint32_t N, uint32_t top_k) {
      OpsSampleArgs sa{M, N, 0.8f, 0.95f, top_k, 42u, 0u, 10u, 0u, 0u, 0.02f};
      const uint32_t nch = (N + 8191u) / 8192u;
      auto time_gpu = [&](auto encode_fn) -> double {
        // warmup
        for (int w = 0; w < 5; w++) {
          id<MTLCommandBuffer> cb = [C.q commandBuffer];
          encode_fn(cb);
          [cb commit];
          [cb waitUntilCompleted];
        }
        double sum_us = 0.0;
        for (int it = 0; it < ITERS; it++) {
          id<MTLCommandBuffer> cb = [C.q commandBuffer];
          encode_fn(cb);
          [cb commit];
          [cb waitUntilCompleted];
          sum_us += (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
        }
        return sum_us / ITERS;
      };

      const double sr_us = time_gpu([&](id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_srows];
        [e setBuffer:olg_buf offset:0 atIndex:0];
        [e setBuffer:oout1 offset:0 atIndex:1];
        [e setBytes:&sa length:sizeof(sa) atIndex:2];
        [e setBuffer:olg_buf offset:0 atIndex:3];
        [e setBytes:&sa length:sizeof(sa) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        [e endEncoding];
      });
      const double s2_us = time_gpu([&](id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_schunk];
        [e setBuffer:olg_buf offset:0 atIndex:0];
        [e setBuffer:ocand offset:0 atIndex:1];
        [e setBytes:&sa length:sizeof(sa) atIndex:2];
        [e setBytes:&sa length:sizeof(sa) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(nch, M, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        [e endEncoding];
        e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_smerge];
        [e setBuffer:olg_buf offset:0 atIndex:0];
        [e setBuffer:oout2 offset:0 atIndex:1];
        [e setBytes:&sa length:sizeof(sa) atIndex:2];
        [e setBuffer:olg_buf offset:0 atIndex:3];
        [e setBytes:&sa length:sizeof(sa) atIndex:4];
        [e setBuffer:ocand offset:0 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        [e endEncoding];
      });
      const double sm_us = time_gpu([&](id<MTLCommandBuffer> cb) {
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_smerge];
        [e setBuffer:olg_buf offset:0 atIndex:0];
        [e setBuffer:oout2 offset:0 atIndex:1];
        [e setBytes:&sa length:sizeof(sa) atIndex:2];
        [e setBuffer:olg_buf offset:0 atIndex:3];
        [e setBytes:&sa length:sizeof(sa) atIndex:4];
        [e setBuffer:ocand offset:0 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        [e endEncoding];
      });
      printf("BENCH ops M=%u N=%-6u K=%-2u: sample_rows=%.1f us (%.1f/row)  chunk+merge=%.1f us (%.1f/row)  merge_only=%.1f us (%.1f/row)\n",
             M, N, top_k, sr_us, sr_us / M, s2_us, s2_us / M, sm_us, sm_us / M);
    };

    // Re-fill normal logits for benchmarking
    float* olg = (float*)olg_buf.contents;
    for (size_t i = 0; i < size_t(MAX_M) * MAX_N; i++) olg[i] = nd(rng);
    bench_ops(1, 151936, 20);
    bench_ops(8, 151936, 20);
    bench_ops(8, 151936, 40);
    bench_ops(8, 151936, 64);
    bench_ops(8, 32768,  20);
  }

  printf("SAMPLE_TEST_OK\n");
  return 0;
}
