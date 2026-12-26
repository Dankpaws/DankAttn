// Shared GPU OPMK bitmask + exact logprobs sampler for DankAttn engines.
// Uploads a compact uint32_t bitmask (~25 KB for 200k vocab) and runs `dank_sample_masked_lp`
// directly on the engine's GPU logits buffer, eliminating the 800 KB logits memcpy and
// 200k-element CPU scan.
#pragma once
#include "../mtl.h"
#include "mtl4.h"
#include "proto.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace dankattn {

struct GpuSampler {
  struct Args {
    uint32_t V;
    uint32_t use_mask;
    uint32_t want_lp;
    uint32_t n_top;
    float temp;
    float top_p;
    uint32_t top_k;
    float min_p;
    uint32_t s0, s1;
    uint32_t pos, selected;
    uint32_t logits_stride;
    uint32_t mask_words;
  };
  struct Out {
    uint32_t chosen;
    float chosen_lp;
    uint32_t n_top;
    uint32_t _pad;
    uint32_t top_ids[24];
    float top_lps[24];
  };
  struct BatchRowOut {
    uint32_t chosen = 0;
    float chosen_lp = 0.0f;
    std::vector<std::pair<uint32_t, float>> tops;
  };

  id<MTLComputePipelineState> pso = nil;
  id<MTLBuffer> mask_buf = nil;
  id<MTLBuffer> out_buf = nil;
  id<MTLBuffer> args_buf = nil;
  uint32_t cap_words = 0;
  uint32_t cap_rows = 0;
  Mtl4Runtime* reg_mtl4 = nullptr;

  void ensure_init(mtl::Ctx& C, uint32_t vocab, uint32_t n_rows = 1u, bool need_mask = true, Mtl4Runtime* mtl4 = nullptr) {
    if (!pso) {
      const std::string src = mtl::slurp(mtl::tree_root() + "/engine/kernels/sampling.metal");
      pso = C.pipe(src, "dank_sample_masked_lp", {{"DANK_SAMPLING_STANDALONE", "1"}});
    }
    const uint32_t rows = std::max(n_rows, 1u);
    const uint32_t words = (vocab + 31u) / 32u;
    const uint32_t req_words = need_mask ? (words * rows) : std::max(words, 64u);
    bool alloc = false;
    if (!mask_buf || req_words > cap_words) {
      const uint32_t grow_words = need_mask ? std::max(req_words, words * std::max(rows, 16u)) : req_words;
      cap_words = std::max({grow_words, cap_words * 2u, 64u});
      mask_buf = C.buf(size_t(cap_words) * 4u);
      alloc = true;
    }
    if (!out_buf || !args_buf || rows > cap_rows) {
      cap_rows = std::max({rows, cap_rows * 2u, 16u});
      out_buf = C.buf(size_t(cap_rows) * sizeof(Out));
      args_buf = C.buf(size_t(cap_rows) * sizeof(Args));
      alloc = true;
    }
    if (mtl4 && mtl4->enabled && (alloc || reg_mtl4 != mtl4)) {
      mtl4->add_buffers({mask_buf, out_buf, args_buf});
      reg_mtl4 = mtl4;
    }
  }

  uint32_t sample(
      mtl::Ctx& C, id<MTLBuffer> logits_buf, size_t logits_byte_off, uint32_t vocab,
      const std::vector<uint32_t>* allowed,
      float temp, float top_p, uint32_t top_k, float min_p,
      uint64_t seed, uint32_t pos,
      bool want_lp, uint32_t n_top,
      float& out_lp, std::vector<std::pair<uint32_t, float>>& out_tops,
      Mtl4Runtime* mtl4 = nullptr, uint32_t selected = UINT32_MAX,
      const proto::PackedMask* packed = nullptr) {
    out_lp = 0.0f;
    out_tops.clear();
    if (vocab == 0 || !logits_buf || (selected != UINT32_MAX && selected >= vocab)) return UINT32_MAX;
    const bool use_mask = (allowed != nullptr && !allowed->empty());
    ensure_init(C, vocab, 1u, use_mask, mtl4);
    if (use_mask) {
      const uint32_t words = (vocab + 31u) / 32u;
      uint32_t* mp = (uint32_t*)mask_buf.contents;
      if (!packed || !packed->upload(allowed, mp, words)) {
        memset(mp, 0, size_t(words) * 4u);
        for (uint32_t id : *allowed) {
          if (id < vocab) mp[id >> 5] |= (1u << (id & 31u));
        }
      }
    }

    Args a{
        vocab,
        use_mask ? 1u : 0u,
        want_lp ? 1u : 0u,
        want_lp ? std::min<uint32_t>(n_top, 20u) : 0u,
        temp > 0.0f ? temp : 0.0f,
        (top_p > 0.0f && top_p <= 1.0f) ? top_p : 1.0f,
        top_k,
        min_p > 0.0f ? min_p : 0.0f,
        uint32_t(seed & 0xFFFFFFFFu),
        uint32_t(seed >> 32),
        pos, selected,
        0u, 0u,
    };

    if (mtl4 && mtl4->enabled) {
      id<MTLComputeCommandEncoder> e = mtl4->begin(false);
      [e setComputePipelineState:pso];
      [e setBuffer:logits_buf offset:logits_byte_off atIndex:0];
      [e setBuffer:mask_buf offset:0 atIndex:1];
      [e setBuffer:out_buf offset:0 atIndex:2];
      [e setBytes:&a length:sizeof(a) atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
      mtl4->commit_and_wait();
    } else {
      id<MTLCommandBuffer> cb = [C.q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:pso];
      [e setBuffer:logits_buf offset:logits_byte_off atIndex:0];
      [e setBuffer:mask_buf offset:0 atIndex:1];
      [e setBuffer:out_buf offset:0 atIndex:2];
      [e setBytes:&a length:sizeof(a) atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) mtl::die("GpuSampler error", cb.error);
    }

    const Out* res = (const Out*)out_buf.contents;
    if (res->chosen >= vocab) return UINT32_MAX;
    out_lp = res->chosen_lp;
    if (want_lp && res->n_top > 0u) {
      out_tops.reserve(res->n_top);
      for (uint32_t i = 0; i < res->n_top; i++) {
        out_tops.emplace_back(res->top_ids[i], res->top_lps[i]);
      }
    }
    return res->chosen;
  }

  // Batched speculative-verify sampling: runs `n_rows` independent rows in a single GPU dispatch
  // (one 1024-thread threadgroup per row) and a single CPU-GPU sync.
  void sample_batch(
      mtl::Ctx& C, id<MTLBuffer> logits_buf, size_t logits_byte_off, uint32_t logits_row_stride,
      uint32_t vocab, uint32_t n_rows,
      const std::vector<const std::vector<uint32_t>*>& allowed_rows,
      float temp, float top_p, uint32_t top_k, float min_p,
      uint64_t seed, uint32_t pos0,
      bool want_lp, uint32_t n_top,
      std::vector<BatchRowOut>& out_rows,
      Mtl4Runtime* mtl4 = nullptr, const uint32_t* selected_rows = nullptr,
      const proto::PackedMask* packed0 = nullptr) {
    out_rows.clear();
    if (n_rows == 0u || vocab == 0u || !logits_buf) return;
    bool any_mask = false;
    for (uint32_t r = 0; r < n_rows; r++) {
      if (r < allowed_rows.size() && allowed_rows[r] && !allowed_rows[r]->empty()) {
        any_mask = true;
        break;
      }
    }
    ensure_init(C, vocab, n_rows, any_mask, mtl4);

    const uint32_t words = (vocab + 31u) / 32u;
    uint32_t* mp_base = (uint32_t*)mask_buf.contents;
    Args* ap = (Args*)args_buf.contents;
    const float eff_temp = temp > 0.0f ? temp : 0.0f;
    const float eff_top_p = (top_p > 0.0f && top_p <= 1.0f) ? top_p : 1.0f;
    const float eff_min_p = min_p > 0.0f ? min_p : 0.0f;
    const uint32_t eff_ntop = want_lp ? std::min<uint32_t>(n_top, 20u) : 0u;
    const uint32_t s0 = uint32_t(seed & 0xFFFFFFFFu), s1 = uint32_t(seed >> 32);

    for (uint32_t r = 0; r < n_rows; r++) {
      const std::vector<uint32_t>* allow = (r < allowed_rows.size()) ? allowed_rows[r] : nullptr;
      const bool use_mask = (allow != nullptr && !allow->empty());
      if (use_mask) {
        uint32_t* mp = mp_base + size_t(r) * words;
        if (r != 0u || !packed0 || !packed0->upload(allow, mp, words)) {
          memset(mp, 0, size_t(words) * 4u);
          for (uint32_t id : *allow) {
            if (id < vocab) mp[id >> 5] |= (1u << (id & 31u));
          }
        }
      }
      ap[r] = Args{
          vocab,
          use_mask ? 1u : 0u,
          want_lp ? 1u : 0u,
          eff_ntop,
          eff_temp,
          eff_top_p,
          top_k,
          eff_min_p,
          s0, s1,
          pos0 + r,
          selected_rows ? selected_rows[r] : UINT32_MAX,
          logits_row_stride,
          any_mask ? words : 0u,
      };
    }

    if (mtl4 && mtl4->enabled) {
      id<MTLComputeCommandEncoder> e = mtl4->begin(false);
      [e setComputePipelineState:pso];
      [e setBuffer:logits_buf offset:logits_byte_off atIndex:0];
      [e setBuffer:mask_buf offset:0 atIndex:1];
      [e setBuffer:out_buf offset:0 atIndex:2];
      [e setBuffer:args_buf offset:0 atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
      mtl4->commit_and_wait();
    } else {
      id<MTLCommandBuffer> cb = [C.q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:pso];
      [e setBuffer:logits_buf offset:logits_byte_off atIndex:0];
      [e setBuffer:mask_buf offset:0 atIndex:1];
      [e setBuffer:out_buf offset:0 atIndex:2];
      [e setBuffer:args_buf offset:0 atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) mtl::die("GpuSampler batch error", cb.error);
    }

    const Out* res = (const Out*)out_buf.contents;
    out_rows.resize(n_rows);
    for (uint32_t r = 0; r < n_rows; r++) {
      const bool bad_sel = selected_rows && selected_rows[r] != UINT32_MAX && selected_rows[r] >= vocab;
      if (bad_sel || res[r].chosen >= vocab) {
        out_rows[r].chosen = UINT32_MAX;
        out_rows[r].chosen_lp = 0.0f;
        out_rows[r].tops.clear();
        continue;
      }
      out_rows[r].chosen = res[r].chosen;
      out_rows[r].chosen_lp = res[r].chosen_lp;
      out_rows[r].tops.clear();
      if (want_lp && res[r].n_top > 0u) {
        out_rows[r].tops.reserve(res[r].n_top);
        for (uint32_t i = 0; i < res[r].n_top; i++) {
          out_rows[r].tops.emplace_back(res[r].top_ids[i], res[r].top_lps[i]);
        }
      }
    }
  }
};

}  // namespace dankattn
