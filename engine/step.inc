// ---------------------------------------------------------------- step encoding
// (included by model.mm)

void Model::set_rope(uint32_t p0, uint32_t M, int slot) {
  rope = rope_slot[slot];
  rope_blk = rope_blk_slot[slot];
  if (!vspans.empty()) {  // image conversation: 3D positions (block keys at their first token's position)
    std::vector<std::array<uint32_t, 3>> ps(M), pb(M);
    for (uint32_t r = 0; r < M; r++) {
      pos3(p0 + r, ps[r].data());
      pos3(((p0 + r) / ratio) * ratio, pb[r].data());
    }
    rope_rows3(rope_theta, rot, vision->mrope_section, ps, (float*)rope.contents);
    std::vector<float> tmp(2 * M * rot);
    rope_rows3(rope_theta, rot, vision->mrope_section, pb, tmp.data());
    float* rb = (float*)rope_blk.contents;
    for (uint32_t r = 0; r < M; r++) {
      memcpy(rb + r * 2 * rot, tmp.data() + r * rot, rot * 4);
      memcpy(rb + r * 2 * rot + rot, tmp.data() + (M + r) * rot, rot * 4);
    }
    return;
  }
  static const bool parallel = dankattn::env_b("DANKATTN_PF_HOST_PAR", true);
  if (parallel && M >= 128 && rot && rot % 2 == 0) {
    const auto freq = dankattn::qwen_pf::rope_freq(rope_theta, rot);
    const double* inv = freq.data();
    float* tokens = (float*)rope.contents;
    float* blocks = (float*)rope_blk.contents;
    const uint32_t width = rot, stride = ratio;
    constexpr uint32_t grain = 32;
    dispatch_apply((M + grain - 1) / grain, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
      const uint32_t begin = uint32_t(i) * grain;
      dankattn::qwen_pf::rope_range(inv, width, stride, p0, M, begin, std::min(M, begin + grain), tokens, blocks);
    });
    return;
  }
  std::vector<uint32_t> ps(M), pb(M);
  for (uint32_t r = 0; r < M; r++) {
    ps[r] = p0 + r;
    pb[r] = ((p0 + r) / ratio) * ratio;
  }
  rope_rows(rope_theta, rot, ps, (float*)rope.contents);
  std::vector<float> tmp(2 * M * rot);
  rope_rows(rope_theta, rot, pb, tmp.data());
  float* rb = (float*)rope_blk.contents;
  for (uint32_t r = 0; r < M; r++) {
    memcpy(rb + r * 2 * rot, tmp.data() + r * rot, rot * 4);
    memcpy(rb + r * 2 * rot + rot, tmp.data() + (M + r) * rot, rot * 4);
  }
}

void Model::copy(Rec& rc, id<MTLBuffer> src, uint32_t src0, id<MTLBuffer> dst, uint32_t dst0, uint32_t rows, uint32_t n,
                 bool barrier) {
  struct { uint32_t n, src0, dst0, rows; } a{n, src0, dst0, rows};
  copy_enc(rc.op("copy", barrier), src, src0, dst, dst0, rows, n);
}

void Model::copy_enc(id<MTLComputeCommandEncoder> e, id<MTLBuffer> src, uint32_t src0, id<MTLBuffer> dst,
                     uint32_t dst0, uint32_t rows, uint32_t n) {
  struct { uint32_t n, src0, dst0, rows; } b{n, src0, dst0, rows};
  [e setComputePipelineState:k_copy];
  [e setBuffer:src offset:0 atIndex:0];
  [e setBuffer:dst offset:0 atIndex:1];
  [e setBytes:&b length:sizeof b atIndex:2];
  [e dispatchThreads:MTLSizeMake(n, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static bool step_overlap(uint32_t rows) {
  static const int mode = dankattn::env_i("DANKATTN_STEP_OVERLAP", 1);
  return mode == 2 || (mode == 1 && rows <= 4);
}

// One decoder layer: [PLE] -> attention/GDN -> MoE. h holds the residual streams; the MoE
// output is left pending (1: in moe_o, 2: directly in yd/ysh for hc_pre inject=2).
void Model::encode_layer(Rec& rc, Layer& l, uint32_t M, uint32_t p0, int mode, uint32_t& pending, bool kv_only) {
  id<MTLComputeCommandEncoder> e;
  const size_t li = size_t(&l - L.data());  // only meaningful for trunk layers (joint steps)
  const bool overlap = step_overlap(M) && jl.empty();
  if (l.ple && ple_wait) {
    if (rc.mtl4_e) {
      if (ple_event.signaledValue < ple_wait) {
        rc.mtl4_e = mtl4->flush();
        [mtl4->q4 waitForEvent:ple_event value:ple_wait];
      }
    } else {
      if (rc.e) [rc.e endEncoding];
      rc.e = nil;
      [rc.cb encodeWaitForEvent:ple_event value:ple_wait];
    }
  }
  const int df2_tap = (has_df2 && !rc.branch_logits && &l >= L.data() && &l < L.data() + nL)
                          ? df2_tap_at_layer[size_t(&l - L.data())] : -1;
  if (l.ple) {
    const bool landed = pending != 0;
    if (pending) {  // the previous MoE output must land in h before PLE reads it
      encode_hc_pre(rc, l.ahc_norm, M, pending, moe_o);
      pending = 0;
    }
    if (df2_tap >= 0) {
      struct { uint32_t H, HC, MP, tap_idx, row0; } ta{H, HC, MP, uint32_t(df2_tap), 0u};
      e = rc.op("df2.tap");
      [e setComputePipelineState:k_df2_tap_mean];
      [e setBuffer:h offset:0 atIndex:0];
      [e setBuffer:df2_taps offset:0 atIndex:1];
      [e setBytes:&ta length:sizeof ta atIndex:2];
      [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    // Keep the PLE event wait and the first fence. KV reads ple_e, independent
    // of residual injection (h/hn/hnf) or the tap. ple_gate joins both.
    mm(rc, "mm.ple.kv", l.ple_kv, ple_e, yin, M, 0, 0, 0, nil, 0, 1.0f,
       !(overlap && (landed || df2_tap >= 0)));
    PleArgs pa{M, 1, l.ple_kv.N, H, HC, ple_par, 9, 3, 4, uint32_t(mode)};
    e = rc.op("ple_gate");
    [e setComputePipelineState:k_ple_gate];
    [e setBuffer:yin offset:0 atIndex:0];
    [e setBuffer:h offset:0 atIndex:1];
    [e setBuffer:l.ple_nk.b offset:l.ple_nk.off atIndex:2];
    [e setBuffer:l.ple_nq.b offset:l.ple_nq.off atIndex:3];
    [e setBuffer:l.ple_nc.b offset:l.ple_nc.off atIndex:4];
    [e setBuffer:ple_gv offset:0 atIndex:5];
    [e setBuffer:ple_gvn offset:0 atIndex:6];
    [e setBytes:&pa length:sizeof pa atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    if (!jl.empty()) encode_ple_lanes(rc, l, li, mode); else {
    state_fence(rc);
    e = rc.op("ple_conv");
    [e setComputePipelineState:k_ple_conv];
    [e setBuffer:h offset:0 atIndex:0];
    [e setBuffer:ple_gv offset:0 atIndex:1];
    [e setBuffer:ple_gvn offset:0 atIndex:2];
    [e setBuffer:l.plehist offset:0 atIndex:3];
    [e setBuffer:l.ple_conv.b offset:l.ple_conv.off atIndex:4];
    [e setBytes:&pa length:sizeof pa atIndex:5];
    [e dispatchThreads:MTLSizeMake(H * HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  }
  // ride-along prefetch of mm.in's weights: the previous layer's route read the head,
  // this layer's first hc_pre continues from there
  if (dec(M) && pf_hc) pf_set(l.in, &l != L.data() ? pf_route : 0);
  pf_take = pf_hc;
  hc_block(rc, l.ahc_dn, l.ahc_up, l.ahc_norm, M, pending, moe_o);
  pf = {};
  pending = 0;
  if (!l.ple && df2_tap >= 0) {
    struct { uint32_t H, HC, MP, tap_idx, row0; } ta{H, 1u, MP, uint32_t(df2_tap), 0u};
    e = rc.op("df2.tap");
    [e setComputePipelineState:k_df2_tap_mean];
    [e setBuffer:x offset:0 atIndex:0];
    [e setBuffer:df2_taps offset:0 atIndex:1];
    [e setBytes:&ta length:sizeof ta atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  // The tap reads linear x and writes only df2_taps. mm.in reads xf.
  // Both wait for HC up, and GDN/attn_prep still fence the pair.
  const bool input_barrier = !(overlap && !l.ple && df2_tap >= 0);
  if (!l.attn) {
    id<MTLBuffer> gi = dec(M) ? l.gin : yin;
    mm(rc, "mm.in", l.in, xf, gi, M, 0, 0, 0, nil, 0, 1.0f, input_barrier);
    if (!jl.empty() && lane_batch) encode_gdn_lanes_b(rc, l, li, mode); else if (!jl.empty()) encode_gdn_lanes(rc, l, li, mode); else {
    GdnArgs ga{M, 1, l.in.N, nk, nv, dk, dv, conv_par, uint32_t(mode)};
    encode_gdn(rc, l, gi, ga, M);
    }
  } else {
#ifdef DANKATTN_RETENTION_BENCH
    const bool dense_no_idx = jl.empty() && retention.active && retention.dense_no_idx;
    const Lin& in = dense_no_idx && l.dense_in.N ? l.dense_in : l.in;
    mm(rc, "mm.in", in, xf, yin, M, 0, 0, 0, nil, 0, 1.0f, input_barrier);
#else
    mm(rc, "mm.in", l.in, xf, yin, M, 0, 0, 0, nil, 0, 1.0f, input_barrier);
#endif
    if (!jl.empty() && lane_batch) encode_attn_lanes_b(rc, l, li); else if (!jl.empty()) encode_attn_lanes(rc, l, li); else {
#ifdef DANKATTN_RETENTION_BENCH
    const uint32_t kv0 = retention.physical(p0);
    AttnArgs aa{M, 1, in.N, nh, nkv, hd, inh, ihd, rot, kv0, ratio, kv_cap, budget, 0, kv8};
    if (dense_no_idx) {
      // forward and both speculative verify paths initialize nsel to all keys.
      e = rc.op("attn_prep_dense");
      [e setComputePipelineState:k_attn_prep_dense];
      [e setBuffer:yin offset:0 atIndex:0];
      [e setBuffer:rope offset:0 atIndex:1];
      [e setBuffer:l.q_norm.b offset:l.q_norm.off atIndex:2];
      [e setBuffer:l.k_norm.b offset:l.k_norm.off atIndex:3];
      [e setBuffer:q offset:0 atIndex:4];
      [e setBuffer:gate offset:0 atIndex:5];
      [e setBuffer:l.Kc offset:0 atIndex:6];
      [e setBuffer:l.Vc offset:0 atIndex:7];
      [e setBytes:&aa length:sizeof aa atIndex:8];
      [e dispatchThreadgroups:MTLSizeMake(M, nh + nkv, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      if (!l.rawk || !l.bk) mtl::die("indexed attention requires indexer KV");
#else
    AttnArgs aa{M, 1, l.in.N, nh, nkv, hd, inh, ihd, rot, p0, ratio, kv_cap, budget, 0, kv8};
#endif
    e = rc.op("attn_prep");
    [e setComputePipelineState:k_attn_prep];
    [e setBuffer:yin offset:0 atIndex:0];
    [e setBuffer:rope offset:0 atIndex:1];
    [e setBuffer:l.q_norm.b offset:l.q_norm.off atIndex:2];
    [e setBuffer:l.k_norm.b offset:l.k_norm.off atIndex:3];
    [e setBuffer:l.iq_norm.b offset:l.iq_norm.off atIndex:4];
    [e setBuffer:l.ik_norm.b offset:l.ik_norm.off atIndex:5];
    [e setBuffer:q offset:0 atIndex:6];
    [e setBuffer:gate offset:0 atIndex:7];
    [e setBuffer:l.Kc offset:0 atIndex:8];
    [e setBuffer:l.Vc offset:0 atIndex:9];
    [e setBuffer:iq offset:0 atIndex:10];
    [e setBuffer:l.rawk offset:0 atIndex:11];
    [e setBuffer:l.bk offset:0 atIndex:12];
    [e setBuffer:rope_blk offset:0 atIndex:13];
    [e setBytes:&aa length:sizeof aa atIndex:14];
    [e dispatchThreadgroups:MTLSizeMake(M, nh + nkv + inh, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
#ifdef DANKATTN_RETENTION_BENCH
    }
    const bool completes = !dense_no_idx && (kv0 + M) / ratio > kv0 / ratio;
    const bool sparse = !dense_no_idx && (kv0 + M) / ratio > budget / ratio;
#else
    bool completes = false, sparse = false;
    for (uint32_t r = 0; r < M; r++) {
      completes |= (p0 + r + 1) % ratio == 0;
      sparse |= (p0 + r + 1) / ratio > budget / ratio;
    }
#endif
    if (completes) {
    e = rc.op("attn_blocks");
    [e setComputePipelineState:k_attn_blocks];
    [e setBuffer:l.rawk offset:0 atIndex:0];
    [e setBuffer:l.ik_norm.b offset:l.ik_norm.off atIndex:1];
    [e setBuffer:l.bk offset:0 atIndex:2];
    [e setBuffer:rope_blk offset:0 atIndex:3];
    [e setBytes:&aa length:sizeof aa atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(ihd, 1, 1)];
    }
    // A known successor needs only draft KV, raw keys and completed index
    // blocks. No later layer consumes this row's attention or MoE output.
    if (kv_only) {
      xf_q8_gs = 0;
      return;
    }
    if (sparse) {
#ifdef DANKATTN_RETENTION_BENCH
      const uint32_t maxnb = (kv0 + M) / ratio;
      const bool decode = dec(M);
      const auto plan = dankattn::qsa::plan(M, kv_cap / ratio, maxnb, decode ? 0 : qsa_slab_words);
#else
      const uint32_t maxnb = (p0 + M) / ratio;
      const bool decode = dec(M);
      const auto plan = dankattn::qsa::plan(M, cap / ratio, maxnb, decode ? 0 : qsa_slab_words);
#endif
      for (uint32_t first = 0; first < M; first += plan.rows) {
        AttnArgs sa = aa;
        sa.M = std::min(plan.rows, M - first);
        sa.p0 += first;
        sa.cap = plan.stride * ratio;  // these kernels only use cap for the scores
        const size_t iq_off = size_t(first) * inh * ihd * 4;
        e = rc.op("qsa_sc");
        [e setComputePipelineState:k_qsa_scores];
        [e setBuffer:iq offset:iq_off atIndex:0];
        [e setBuffer:l.bk offset:0 atIndex:1];
        [e setBuffer:scores offset:0 atIndex:2];
        [e setBytes:&sa length:sizeof sa atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(((sa.p0 + sa.M) / ratio + 127) / 128, (sa.M + 16 / inh - 1) / (16 / inh), 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (qmt_nb && decode && maxnb >= qmt_nb) {
          // Decode always uses one full-stride slab, including the multi-pass selector.
          for (uint32_t pass = 0; pass < 6; pass++) {
            struct { uint32_t pass, ch, cmax; } qa{pass, QMT_CH, qmt_cmax};
            e = rc.op("qsa");
            [e setComputePipelineState:k_qsa_mt];
            [e setBuffer:scores offset:0 atIndex:0];
            [e setBuffer:qmt_h offset:0 atIndex:1];
            [e setBuffer:qmt_c offset:0 atIndex:2];
            [e setBuffer:sel offset:0 atIndex:3];
            [e setBuffer:nsel offset:0 atIndex:4];
            [e setBytes:&sa length:sizeof sa atIndex:5];
            [e setBytes:&qa length:sizeof qa atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake((maxnb + QMT_CH - 1) / QMT_CH, M, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
          }
        } else {
          e = rc.op("qsa");
          const bool compact = k_qsa_compact && dankattn::qsa::use_compact(decode, sa.M, (sa.p0 + 1) / ratio, qsa_compact_nb);
          [e setComputePipelineState:compact ? k_qsa_compact : k_qsa];
          [e setBuffer:iq offset:iq_off atIndex:0];
          [e setBuffer:l.bk offset:0 atIndex:1];
          [e setBuffer:scores offset:0 atIndex:2];
          [e setBuffer:sel offset:size_t(first) * (budget / ratio) * 4 atIndex:3];
          [e setBuffer:nsel offset:size_t(first) * 4 atIndex:4];
          [e setBytes:&sa length:sizeof sa atIndex:5];
          [e dispatchThreadgroups:MTLSizeMake(sa.M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        }
      }
    }
    static const bool attn_pf = !(getenv("DANKATTN_ATTN_PF") && atoi(getenv("DANKATTN_ATTN_PF")) == 0);
    static const uint32_t attn_pf_fast = dankattn::env_b("DANKATTN_ATTN_PF_FAST", true);
    if (!sparse && !dec(M) && attn_mma && attn_pf) {
      e = rc.op("attn_pf");
      [e setComputePipelineState:k_attn_prefill];
      [e setBuffer:q offset:0 atIndex:0];
      [e setBuffer:gate offset:0 atIndex:1];
      [e setBuffer:l.Kc offset:0 atIndex:2];
      [e setBuffer:l.Vc offset:0 atIndex:3];
      [e setBuffer:of offset:0 atIndex:4];
      [e setBytes:&aa length:sizeof aa atIndex:5];
      [e setBytes:&attn_pf_fast length:sizeof attn_pf_fast atIndex:6];
      [e dispatchThreadgroups:MTLSizeMake((M + 15) / 16, nh, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (sparse && !dec(M) && attn_mma && attn_pf) {
      static const bool attn_pf4tg = !(getenv("DANKATTN_ATTN_PF4TG") && atoi(getenv("DANKATTN_ATTN_PF4TG")) == 0);
      static const bool attn_pf2 = !(getenv("DANKATTN_ATTN_PF2") && atoi(getenv("DANKATTN_ATTN_PF2")) == 0);
#ifdef DANKATTN_RETENTION_BENCH
      const bool use_pf4tg = attn_pf4tg && kv8 && (nh / nkv <= 8) && (ratio == 4) && (budget / ratio <= 512) && (kv0 + M <= 4194300u);
#else
      const bool use_pf4tg = attn_pf4tg && kv8 && (nh / nkv <= 8) && (ratio == 4) && (budget / ratio <= 512) && (p0 + M <= 4194300u);
#endif
      const bool use_pf2 = !use_pf4tg && attn_pf2 && (nh / nkv <= 8) && (ratio == 4) && (budget / ratio <= 512);
      e = rc.op("attn_rows_pf");
      [e setComputePipelineState:(use_pf4tg ? k_attn_rows_pf4_tg : (use_pf2 ? k_attn_rows_pf2 : k_attn_rows_pf))];
      [e setBuffer:q offset:0 atIndex:0];
      [e setBuffer:gate offset:0 atIndex:1];
      [e setBuffer:l.Kc offset:0 atIndex:2];
      [e setBuffer:l.Vc offset:0 atIndex:3];
      [e setBuffer:sel offset:0 atIndex:4];
      [e setBuffer:nsel offset:0 atIndex:5];
      [e setBuffer:of offset:0 atIndex:6];
      [e setBytes:&aa length:sizeof aa atIndex:7];
      [e setBytes:&attn_pf_fast length:sizeof attn_pf_fast atIndex:8];
      [e dispatchThreadgroups:MTLSizeMake(use_pf4tg ? ((M + 3) / 4) : (use_pf2 ? ((M + 1) / 2) : M), nkv, 1)
        threadsPerThreadgroup:MTLSizeMake(use_pf4tg ? 256 : 128, 1, 1)];
    } else {
    // splits the rows can use (attn.metal nsplits): rows hold at most p0 + M keys, sparse rows at most budget + ratio - 1
#ifdef DANKATTN_RETENTION_BENCH
    const uint32_t ntok_max = sparse ? std::min<uint32_t>(kv0 + M, budget + ratio) : kv0 + M;
#else
    const uint32_t ntok_max = sparse ? std::min<uint32_t>(p0 + M, budget + ratio) : p0 + M;
#endif
    const uint32_t sk = aa.skeys == 0 ? std::max<uint32_t>(32u, (ntok_max + 31u) / 32u) : 128u;
    const uint32_t attn_z = std::min<uint32_t>(aa.skeys == 0 ? 32u : 16u, (ntok_max + sk - 1) / sk);
    // With no QSA, blocks updates bk from rawk while rows reads Q/K/V.
    // Otherwise keep the full bk -> scores -> selection -> rows chain.
    e = rc.op("attn_rows", !(overlap && completes && !sparse));
    [e setComputePipelineState:k_attn_rows];
    [e setBuffer:q offset:0 atIndex:0];
    [e setBuffer:gate offset:0 atIndex:1];
    [e setBuffer:l.Kc offset:0 atIndex:2];
    [e setBuffer:l.Vc offset:0 atIndex:3];
    [e setBuffer:sel offset:0 atIndex:4];
    [e setBuffer:nsel offset:0 atIndex:5];
    [e setBuffer:attn_part offset:0 atIndex:6];
    [e setBytes:&aa length:sizeof aa atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(M, nkv, attn_z) threadsPerThreadgroup:MTLSizeMake(attn_mma ? 128 : 32 * (nh / nkv), 1, 1)];
    e = rc.op("attn_merge");
    [e setComputePipelineState:k_attn_merge];
    [e setBuffer:attn_part offset:0 atIndex:0];
    [e setBuffer:gate offset:0 atIndex:1];
    [e setBuffer:nsel offset:0 atIndex:2];
    [e setBuffer:of offset:0 atIndex:3];
    [e setBytes:&aa length:sizeof aa atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(M, nh, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
    }
    }
  }
  mm(rc, "mm.out", l.out, of, yo, M);
  hc_block(rc, l.mhc_dn, l.mhc_up, l.mhc_norm, M, 1, yo);
  if (dense) {  // Qwen4 SwiGLU: output pending in moe_o like the MoE's, injected by the next hc_pre
    encode_ffn(rc, l, M);
    pending = 1;
    return;
  }
  mm(rc, "mm.moe.in", l.moe_in, xf, yin, M);
  RouteArgs ra{M, 1, l.moe_in.N, E, I, topk};
  if (dec(M)) {
    // one row (plain decode): the same routing without the many-row plan's tables and barriers (bit-identical);
    // DANKATTN_ROUTE1=0 keeps moe_route
    static const bool route1 = !(getenv("DANKATTN_ROUTE1") && atoi(getenv("DANKATTN_ROUTE1")) == 0);
    e = rc.op("route");
    const uint32_t compact_threads = 32 * (M + 8);
    const bool compact = k_route16 && M <= 16 && (M > 1 || route1) && !(ra.N & 3u) &&
                         compact_threads <= k_route16.maxTotalThreadsPerThreadgroup;
    auto router = (route1 && M == 1 && E <= 256 && topk <= 32) ? k_route1 : k_route;
    [e setComputePipelineState:compact ? k_route16 : router];
    [e setBuffer:yin offset:0 atIndex:0];
    [e setBuffer:topi offset:0 atIndex:1];
    [e setBuffer:topw offset:0 atIndex:2];
    [e setBuffer:shf offset:0 atIndex:3];
    [e setBuffer:sgate offset:0 atIndex:4];
    [e setBytes:&ra length:sizeof ra atIndex:5];
    [e setBuffer:slots offset:0 atIndex:6];
    [e setBuffer:nslots offset:0 atIndex:7];
    [e setBuffer:slot_of offset:0 atIndex:8];
    [e setBuffer:rmask offset:0 atIndex:9];
    Layer* nx = &l + 1 < L.data() + L.size() ? &l + 1 : nullptr;  // next layer's mm.in weights
    if (nx) pf_set(nx->in);
    const uint32_t rt = compact ? compact_threads : 32 * std::min<uint32_t>(std::max<uint32_t>(M, 8), 32);  // simdgroups loop over rows past 32
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1 + pf_ride(e, 1, 1, rt, pf_route)) threadsPerThreadgroup:MTLSizeMake(rt, 1, 1)];
    const uint32_t SLm = M * topk;
    // shared expert down and routed gate/up are independent: no barrier between them
    if (dump_nslots) {  // btest: this layer's distinct experts
      const uint32_t li = uint32_t(&l - L.data());
      e = rc.op("copy_u32");
      [e setComputePipelineState:k_copy_u32];
      [e setBuffer:nslots offset:0 atIndex:0];
      [e setBuffer:dump_nslots offset:0 atIndex:1];
      [e setBytes:&li length:4 atIndex:2];
      [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    // A wide step (more than VMAX rows on the decode kernels) gathers each expert's rows into 16-row tiles (the
    // prefill tile plan) and runs the grouped mm2 GATHER kernels: the decode grouped kernel's per-row arithmetic,
    // without running every routed expert over all of the step's rows (64 rows: 49 -> 11 ms, M5 Ultra, 2026-12-10).
    if (M > VMAX && fused_layout) {
      struct { uint32_t M, topk, E, maxtiles; } ta{M, topk, E, maxtiles};
      e = rc.op("plan");
      [e setComputePipelineState:k_plan_count];
      [e setBuffer:topi offset:0 atIndex:0];
      [e setBuffer:plan_cnt offset:0 atIndex:1];
      [e setBytes:&ta length:sizeof ta atIndex:2];
      [e dispatchThreads:MTLSizeMake(M * topk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      e = rc.op("plan");
      [e setComputePipelineState:k_plan_prefix];
      [e setBuffer:plan_cnt offset:0 atIndex:0];
      [e setBuffer:plan_first offset:0 atIndex:1];
      [e setBuffer:tile_exp offset:0 atIndex:2];
      [e setBuffer:ntiles offset:0 atIndex:3];
      [e setBuffer:tile_rows offset:0 atIndex:4];
      [e setBytes:&ta length:sizeof ta atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
      e = rc.op("plan");
      [e setComputePipelineState:k_plan_scatter];
      [e setBuffer:topi offset:0 atIndex:0];
      [e setBuffer:plan_cnt offset:0 atIndex:1];
      [e setBuffer:plan_first offset:0 atIndex:2];
      [e setBuffer:tile_rows offset:0 atIndex:3];
      [e setBuffer:assign_pos offset:0 atIndex:4];
      [e setBytes:&ta length:sizeof ta atIndex:5];
      [e dispatchThreads:MTLSizeMake(M * topk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      e = rc.op("plan");
      [e setComputePipelineState:k_zero];
      [e setBuffer:plan_cnt offset:0 atIndex:0];
      [e dispatchThreads:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      const uint32_t NT = M * topk / 16 + E < maxtiles ? M * topk / 16 + E : maxtiles;
      std::swap(slots, tile_exp);
      std::swap(nslots, ntiles);
      gather_mode = true;
      mm(rc, "mm.moe.gu", l.moe_gu, xf, ygu, 16, NT, 16 * H / 8, 16 * l.moe_gu.N, nil, 0, 1.0f, true, 3, af, nil, nil, I);
      gather_mode = false;
      mm(rc, "mm.moe.dn", l.moe_dn, af, yd, 16, NT, 16 * I / 8, 16 * l.moe_dn.N);
      std::swap(slots, tile_exp);
      std::swap(nslots, ntiles);
      mm(rc, "mm.moe.sdown", l.moe_sdown, shf, ysh, M);
      pf = {};
      if (!dump_h) {
        pending = 3;
        return;
      }
      CombArgs ca{M, 1, H, topk, 1};
      e = rc.op("comb");
      [e setComputePipelineState:k_comb_tiles];
      [e setBuffer:yd offset:0 atIndex:0];
      [e setBuffer:ysh offset:0 atIndex:1];
      [e setBuffer:topi offset:0 atIndex:2];
      [e setBuffer:topw offset:0 atIndex:3];
      [e setBuffer:assign_pos offset:0 atIndex:4];
      [e setBuffer:sgate offset:0 atIndex:5];
      [e setBuffer:moe_o offset:0 atIndex:6];
      [e setBytes:&ca length:sizeof ca atIndex:7];
      [e dispatchThreadgroups:MTLSizeMake((H + 255) / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      pending = 1;
      return;
    }
    mm(rc, "mm.moe.sdown", l.moe_sdown, shf, ysh, M);
    rmask_on = rmask_ok;  // this route's masks cover the gate|up and down that follow
    if (fused_layout) {
      mm(rc, "mm.moe.gu", l.moe_gu, xf, ygu, M, SLm, 0, M * l.moe_gu.N, nil, 0, 1.0f, false, 3, af, nil, nil, I);
    } else {
    mm(rc, "mm.moe.gu", l.moe_gu, xf, ygu, M, SLm, 0, M * l.moe_gu.N, nil, 0, 1.0f, false);
    ActArgs aa2{M, 1, l.moe_gu.N, I};
    e = rc.op("act");
    [e setComputePipelineState:k_act];
    [e setBuffer:ygu offset:0 atIndex:0];
    [e setBuffer:af offset:0 atIndex:1];
    [e setBuffer:nslots offset:0 atIndex:2];
    [e setBytes:&aa2 length:sizeof aa2 atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(M, SLm, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    mm(rc, "mm.moe.dn", l.moe_dn, af, yd, M, SLm, 16 * tiles_for(M) * I / 8, M * l.moe_dn.N);  // af: 16 * TILES rows per slot
    rmask_on = false;
    if (!dump_h) {
      pf = {};
      pending = 2;
      return;
    }
    CombArgs ca{M, 1, H, topk, 1};
    e = rc.op("comb");
    [e setComputePipelineState:k_comb];
    [e setBuffer:yd offset:0 atIndex:0];
    [e setBuffer:ysh offset:0 atIndex:1];
    [e setBuffer:topi offset:0 atIndex:2];
    [e setBuffer:topw offset:0 atIndex:3];
    [e setBuffer:slot_of offset:0 atIndex:4];
    [e setBuffer:sgate offset:0 atIndex:5];
    [e setBuffer:moe_o offset:0 atIndex:6];
    [e setBytes:&ca length:sizeof ca atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake((H + 255) / 256, M, 1 + pf_ride(e, (H + 255) / 256, M, 256, pf_comb)) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    pf = {};
  } else {
    // prefill: each expert's rows gathered into 16-row tiles; same per-row arithmetic
    e = rc.op("route");
    [e setComputePipelineState:k_route_rows];
    [e setBuffer:yin offset:0 atIndex:0];
    [e setBuffer:topi offset:0 atIndex:1];
    [e setBuffer:topw offset:0 atIndex:2];
    [e setBuffer:shf offset:0 atIndex:3];
    [e setBuffer:sgate offset:0 atIndex:4];
    [e setBytes:&ra length:sizeof ra atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake((M + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    static const bool use_mmpg = getenv("DANKATTN_MMPG") ? (atoi(getenv("DANKATTN_MMPG")) != 0) : big_gpu;
    static const bool pf_fast_moe = !(getenv("DANKATTN_PF_FAST") && atoi(getenv("DANKATTN_PF_FAST")) == 0);
    bool yd_is_bf16 = false;
    if (use_mmpg && fused_layout && (l.moe_gu.bits == 4 || l.moe_gu.bits == 8) && (l.moe_dn.bits == 4 || l.moe_dn.bits == 8)) {
      const bool fast_gu = pf_fast_moe || (l.moe_gu.sgs == 1 && l.moe_gu.ksplit == 1);
      const bool fast_dn = pf_fast_moe || (l.moe_dn.sgs == 1 && l.moe_dn.ksplit == 1);
      const uint32_t tile_r = 64u;
      const uint32_t nf_gu = fast_gu ? 2u : 1u, nf_dn = fast_dn ? 2u : 1u;
      const uint32_t gx_gu = (l.moe_gu.N / 32u + nf_gu - 1u) / nf_gu;
      const uint32_t gx_dn = (l.moe_dn.N / 32u + nf_dn - 1u) / nf_dn;
      struct { uint32_t M, topk, E, tile_rows, gx_gu, gx_dn; } la{M, topk, E, tile_r, gx_gu, gx_dn};
      e = rc.op("plan");
      [e setComputePipelineState:k_plan_lists];
      [e setBuffer:topi offset:0 atIndex:0];
      [e setBuffer:slots offset:0 atIndex:1];
      [e setBuffer:nslots offset:0 atIndex:2];
      [e setBuffer:roff offset:0 atIndex:3];
      [e setBuffer:rcnt offset:0 atIndex:4];
      [e setBuffer:rlist offset:0 atIndex:5];
      [e setBuffer:assign_pos offset:0 atIndex:6];
      [e setBytes:&la length:sizeof la atIndex:7];
      [e setBuffer:wtile offset:0 atIndex:8];
      [e setBuffer:mmpg_ind offset:0 atIndex:9];
      [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
      static const bool pf_i8_moe = !(getenv("DANKATTN_PF_I8") && atoi(getenv("DANKATTN_PF_I8")) == 0);
      static const bool yd_bf16 = !(getenv("DANKATTN_YD_BF16") && atoi(getenv("DANKATTN_YD_BF16")) == 0);
      const bool i8_gu = !act_fp16 && pf_i8_moe && fast_gu && attn_mma && (l.moe_gu.gs == 64 || l.moe_gu.gs == 128);
      const bool i8_dn = !act_fp16 && pf_i8_moe && fast_dn && attn_mma && (l.moe_dn.gs == 64 || l.moe_dn.gs == 128) && (!dump_h || !yd_bf16);
      yd_is_bf16 = i8_dn && yd_bf16;
      auto enc_q8 = [&](id<MTLBuffer> src, uint32_t rows, uint32_t K, uint32_t gs) {
        struct { uint32_t M, K; } qa{rows, K};
        id<MTLComputeCommandEncoder> qe = rc.op("frag_q8", true);
        [qe setComputePipelineState:k_frag_q8[gs == 64]];
        [qe setBuffer:src offset:0 atIndex:0];
        [qe setBuffer:x_i8 offset:0 atIndex:1];
        [qe setBuffer:x_sc offset:0 atIndex:2];
        [qe setBytes:&qa length:sizeof qa atIndex:3];
        [qe dispatchThreadgroups:MTLSizeMake(K / gs, (rows + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      };
      auto enc_mmpg = [&](const char* tag, const Lin& w, id<MTLComputePipelineState> pipe, id<MTLBuffer> X,
                          id<MTLBuffer> Y, id<MTLBuffer> e0, uint32_t ldx, uint32_t epiR, NSUInteger ind_off, bool use_i8) {
        MmArgs a{w.N, w.K, M, w.ksplit, 0, 0, 0, 0, 0, w.sgs, ldx, 1.0f, 0, epiR, H, HC};
        a.rm = 1u;
        a.wstride = uint32_t(size_t(w.N) * w.K * w.bits / 8 / 16);
        a.sstride = uint32_t(size_t(w.N) * (w.K / w.gs));
        id<MTLComputeCommandEncoder> enc = rc.op(tag, true);
        [enc setComputePipelineState:pipe];
        id<MTLBuffer> xb = use_i8 ? x_i8 : X;
        id<MTLBuffer> pb = use_i8 ? x_sc : part;
        if (rc.mtl4_e) {
          const id<MTLBuffer> bufs[16] = {w.w, w.s, xb, pb, Y, nil, slots, nslots, counters,
                                          (e0 ? e0 : part), part, part, roff, rcnt, rlist, wtile};
          const NSUInteger offs[16] = {w.woff, w.soff, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
          mtl4->bind_baked(bufs, offs, 16u, 5u, &a, sizeof a);
        } else {
          [enc setBuffer:w.w offset:w.woff atIndex:0];
          [enc setBuffer:w.s offset:w.soff atIndex:1];
          [enc setBuffer:xb offset:0 atIndex:2];
          [enc setBuffer:pb offset:0 atIndex:3];
          [enc setBuffer:Y offset:0 atIndex:4];
          [enc setBytes:&a length:sizeof a atIndex:5];
          [enc setBuffer:slots offset:0 atIndex:6];
          [enc setBuffer:nslots offset:0 atIndex:7];
          [enc setBuffer:counters offset:0 atIndex:8];
          [enc setBuffer:(e0 ? e0 : part) offset:0 atIndex:9];
          [enc setBuffer:part offset:0 atIndex:10];
          [enc setBuffer:part offset:0 atIndex:11];
          [enc setBuffer:roff offset:0 atIndex:12];
          [enc setBuffer:rcnt offset:0 atIndex:13];
          [enc setBuffer:rlist offset:0 atIndex:14];
          [enc setBuffer:wtile offset:0 atIndex:15];
        }
        [enc dispatchThreadgroupsWithIndirectBuffer:mmpg_ind indirectBufferOffset:ind_off
                              threadsPerThreadgroup:MTLSizeMake(128u, 1, 1)];
      };
      if (i8_gu && xf_q8_gs != l.moe_gu.gs) enc_q8(xf, M, l.moe_gu.K, l.moe_gu.gs);
      xf_q8_gs = 0u;
      enc_mmpg("mm.moe.gu", l.moe_gu, i8_gu ? k_mmpg_gu_i8[l.moe_gu.bits == 8][l.moe_gu.gs == 64] : k_mmpg_gu[l.moe_gu.bits == 8][l.moe_gu.gs == 64][fast_gu], xf, ygu, af, 0u, I, 0u, i8_gu);
      if (i8_dn) enc_q8(af, M * topk, l.moe_dn.K, l.moe_dn.gs);
      enc_mmpg("mm.moe.dn", l.moe_dn, i8_dn ? k_mmpg_dn_i8[l.moe_dn.bits == 8][l.moe_dn.gs == 64] : k_mmpg_dn[l.moe_dn.bits == 8][l.moe_dn.gs == 64][fast_dn], af, yd, nil, 2u, 0u, 12u, i8_dn);
    } else {
    struct { uint32_t M, topk, E, maxtiles; } ta{M, topk, E, maxtiles};
    e = rc.op("plan");
    [e setComputePipelineState:k_plan_count];
    [e setBuffer:topi offset:0 atIndex:0];
    [e setBuffer:plan_cnt offset:0 atIndex:1];
    [e setBytes:&ta length:sizeof ta atIndex:2];
    [e dispatchThreads:MTLSizeMake(M * topk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    e = rc.op("plan");
    [e setComputePipelineState:k_plan_prefix];
    [e setBuffer:plan_cnt offset:0 atIndex:0];
    [e setBuffer:plan_first offset:0 atIndex:1];
    [e setBuffer:tile_exp offset:0 atIndex:2];
    [e setBuffer:ntiles offset:0 atIndex:3];
    [e setBuffer:tile_rows offset:0 atIndex:4];
    [e setBytes:&ta length:sizeof ta atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    e = rc.op("plan");
    [e setComputePipelineState:k_plan_scatter];
    [e setBuffer:topi offset:0 atIndex:0];
    [e setBuffer:plan_cnt offset:0 atIndex:1];
    [e setBuffer:plan_first offset:0 atIndex:2];
    [e setBuffer:tile_rows offset:0 atIndex:3];
    [e setBuffer:assign_pos offset:0 atIndex:4];
    [e setBytes:&ta length:sizeof ta atIndex:5];
    [e dispatchThreads:MTLSizeMake(M * topk, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    // the fill counters must be zero again for the next layer
    e = rc.op("plan");
    [e setComputePipelineState:k_zero];
    [e setBuffer:plan_cnt offset:0 atIndex:0];
    [e dispatchThreads:MTLSizeMake(E, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    const uint32_t T = M * topk / 16 + E < maxtiles ? M * topk / 16 + E : maxtiles;
    // grouped matmuls over tiles: slot = tile, expert = tile_exp[tile], 16 rows each
    std::swap(slots, tile_exp);
    std::swap(nslots, ntiles);
    if (fused_layout) {
      gather_mode = true;  // the tile rows are read from xf directly
      mm(rc, "mm.moe.gu", l.moe_gu, xf, ygu, 16, T, 16 * H / 8, 16 * l.moe_gu.N, nil, 0, 1.0f, true, 3, af, nil, nil, I);
      gather_mode = false;
    } else {
    gather_mode = true;
    mm(rc, "mm.moe.gu", l.moe_gu, xf, ygu, 16, T, 16 * H / 8, 16 * l.moe_gu.N);
    gather_mode = false;
    ActArgs aa2{16, 1, l.moe_gu.N, I};
    e = rc.op("act");
    [e setComputePipelineState:k_act];
    [e setBuffer:ygu offset:0 atIndex:0];
    [e setBuffer:af offset:0 atIndex:1];
    [e setBuffer:nslots offset:0 atIndex:2];
    [e setBytes:&aa2 length:sizeof aa2 atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(16, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    mm(rc, "mm.moe.dn", l.moe_dn, af, yd, 16, T, 16 * I / 8, 16 * l.moe_dn.N);
    std::swap(slots, tile_exp);
    std::swap(nslots, ntiles);
    }
    mm(rc, "mm.moe.sdown", l.moe_sdown, shf, ysh, M);
    if (!dump_h) {
      pending = yd_is_bf16 ? 4 : 3;
      return;
    }
    CombArgs ca{M, 1, H, topk, 1};
    e = rc.op("comb");
    [e setComputePipelineState:k_comb_tiles];
    [e setBuffer:yd offset:0 atIndex:0];
    [e setBuffer:ysh offset:0 atIndex:1];
    [e setBuffer:topi offset:0 atIndex:2];
    [e setBuffer:topw offset:0 atIndex:3];
    [e setBuffer:assign_pos offset:0 atIndex:4];
    [e setBuffer:sgate offset:0 atIndex:5];
    [e setBuffer:moe_o offset:0 atIndex:6];
    [e setBytes:&ca length:sizeof ca atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake((H + 255) / 256, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  pending = 1;
}

// Dense SwiGLU (Qwen4): x -> [gate; up] -> silu(gate) * up -> down, rows independent, so one path
// serves decode, verify, lanes and prefill. down writes moe_o as f32 [M][H], what hc_pre's
// inject 1 reads (the same contract as mm.out -> yo).
void Model::encode_ffn(Rec& rc, Layer& l, uint32_t M) {
  mm(rc, "mm.ffn.gu", l.ffn_gu, xf, ygu, M);
  ActArgs aa{M, 1, l.ffn_gu.N, If};
  id<MTLComputeCommandEncoder> e = rc.op("ffn_act");
  [e setComputePipelineState:k_ffn_act];
  [e setBuffer:ygu offset:0 atIndex:0];
  [e setBuffer:af offset:0 atIndex:1];
  [e setBytes:&aa length:sizeof aa atIndex:2];
  [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  mm(rc, "mm.ffn.dn", l.ffn_dn, af, moe_o, M);
}

// GatedDeltaNet in three passes (pre / scan / post); post is skipped for commits.
void Model::encode_gdn(Rec& rc, Layer& l, id<MTLBuffer> gi, const GdnArgs& ga, uint32_t M) {
  state_fence(rc);
  id<MTLComputeCommandEncoder> e;
  if (dec(M)) {  // few rows: one kernel (same arithmetic as the split passes)
    // a commit replay (mode 2) of layer l reads only layer l's stored inputs, conv history and state and writes no
    // output, so with commit_overlap the layers run without barriers between them and carry no prefetch
    const bool nobar = commit_overlap && ga.mode == 2 && gdn_commit_started;
    e = rc.op("gdn", !nobar);
    if (ga.mode == 2) gdn_commit_started = true;
    [e setComputePipelineState:(k_gdn_verify && ga.mode == 1 && M >= 4 ? k_gdn_verify : k_gdn)];
    [e setBuffer:gi offset:0 atIndex:0];
    [e setBuffer:l.convh offset:0 atIndex:1];
    [e setBuffer:l.conv.b offset:l.conv.off atIndex:2];
    [e setBuffer:l.S offset:0 atIndex:3];
    [e setBuffer:l.A_log.b offset:l.A_log.off atIndex:4];
    [e setBuffer:l.dt_bias.b offset:l.dt_bias.off atIndex:5];
    [e setBuffer:l.gnorm.b offset:l.gnorm.off atIndex:6];
    [e setBuffer:of offset:0 atIndex:7];
    [e setBytes:&ga length:sizeof ga atIndex:8];
    if (ga.mode == 2 && commit_overlap) {
      pf = {};
      [e dispatchThreadgroups:MTLSizeMake(nv, 1, 1 + pf_ride(e, nv, 1, 1024, 0)) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
      return;
    }
    pf_set(l.out);  // mm.out follows
    [e dispatchThreadgroups:MTLSizeMake(nv, 1, 1 + pf_ride(e, nv, 1, 1024, pf_gdn)) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    pf = {};
    return;
  }
  static const bool use_gdn_chunk = !(getenv("DANKATTN_GDN_CHUNK") && atoi(getenv("DANKATTN_GDN_CHUNK")) == 0);
  if (use_gdn_chunk && k_gdn_chunk_wy && M >= 64) {
    const uint32_t nch = (M + 31u) / 32u;
    static const uint32_t gdn_pf_fast = dankattn::env_b("DANKATTN_GDN_PF_FAST", true);
    e = rc.op("gdn.wy");
    [e setComputePipelineState:k_gdn_chunk_wy];
    [e setBuffer:gi offset:0 atIndex:0];
    [e setBuffer:l.convh offset:0 atIndex:1];
    [e setBuffer:l.conv.b offset:l.conv.off atIndex:2];
    [e setBuffer:l.A_log.b offset:l.A_log.off atIndex:3];
    [e setBuffer:l.dt_bias.b offset:l.dt_bias.off atIndex:4];
    [e setBuffer:g_w offset:0 atIndex:5];
    [e setBuffer:g_u offset:0 atIndex:6];
    [e setBuffer:g_ks offset:0 atIndex:7];
    [e setBuffer:g_qs offset:0 atIndex:8];
    [e setBuffer:g_p offset:0 atIndex:9];
    [e setBuffer:g_gc offset:0 atIndex:10];
    [e setBytes:&ga length:sizeof ga atIndex:11];
    [e setBytes:&gdn_pf_fast length:sizeof gdn_pf_fast atIndex:12];
    [e dispatchThreadgroups:MTLSizeMake(nch, nv, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    e = rc.op("gdn.recur");
    [e setComputePipelineState:k_gdn_chunk_recur];
    [e setBuffer:gi offset:0 atIndex:0];
    [e setBuffer:l.convh offset:0 atIndex:1];
    [e setBuffer:l.S offset:0 atIndex:2];
    [e setBuffer:g_w offset:0 atIndex:3];
    [e setBuffer:g_u offset:0 atIndex:4];
    [e setBuffer:g_ks offset:0 atIndex:5];
    [e setBuffer:g_qs offset:0 atIndex:6];
    [e setBuffer:g_p offset:0 atIndex:7];
    [e setBuffer:g_gc offset:0 atIndex:8];
    [e setBuffer:g_o offset:0 atIndex:9];
    [e setBytes:&ga length:sizeof ga atIndex:10];
    [e dispatchThreadgroups:MTLSizeMake(nv, dv / 32, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  } else {
  e = rc.op("gdn.pre");
  [e setComputePipelineState:k_gdn_pre];
  [e setBuffer:gi offset:0 atIndex:0];
  [e setBuffer:l.convh offset:0 atIndex:1];
  [e setBuffer:l.conv.b offset:l.conv.off atIndex:2];
  [e setBuffer:l.A_log.b offset:l.A_log.off atIndex:3];
  [e setBuffer:l.dt_bias.b offset:l.dt_bias.off atIndex:4];
  [e setBuffer:g_qn offset:0 atIndex:5];
  [e setBuffer:g_kn offset:0 atIndex:6];
  [e setBuffer:g_vv offset:0 atIndex:7];
  [e setBuffer:g_bd offset:0 atIndex:8];
  [e setBytes:&ga length:sizeof ga atIndex:9];
  [e dispatchThreadgroups:MTLSizeMake(M, nv, 1) threadsPerThreadgroup:MTLSizeMake(dv, 1, 1)];
  e = rc.op("gdn.scan");
  [e setComputePipelineState:k_gdn_scan];
  [e setBuffer:gi offset:0 atIndex:0];
  [e setBuffer:l.convh offset:0 atIndex:1];
  [e setBuffer:l.S offset:0 atIndex:2];
  [e setBuffer:g_qn offset:0 atIndex:3];
  [e setBuffer:g_kn offset:0 atIndex:4];
  [e setBuffer:g_vv offset:0 atIndex:5];
  [e setBuffer:g_bd offset:0 atIndex:6];
  [e setBuffer:g_o offset:0 atIndex:7];
  [e setBytes:&ga length:sizeof ga atIndex:8];
  [e dispatchThreadgroups:MTLSizeMake(nv, dv / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  }
  if (ga.mode == 2) return;
  e = rc.op("gdn.post");
  [e setComputePipelineState:k_gdn_post];
  [e setBuffer:gi offset:0 atIndex:0];
  [e setBuffer:g_o offset:0 atIndex:1];
  [e setBuffer:l.gnorm.b offset:l.gnorm.off atIndex:2];
  [e setBuffer:of offset:0 atIndex:3];
  [e setBytes:&ga length:sizeof ga atIndex:4];
  [e dispatchThreadgroups:MTLSizeMake(M, nv, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

// Sampled rows overwrite out[row] (the argmax). Two stages (sample_chunk on chunks x rows, then sample_merge)
// when the candidates fit, else the one-threadgroup-per-row sample_rows; both pick the same token.
void Model::encode_sample(Rec& rc, const char* name, id<MTLBuffer> lg, id<MTLBuffer> out, const void* sa, size_t sa_len,
                          id<MTLBuffer> idmap, size_t idmap_off, const void* rs, size_t rs_len, uint32_t M, uint32_t N) {
  const uint32_t nch = (N + 8191) / 8192;
  id<MTLComputeCommandEncoder> e;
  if (k_sample_merge && M <= samp_rows && nch * 64 <= 2048) {
    e = rc.op(name);
    [e setComputePipelineState:k_sample_chunk];
    [e setBuffer:lg offset:0 atIndex:0];
    [e setBuffer:samp_cand offset:0 atIndex:1];
    [e setBytes:sa length:sa_len atIndex:2];
    [e setBytes:rs length:rs_len atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(nch, M, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    e = rc.op(name);
    [e setComputePipelineState:k_sample_merge];
    [e setBuffer:lg offset:0 atIndex:0];
    [e setBuffer:out offset:0 atIndex:1];
    [e setBytes:sa length:sa_len atIndex:2];
    [e setBuffer:idmap offset:idmap_off atIndex:3];
    [e setBytes:rs length:rs_len atIndex:4];
    [e setBuffer:samp_cand offset:0 atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    return;
  }
  e = rc.op(name);
  [e setComputePipelineState:k_sample];
  [e setBuffer:lg offset:0 atIndex:0];
  [e setBuffer:out offset:0 atIndex:1];
  [e setBytes:sa length:sa_len atIndex:2];
  [e setBuffer:idmap offset:idmap_off atIndex:3];
  [e setBytes:rs length:rs_len atIndex:4];
  [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
}

// A trunk row predicts the next token, an MTP row the one after it.
void Model::prepare_sampling_rows(uint32_t ahead) {
  row_samp.clear();
  bool any_sampled = false;
  for (auto& ln : jl) any_sampled |= ln.m->temp > 0.0f;
  if (!any_sampled) return;
  for (auto& ln : jl) {
    // The MTP suffix uses local RoPE positions, but sampling still uses
    // the absolute position of the token being proposed.
    const uint32_t start = ln.p0 + ahead + (ahead == 2 ? ln.m->mtp_lane_origin : 0u);
    for (uint32_t r = 0; r < ln.M; r++)
      row_samp.push_back({ln.m->temp, ln.m->top_p, ln.m->top_k, uint32_t(ln.m->sample_seed),
                          uint32_t(ln.m->sample_seed >> 32), start + r, ln.m->min_p});
  }
}

// mixer read-out of h (after injecting the pending MoE output) -> lm_head -> argmax
void Model::encode_head(Rec& rc, const Lin& dn, const Lin& up, const Raw& norm, uint32_t M, uint32_t pending, uint32_t p0,
                        const Lin* head) {
  hc_block(rc, dn, up, norm, M, pending, moe_o);
  if (rc.branch_logits) {
    // Thousand Minds samples the full FP32 rows on the host. Leave amax_* untouched.
    mm(rc, "mm.lm.head", lm_head, xf, logits, M);
    return;
  }
  const bool mapped = head && head == &mtp_head && has_sub_head;
  const bool per_row = !row_samp.empty();
  const bool sampled = per_row || (!lane_rows && temp > 0.0f);  // sampled tokens overwrite the argmax
  if (per_row && row_samp.size() < M) mtl::die("encode_head: row_samp has fewer rows than the step");
  // row r predicts position p0 + r + 1
  SampleArgs sa{
      M, head ? head->N : lm_head.N, temp, top_p, top_k, uint32_t(sample_seed), uint32_t(sample_seed >> 32), p0 + 1,
      mapped ? 1u : 0u, per_row ? 1u : 0u, min_p};
  const void* rs = per_row ? (const void*)row_samp.data() : (const void*)&sa;
  const size_t rs_len = per_row ? row_samp.size() * sizeof(RowSamp) : sizeof sa;
  id<MTLComputeCommandEncoder> e;
  auto argmax_sample = [&](bool ready) {
    if (!ready) {
      ArgArgs ga{M, 1, head ? head->N : lm_head.N};
      e = rc.op("argmax");
      [e setComputePipelineState:k_argmax];
      [e setBuffer:logits offset:0 atIndex:0];
      [e setBuffer:amax_i offset:0 atIndex:1];
      [e setBuffer:amax_v offset:0 atIndex:2];
      [e setBuffer:amax_m offset:0 atIndex:4];
      [e setBytes:&ga length:sizeof ga atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }
    if (sampled)
      encode_sample(rc, "sample", logits, amax_i, &sa, sizeof sa, mapped ? sub_ids.b : logits, mapped ? sub_ids.off : 0, rs,
                    rs_len, M, sa.N);
  };
  auto cp32 = [&](id<MTLBuffer> s, id<MTLBuffer> d, uint32_t d0, uint32_t n) {
    e = rc.op("copy_u32");
    [e setComputePipelineState:k_copy_u32];
    [e setBuffer:s offset:0 atIndex:0];
    [e setBuffer:d offset:0 atIndex:1];
    [e setBytes:&d0 length:4 atIndex:2];
    [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  };
  const bool lp_go = lp_mode && !lp_full && (!head || head == &lm_head) && M <= VMAX;
  if (lp_go && lp_mode == 2) {  // reference: the full head, argmax and sampler, kept for lp_check
    mm(rc, "mm.lm.head", lm_head, xf, logits, M);
    argmax_sample(false);
    cp32(amax_i, lp_refi, 0, M);
    cp32(amax_m, lp_refi, M, M);
    cp32(amax_v, lp_refi, 2 * M, M);
    cp32(logits, lp_ref, 0, M * lm_head.N);
  }
  if (lp_go) encode_lm_pruned(rc, M, rs, rs_len, per_row, sampled ? temp : 0.0f, top_k);
  else mm(rc, "mm.lm.head", head ? *head : lm_head, xf, logits, M);
  argmax_sample(lp_go && k_lp_scatter_max);
  if (lp_go && lp_mode == 2) {
    struct { uint32_t M, N, KS, cap, gx, gy, gz, per_row; float temp; uint32_t top_k; } la{M, lm_head.N, 0, 0, 0, 0, 0, 0, 0, 0};
    e = rc.op("lm.check");
    [e setComputePipelineState:k_lp_check];
    [e setBuffer:logits offset:0 atIndex:0];
    [e setBuffer:lp_ref offset:0 atIndex:1];
    [e setBuffer:lp_yh offset:0 atIndex:2];
    [e setBuffer:lp_c offset:0 atIndex:3];
    [e setBuffer:lp_xn offset:0 atIndex:4];
    [e setBuffer:lp_st offset:0 atIndex:5];
    [e setBytes:&la length:sizeof la atIndex:6];
    [e setBuffer:lp_refi offset:0 atIndex:7];
    [e setBuffer:amax_i offset:0 atIndex:8];
    [e setBuffer:amax_m offset:0 atIndex:9];
    [e setBuffer:amax_v offset:0 atIndex:10];
    [e dispatchThreads:MTLSizeMake(lm_head.N, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  if (mapped) {
    e = rc.op("map");
    [e setComputePipelineState:k_map_ids];
    [e setBuffer:amax_i offset:0 atIndex:0];
    [e setBuffer:sub_ids.b offset:sub_ids.off atIndex:1];
    [e setBytes:&M length:4 atIndex:2];
    [e dispatchThreads:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  }
}

// Exact lm_head pruning (ops.metal lp_*): shadow head, candidates, exact recompute of the candidates with the
// head's own mm2 on gathered fragments, scatter into a -inf row; more than LP_CAP fragments of candidates in
// one column runs the full head instead (indirect grid written by lp_bucket). Returns true when encoded.
bool Model::encode_lm_pruned(Rec& rc, uint32_t M, const void* rs, size_t rs_len, bool per_row, float t, uint32_t tk) {
  const uint32_t N = lm_head.N, KS = lm_head.K / 32, nch = (N + 8191) / 8192;
  uint32_t nft = 1;  // mm()'s fragments per threadgroup for this head
  while (lm_head.sgs * nft < 4 && (N / 32) % (nft * 2) == 0) nft *= 2;
  struct { uint32_t M, N, KS, cap, gx, gy, gz, per_row; float temp; uint32_t top_k; } la{
      M, N, KS, LP_CAP, N / 32 / nft, lm_head.ksplit, 1u, per_row ? 1u : 0u, t, tk};
  mm(rc, "mm.lm.shadow", lmq, xf, lp_yh, M);
  id<MTLComputeCommandEncoder> e = rc.op("lm.select");
  [e setComputePipelineState:k_lp_chunk];
  [e setBuffer:lp_yh offset:0 atIndex:0];
  [e setBuffer:xf offset:0 atIndex:1];
  [e setBuffer:lp_c offset:0 atIndex:2];
  [e setBuffer:logits offset:0 atIndex:3];
  [e setBuffer:lp_tk offset:0 atIndex:4];
  [e setBytes:&la length:sizeof la atIndex:5];
  [e setBytes:rs length:rs_len atIndex:6];
  [e setBuffer:lp_xn offset:0 atIndex:7];
  [e dispatchThreadgroups:MTLSizeMake(nch, M, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  e = rc.op("lm.select");
  [e setComputePipelineState:k_lp_mark];
  [e setBuffer:lp_yh offset:0 atIndex:0];
  [e setBuffer:lp_xn offset:0 atIndex:1];
  [e setBuffer:lp_c offset:0 atIndex:2];
  [e setBuffer:lp_bits offset:0 atIndex:3];
  [e setBuffer:lp_tk offset:0 atIndex:4];
  [e setBytes:&la length:sizeof la atIndex:5];
  [e setBytes:rs length:rs_len atIndex:6];
  [e dispatchThreadgroups:MTLSizeMake(nch, M, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  e = rc.op("lm.select");
  [e setComputePipelineState:k_lp_bucket];
  [e setBuffer:lp_bits offset:0 atIndex:0];
  [e setBuffer:lp_slot offset:0 atIndex:1];
  [e setBuffer:lp_ctl offset:0 atIndex:2];
  [e setBytes:&la length:sizeof la atIndex:3];
  [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  e = rc.op("lm.gather");
  [e setComputePipelineState:k_lp_gather];
  [e setBuffer:lm_head.w offset:lm_head.woff atIndex:0];
  [e setBuffer:lpw.w offset:0 atIndex:1];
  [e setBuffer:lp_slot offset:0 atIndex:2];
  [e setBuffer:lp_ctl offset:0 atIndex:3];
  [e setBytes:&la length:sizeof la atIndex:4];
  [e dispatchThreadgroups:MTLSizeMake(LP_CAP, KS, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  auto fallback = [&](bool barrier) {
    const size_t pfb = pf.bytes;
    pf.bytes = 0;
    mm_ind = lp_ctl;
    mm_ind_off = 16;
    mm(rc, "mm.lm.head", lm_head, xf, logits, M, 0, 0, 0, nil, 0, 1.0f, barrier);  // empty grid unless the candidates overflowed
    mm_ind = nil;
    pf.bytes = pfb;
  };
  // Fused argmax needs the full logits on overflow. Otherwise the
  // indirect grid is empty and the kernel reads only gathered slots.
  // Gather and indirect fallback both read the head and bucket control.
  // Only gather writes lpw. Keep exact fenced (shared part/counters).
  // Plain scatter also returns without writing on overflow (ctl[1]).
  const bool early = step_overlap(M) && jl.empty();
  if (early) fallback(false);
  mm(rc, "mm.lm.exact", lpw, xf, lp_y, M);
  if (k_lp_scatter_max && !early) fallback(true);
  e = rc.op(k_lp_scatter_max ? "lm.scatter_max" : "lm.scatter");
  [e setComputePipelineState:(k_lp_scatter_max ? k_lp_scatter_max : k_lp_scatter)];
  [e setBuffer:lp_y offset:0 atIndex:0];
  [e setBuffer:logits offset:0 atIndex:1];
  [e setBuffer:lp_slot offset:0 atIndex:2];
  [e setBuffer:lp_ctl offset:0 atIndex:3];
  [e setBytes:&la length:sizeof la atIndex:4];
  if (k_lp_scatter_max) {
    [e setBuffer:amax_i offset:0 atIndex:5];
    [e setBuffer:amax_v offset:0 atIndex:6];
    [e setBuffer:amax_m offset:0 atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  } else {
    [e dispatchThreadgroups:MTLSizeMake(LP_CAP, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    if (!early) fallback(true);
  }
  return true;
}

void Model::begin(Rec& rc, std::map<std::string, double>* profile) {
  enc_t0 = std::chrono::steady_clock::now();
  rc.prof = profile != nullptr;
  if (mtl4 && mtl4->enabled) {
    rc.mtl4 = mtl4;
    rc.mtl4_e = mtl4->begin(/*auto_barrier=*/false, MTL4VisibilityOptionNone, /*record_ts=*/true, /*prof=*/rc.prof);
    return;
  }
  rc.cb = [C.q commandBuffer];
  rc.conc = getenv("DANKATTN_CONC") != nullptr;
  if (rc.prof) rc.ext_pool = &prof_pool;
  static const uint32_t chunk0 = getenv("DANKATTN_CHUNK0") ? atoi(getenv("DANKATTN_CHUNK0")) : 4;
  static const uint32_t chunk = getenv("DANKATTN_CHUNK") ? atoi(getenv("DANKATTN_CHUNK")) : 256;
  if (!rc.prof) { rc.chunk0 = chunk0; rc.chunk = chunk; }
}

double Model::finish(Rec& rc, std::map<std::string, double>* profile) {
  if (rc.mtl4_e) {
    t_encode += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - enc_t0).count();
    mtl::last_use().store(mtl::now_s());
    double gpu_ms = 0.0;
    mtl4->commit_and_wait(&gpu_ms);
    if (profile) mtl4->resolve_prof(*profile);
    rc.mtl4_e = nil;
    rc.mtl4 = nullptr;
    if (lp_mode == 2) {  // test mode: the check totals, also for a server stopped by a signal
      if (++lp_n % 200 == 0) lp_report();
    }
    return gpu_ms;
  }
  if (rc.e) [rc.e endEncoding];
  t_encode += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - enc_t0).count();
  MTLTimestamp c0 = 0, g0 = 0, c1 = 0, g1 = 0;
  if (rc.prof) [C.dev sampleTimestamps:&c0 gpuTimestamp:&g0];
  mtl::last_use().store(mtl::now_s());
  [rc.cb commit];
  static const bool spin = getenv("DANKATTN_SPIN") != nullptr;
  if (spin) {  // poll instead of sleeping on the completion: avoids the scheduler wake-up latency
    while (rc.cb.status < MTLCommandBufferStatusCompleted) {
#if defined(__arm64__)
      __asm__ __volatile__("yield");
#endif
    }
  }
  [rc.cb waitUntilCompleted];
  if (rc.cb.error) mtl::die("command buffer", rc.cb.error);
  for (id<MTLCommandBuffer> c : rc.sent) {  // committed before rc.cb on the same queue: already done
    [c waitUntilCompleted];
    if (c.error) mtl::die("command buffer", c.error);
  }
  if (rc.prof) {
    [C.dev sampleTimestamps:&c1 gpuTimestamp:&g1];
    const double ns_per_tick = g1 > g0 ? double(c1 - c0) / double(g1 - g0) : 1.0;
    for (size_t b = 0; b * PROF_OPS < rc.names.size(); b++) {
      const size_t n = std::min(PROF_OPS, rc.names.size() - b * PROF_OPS);
      NSData* d = [prof_pool[b] resolveCounterRange:NSMakeRange(0, 2 * n)];
      const MTLCounterResultTimestamp* ts = (const MTLCounterResultTimestamp*)d.bytes;
      for (size_t i = 0; i < n; i++)
        (*profile)[rc.names[b * PROF_OPS + i]] += double(ts[2 * i + 1].timestamp - ts[2 * i].timestamp) * ns_per_tick * 1e-6;
    }
  }
  if (!rc.sent.empty()) return (rc.cb.GPUEndTime - rc.sent[0].GPUStartTime) * 1e3;  // first start to last end
  return mtl::gpu_seconds(rc.cb) * 1e3;
}

void Model::start_plain_rows(const uint32_t* toks, uint32_t M) {
  auto hist = std::make_shared<std::vector<uint32_t>>(
      dankattn::prompt_window(history, toks, M, ngram->ngram_size));
  const uint64_t val = ++ple_counter;
  ple_wait = val;
  plain_rows_grp = dispatch_group_create();
  const NgramTable* tab = ngram;
  uint16_t* dst = (uint16_t*)ple_e.contents;
  id<MTLSharedEvent> evt = ple_event;
  dispatch_group_async(plain_rows_grp, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
    tab->rows_frag(*hist, M, dst);
    evt.signaledValue = val;
  });
}

void Model::finish_plain_rows() {
  if (plain_rows_grp) {  // the async rows have landed (the GPU passed the PLE layer); ple_e is free again
    dispatch_group_wait(plain_rows_grp, DISPATCH_TIME_FOREVER);
    plain_rows_grp = nil;
    ple_wait = 0;
  }
}

// Trunk forward over M tokens at positions pos.. . mode 0 commits every row; mode 1
// (verify) leaves recurrent state, conv/PLE history and pos untouched until commit(j).
#ifdef DANKATTN_RETENTION_BENCH
// Reserve speculative lookahead only for growable KV. Retained KV has a
// fixed physical extent and needs room for the actual verify rows only.
void Model::prepare_trunk_kv(uint32_t rows, uint32_t reserve) {
  if (!retention.active) {
    ensure_kv_cap(std::min<size_t>(cap, size_t(pos) + std::max(rows, reserve)));
    return;
  }
  if (pos < retention.prefix_len || retention.kept > retention.prefix_len ||
      size_t(retention.physical(pos)) + rows > kv_cap)
    mtl::die("retained KV capacity exceeded");
}
#endif
std::vector<uint32_t> Model::forward(const std::vector<uint32_t>& toks, int mode, double* gpu_ms,
                                     std::vector<float>* logits_out, std::map<std::string, double>* profile, Output output,
                                     bool save_h_tgt, bool commit_df2) {
  const uint32_t M = uint32_t(toks.size());
  if (M == 0 || M > MP || (mode != 0 && !dec(M))) mtl::die("forward: invalid row count for this mode");
  if (want_all && M > SROWS) mtl::die("forward: per-row logits for at most SROWS rows");
  if (!cache_fits(size_t(pos) + M)) mtl::die("forward: KV capacity exceeded");
#ifdef DANKATTN_RETENTION_BENCH
  prepare_trunk_kv(M);
#else
  ensure_kv_cap(size_t(pos) + M);
#endif
  memcpy(ids.contents, toks.data(), M * 4);
  const uint32_t p0 = pos;
  nsel = nsel_trunk;
  auto th0 = std::chrono::steady_clock::now();
  set_rope(p0, M);
  if (mode == 0) vis_prepare(p0, M);
  else vis_rows = 0;
  const auto th1 = std::chrono::steady_clock::now();
  pending_toks = toks;
  const bool had_pre = pre_frag_M == M;
  if (had_pre) {
    // rows fetched in the background while the previous chunk was on the GPU (see feed)
    // Empty staging means feed() already wrote the foreground tile directly.
    if (!pre_frag.empty()) memcpy(ple_e.contents, pre_frag.data(), pre_frag.size() * 2);
  } else if (ngram) {  // no table without PLE layers (dense Qwen4)
    // decode / verify steps: the rows are fetched on another thread while the host encodes and the GPU runs the
    // layers before the first PLE layer, which waits for ple_event (as the speculation rounds do). Bit-identical.
    // DANKATTN_PLAIN_ASYNC=0 fetches them before encoding.
    static const bool plain_async = !(getenv("DANKATTN_PLAIN_ASYNC") && atoi(getenv("DANKATTN_PLAIN_ASYNC")) == 0);
    if (plain_async && dec(M) && mtl4 && mtl4->enabled && !profile) {
      start_plain_rows(toks.data(), M);
    } else {
      auto hist = dankattn::prompt_window(history, toks.data(), M, ngram->ngram_size);
      ngram->rows_frag(hist, M, (uint16_t*)ple_e.contents);
    }
  }
  pre_frag_M = 0;
  for (uint32_t r = 0; r < M; r++) ((uint32_t*)nsel.contents)[r] = 0xFFFFFFFFu;
  t_host += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
  static const bool hdbg = getenv("DANKATTN_HOST_DBG") != nullptr;
  if (hdbg && M > 16) {
    const auto th2 = std::chrono::steady_clock::now();
    fprintf(stderr, "host M=%u: rope %.2f ms, ple(%s) %.2f ms\n", M, std::chrono::duration<double, std::milli>(th1 - th0).count(),
            had_pre ? "prefetched" : "sync", std::chrono::duration<double, std::milli>(th2 - th1).count());
  }

  Rec rc;
  begin(rc, profile);
  const bool lp_full0 = lp_full;
  if (logits_out) lp_full = true;  // the caller reads every logit
  const uint32_t MH = encode_trunk(rc, M, mode, p0, output, 0, save_h_tgt);
  if (commit_df2 && has_df2) encode_df2_commit(rc, M, 0);
  lp_full = lp_full0;
  vis_rows = 0;
  const double ms = finish(rc, profile);
  finish_plain_rows();
  if (gpu_ms) *gpu_ms = ms;
  if (mode == 0) {
    pos += M;
    conv_par ^= 1;
    ple_par ^= 1;
    history.insert(history.end(), toks.begin(), toks.end());
  }
  if (logits_out) {
    logits_out->resize(size_t(MH) * vocab);
    memcpy(logits_out->data(), logits.contents, size_t(MH) * vocab * 4);
  }
  std::vector<uint32_t> out(MH);
  if (MH) memcpy(out.data(), amax_i.contents, MH * 4);
  return out;
}

// The input x has already been emitted. Only callback-accepted outputs count.
// Keep each burst bounded (constant arena, command allocators and yield latency).
uint32_t Model::plain_decode(uint32_t x, uint32_t count, const std::function<bool(uint32_t)>& cb, SpecStats* st) {
  static const bool enabled = dankattn::env_b("DANKATTN_PLAIN_CHAIN", true) &&
                              dankattn::env_b("DANKATTN_PLAIN_ASYNC", true);
  const bool chain = enabled && mtl4 && mtl4->enabled && ple_event && ngram && nL == 40 &&
                     !L[0].attn && !L[0].ple && L[1].ple && !dump_h && !dump_nslots &&
                     vspans.empty() && jl.empty() && !pre_frag_M && !ple_wait && lp_mode != 2;
  uint32_t n = 0;
  while (n < count) {
    const uint32_t batch = std::min(4u, count - n);
    bool yield = false;
    if (!chain || batch == 1 || !cache_fits(size_t(pos) + batch)) {
      double ms;
      x = forward({x}, 0, &ms)[0];
      if (st) { st->verify_ms += ms; st->rounds++; }
      if (!cb(x) || ++n == count) break;
      yield = on_round_yield && (!has_yield_work || has_yield_work());
    } else {
#ifdef DANKATTN_RETENTION_BENCH
      prepare_trunk_kv(batch);
#else
      ensure_kv_cap(size_t(pos) + batch);
#endif
      nsel = nsel_trunk;
      vis_rows = 0;
      memcpy(ids.contents, &x, sizeof x);
      start_plain_rows(&x, 1);
      Rec rc;
      begin(rc, nullptr);
      bool stop = false;
      for (uint32_t i = 0; i < batch; i++) {
        // Previous head has signaled before we reuse host-written buffers.
        set_rope(pos, 1);
        *(uint32_t*)nsel.contents = ~0u;
        pending_toks = {x};
        if (i) {
          // Layer zero ran in verify mode. Commit just its recurrent update,
          // using the still-live gin, before any later step can overwrite it.
          auto& l = L[0];
          GdnArgs ga{1, 1, l.in.N, nk, nv, dk, dv, conv_par, 2};
          gdn_commit_started = false;
          encode_gdn(rc, l, l.gin, ga, 1);
        }
        encode_trunk(rc, 1, 0, pos, Output::Tokens, i ? 1 : 0);
        conv_par ^= 1;
        ple_par ^= 1;
        const bool ahead = i + 1 < batch;
        if (ahead) {
          // The final h_tgt copy already fenced the sampler. ids and
          // amax_i are disjoint from that copy and the final tap.
          auto e = rc.op("copy_u32", false);
          const uint32_t zero = 0;
          [e setComputePipelineState:k_copy_u32];
          [e setBuffer:amax_i offset:0 atIndex:0];
          [e setBuffer:ids offset:0 atIndex:1];
          [e setBytes:&zero length:4 atIndex:2];
          [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
          // The preceding PLE wait orders the CPU row signal before this GPU signal.
          const uint64_t ready = ++ple_counter;
          rc.mtl4_e = mtl4->flush_and_signal(ple_event, ready);
          // Only scratch writes until the callback accepts x. No KV, PLE or
          // recurrent state to undo on EOS, cancellation, or a scheduler yield.
          encode_embed(rc, 1);
          uint32_t pending = 0;
          encode_layer(rc, L[0], 1, pos + 1, 1, pending);
          // Land the pending MoE before layer one's PLE wait. It needs
          // only scratch from layer zero, independent of the n-gram row.
          if (pending) encode_hc_pre(rc, L[1].ahc_norm, 1, pending, moe_o);
          rc.mtl4_e = mtl4->flush();
          const auto wait_start = std::chrono::steady_clock::now();
          while (ple_event.signaledValue < ready) {
            mtl4->check_fb_error();
            [ple_event waitUntilSignaledValue:ready timeoutMS:100];
          }
          enc_t0 += std::chrono::steady_clock::now() - wait_start;
        } else {
          const double ms = finish(rc, nullptr);
          if (st) st->verify_ms += ms;
        }
        finish_plain_rows();
        history.push_back(x);
        pos++;
        if (st) st->rounds++;
        x = *(const uint32_t*)amax_i.contents;
        stop = !cb(x) || ++n == count;
        yield = !stop && on_round_yield && (!has_yield_work || has_yield_work());
        if (stop || yield) {
          if (ahead) {
            const double ms = finish(rc, nullptr);
            if (st) st->verify_ms += ms;
          }
          break;
        }
        if (ahead) start_plain_rows(&x, 1);
      }
      if (stop) break;
    }
    if (yield) on_round_yield();
    if (handoff_now) break;
  }
  return n;
}

void Model::encode_embed(Rec& rc, uint32_t M) {
  EmbArgs ea{M, H, HC};
  id<MTLComputeCommandEncoder> e = rc.op("embed");
  [e setComputePipelineState:k_embed];
  [e setBuffer:ids offset:0 atIndex:0];
  [e setBuffer:embed.b offset:embed.off atIndex:1];
  [e setBuffer:h offset:0 atIndex:2];
  [e setBytes:&ea length:sizeof ea atIndex:3];
  [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  if (vis_rows == M) {  // image rows: the tower's embeddings replace <|image_pad|>'s (vis_prepare)
    e = rc.op("embed_vis");
    [e setComputePipelineState:k_embed_vis];
    [e setBuffer:vis_rowmap offset:0 atIndex:0];
    [e setBuffer:vis_step offset:0 atIndex:1];
    [e setBuffer:h offset:0 atIndex:2];
    [e setBytes:&ea length:sizeof ea atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  }
}

// A chained plain step can resume after layer zero with its MoE output already injected.
uint32_t Model::encode_trunk(Rec& rc, uint32_t M, int mode, uint32_t p0, Output output,
                             uint32_t first_layer, bool save_h_tgt) {
  uint32_t pending = 0;
  if (!first_layer) encode_embed(rc, M);
  static const bool early_flush = !(getenv("DANKATTN_EARLY_FLUSH") && atoi(getenv("DANKATTN_EARLY_FLUSH")) == 0);
  for (uint32_t li = first_layer; li < nL; li++) {
    encode_layer(rc, L[li], M, p0, mode, pending);
    if (early_flush && rc.mtl4_e && !rc.prof && li == 2u && dec(M)) rc.mtl4_e = mtl4->flush();
    if (dump_h) {  // dtest: layer li's rows, before the next layer injects the pending MoE output
      copy(rc, h, 0, dump_h, li * M, M, H * HC);
      copy(rc, moe_o, 0, dump_moe, li * M, M, H);
    }
  }
  uint32_t MH = M;
  static const bool pf_skip_htgt = dankattn::env_b("DANKATTN_PF_SKIP_HTGT", true);
  const bool keep_h_tgt = dec(M) || !pf_skip_htgt || save_h_tgt || want_all;
  const bool final_df2_tap = !rc.branch_logits && has_df2 && df2_tap_at_layer.size() > nL && df2_tap_at_layer[nL] >= 0;
  auto emit_final_df2_tap = [&](id<MTLBuffer> src, bool barrier) {
    struct { uint32_t H, HC, MP, tap_idx, row0; } ta{H, HC, MP, uint32_t(df2_tap_at_layer[nL]), 0u};
    id<MTLComputeCommandEncoder> e = rc.op("df2.tap", barrier);
    [e setComputePipelineState:k_df2_tap_mean];
    [e setBuffer:src offset:0 atIndex:0];
    [e setBuffer:df2_taps offset:0 atIndex:1];
    [e setBytes:&ta length:sizeof ta atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  };
  if (!dec(M)) {
    // prefill: only the last row needs logits. Land the MoE output in h, keep every row's
    // final streams in h_tgt only when needed (plain MTP / streak chunks), then run the mixer
    // and lm_head on the last row.
    encode_hc_pre(rc, mix_norm, M, pending, moe_o);
    if (keep_h_tgt) copy(rc, h, 0, h_tgt, 0, M, H * HC);
    pending = 0;
    if (!keep_h_tgt && final_df2_tap) emit_final_df2_tap(h, true);
    if (output == Output::PrefillState) MH = 0;
    else if (!want_all) {  // streak chunks keep every row: the head then runs exactly as it does per row
      copy(rc, keep_h_tgt ? h_tgt : h, M - 1, h, 0, 1, H * HC);
      MH = 1;
    }
  }
  if (MH) encode_head(rc, mix_dn, mix_up, mix_norm, MH, pending, (!dec(M) && MH == 1) ? p0 + M - 1 : p0);
  if (rc.branch_logits) return MH;  // branches save h directly and have no drafter
  if (dec(M)) {
    // The joint verify can leave pending pairs for *other* lanes when
    // this driver is immediately reused for an unrelated request.
    copy(rc, h, 0, dankattn::qwen_pf::joint_verify(lane_rows, mode) ? lane_h_tgt : h_tgt, 0, M, H * HC);
  }
  if (keep_h_tgt && final_df2_tap) emit_final_df2_tap(!dec(M) ? h_tgt : h, !dec(M));
  if (output != Output::Tokens) copy(rc, keep_h_tgt ? h_tgt : h, M - 1, h_last_row, 0, 1, H * HC);
  return MH;
}

// After a verify forward: make the first j rows permanent (bit-identical to having fed them
// with mode 0), by replaying their recurrent updates from the stored layer inputs.
void Model::encode_commit(Rec& rc, uint32_t j, id<MTLBuffer> gpu_acc) {
  state_fence(rc);
  gdn_commit_started = false;
  id<MTLComputeCommandEncoder> e;
  const bool use_baked = rc.mtl4_e && mtl4 && mtl4->enabled;
  for (auto& l : L) {
    if (l.ple) {
      PleArgs pa{j, 1, l.ple_kv.N, H, HC, ple_par, 9, 3, 4, 2};
      const bool nobar = commit_overlap && gdn_commit_started;
      e = rc.op("ple_conv", !nobar);
      gdn_commit_started = true;
      if (gpu_acc) {
        [e setComputePipelineState:k_ple_conv_acc];
        if (use_baked) {
          const id<MTLBuffer> bufs[7] = {h, ple_gv, ple_gvn, l.plehist, l.ple_conv.b, nil, gpu_acc};
          const NSUInteger offs[7] = {0, 0, 0, 0, l.ple_conv.off, 0, 0};
          mtl4->bind_baked(bufs, offs, 7u, 5u, &pa, sizeof pa);
        } else {
          [e setBuffer:h offset:0 atIndex:0];
          [e setBuffer:ple_gv offset:0 atIndex:1];
          [e setBuffer:ple_gvn offset:0 atIndex:2];
          [e setBuffer:l.plehist offset:0 atIndex:3];
          [e setBuffer:l.ple_conv.b offset:l.ple_conv.off atIndex:4];
          [e setBytes:&pa length:sizeof pa atIndex:5];
          [e setBuffer:gpu_acc offset:0 atIndex:6];
        }
      } else {
        [e setComputePipelineState:k_ple_conv];
        [e setBuffer:h offset:0 atIndex:0];
        [e setBuffer:ple_gv offset:0 atIndex:1];
        [e setBuffer:ple_gvn offset:0 atIndex:2];
        [e setBuffer:l.plehist offset:0 atIndex:3];
        [e setBuffer:l.ple_conv.b offset:l.ple_conv.off atIndex:4];
        [e setBytes:&pa length:sizeof pa atIndex:5];
      }
      [e dispatchThreads:MTLSizeMake(H * HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (l.attn) continue;
    GdnArgs ga{j, 1, l.in.N, nk, nv, dk, dv, conv_par, 2};
    if (gpu_acc) {
      const bool nobar = commit_overlap && gdn_commit_started;
      e = rc.op("gdn", !nobar);
      gdn_commit_started = true;
      [e setComputePipelineState:k_gdn_acc];
      if (use_baked) {
        const id<MTLBuffer> bufs[10] = {l.gin, l.convh, l.conv.b, l.S, l.A_log.b, l.dt_bias.b, l.gnorm.b, of, nil, gpu_acc};
        const NSUInteger offs[10] = {0, 0, l.conv.off, 0, l.A_log.off, l.dt_bias.off, l.gnorm.off, 0, 0, 0};
        mtl4->bind_baked(bufs, offs, 10u, 8u, &ga, sizeof ga);
      } else {
        [e setBuffer:l.gin offset:0 atIndex:0];
        [e setBuffer:l.convh offset:0 atIndex:1];
        [e setBuffer:l.conv.b offset:l.conv.off atIndex:2];
        [e setBuffer:l.S offset:0 atIndex:3];
        [e setBuffer:l.A_log.b offset:l.A_log.off atIndex:4];
        [e setBuffer:l.dt_bias.b offset:l.dt_bias.off atIndex:5];
        [e setBuffer:l.gnorm.b offset:l.gnorm.off atIndex:6];
        [e setBuffer:of offset:0 atIndex:7];
        [e setBytes:&ga length:sizeof ga atIndex:8];
        [e setBuffer:gpu_acc offset:0 atIndex:9];
      }
      [e dispatchThreadgroups:MTLSizeMake(nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    } else {
      encode_gdn(rc, l, l.gin, ga, j);
    }
  }
  conv_par ^= 1;
  ple_par ^= 1;
  if (!gpu_acc) {
    pos += j;
    history.insert(history.end(), pending_toks.begin(), pending_toks.begin() + j);
  }
}

// ---------------------------------------------------------------- lanes
void Model::encode_ple_lanes(Rec& rc, Layer& l, size_t li, int mode) {
  state_fence(rc);
  const size_t W = size_t(H) * HC;
  for (auto& ln : jl) {
    Layer& ll = &l == &mtp ? ln.m->mtp : ln.layers[li];  // the MTP layer is not in L
    PleArgs pa{ln.M, 1, l.ple_kv.N, H, HC, ln.ple_par, 9, 3, 4, uint32_t(mode)};
    // The first dispatch waits for ple_gate. Branches have disjoint h rows and private histories.
    id<MTLComputeCommandEncoder> e = rc.op("ple_conv", !rc.branch_logits || ln.row0 == 0);
    [e setComputePipelineState:k_ple_conv];
    [e setBuffer:h offset:ln.row0 * W * 4 atIndex:0];
    [e setBuffer:ple_gv offset:ln.row0 * W * 4 atIndex:1];
    [e setBuffer:ple_gvn offset:ln.row0 * W * 4 atIndex:2];
    [e setBuffer:ll.plehist offset:0 atIndex:3];
    [e setBuffer:l.ple_conv.b offset:l.ple_conv.off atIndex:4];
    [e setBytes:&pa length:sizeof pa atIndex:5];
    [e dispatchThreads:MTLSizeMake(H * HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
}

void Model::encode_gdn_lanes(Rec& rc, Layer& l, size_t li, int mode) {
  state_fence(rc);
  for (auto& ln : jl) {
    Layer& ll = &l == &mtp ? ln.m->mtp : ln.layers[li];  // the MTP layer is not in L
    GdnArgs ga{ln.M, 1, l.in.N, nk, nv, dk, dv, ln.conv_par, uint32_t(mode), ln.row0};
    id<MTLComputeCommandEncoder> e = rc.op("gdn");
    [e setComputePipelineState:k_gdn];
    [e setBuffer:l.gin offset:size_t(ln.row0) * l.in.N * 4 atIndex:0];
    [e setBuffer:ll.convh offset:0 atIndex:1];
    [e setBuffer:l.conv.b offset:l.conv.off atIndex:2];
    [e setBuffer:ll.S offset:0 atIndex:3];
    [e setBuffer:l.A_log.b offset:l.A_log.off atIndex:4];
    [e setBuffer:l.dt_bias.b offset:l.dt_bias.off atIndex:5];
    [e setBuffer:l.gnorm.b offset:l.gnorm.off atIndex:6];
    [e setBuffer:of offset:0 atIndex:7];
    [e setBytes:&ga length:sizeof ga atIndex:8];
    pf = {};
    [e dispatchThreadgroups:MTLSizeMake(nv, 1, 1 + pf_ride(e, nv, 1, 1024, 0)) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  }
}

void Model::encode_attn_lanes(Rec& rc, Layer& l, size_t li) {
  size_t score_offset = 0;
  for (auto& ln : jl) {
    Layer& ll = &l == &mtp ? ln.m->mtp : ln.layers[li];  // the MTP layer is not in L
    const uint32_t M = ln.M, p0 = ln.p0;
    const size_t r0 = ln.row0;
    const size_t o_y = r0 * l.in.N * 4, o_q = r0 * nh * hd * 4, o_iq = r0 * inh * ihd * 4,
                 o_sc = score_offset, o_sel = r0 * (budget / ratio) * 4, o_n = r0 * 4,
                 o_part = r0 * nh * ASPLIT * (hd + 2) * 4;
    const uint32_t cap = ln.cap;  // K/V scale offset and score stride belong to this lane
    score_offset += size_t(M) * (cap / ratio) * 4;
    id<MTLBuffer> rp = rope_slot[ln.slot], rb = rope_blk_slot[ln.slot];
    AttnArgs aa{M, 1, l.in.N, nh, nkv, hd, inh, ihd, rot, p0, ratio, cap, budget, ln.row0, kv8};
    id<MTLComputeCommandEncoder> e = rc.op("attn_prep");
    [e setComputePipelineState:k_attn_prep];
    [e setBuffer:yin offset:o_y atIndex:0];
    [e setBuffer:rp offset:0 atIndex:1];
    [e setBuffer:l.q_norm.b offset:l.q_norm.off atIndex:2];
    [e setBuffer:l.k_norm.b offset:l.k_norm.off atIndex:3];
    [e setBuffer:l.iq_norm.b offset:l.iq_norm.off atIndex:4];
    [e setBuffer:l.ik_norm.b offset:l.ik_norm.off atIndex:5];
    [e setBuffer:q offset:o_q atIndex:6];
    [e setBuffer:gate offset:o_q atIndex:7];
    [e setBuffer:ll.Kc offset:0 atIndex:8];
    [e setBuffer:ll.Vc offset:0 atIndex:9];
    [e setBuffer:iq offset:o_iq atIndex:10];
    [e setBuffer:ll.rawk offset:0 atIndex:11];
    [e setBuffer:ll.bk offset:0 atIndex:12];
    [e setBuffer:rb offset:0 atIndex:13];
    [e setBytes:&aa length:sizeof aa atIndex:14];
    [e dispatchThreadgroups:MTLSizeMake(M, nh + nkv + inh, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    bool completes = false, sparse = false;
    for (uint32_t r = 0; r < M; r++) {
      completes |= (p0 + r + 1) % ratio == 0;
      sparse |= (p0 + r + 1) / ratio > budget / ratio;
    }
    if (completes) {
      e = rc.op("attn_blocks");
      [e setComputePipelineState:k_attn_blocks];
      [e setBuffer:ll.rawk offset:0 atIndex:0];
      [e setBuffer:l.ik_norm.b offset:l.ik_norm.off atIndex:1];
      [e setBuffer:ll.bk offset:0 atIndex:2];
      [e setBuffer:rb offset:0 atIndex:3];
      [e setBytes:&aa length:sizeof aa atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(ihd, 1, 1)];
    }
    if (sparse) {
      e = rc.op("qsa_sc");
      [e setComputePipelineState:k_qsa_scores];
      [e setBuffer:iq offset:o_iq atIndex:0];
      [e setBuffer:ll.bk offset:0 atIndex:1];
      [e setBuffer:scores offset:o_sc atIndex:2];
      [e setBytes:&aa length:sizeof aa atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(((p0 + M) / ratio + 127) / 128, (M + 16 / inh - 1) / (16 / inh), 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      e = rc.op("qsa");
      [e setComputePipelineState:k_qsa];
      [e setBuffer:iq offset:o_iq atIndex:0];
      [e setBuffer:ll.bk offset:0 atIndex:1];
      [e setBuffer:scores offset:o_sc atIndex:2];
      [e setBuffer:sel offset:o_sel atIndex:3];
      [e setBuffer:nsel offset:o_n atIndex:4];
      [e setBytes:&aa length:sizeof aa atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }
    e = rc.op("attn_rows");
    [e setComputePipelineState:k_attn_rows];
    [e setBuffer:q offset:o_q atIndex:0];
    [e setBuffer:gate offset:o_q atIndex:1];
    [e setBuffer:ll.Kc offset:0 atIndex:2];
    [e setBuffer:ll.Vc offset:0 atIndex:3];
    [e setBuffer:sel offset:o_sel atIndex:4];
    [e setBuffer:nsel offset:o_n atIndex:5];
    [e setBuffer:attn_part offset:o_part atIndex:6];
    [e setBytes:&aa length:sizeof aa atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(M, nkv, ASPLIT) threadsPerThreadgroup:MTLSizeMake(attn_mma ? 128 : 32 * (nh / nkv), 1, 1)];
    e = rc.op("attn_merge");
    [e setComputePipelineState:k_attn_merge];
    [e setBuffer:attn_part offset:o_part atIndex:0];
    [e setBuffer:gate offset:o_q atIndex:1];
    [e setBuffer:nsel offset:o_n atIndex:2];
    [e setBuffer:of offset:0 atIndex:3];
    [e setBytes:&aa length:sizeof aa atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(M, nh, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
  }
}

// ---- lane-batched stateful ops (one dispatch per layer for every lane; see model.h lane_batch)
struct LaneAttnH { uint64_t Kc, Vc, rawk, bk; uint32_t p0, row0, rows, pad; };
struct LaneGdnH { uint64_t S, convh; uint32_t M, row0, conv_par, pad; };

void Model::lanes_tables() {
  std::vector<uint32_t> ps, pb;
  std::vector<std::array<uint32_t, 3>> ps3, pb3;
  bool m3 = false;
  for (auto& ln : jl) m3 = m3 || !ln.m->vspans.empty();
  uint8_t* rl = (uint8_t*)rowlane.contents;
  for (size_t k = 0; k < jl.size(); k++)
    for (uint32_t r = 0; r < jl[k].M; r++) {
      ps.push_back(jl[k].p0 + r);
      pb.push_back(((jl[k].p0 + r) / ratio) * ratio);
      if (m3) {
        std::array<uint32_t, 3> a, b;
        jl[k].m->pos3(ps.back(), a.data());
        jl[k].m->pos3(pb.back(), b.data());
        for (auto& s : jl[k].m->vspans)
          if (ps.back() >= s.kv0 && ps.back() < s.kv0 + s.n) mtl::die("joint step: image rows on a lane (slot path only)");
        ps3.push_back(a);
        pb3.push_back(b);
      }
      rl[jl[k].row0 + r] = uint8_t(k);
    }
  const uint32_t M = uint32_t(ps.size());
  std::vector<float> tmp(2 * M * rot);
  if (m3) {  // rope_rows3 equals rope_rows on text rows, so lanes without images keep their bits
    rope_rows3(rope_theta, rot, vision->mrope_section, ps3, (float*)rope_lanes.contents);
    rope_rows3(rope_theta, rot, vision->mrope_section, pb3, tmp.data());
  } else {
    rope_rows(rope_theta, rot, ps, (float*)rope_lanes.contents);
    rope_rows(rope_theta, rot, pb, tmp.data());
  }
  float* rb = (float*)rope_blk_lanes.contents;
  for (uint32_t r = 0; r < M; r++) {
    memcpy(rb + r * 2 * rot, tmp.data() + r * rot, rot * 4);
    memcpy(rb + r * 2 * rot + rot, tmp.data() + (M + r) * rot, rot * 4);
  }
}

void Model::encode_gdn_lanes_b(Rec& rc, Layer& l, size_t li, int mode) {
  state_fence(rc);
  LaneGdnH* tab = (LaneGdnH*)lane_gdn_tab.contents + li * NSLOT;
  // Metal 4 already has the buffers in residency sets. Only legacy encoders need useResources.
  std::vector<id<MTLResource>> res;
  if (!rc.mtl4_e) res.reserve(2 * jl.size());
  for (size_t k = 0; k < jl.size(); k++) {
    Layer& ll = jl[k].layers[li];
    tab[k] = {ll.S.gpuAddress, ll.convh.gpuAddress, jl[k].M, jl[k].row0, jl[k].conv_par, 0};
    if (!rc.mtl4_e) {
      res.push_back(ll.S);
      res.push_back(ll.convh);
    }
  }
  GdnArgs ga{0, 1, l.in.N, nk, nv, dk, dv, 0, uint32_t(mode), 0};
  id<MTLComputeCommandEncoder> e = rc.op("gdn");
  [e setComputePipelineState:k_gdn_lanes];
  [e setBuffer:l.gin offset:0 atIndex:0];
  [e setBuffer:lane_gdn_tab offset:li * NSLOT * sizeof(LaneGdnH) atIndex:1];
  [e setBuffer:l.conv.b offset:l.conv.off atIndex:2];
  [e setBuffer:l.A_log.b offset:l.A_log.off atIndex:4];
  [e setBuffer:l.dt_bias.b offset:l.dt_bias.off atIndex:5];
  [e setBuffer:l.gnorm.b offset:l.gnorm.off atIndex:6];
  [e setBuffer:of offset:0 atIndex:7];
  [e setBytes:&ga length:sizeof ga atIndex:8];
  if (!rc.mtl4_e) [e useResources:res.data() count:res.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
  [e dispatchThreadgroups:MTLSizeMake(nv, 1, jl.size()) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
}

// Batched attention shares one K/V scale offset. Mixed strides need per-slot RoPE and dispatches.
static bool same_lane_capacity(const std::vector<Model::LaneRef>& lanes) {
  for (const auto& ln : lanes)
    if (ln.cap != lanes.front().cap) return false;
  return true;
}

void Model::encode_attn_lanes_b(Rec& rc, Layer& l, size_t li) {
  if (!same_lane_capacity(jl)) return encode_attn_lanes(rc, l, li);
  const uint32_t cap = jl.front().cap;
  const bool is_mtp = &l == &mtp;
  const size_t slot = is_mtp ? nL : li;
  LaneAttnH* tab = (LaneAttnH*)lane_attn_tab.contents + slot * NSLOT;
  const size_t toff = slot * NSLOT * sizeof(LaneAttnH);
  std::vector<id<MTLResource>> res;
  if (!rc.mtl4_e) res.reserve(4 * jl.size());
  uint32_t M = 0, sparse = 0, maxrows = 0, maxnb = 0, max_end = 0;
  bool completes = false;
  for (size_t k = 0; k < jl.size(); k++) {
    Layer& ll = is_mtp ? jl[k].m->mtp : jl[k].layers[li];
    tab[k] = {ll.Kc.gpuAddress, ll.Vc.gpuAddress, ll.rawk.gpuAddress, ll.bk.gpuAddress, jl[k].p0, jl[k].row0, jl[k].M, 0};
    const uint32_t end = jl[k].p0 + jl[k].M;
    max_end = std::max(max_end, end);
    const uint32_t nb = end / ratio;
    if (nb > budget / ratio) {
      sparse++;
      maxnb = std::max(maxnb, nb);
      maxrows = std::max(maxrows, jl[k].M);
    }
    if (!rc.mtl4_e)
      for (id<MTLBuffer> b : {ll.Kc, ll.Vc, ll.rawk, ll.bk}) res.push_back(b);
    completes |= nb != jl[k].p0 / ratio;
    M += jl[k].M;
  }
  Layer& l0 = is_mtp ? jl[0].m->mtp : jl[0].layers[li];  // any lane's buffers fill the unused bindings
  AttnArgs aa{M, 1, l.in.N, nh, nkv, hd, inh, ihd, rot, 0, ratio, cap, budget, 0, kv8};
  auto lanes_bind = [&](id<MTLComputeCommandEncoder> e) {
    [e setBuffer:lane_attn_tab offset:toff atIndex:20];
    [e setBuffer:rowlane offset:0 atIndex:21];
    if (!rc.mtl4_e) [e useResources:res.data() count:res.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
  };
  id<MTLComputeCommandEncoder> e = rc.op("attn_prep");
  [e setComputePipelineState:k_attn_prep_l];
  [e setBuffer:yin offset:0 atIndex:0];
  [e setBuffer:rope_lanes offset:0 atIndex:1];
  [e setBuffer:l.q_norm.b offset:l.q_norm.off atIndex:2];
  [e setBuffer:l.k_norm.b offset:l.k_norm.off atIndex:3];
  [e setBuffer:l.iq_norm.b offset:l.iq_norm.off atIndex:4];
  [e setBuffer:l.ik_norm.b offset:l.ik_norm.off atIndex:5];
  [e setBuffer:q offset:0 atIndex:6];
  [e setBuffer:gate offset:0 atIndex:7];
  [e setBuffer:l0.Kc offset:0 atIndex:8];
  [e setBuffer:l0.Vc offset:0 atIndex:9];
  [e setBuffer:iq offset:0 atIndex:10];
  [e setBuffer:l0.rawk offset:0 atIndex:11];
  [e setBuffer:l0.bk offset:0 atIndex:12];
  [e setBuffer:rope_blk_lanes offset:0 atIndex:13];
  [e setBytes:&aa length:sizeof aa atIndex:14];
  lanes_bind(e);
  // Indexer queries are only read by QSA. KV head zero still writes raw keys for future blocks.
  [e dispatchThreadgroups:MTLSizeMake(M, nh + nkv + (sparse ? inh : 0), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  if (completes) {
    e = rc.op("attn_blocks");
    [e setComputePipelineState:k_attn_blocks_l];
    [e setBuffer:l0.rawk offset:0 atIndex:0];
    [e setBuffer:l.ik_norm.b offset:l.ik_norm.off atIndex:1];
    [e setBuffer:l0.bk offset:0 atIndex:2];
    [e setBuffer:rope_blk_lanes offset:0 atIndex:3];
    [e setBytes:&aa length:sizeof aa atIndex:4];
    lanes_bind(e);
    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(ihd, 1, 1)];
  }
  if (sparse > 1 && k_qsa_scores_l) {
    // Z identifies the block-key cache. Selection can then use the flat
    // row grid, including dense sentinels and partial final tiles.
    const uint32_t rpt = 16 / inh;
    e = rc.op("qsa_sc");
    [e setComputePipelineState:k_qsa_scores_l];
    [e setBuffer:iq offset:0 atIndex:0];
    [e setBuffer:l0.bk offset:0 atIndex:1];
    [e setBuffer:scores offset:0 atIndex:2];
    [e setBytes:&aa length:sizeof aa atIndex:3];
    lanes_bind(e);
    [e dispatchThreadgroups:MTLSizeMake((maxnb + 127) / 128, (maxrows + rpt - 1) / rpt, jl.size())
         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    e = rc.op("qsa");
    [e setComputePipelineState:k_qsa_l];
    [e setBuffer:iq offset:0 atIndex:0];
    [e setBuffer:l0.bk offset:0 atIndex:1];
    [e setBuffer:scores offset:0 atIndex:2];
    [e setBuffer:sel offset:0 atIndex:3];
    [e setBuffer:nsel offset:0 atIndex:4];
    [e setBytes:&aa length:sizeof aa atIndex:5];
    lanes_bind(e);
    [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  } else if (sparse) {
    for (auto& ln : jl) {
      Layer& ll = is_mtp ? ln.m->mtp : ln.layers[li];
      const uint32_t Ml = ln.M, p0 = ln.p0;
      if ((p0 + Ml) / ratio <= budget / ratio) continue;
      const size_t r0 = ln.row0, o_iq = r0 * inh * ihd * 4, o_sc = r0 * (cap / ratio) * 4, o_sel = r0 * (budget / ratio) * 4,
                   o_n = r0 * 4;
      AttnArgs al{Ml, 1, l.in.N, nh, nkv, hd, inh, ihd, rot, p0, ratio, cap, budget, ln.row0, kv8};
      e = rc.op("qsa_sc");
      [e setComputePipelineState:k_qsa_scores];
      [e setBuffer:iq offset:o_iq atIndex:0];
      [e setBuffer:ll.bk offset:0 atIndex:1];
      [e setBuffer:scores offset:o_sc atIndex:2];
      [e setBytes:&al length:sizeof al atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(((p0 + Ml) / ratio + 127) / 128, (Ml + 16 / inh - 1) / (16 / inh), 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      e = rc.op("qsa");
      [e setComputePipelineState:k_qsa];
      [e setBuffer:iq offset:o_iq atIndex:0];
      [e setBuffer:ll.bk offset:0 atIndex:1];
      [e setBuffer:scores offset:o_sc atIndex:2];
      [e setBuffer:sel offset:o_sel atIndex:3];
      [e setBuffer:nsel offset:o_n atIndex:4];
      [e setBytes:&al length:sizeof al atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(Ml, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }
  }
  e = rc.op("attn_rows");
  [e setComputePipelineState:k_attn_rows_l];
  [e setBuffer:q offset:0 atIndex:0];
  [e setBuffer:gate offset:0 atIndex:1];
  [e setBuffer:l0.Kc offset:0 atIndex:2];
  [e setBuffer:l0.Vc offset:0 atIndex:3];
  [e setBuffer:sel offset:0 atIndex:4];
  [e setBuffer:nsel offset:0 atIndex:5];
  [e setBuffer:attn_part offset:0 atIndex:6];
  [e setBytes:&aa length:sizeof aa atIndex:7];
  lanes_bind(e);
  // Bound only the grid. attn.metal still chooses and merges each row's own nsplits.
  // Each row has at most max_end keys and nsplits divides by at least 32 (legacy 128).
  const uint32_t attn_z = aa.skeys == 0 ? std::min(ASPLIT, (max_end - 1) / 32 + 1)
                                      : std::min(16u, (max_end - 1) / 128 + 1);
  [e dispatchThreadgroups:MTLSizeMake(M, nkv, attn_z) threadsPerThreadgroup:MTLSizeMake(attn_mma ? 128 : 32 * (nh / nkv), 1, 1)];
  e = rc.op("attn_merge");
  [e setComputePipelineState:k_attn_merge_l];
  [e setBuffer:attn_part offset:0 atIndex:0];
  [e setBuffer:gate offset:0 atIndex:1];
  [e setBuffer:nsel offset:0 atIndex:2];
  [e setBuffer:of offset:0 atIndex:3];
  [e setBytes:&aa length:sizeof aa atIndex:4];
  lanes_bind(e);
  [e dispatchThreadgroups:MTLSizeMake(M, nh, 1) threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
}

std::vector<std::vector<uint32_t>> Model::forward_lanes(const std::vector<Model*>& lanes,
                                                        const std::vector<std::vector<uint32_t>>& toks, int mode,
                                                        std::vector<std::vector<float>>* logits_out, double* gpu_ms,
                                                        std::map<std::string, double>* profile) {
  return forward_lanes_impl(lanes, toks, mode, logits_out, gpu_ms, profile);
}

const float* Model::forward_branches(const std::vector<BranchSlot*>& lanes, const std::vector<uint32_t>& tokens) {
  forward_lanes_impl(lanes, tokens, 0, nullptr, nullptr, nullptr);
  return static_cast<const float*>(logits.contents);
}

template<class Lane, class TokenRow>
std::vector<std::vector<uint32_t>> Model::forward_lanes_impl(const std::vector<Lane*>& lanes,
    const std::vector<TokenRow>& toks, int mode, std::vector<std::vector<float>>* logits_out,
    double* gpu_ms, std::map<std::string, double>* profile) {
  constexpr bool branches = std::is_same_v<Lane, BranchSlot>;
  auto tokens = [&](size_t k) -> std::span<const uint32_t> {
    if constexpr (branches) return {&toks[k], 1};
    else return toks[k];
  };
  if (lanes.empty() || lanes.size() != toks.size() || lanes.size() > size_t(NSLOT)) mtl::die("forward_lanes: 1..NSLOT lanes");
  if (!fused_layout) mtl::die("forward_lanes: needs the fused-layout pack");
  uint32_t M = 0;
  jl.clear();
  for (size_t k = 0; k < lanes.size(); k++) {
    Lane* m = lanes[k];
    const uint32_t Ml = uint32_t(tokens(k).size());
#ifdef DANKATTN_RETENTION_BENCH
    if (Ml == 0 || size_t(m->pos) + Ml > m->cap)
#else
    if (Ml == 0 || m->pos + Ml > m->cap || size_t(VMAX) * (m->cap / ratio) * 4 > scores.length)
#endif
      mtl::die("forward_lanes: empty lane, insufficient scratch or full");
    if constexpr (branches)
      jl.push_back({this, M, Ml, m->pos, int(k), m->L.data(), m->cap, m->conv_par, m->ple_par});
    else {
#ifdef DANKATTN_RETENTION_BENCH
      const auto& r = m->retention;
      if (r.dense_no_idx) mtl::die("indexer-free retained attention requires a single lane");
      if (!r.active) m->ensure_kv_cap(size_t(m->pos) + Ml);
      if ((r.active && (m->pos < r.prefix_len || r.kept > r.prefix_len)) ||
          size_t(r.physical(m->pos)) + Ml > m->kv_cap)
        mtl::die("forward_lanes: physical KV capacity exceeded");
#else
      m->ensure_kv_cap(size_t(m->pos) + Ml);
#endif
      jl.push_back({m, M, Ml, m->pos, int(k)});
    }
#ifdef DANKATTN_RETENTION_BENCH
    if (size_t(VMAX) * (jl.back().cap / ratio) * 4 > scores.length)
      mtl::die("forward_lanes: insufficient score scratch");
#endif
    M += Ml;
  }
  if (M > VMAX) mtl::die("forward_lanes: more than VMAX rows");
  nsel = nsel_trunk;
  std::fill_n(static_cast<uint32_t*>(nsel.contents), M, 0xFFFFFFFFu);
  const uint32_t Kn = ngram ? (ngram->ngram_size - 1) * ngram->heads_per * ngram->dim : 0;
  // rows_frag_at overwrites every active row. Only a partial tile needs zero padding.
  auto* ple = Kn ? static_cast<uint16_t*>(ple_e.contents) : nullptr;
  if (Kn && M % 16) memset(ple + size_t(M / 16) * 16 * Kn, 0, size_t(16) * Kn * 2);
  // Only the per-lane attention fallback reads the individual RoPE slots.
  const bool batched_attn = lane_batch && same_lane_capacity(jl);
  auto* input = static_cast<uint32_t*>(ids.contents);
  if constexpr (branches) memcpy(input, toks.data(), M * sizeof(uint32_t));
  for (auto& ln : jl) {
    const size_t k = size_t(ln.slot);
    const auto t = tokens(k);
    auto& lane = *lanes[k];
    if constexpr (!branches) {
      memcpy(input + ln.row0, t.data(), t.size_bytes());
      lane.pending_toks = toks[k];
    }
    if (!batched_attn) set_rope(ln.p0, ln.M, ln.slot);
    if (ngram) {
      auto hist = dankattn::prompt_window(lane.history, t.data(), ln.M, ngram->ngram_size);
      ngram->rows_frag_at(hist, ln.M, ln.row0, ple);
    }
  }
  rope = rope_slot[0];
  rope_blk = rope_blk_slot[0];
  if (lane_batch) lanes_tables();
  // each row samples with its own lane's settings, keyed by its own position (as when the lane runs alone)
  if constexpr (branches) row_samp.clear();
  else prepare_sampling_rows(1);
  pre_frag_M = 0;
  Rec rc;
  rc.branch_logits = branches;
  begin(rc, profile);
  lane_rows = true;
  const bool lp_full0 = lp_full;
  if (logits_out) lp_full = true;  // ordinary lanes requesting both tokens and full logits
#ifdef DANKATTN_RETENTION_BENCH
  // RoPE and sampling above consume logical positions. Both attention paths
  // now read physical offsets from the transient lane descriptors, including
  // the batched GPU table, block completion, QSA and the split grid bound.
  const uint32_t logical_start = jl[0].p0;
  if constexpr (!branches)
    for (auto& ln : jl) ln.p0 = ln.m->retention.physical(ln.p0);
  encode_trunk(rc, M, mode, logical_start);
#else
  encode_trunk(rc, M, mode, jl[0].p0);
#endif
  if constexpr (branches) {
    // One fence for the final mixer, then independent copies to each branch's private state.
    for (const auto& ln : jl) copy(rc, h, ln.row0, lanes[ln.slot]->h_last_row, 0, 1, H * HC, ln.row0 == 0);
  }
  lp_full = lp_full0;
  lane_rows = false;
  row_samp.clear();
  const double ms = finish(rc, profile);
  if (gpu_ms) *gpu_ms = ms;
  std::vector<std::vector<uint32_t>> out(branches ? 0 : lanes.size());
  if (logits_out) logits_out->assign(lanes.size(), {});
  for (auto& ln : jl) {
    const size_t k = size_t(ln.slot);
    if constexpr (!branches)
      out[k].assign((const uint32_t*)amax_i.contents + ln.row0, (const uint32_t*)amax_i.contents + ln.row0 + ln.M);
    if (logits_out)
      (*logits_out)[k].assign((const float*)logits.contents + size_t(ln.row0) * vocab,
                              (const float*)logits.contents + size_t(ln.row0 + ln.M) * vocab);
    if (mode == 0) {
      auto& lane = *lanes[k];
      lane.pos += ln.M;
      lane.conv_par ^= 1;
      lane.ple_par ^= 1;
      const auto t = tokens(k);
      lane.history.insert(lane.history.end(), t.begin(), t.end());
      if constexpr (branches) {
        const size_t keep = ngram ? ngram->ngram_size - 1 : 0;
        if (lane.history.size() > keep) lane.history.erase(lane.history.begin(), lane.history.end() - keep);
      }
    }
  }
  jl.clear();
  return out;
}

// After a joint verify on driver `drv`: make this lane's first j rows (rows row0.. of the step)
// permanent, from the layer inputs the step left in the driver's scratch.
void Model::commit_lane(Model& drv, uint32_t row0, uint32_t j) {
  if (j == 0) return;
  Rec rc;
  begin(rc, nullptr);
  encode_commit_lane(rc, drv, row0, j);
  finish(rc, nullptr);
}

// commit_lane's work, encoded into rc (so several lanes' commits share one command buffer); the
// position, parities and history advance now, since the encoded commands already carry them.
void Model::encode_commit_lane(Rec& rc, Model& drv, uint32_t row0, uint32_t j) {
  state_fence(rc);
  if (j == 0) return;
  // Mode 2 only writes this lane's per-layer state. The shared verify
  // inputs are read-only and neither kernel emits activations. Keep the
  // first barrier on the driver, even when the first lane is a peer.
  auto replay = [&](const char* name) {
    const bool barrier = !drv.commit_overlap || !drv.gdn_commit_started;
    if (drv.commit_overlap) drv.gdn_commit_started = true;
    return rc.op(name, barrier);
  };
  const size_t W = size_t(H) * HC;
  for (size_t li = 0; li < L.size(); li++) {
    Layer& l = L[li];
    Layer& dl = drv.L[li];
    id<MTLComputeCommandEncoder> e;
    if (l.ple) {
      PleArgs pa{j, 1, l.ple_kv.N, H, HC, ple_par, 9, 3, 4, 2};
      e = replay("ple_conv");
      [e setComputePipelineState:k_ple_conv];
      [e setBuffer:drv.h offset:row0 * W * 4 atIndex:0];
      [e setBuffer:drv.ple_gv offset:row0 * W * 4 atIndex:1];
      [e setBuffer:drv.ple_gvn offset:row0 * W * 4 atIndex:2];
      [e setBuffer:l.plehist offset:0 atIndex:3];
      [e setBuffer:l.ple_conv.b offset:l.ple_conv.off atIndex:4];
      [e setBytes:&pa length:sizeof pa atIndex:5];
      [e dispatchThreads:MTLSizeMake(H * HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (l.attn) continue;
    GdnArgs ga{j, 1, l.in.N, nk, nv, dk, dv, conv_par, 2, row0};
    e = replay("gdn");
    [e setComputePipelineState:k_gdn];
    [e setBuffer:dl.gin offset:size_t(row0) * l.in.N * 4 atIndex:0];
    [e setBuffer:l.convh offset:0 atIndex:1];
    [e setBuffer:l.conv.b offset:l.conv.off atIndex:2];
    [e setBuffer:l.S offset:0 atIndex:3];
    [e setBuffer:l.A_log.b offset:l.A_log.off atIndex:4];
    [e setBuffer:l.dt_bias.b offset:l.dt_bias.off atIndex:5];
    [e setBuffer:l.gnorm.b offset:l.gnorm.off atIndex:6];
    [e setBuffer:drv.of offset:0 atIndex:7];
    [e setBytes:&ga length:sizeof ga atIndex:8];
    pf = {};
    [e dispatchThreadgroups:MTLSizeMake(nv, 1, 1 + pf_ride(e, nv, 1, 1024, 0)) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  }
  conv_par ^= 1;
  ple_par ^= 1;
  pos += j;
  history.insert(history.end(), pending_toks.begin(), pending_toks.begin() + j);
}

// After a verify forward: make the first j rows permanent (bit-identical to having fed them
// with mode 0), by replaying their recurrent updates from the stored layer inputs.
void Model::commit(uint32_t j) {
  if (j == 0) return;
  Rec rc;
  begin(rc, nullptr);
  encode_commit(rc, j);
  finish(rc, nullptr);
}

std::vector<uint32_t> Model::step(const std::vector<uint32_t>& toks, double* gpu_ms, std::vector<float>* logits_out,
                                  std::map<std::string, double>* profile) {
  return forward(toks, 0, gpu_ms, logits_out, profile);
}

// MTP head over M <= 4 (token, hidden) pairs at its own positions mtp_pos.. .
// hidden rows come from src[src0 ..]; outputs: argmax per row, pre-mixer hidden in mtp_h.
// Encode one MTP call: tokens from host_toks (written now) or, when null, the previous
// MTP call's argmax (already copied into ids on the GPU). out_slot >= 0 copies the last
// row's argmax to draft_out[out_slot] and chains it into ids for the next call; the last
// row's pre-mixer streams go to seed_h.
void Model::encode_mtp(Rec& rc, uint32_t M, const uint32_t* host_toks, id<MTLBuffer> src, uint32_t src0, int slot,
                       int out_slot, uint32_t sample_base, bool cache_only, dankattn::qwen_pf::MtpMatmul replay) {
  if (M == 0 || M * HC > MP) mtl::die("mtp: too many rows");
  if (!cache_fits(mtp_pos + M)) mtl::die("mtp: draft-head KV capacity exceeded");
  nsel = nsel_mtp;
  id<MTLBuffer> idsb = mtp_ids[slot];
  if (host_toks) memcpy(idsb.contents, host_toks, M * 4);
  set_rope(mtp_pos, M, !dec(M) ? 0 : slot);
  EmbArgs ea{M, H, 1};
  id<MTLComputeCommandEncoder> e = rc.op("embed");
  [e setComputePipelineState:k_embed];
  [e setBuffer:idsb offset:0 atIndex:0];
  [e setBuffer:embed.b offset:embed.off atIndex:1];
  [e setBuffer:erows offset:0 atIndex:2];
  [e setBytes:&ea length:sizeof ea atIndex:3];
  [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  struct { uint32_t D, K, src_stride, src_row0; } ra{H, H, H, 0}, rh{H * HC, H, H * HC, src0};
  // rms_frag on src is independent of embed(idsb -> erows): overlap without a barrier
  e = rc.op("rms_frag", false);
  [e setComputePipelineState:k_rms_frag];
  [e setBuffer:src offset:0 atIndex:0];
  [e setBuffer:mtp_norm_hid.b offset:mtp_norm_hid.off atIndex:1];
  [e setBuffer:hnf offset:0 atIndex:2];
  [e setBytes:&rh length:sizeof rh atIndex:3];
  [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  // wait for embed + rms_frag(src), then overlap rms_frag(erows) and mtp_fc_hid(hnf)
  e = rc.op("rms_frag");
  [e setComputePipelineState:k_rms_frag];
  [e setBuffer:erows offset:0 atIndex:0];
  [e setBuffer:mtp_norm_emb.b offset:mtp_norm_emb.off atIndex:1];
  [e setBuffer:xf offset:0 atIndex:2];
  [e setBytes:&ra length:sizeof ra atIndex:3];
  [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  rc.replay = replay.hidden;
  mm(rc, "mm.mtp.fc", mtp_fc_hid, hnf, ph, M * HC, 0, 0, 0, nil, 0, 1.0f, false);
  rc.replay = replay.token;
  mm(rc, "mm.mtp.fc", mtp_fc_emb, xf, pe, M);
  struct { uint32_t H, HC; } fa{H, HC};
  e = rc.op("mtp_fuse");
  [e setComputePipelineState:k_mtp_fuse];
  [e setBuffer:pe offset:0 atIndex:0];
  [e setBuffer:ph offset:0 atIndex:1];
  [e setBuffer:h offset:0 atIndex:2];
  [e setBytes:&fa length:sizeof fa atIndex:3];
  [e dispatchThreads:MTLSizeMake(H * HC, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  uint32_t pending = 0;
  encode_layer(rc, mtp, M, mtp_pos, 0, pending, cache_only);
  rc.replay = DensePath::Auto;
  // Intermediate prompt pairs only populate K/V. The next pair already
  // has a target hidden row and a known input token.
  if (cache_only) {
    mtp_pos += M;
    return;
  }
  uint32_t MH = M;
  if (!dec(M)) {  // prefill: every row's streams kept, logits for the last row only
    encode_hc_pre(rc, mtp_mix_norm, M, pending, moe_o);
    copy(rc, h, 0, mtp_h, 0, M, H * HC);
    copy(rc, mtp_h, M - 1, h, 0, 1, H * HC);
    pending = 0;
    MH = 1;
  }
  encode_head(rc, mtp_mix_dn, mtp_mix_up, mtp_mix_norm, MH, pending, sample_base + (!dec(M) ? mtp_pos + M - 1 : mtp_pos) + 1,
              has_draft_head ? &mtp_head : nullptr);
  // trailing copies are mutually independent (all read h/mtp_h/amax_i/amax_m written above)
  bool first_cp = true;
  auto cp_indep = [&](id<MTLBuffer> s, uint32_t s0, id<MTLBuffer> d, uint32_t d0, uint32_t rows, uint32_t n) {
    copy(rc, s, s0, d, d0, rows, n, first_cp);
    first_cp = false;
  };
  if (dec(M)) cp_indep(h, 0, mtp_h, 0, M, H * HC);
  cp_indep(dec(M) ? h : mtp_h, M - 1, seed_h, 0, 1, H * HC);
  if (out_slot >= 0) {
    cp_indep(amax_i, MH - 1, draft_out, out_slot, 1, 1);
    cp_indep(amax_m, MH - 1, draft_m, out_slot, 1, 1);
    if (slot + 1 < NSLOT) cp_indep(amax_i, MH - 1, mtp_ids[slot + 1], 0, 1, 1);
  }
  mtp_pos += M;
}

std::vector<uint32_t> Model::mtp_forward(const std::vector<uint32_t>& toks, id<MTLBuffer> src, uint32_t src0,
                                         double* gpu_ms, bool cache_only, dankattn::qwen_pf::MtpMatmul replay) {
  const uint32_t M = uint32_t(toks.size());
  ensure_kv_cap(size_t(mtp_pos) + M);
  for (uint32_t r = 0; r < M; r++) ((uint32_t*)nsel_mtp.contents)[r] = 0xFFFFFFFFu;
  Rec rc;
  begin(rc, mtp_profile);
  encode_mtp(rc, M, toks.data(), src, src0, 1, -1, mtp_lane_origin, cache_only, replay);
  const double ms = finish(rc, mtp_profile);
  if (gpu_ms) *gpu_ms = ms;
  if (cache_only) return {};
  const uint32_t MH = !dec(M) ? 1 : M;
  std::vector<uint32_t> out(MH);
  memcpy(out.data(), amax_i.contents, MH * 4);
  return out;
}



size_t Model::ckpt_bytes() const {
  size_t n = size_t(H) * HC * 4;
  for (auto& l : L)
    for (id<MTLBuffer> b : {l.S, l.convh, l.plehist})
      if (b) n += b.length;
  return n;
}

// The state -> blob copies, in blob layout: per layer S, convh, plehist, then the last-row hidden.
void Model::state_copy(const std::vector<dankattn::BlitCopy>& cps, bool wait) {
  if (mtl4 && mtl4->enabled && !wait) { mtl4->copy_async(cps); return; }
  sync_copies();  // a blob or state an earlier q4 copy is still using
  id<MTLCommandBuffer> cb = [C.q commandBuffer];
  id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
  for (const auto& c : cps)
    if (c.sz) [bl copyFromBuffer:c.src sourceOffset:c.soff toBuffer:c.dst destinationOffset:c.doff size:c.sz];
  [bl endEncoding];
  [cb commit];
  if (wait) [cb waitUntilCompleted];
  else legacy_copy_cb = cb;
}

void Model::state_fence(Rec& rc) {
  if (rc.mtl4_e && mtl4) mtl4->fence_copies();
}

size_t Model::df2_ckpt_bytes() const {
  return has_df2 ? size_t(df2_nL) * 2 * df2_ring_bytes() : 0;
}

void Model::recycle_ckpt(Checkpoint& c) {
  if (c.blob) { ckpt_pool.push_back(c.blob); c.blob = nil; }
  if (c.df2_blob) {
    if (df2_ckpt_pool.size() < DF2_CKPT_POOL_MAX) df2_ckpt_pool.push_back(c.df2_blob);
    else df2_ckpt_drop.push_back(c.df2_blob);
    c.df2_blob = nil;
  }
}

// The pcache worker can recycle checkpoints. Only the scheduler touches the residency set.
void Model::drain_df2_ckpt_drop() {
  if (df2_ckpt_drop.empty()) return;
  sync_copies();
  if (mtl4 && mtl4->enabled) mtl4->remove_unwired_buffers(df2_ckpt_drop);
  df2_ckpt_drop.clear();
}

// A pooled blob, or a new one; new ones join the queue's (unwired) residency set, which MTL4 needs for any buffer
// made after construction (checkpoints at 1M context can reach ~4.5 GB, so they are not wired).
static id<MTLBuffer> ckpt_blob(Model& m) {
  if (!m.ckpt_pool.empty()) { id<MTLBuffer> b = m.ckpt_pool.back(); m.ckpt_pool.pop_back(); return b; }
  id<MTLBuffer> b = m.C.buf(m.ckpt_bytes());
  if (m.mtl4 && m.mtl4->enabled) m.mtl4->add_unwired_buffers({b});
  return b;
}

static id<MTLBuffer> df2_ckpt_blob(Model& m) {
  if (!m.df2_ckpt_pool.empty()) {
    id<MTLBuffer> b = m.df2_ckpt_pool.back();
    m.df2_ckpt_pool.pop_back();
    return b;
  }
  id<MTLBuffer> b = m.C.buf(m.df2_ckpt_bytes());
  if (m.mtl4 && m.mtl4->enabled) m.mtl4->add_unwired_buffers({b});
  return b;
}

static void append_df2_copies(Model& m, std::vector<dankattn::BlitCopy>& v, id<MTLBuffer> blob, bool to_blob) {
  const size_t n = m.df2_ring_bytes();
  size_t off = 0;
  for (uint32_t l = 0; l < m.df2_nL; ++l)
    for (id<MTLBuffer> b : {m.df2_L[l].k_cache, m.df2_L[l].v_cache}) {
      v.push_back(to_blob ? dankattn::BlitCopy{b, 0, blob, off, n} : dankattn::BlitCopy{blob, off, b, 0, n});
      off += n;
    }
}

static std::vector<dankattn::BlitCopy> ckpt_copies(Model& m, id<MTLBuffer> blob, bool to_blob) {
  std::vector<dankattn::BlitCopy> v;
  size_t off = 0;
  auto add = [&](id<MTLBuffer> b, size_t n) {
    v.push_back(to_blob ? dankattn::BlitCopy{b, 0, blob, off, n} : dankattn::BlitCopy{blob, off, b, 0, n});
    off += n;
  };
  for (auto& l : m.L)
    for (id<MTLBuffer> b : {l.S, l.convh, l.plehist})
      if (b) add(b, b.length);
  add(m.h_last_row, size_t(m.H) * m.HC * 4);
  return v;
}

// Copies into pooled buffers, committed without a CPU wait; state_fence orders the next state write after them.
void Model::save_ckpt() {
  Checkpoint c;
  c.pos = pos;
  if (mtp_boundary.end == pos) c.mtp_matmul = mtp_boundary.matmul;
  c.conv_par = conv_par;
  c.ple_par = ple_par;
  c.blob = ckpt_blob(*this);
  auto cps = ckpt_copies(*this, c.blob, true);
  const bool save_df2 = has_df2 && dankattn::qwen_pf::ring_complete(pos, df2_ctx_pos, df2_valid_len, df2_window);
  if (save_df2) {
    c.df2_blob = df2_ckpt_blob(*this);
    append_df2_copies(*this, cps, c.df2_blob, true);
  }
  state_copy(cps, false);
  for (size_t bp : branch_pts)
    if (c.pos <= bp && bp < size_t(c.pos) + CKPT) c.pinned = ++pin_tick;
  ckpts.push_back(c);
  // keep the ckpt_keep newest (8), plus every ckpt_far (8192) tokens further back (~120 MB each)
  std::vector<Checkpoint> kept;
  for (size_t i = 0; i < ckpts.size(); i++) {
    if (i + ckpt_keep >= ckpts.size() || ckpts[i].pos % ckpt_far == 0 || ckpts[i].pinned) kept.push_back(ckpts[i]);
    else recycle_ckpt(ckpts[i]);
  }
  ckpts.swap(kept);
  drain_df2_ckpt_drop();
}

bool Model::restore_ckpt(size_t common) {
  while (!ckpts.empty() && ckpts.back().pos > common) { recycle_ckpt(ckpts.back()); ckpts.pop_back(); }
  if (ckpts.empty()) {
    drain_df2_ckpt_drop();
    return false;
  }
  // a request branched from this checkpoint: the next branch (another conversation on the same
  // system prompt) will most likely want it too, so it is exempt from the retention policy.
  // At most ckpt_pins stay pinned; the least recently used pin is released.
  ckpts.back().pinned = ++pin_tick;
  {
    size_t np = 0, oldest = 0;
    for (size_t i = 0; i < ckpts.size(); i++)
      if (ckpts[i].pinned) { if (!np || ckpts[i].pinned < ckpts[oldest].pinned) oldest = i; np++; }
    if (np > ckpt_pins) ckpts[oldest].pinned = 0;
  }
  const Checkpoint& c = ckpts.back();
  auto cps = ckpt_copies(*this, c.blob, false);
  const bool restore_df2 = has_df2 && c.df2_blob != nil;
  if (restore_df2) append_df2_copies(*this, cps, c.df2_blob, false);
  state_copy(cps, true);
  drain_df2_ckpt_drop();
  pos = c.pos;
  conv_par = c.conv_par;
  ple_par = c.ple_par;
  if (mtp_synced) {
    mtp_pos = dankattn::qwen_pf::mtp_checkpoint_rows(pos, true, mtp_lane_origin, mtp_pos);
    mtp_synced = mtp_pos != 0;
    mtp_boundary = mtp_synced ? mtp_boundary.checkpoint(pos, history, c.mtp_matmul) : dankattn::qwen_pf::MtpBoundary{};
  }
  history.resize(pos);
  lk.clear_all();
  if (has_df2) {
    const bool survived = restore_df2 ||
        (df2_synced && dankattn::qwen_pf::ring_survives(df2_ctx_pos, pos, df2_cap));
    df2_synced = survived;
    df2_ctx_pos = pos;
    df2_valid_len = survived ? std::min(pos, df2_cap) : 0;
    df2_lane_pos = UINT32_MAX;
  }
  return true;
}

Checkpoint Model::snapshot() {
  Checkpoint c;
  c.pos = pos;
  c.conv_par = conv_par;
  c.ple_par = ple_par;
  c.blob = ckpt_blob(*this);
  state_copy(ckpt_copies(*this, c.blob, true), false);
  return c;
}

void Model::rollback(const Checkpoint& c) {
  state_copy(ckpt_copies(*this, c.blob, false), true);
  lk.truncate_history(c.pos);
  pos = c.pos;
  conv_par = c.conv_par;
  ple_par = c.ple_par;
  history.resize(pos);
}

void Model::kv_copy(id<MTLBlitCommandEncoder> bl, const Layer& s, uint32_t scap, Layer& d, size_t P) const {
  if (!s.Kc || !d.Kc || !P) return;
  for (auto [a, b] : {std::pair{s.Kc, d.Kc}, {s.Vc, d.Vc}}) {
    if (!kv8) { [bl copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:P * nkv * hd * 2]; continue; }
    [bl copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:P * nkv * hd];
    [bl copyFromBuffer:a sourceOffset:size_t(scap) * nkv * hd toBuffer:b destinationOffset:kv_data(kv_cap)
                  size:P * nkv * (hd / 32) * 2];
  }
}

void Model::fork_from(const Model& src) {
  sync_copies();
  if (src.pos > cap || src.L.size() != L.size()) mtl::die("fork_from: source does not fit this slot");
  for (auto& c : ckpts) recycle_ckpt(c);
  ckpts.clear();
  branch_pts.clear();
  const size_t P = src.pos;
  ensure_kv_cap(P);
  id<MTLCommandBuffer> cb = [C.q commandBuffer];
  id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
  auto cp = [&](id<MTLBuffer> a, id<MTLBuffer> b, size_t n) {
    if (a && b && n) [bl copyFromBuffer:a sourceOffset:0 toBuffer:b destinationOffset:0 size:n];
  };
  for (size_t li = 0; li < L.size(); li++) {
    const Layer& s = src.L[li];
    Layer& d = L[li];
    if (d.attn) {  // [pos][...] caches: the rows below P; block keys of the blocks complete at P
      kv_copy(bl, s, src.kv_cap, d, P);
      cp(s.rawk, d.rawk, P * ihd * 2);
      cp(s.bk, d.bk, (P / ratio) * ihd * 4);
    }
    for (auto [a, b] : {std::pair{s.S, d.S}, {s.convh, d.convh}, {s.plehist, d.plehist}})
      if (a) cp(a, b, a.length);
  }
  cp(src.h_last_row, h_last_row, size_t(H) * HC * 4);
  const bool copy_mtp = has_mtp && mtp.attn && src.mtp_synced &&
      uint64_t(src.mtp_lane_origin) + src.mtp_pos + src.mtp_boundary.pending == P;
  if (copy_mtp) {
    const size_t n = src.mtp_pos;
    kv_copy(bl, src.mtp, src.kv_cap, mtp, n);
    cp(src.mtp.rawk, mtp.rawk, n * ihd * 2);
    cp(src.mtp.bk, mtp.bk, (n / ratio) * ihd * 4);
    if (src.mtp_boundary.pending) {
      const size_t row = size_t(H) * HC * 4;
      [bl copyFromBuffer:src.h_tgt sourceOffset:VMAX * row toBuffer:h_tgt destinationOffset:VMAX * row
                    size:src.mtp_boundary.pending * row];
    }
  }
  // the DFlash2 context ring (positional, df2_cap slots per drafter layer), so a forked lane drafts with DFlash2 at once
  const bool copy_df2 = has_df2 && src.has_df2 && src.df2_synced && src.df2_ctx_pos == src.pos;
  if (copy_df2)
    for (uint32_t l = 0; l < df2_nL; l++) {
      cp(src.df2_L[l].k_cache, df2_L[l].k_cache, df2_ring_bytes());
      cp(src.df2_L[l].v_cache, df2_L[l].v_cache, df2_ring_bytes());
    }
  [bl endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  drain_df2_ckpt_drop();
  pos = src.pos;
  conv_par = src.conv_par;
  ple_par = src.ple_par;
  history = src.history;
  vspans.clear();  // positions only: pixels and embeddings stay with the source's request
  for (const auto& s : src.vspans) vspans.push_back({s.kv0, s.n, s.hm, s.wm, s.hash, nullptr, nullptr});
  lk.clear_all();
  mtp_synced = copy_mtp;
  mtp_pos = copy_mtp ? src.mtp_pos : 0;
  mtp_lane_origin = copy_mtp ? src.mtp_lane_origin : 0;
  mtp_boundary = copy_mtp ? src.mtp_boundary : dankattn::qwen_pf::MtpBoundary{};
  df2_synced = copy_df2;
  df2_ctx_pos = copy_df2 ? src.df2_ctx_pos : 0;
  df2_valid_len = copy_df2 ? std::min(src.df2_ctx_pos, df2_cap) : 0;
  df2_lane_pos = UINT32_MAX;
}

// Detect accidental corruption of the header, token IDs and model state, including
// same-length damage. Accumulate during I/O so startup only needs the header and IDs.
static uint32_t prefix_crc(uint32_t crc, const void* data, size_t n) {
  auto p = static_cast<const uint8_t*>(data);
  while (n >= 8) {
    uint64_t v;
    memcpy(&v, p, 8);
    crc = __crc32cd(crc, v);
    p += 8;
    n -= 8;
  }
  while (n--) crc = __crc32cb(crc, *p++);
  return crc;
}

struct Q4PrefixHdr {
  uint32_t magic;
  uint32_t version;
  uint64_t fp;
  uint32_t pos;
  uint32_t conv_par;
  uint32_t ple_par;
  uint32_t flags;  // Q4PC_DF2: the DFlash2 context ring follows the trunk state
};
static constexpr uint32_t Q4_PCACHE_MAGIC = 0x51345043u;  // "Q4PC"
// v2 (2026-12-11): carries the DFlash2 drafter's context ring. v1 files restored the trunk but left the drafter
// unsynced, so generate() with speculation (every normal slot request) discarded the restore and re-prefilled from
// zero. v3 binds the snapshot to the mapped pack, overlay, n-gram table and prefill settings.
static constexpr uint32_t Q4_PCACHE_VERSION = 3u;
static constexpr uint32_t Q4PC_DF2 = 1u;

uint64_t Model::prefix_fingerprint() const {
  uint64_t h = 1469598103934665603ull;
  auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
  mix(pack_identity.value); mix(MP); mix(act_fp16); mix(attn_skeys());
  // Tile-aligned splits regroup the attention reduction. Earlier fingerprints
  // did not distinguish the two settings, so neither can safely reuse them.
  mix(attn_tile_splits);
  for (const char* key : {"DANKATTN_GDN_CHUNK", "DANKATTN_PF_FAST"}) {
    const char* value = getenv(key);
    mix(!value || atoi(value) != 0);
  }
  for (int tap : df2_tap_at_layer) mix(tap);
  mix(L.size()); mix(H); mix(HC); mix(nkv); mix(hd); mix(ihd); mix(ratio); mix(kv8 ? 1u : 0u); mix(vocab);
  for (const auto& l : L) {
    mix(l.attn ? 1u : 0u);
    mix(l.S ? l.S.length : 0u);
    mix(l.convh ? l.convh.length : 0u);
    mix(l.plehist ? l.plehist.length : 0u);
  }
  if (has_df2) { mix(df2_nL); mix(df2_cap); mix(df2_nkv); mix(df2_hd); }
  return h;
}

// The drafter's persistent state: per layer a K and a V ring of df2_cap fp16 rows (slot = position % df2_cap).
size_t Model::df2_ring_bytes() const { return size_t(df2_cap) * df2_nkv * df2_hd * 2u; }

size_t Model::prefix_bytes(uint32_t p) const {
  size_t tot = sizeof(Q4PrefixHdr) + sizeof(uint32_t) + size_t(p) * 4u + size_t(H) * HC * 4u;
  if (has_df2) tot += 4u + size_t(df2_nL) * 2u * df2_ring_bytes();
  for (const auto& l : L) {
    if (l.attn && l.Kc) {
      if (!kv8) tot += size_t(p) * nkv * hd * 4u;
      else tot += size_t(p) * nkv * (hd * 2u + (hd / 32u) * 4u);
      if (l.rawk) tot += size_t(p) * ihd * 2u;
      if (l.bk) tot += size_t(p / ratio) * ihd * 4u;
    }
    for (id<MTLBuffer> b : {l.S, l.convh, l.plehist}) if (b) tot += b.length;
  }
  return tot;
}

bool Model::read_prefix_header(const std::string& path, uint64_t expected_fp,
                               std::vector<uint32_t>& out_toks, size_t* out_bytes) const {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return false;
  Q4PrefixHdr hdr{};
  if (fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != Q4_PCACHE_MAGIC ||
      hdr.version != Q4_PCACHE_VERSION || hdr.fp != expected_fp || hdr.pos == 0 || hdr.pos > cap ||
      hdr.conv_par > 1 || hdr.ple_par > 1 ||
      (hdr.flags & ~Q4PC_DF2) || ((hdr.flags & Q4PC_DF2) && !has_df2)) {
    fclose(f);
    return false;
  }
  size_t expected = prefix_bytes(hdr.pos);
  if (has_df2 && !(hdr.flags & Q4PC_DF2)) expected -= 4u + size_t(df2_nL) * 2u * df2_ring_bytes();
  struct stat st{};
  if (fstat(fileno(f), &st) || size_t(st.st_size) != expected) {
    fclose(f);
    return false;
  }
  out_toks.resize(hdr.pos);
  const bool ok = fread(out_toks.data(), 4, hdr.pos, f) == hdr.pos;
  if (ok && out_bytes) *out_bytes = expected;
  fclose(f);
  return ok;
}

bool Model::save_prefix(const std::string& path, double* out_ms, size_t* out_bytes) {
  sync_copies();
  return save_prefix_synced(path, out_ms, out_bytes);
}

bool Model::save_prefix_synced(const std::string& path, double* out_ms, size_t* out_bytes) {
  if (pos == 0 || history.size() < pos || !vspans.empty()) return false;
  const auto t0 = std::chrono::steady_clock::now();
  const std::string tmp = path + ".tmp";
  int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  if (fd < 0) return false;
  FILE* f = fdopen(fd, "wb");
  if (!f) { close(fd); unlink(tmp.c_str()); return false; }
  uint32_t crc = ~0u;
  size_t written = 0;
  auto wr = [&](const void* p, size_t n) -> bool {
    if (n == 0) return true;
    if (fwrite(p, 1, n, f) != n) return false;
    crc = prefix_crc(crc, p, n);
    written += n;
    return true;
  };
  // The ring is only worth keeping when it is in step with the trunk (the last request speculated). Without it the
  // next speculative request finds the drafter unsynced and starts over, as v1 did for every file.
  const bool with_df2 = has_df2 && df2_synced;
  const Q4PrefixHdr hdr{Q4_PCACHE_MAGIC, Q4_PCACHE_VERSION, prefix_fingerprint(), pos, conv_par, ple_par,
                        with_df2 ? Q4PC_DF2 : 0u};
  bool ok = wr(&hdr, sizeof(hdr)) && wr(history.data(), size_t(pos) * 4u);
  const size_t P = pos;
  for (const auto& l : L) {
    if (!ok) break;
    if (l.attn && l.Kc) {
      for (id<MTLBuffer> kv : {l.Kc, l.Vc}) {
        const uint8_t* base = (const uint8_t*)kv.contents;
        if (!kv8) {
          ok = ok && wr(base, P * nkv * hd * 2u);
        } else {
          ok = ok && wr(base, P * nkv * hd);
          ok = ok && wr(base + kv_data(kv_cap), P * nkv * (hd / 32u) * 2u);
        }
      }
      if (l.rawk) ok = ok && wr(l.rawk.contents, P * ihd * 2u);
      if (l.bk) ok = ok && wr(l.bk.contents, (P / ratio) * ihd * 4u);
    }
    for (id<MTLBuffer> b : {l.S, l.convh, l.plehist})
      if (b) ok = ok && wr(b.contents, b.length);
  }
  ok = ok && wr(h_last_row.contents, size_t(H) * HC * 4u);
  if (with_df2) {
    ok = ok && wr(&df2_ctx_pos, 4u);
    for (const auto& dl : df2_L) ok = ok && wr(dl.k_cache.contents, df2_ring_bytes()) && wr(dl.v_cache.contents, df2_ring_bytes());
  }
  ok = ok && fwrite(&crc, sizeof(crc), 1, f) == 1;
  written += sizeof(crc);
  if (fclose(f) != 0) ok = false;
  if (!ok || rename(tmp.c_str(), path.c_str()) != 0) {
    unlink(tmp.c_str());
    return false;
  }
  if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (out_bytes) *out_bytes = written;
  return true;
}

bool Model::load_prefix(const std::string& path, double* out_ms) {
  sync_copies();
  const bool loaded = load_prefix_synced(path, out_ms);
  drain_df2_ckpt_drop();
  return loaded;
}

bool Model::load_prefix_synced(const std::string& path, double* out_ms, bool allow_growth) {
  const auto t0 = std::chrono::steady_clock::now();
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return false;
  Q4PrefixHdr hdr{};
  if (fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != Q4_PCACHE_MAGIC ||
      hdr.version != Q4_PCACHE_VERSION || hdr.fp != prefix_fingerprint() || hdr.pos == 0 || hdr.pos > cap ||
      hdr.pos > loan_limit || (!allow_growth && hdr.pos > kv_cap) ||
      hdr.conv_par > 1 || hdr.ple_par > 1 ||
      (hdr.flags & ~Q4PC_DF2) || ((hdr.flags & Q4PC_DF2) && !has_df2)) {
    fclose(f);
    return false;
  }
  std::vector<uint32_t> toks(hdr.pos);
  if (fread(toks.data(), 4, hdr.pos, f) != hdr.pos) {
    fclose(f);
    return false;
  }
  uint32_t crc = prefix_crc(~0u, &hdr, sizeof(hdr));
  crc = prefix_crc(crc, toks.data(), toks.size() * sizeof(uint32_t));
  auto rdb = [&](void* p, size_t n) -> bool {
    if (!n) return true;
    if (fread(p, 1, n, f) != n) return false;
    crc = prefix_crc(crc, p, n);
    return true;
  };
  const size_t P = hdr.pos;
  ensure_kv_cap(P);
  bool ok = true;
  for (auto& l : L) {
    if (!ok) break;
    if (l.attn && l.Kc) {
      for (id<MTLBuffer> kv : {l.Kc, l.Vc}) {
        uint8_t* base = (uint8_t*)kv.contents;
        if (!kv8) {
          ok = ok && rdb(base, P * nkv * hd * 2u);
        } else {
          ok = ok && rdb(base, P * nkv * hd);
          ok = ok && rdb(base + kv_data(kv_cap), P * nkv * (hd / 32u) * 2u);
        }
      }
      if (l.rawk) ok = ok && rdb(l.rawk.contents, P * ihd * 2u);
      if (l.bk) ok = ok && rdb(l.bk.contents, (P / ratio) * ihd * 4u);
    }
    for (id<MTLBuffer> b : {l.S, l.convh, l.plehist})
      if (b) ok = ok && rdb(b.contents, b.length);
  }
  ok = ok && rdb(h_last_row.contents, size_t(H) * HC * 4u);
  const bool with_df2 = (hdr.flags & Q4PC_DF2) != 0u;
  uint32_t ring_pos = 0;
  if (with_df2) {
    ok = ok && rdb(&ring_pos, 4u);
    for (auto& dl : df2_L) ok = ok && rdb(dl.k_cache.contents, df2_ring_bytes()) && rdb(dl.v_cache.contents, df2_ring_bytes());
  }
  uint32_t stored = 0;
  ok = ok && fread(&stored, sizeof(stored), 1, f) == 1 && stored == crc && fgetc(f) == EOF && !ferror(f);
  fclose(f);
  if (!ok) {
    reset_synced();
    return false;
  }
  // Checkpoints of the conversation this slot held stay valid up to where it and the loaded one agree (a recurrent
  // state at p depends only on the tokens before p): usually the shared system prompt, so a later turn that edits the
  // loaded conversation below its end can resume there instead of from zero.
  size_t common = 0;
  while (common < history.size() && common < toks.size() && history[common] == toks[common]) common++;
  {
    std::vector<Checkpoint> kept;
    for (auto& c : ckpts) {
      if (c.pos <= common) kept.push_back(c);
      else recycle_ckpt(c);
    }
    ckpts.swap(kept);
  }
  branch_pts.erase(std::remove_if(branch_pts.begin(), branch_pts.end(), [&](size_t b) { return b > common; }),
                   branch_pts.end());
  vspans.clear();
  pos = hdr.pos;
  conv_par = hdr.conv_par;
  ple_par = hdr.ple_par;
  history = std::move(toks);
  lk.clear_all();  // rebuilt from history by the next speculative round (lk.sync_history), as after restore_ckpt
  mtp_synced = false;  // the MTP head is not saved: with DFlash2 the slot path does not use it
  mtp_boundary = {};
  mtp_pos = 0;
  df2_ctx_pos = ring_pos;
  df2_valid_len = with_df2 ? std::min(ring_pos, df2_cap) : 0;
  df2_synced = with_df2;
  df2_lane_pos = UINT32_MAX;
  if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

size_t Model::draft_checkpoint(size_t common, size_t feed_end) const {
  size_t p = 0;
  for (const auto& c : ckpts)
    if (c.pos <= common && c.pos <= pos && dankattn::qwen_pf::ckpt_df2_usable(
            c.pos, c.df2_blob != nil, uint32_t(feed_end), df2_window, df2_synced, df2_ctx_pos, df2_cap))
      p = std::max<size_t>(p, c.pos);
  return p;
}

size_t Model::fork_draft_checkpoint(size_t common, size_t limit, size_t feed_end) const {
  size_t p = 0;
  for (const auto& c : ckpts)
    if (c.pos <= common && c.pos <= pos && dankattn::qwen_pf::fork_ckpt_df2_usable(
            c.pos, c.df2_blob != nil, uint32_t(limit), uint32_t(feed_end)))
      p = std::max<size_t>(p, c.pos);
  return p;
}

size_t Model::ckpt_below(size_t common) const {
  size_t p = 0;
  for (auto& c : ckpts) if (c.pos <= common && c.pos <= pos) p = std::max<size_t>(p, c.pos);
  return p;
}

// Both fork paths clear the destination's checkpoints. Keep the last
// matching one for edits that cannot borrow again (e.g. logprob requests).
// The two conversations can recycle their checkpoint buffers independently.
void Model::keep_fork_checkpoint(Model& src) {
  if (!ckpts.empty() || &src == this) return;
  for (auto it = src.ckpts.rbegin(); it != src.ckpts.rend(); ++it) {
    if (it->pos > pos) continue;
    src.sync_copies();
    Checkpoint c = *it;
    c.pinned = 0;
    c.blob = ckpt_blob(*this);
    c.df2_blob = nil;
    std::vector<dankattn::BlitCopy> cps{{it->blob, 0, c.blob, 0, ckpt_bytes()}};
    if (has_df2 && src.has_df2 && it->df2_blob && df2_ckpt_bytes() == src.df2_ckpt_bytes()) {
      c.df2_blob = df2_ckpt_blob(*this);
      cps.push_back({it->df2_blob, 0, c.df2_blob, 0, df2_ckpt_bytes()});
    }
    state_copy(cps, true);
    ckpts.push_back(c);
    break;
  }
}

size_t Model::fork_prefix(Model& src, size_t common, bool copy_df2) {
  sync_copies();
  if (&src == this || src.L.size() != L.size()) return 0;
  const Checkpoint* ck = nullptr;
  for (auto& c : src.ckpts)
    if (c.pos <= common && c.pos <= src.pos && c.pos <= cap && (!ck || c.pos > ck->pos)) ck = &c;
  if (!ck) return 0;
  src.sync_copies();
  // more siblings on the same prefix will likely follow: keep this checkpoint (as restore_ckpt does)
  const_cast<Checkpoint*>(ck)->pinned = ++src.pin_tick;
  {
    size_t np = 0, oldest = 0;
    for (size_t i = 0; i < src.ckpts.size(); i++)
      if (src.ckpts[i].pinned) { if (!np || src.ckpts[i].pinned < src.ckpts[oldest].pinned) oldest = i; np++; }
    if (np > src.ckpt_pins && &src.ckpts[oldest] != ck) src.ckpts[oldest].pinned = 0;
  }
  for (auto& c : ckpts) recycle_ckpt(c);
  ckpts.clear();
  branch_pts.clear();
  const size_t P = ck->pos;
  ensure_kv_cap(P);
  id<MTLCommandBuffer> cb = [C.q commandBuffer];
  id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
  auto cp = [&](id<MTLBuffer> a, size_t ao, id<MTLBuffer> b, size_t n) {
    if (a && b && n) [bl copyFromBuffer:a sourceOffset:ao toBuffer:b destinationOffset:0 size:n];
  };
  size_t off = 0;  // the checkpoint blob: per layer S, convh, plehist, then the last-row hidden
  for (size_t li = 0; li < L.size(); li++) {
    const Layer& s = src.L[li];
    Layer& d = L[li];
    if (d.attn) {  // positional caches: the source's rows below P are final
      kv_copy(bl, s, src.kv_cap, d, P);
      cp(s.rawk, 0, d.rawk, P * ihd * 2);
      cp(s.bk, 0, d.bk, (P / ratio) * ihd * 4);
    }
    for (auto [a, b] : {std::pair{s.S, d.S}, {s.convh, d.convh}, {s.plehist, d.plehist}})
      if (a) { cp(ck->blob, off, b, a.length); off += a.length; }
  }
  cp(ck->blob, off, h_last_row, size_t(H) * HC * 4);
  const bool restore_df2 = copy_df2 && has_df2 && src.has_df2 && ck->df2_blob != nil &&
                           df2_nL == src.df2_nL && df2_ring_bytes() == src.df2_ring_bytes();
  if (restore_df2) {
    const size_t n = df2_ring_bytes();
    for (uint32_t l = 0; l < df2_nL; ++l) {
      cp(ck->df2_blob, size_t(l) * 2 * n, df2_L[l].k_cache, n);
      cp(ck->df2_blob, (size_t(l) * 2 + 1) * n, df2_L[l].v_cache, n);
    }
  }
  const size_t draft_rows = dankattn::qwen_pf::mtp_checkpoint_rows(
      uint32_t(P), src.mtp_synced, src.mtp_lane_origin, src.mtp_pos);
  const bool copy_mtp = has_mtp && mtp.attn && draft_rows;
  if (copy_mtp) {
    kv_copy(bl, src.mtp, src.kv_cap, mtp, draft_rows);
    cp(src.mtp.rawk, 0, mtp.rawk, draft_rows * ihd * 2);
    cp(src.mtp.bk, 0, mtp.bk, (draft_rows / ratio) * ihd * 4);
  }
  [bl endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  drain_df2_ckpt_drop();
  pos = uint32_t(P);
  conv_par = ck->conv_par;
  ple_par = ck->ple_par;
  history.assign(src.history.begin(), src.history.begin() + long(P));
  vspans.clear();
  for (const auto& s : src.vspans)
    if (s.kv0 < P) vspans.push_back({s.kv0, s.n, s.hm, s.wm, s.hash, nullptr, nullptr});
  lk.clear_all();
  mtp_synced = copy_mtp;
  mtp_pos = copy_mtp ? uint32_t(draft_rows) : 0;
  mtp_lane_origin = copy_mtp ? src.mtp_lane_origin : 0;
  mtp_boundary = copy_mtp ? src.mtp_boundary.checkpoint(pos, src.history, ck->mtp_matmul) : dankattn::qwen_pf::MtpBoundary{};
  df2_synced = restore_df2;
  df2_ctx_pos = pos;
  df2_valid_len = restore_df2 ? std::min(pos, df2_cap) : 0;
  df2_lane_pos = UINT32_MAX;
  return P;
}

// Feed tokens through the trunk (and the MTP head, when speculating) and return the trunk's
// next-token argmax. MTP pairs (H_p, x_{p+1}): the last pair of the suffix uses the bonus.
void Model::encode_df2_commit(Rec& rc, uint32_t n_commit, uint32_t tap_row0, id<MTLBuffer> gpu_acc) {
  if (!has_df2 || n_commit == 0u) return;
  // The drafter's context K/V is a ring of df2_cap slots (slot = position % cap), and its attention reads only the
  // newest df2_window positions. A commit of more than df2_cap rows (a 4096-row prefill chunk into the 2048-slot
  // ring) would write two rows to each slot in one dispatch, the survivor up to the GPU. Rows older than the newest
  // df2_cap are never read, so only those are committed: the ring ends exactly as sequential writes leave it.
  if (!gpu_acc && n_commit > df2_cap) {
    const uint32_t skip = n_commit - df2_cap;
    df2_ctx_pos += skip;
    tap_row0 += skip;
    n_commit = df2_cap;
  }
  const uint32_t use_acc = gpu_acc ? 1u : 0u;
  id<MTLBuffer> acc_buf = gpu_acc ? gpu_acc : df2_gpu_acc;
  const bool use_baked = rc.mtl4_e && mtl4 && mtl4->enabled;
  auto bind_df2 = [&](id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                      const id<MTLBuffer>* bufs, const NSUInteger* offs, uint32_t count,
                      uint32_t bi, const void* args, size_t args_len) {
    [enc setComputePipelineState:pso];
    if (use_baked) {
      mtl4->bind_baked(bufs, offs, count, bi, args, args_len);
    } else {
      for (uint32_t i = 0; i < count; i++) {
        if (i == bi) [enc setBytes:args length:args_len atIndex:i];
        else [enc setBuffer:bufs[i] offset:(offs ? offs[i] : 0u) atIndex:i];
      }
    }
  };

  const uint32_t n_taps = uint32_t(df2_target_layers.size());
  struct { uint32_t H, MP, n_taps, row0, use_acc; } ca{H, MP, n_taps, tap_row0, use_acc};
  id<MTLComputeCommandEncoder> e = rc.op("df2.cat", !commit_overlap);  // reads only the verify's taps
  {
    const id<MTLBuffer> bufs[4] = {df2_taps, df2_taps_frag, nil, acc_buf};
    bind_df2(e, k_df2_cat_taps, bufs, nullptr, 4u, 2u, &ca, sizeof ca);
  }
  [e dispatchThreadgroups:MTLSizeMake(n_commit, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

  mm(rc, "df2.fc", df2_fc, df2_taps_frag, df2_ctx_h, n_commit);

  struct { uint32_t H, row_off, write_f32, write_frag; float eps; uint32_t use_acc; } ra{H, 0u, 0u, 1u, df2_eps, use_acc};
  e = rc.op("df2.hnorm");
  {
    const id<MTLBuffer> bufs[6] = {df2_ctx_h, df2_hidden_norm.b, df2_h_norm, df2_frag, nil, acc_buf};
    const NSUInteger offs[6] = {0, df2_hidden_norm.off, 0, 0, 0, 0};
    bind_df2(e, k_df2_rms, bufs, offs, 6u, 4u, &ra, sizeof ra);
  }
  [e dispatchThreadgroups:MTLSizeMake(n_commit, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

  // With commit_overlap + ksplit==1 on df2.kv (decode-sized commits): all 5 K/V projections run in parallel
  // into per-layer scratch (no shared split-K partials/counters), then all 5 cache writes run in parallel.
  static const bool df2_fuse = !(getenv("DANKATTN_DF2_FUSE") && atoi(getenv("DANKATTN_DF2_FUSE")) == 0);
  const bool ov = df2_fuse && commit_overlap && n_commit <= MAXM && df2_nL > 0 && df2_L[0].kv.ksplit == 1u;
  if (ov)
    for (uint32_t l = 0; l < df2_nL; l++)
      mm(rc, "df2.kv", df2_L[l].kv, df2_frag, df2_kv_ctx_l[l], n_commit, 0, 0, 0, nil, 0, 1.0f, l == 0);
  for (uint32_t l = 0; l < df2_nL; l++) {
    auto& dl = df2_L[l];
    if (!ov) mm(rc, "df2.kv", dl.kv, df2_frag, df2_kv_ctx, n_commit);
    struct { uint32_t nkv, hd, pos0, cap; float eps, rope_theta; uint32_t use_acc; } ka{df2_nkv, df2_hd, df2_ctx_pos, df2_cap, df2_eps, df2_rope_theta, use_acc};
    e = rc.op("df2.kv_ctx", !ov || l == 0);
    {
      const id<MTLBuffer> bufs[6] = {(ov ? df2_kv_ctx_l[l] : df2_kv_ctx), dl.k_norm.b, dl.k_cache, dl.v_cache, nil, acc_buf};
      const NSUInteger offs[6] = {0, dl.k_norm.off, 0, 0, 0, 0};
      bind_df2(e, k_df2_kv_ctx, bufs, offs, 6u, 4u, &ka, sizeof ka);
    }
    [e dispatchThreadgroups:MTLSizeMake(n_commit, df2_nkv, 1) threadsPerThreadgroup:MTLSizeMake(df2_hd, 1, 1)];
  }
  if (!gpu_acc) {
    df2_ctx_pos += n_commit;
    df2_valid_len = dankattn::qwen_pf::advance_valid(df2_valid_len, n_commit, df2_cap);
  }
}

void Model::df2_commit(uint32_t n_commit, uint32_t tap_row0, double* ms) {
  if (!has_df2 || n_commit == 0u) return;
  Rec rc;
  begin(rc, nullptr);
  encode_df2_commit(rc, n_commit, tap_row0);
  double t = finish(rc, nullptr);
  if (ms) *ms = t;
}

void Model::df2_lane_take(uint32_t anchor, uint32_t gamma) {
  df2_lane_d.assign((const uint32_t*)amax_i.contents, (const uint32_t*)amax_i.contents + gamma);
  df2_lane_pos = uint32_t(pos);
  df2_lane_anchor = anchor;
  for (uint32_t p = 0; p < gamma && p < 16; p++) {
    if (!df2_has_sel) { df2_lane_p[p] = 0.5f; continue; }
    const float* sd = (const float*)df2_sel_dbg.contents + p * 17;
    float mx = -1e30f, z = 0.0f;
    for (int k = 0; k < 16; k++) mx = std::max(mx, sd[k]);
    for (int k = 0; k < 16; k++) z += expf(sd[k] - mx);
    df2_lane_p[p] = expf(sd[uint32_t(sd[16])] - mx) / z;
  }
}

void Model::encode_df2_commit_lanes(Rec& rc, const std::vector<Model*>& L, const std::vector<uint32_t>& row0,
                                    const std::vector<uint32_t>& n) {
  if (!has_df2 || L.empty()) return;
  uint32_t M = 0;
  for (size_t i = 0; i < L.size(); i++) M = std::max(M, row0[i] + n[i]);
  if (M == 0u) return;
  const uint32_t n_taps = uint32_t(df2_target_layers.size());
  struct { uint32_t H, MP, n_taps, row0, use_acc; } ca{H, MP, n_taps, 0u, 0u};
  id<MTLComputeCommandEncoder> e = rc.op("df2.cat", !commit_overlap || !gdn_commit_started);
  [e setComputePipelineState:k_df2_cat_taps];
  [e setBuffer:df2_taps offset:0 atIndex:0];
  [e setBuffer:df2_taps_frag offset:0 atIndex:1];
  [e setBytes:&ca length:sizeof ca atIndex:2];
  [e setBuffer:df2_gpu_acc offset:0 atIndex:3];
  [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  mm(rc, "df2.fc", df2_fc, df2_taps_frag, df2_ctx_h, M);
  struct { uint32_t H, row_off, write_f32, write_frag; float eps; uint32_t use_acc; } ra{H, 0u, 0u, 1u, df2_eps, 0u};
  e = rc.op("df2.hnorm");
  [e setComputePipelineState:k_df2_rms];
  [e setBuffer:df2_ctx_h offset:0 atIndex:0];
  [e setBuffer:df2_hidden_norm.b offset:df2_hidden_norm.off atIndex:1];
  [e setBuffer:df2_h_norm offset:0 atIndex:2];
  [e setBuffer:df2_frag offset:0 atIndex:3];
  [e setBytes:&ra length:sizeof ra atIndex:4];
  [e setBuffer:df2_gpu_acc offset:0 atIndex:5];
  [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  const size_t row_bytes = size_t(2u) * df2_nkv * df2_hd * 4u;
  // Split-K can share partials. Only independent projections with their
  // own output storage may overlap, as in encode_df2_commit.
  bool parallel = commit_overlap && M <= MAXM && df2_kv_ctx_l.size() >= df2_nL;
  for (uint32_t l = 0; l < df2_nL; l++) parallel &= df2_L[l].kv.ksplit == 1u;
  if (parallel) {
    for (uint32_t l = 0; l < df2_nL; l++)
      mm(rc, "df2.kv", df2_L[l].kv, df2_frag, df2_kv_ctx_l[l], M, 0, 0, 0, nil, 0, 1.0f, l == 0);
  }
  for (uint32_t l = 0; l < df2_nL; l++) {
    if (!parallel) mm(rc, "df2.kv", df2_L[l].kv, df2_frag, df2_kv_ctx, M);
    bool first = !parallel || l == 0;
    if (k_df2_kv_ctx4 && L.size() == 4) {
      // The projection spans the joint verify, including rejected suffixes.
      // Only read each lane's accepted prefix, with local RoPE positions.
      struct KvLane {
        uint32_t nkv, hd, pos0, cap;
        float eps, rope_theta;
        uint32_t use_acc, row0, count;
      } args[4];
      id<MTLBuffer> bufs[11] = {parallel ? df2_kv_ctx_l[l] : df2_kv_ctx, df2_L[l].k_norm.b};
      const NSUInteger offs[11] = {0, df2_L[l].k_norm.off};
      for (uint32_t i = 0; i < 4; ++i) {
        args[i] = {df2_nkv, df2_hd, L[i]->df2_ctx_pos, df2_cap, df2_eps, df2_rope_theta, 0u, row0[i], n[i]};
        bufs[2 + 2 * i] = L[i]->df2_L[l].k_cache;
        bufs[3 + 2 * i] = L[i]->df2_L[l].v_cache;
      }
      e = rc.op("df2.kv_ctx4", first);
      [e setComputePipelineState:k_df2_kv_ctx4];
      if (rc.mtl4_e && mtl4 && mtl4->enabled) {
        mtl4->bind_baked(bufs, offs, 11u, 10u, args, sizeof args);
      } else {
        for (uint32_t i = 0; i < 10; ++i) [e setBuffer:bufs[i] offset:offs[i] atIndex:i];
        [e setBytes:args length:sizeof args atIndex:10];
      }
      const uint32_t rows = *std::max_element(n.begin(), n.end());
      [e dispatchThreadgroups:MTLSizeMake(rows, df2_nkv, 4) threadsPerThreadgroup:MTLSizeMake(df2_hd, 1, 1)];
      continue;
    }
    for (size_t i = 0; i < L.size(); i++) {
      if (!n[i]) continue;
      Model& lm = *L[i];
      auto& dl = lm.df2_L[l];
      struct { uint32_t nkv, hd, pos0, cap; float eps, rope_theta; uint32_t use_acc; } ka{
          df2_nkv, df2_hd, lm.df2_ctx_pos, df2_cap, df2_eps, df2_rope_theta, 0u};
      e = rc.op("df2.kv_ctx", first);  // the lanes' rings are separate buffers: their scatters overlap
      first = false;
      [e setComputePipelineState:k_df2_kv_ctx];
      [e setBuffer:(parallel ? df2_kv_ctx_l[l] : df2_kv_ctx) offset:row0[i] * row_bytes atIndex:0];
      [e setBuffer:df2_L[l].k_norm.b offset:df2_L[l].k_norm.off atIndex:1];
      [e setBuffer:dl.k_cache offset:0 atIndex:2];
      [e setBuffer:dl.v_cache offset:0 atIndex:3];
      [e setBytes:&ka length:sizeof ka atIndex:4];
      [e setBuffer:df2_gpu_acc offset:0 atIndex:5];
      [e dispatchThreadgroups:MTLSizeMake(n[i], df2_nkv, 1) threadsPerThreadgroup:MTLSizeMake(df2_hd, 1, 1)];
    }
  }
  for (size_t i = 0; i < L.size(); i++) {
    L[i]->df2_ctx_pos += n[i];
    L[i]->df2_valid_len = dankattn::qwen_pf::advance_valid(L[i]->df2_valid_len, n[i], L[i]->df2_cap);
  }
}

void Model::encode_df2_draft(Rec& rc, uint32_t anchor_tok, uint32_t gamma, id<MTLBuffer> gpu_acc,
                             uint32_t pos_off, std::span<const Df2Lane> batch) {
  // A lane needs just the causal prefix it can verify. Convolution and attention
  // have no forward dependencies, and the selector advances left to right.
  static const bool df2_fuse = !(getenv("DANKATTN_DF2_FUSE") && atoi(getenv("DANKATTN_DF2_FUSE")) == 0);
  const uint32_t count = batch.empty() ? 1u : uint32_t(batch.size());
  const uint32_t block = batch.empty() && !df2_width_mode ? df2_block : gamma + 1u;
  if (block > ((df2_width_mode & Df2Width::LONG) ? VMAX : df2_block))
    mtl::die("DFlash2 draft exceeds scratch capacity");
  const uint32_t B = count * block, proposals = count * gamma;
  if (!batch.empty() && (B > VMAX || block > df2_block || !df2_fuse || !df2_has_sel || gpu_acc || pos_off))
    mtl::die("invalid joint DFlash2 draft");
  if (!gpu_acc) {
    uint32_t* idp = (uint32_t*)df2_ids.contents;
    for (uint32_t i = 0; i < count; i++) {
      idp[i * block] = batch.empty() ? anchor_tok : batch[i].anchor;
      std::fill_n(idp + i * block + 1, block - 1, df2_mask_id);
    }
  }
  const uint32_t use_acc = gpu_acc ? 1u : 0u;
  id<MTLBuffer> acc_buf = gpu_acc ? gpu_acc : df2_gpu_acc;

  const bool use_baked = rc.mtl4_e && mtl4 && mtl4->enabled;
  auto bind_df2 = [&](id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                      const id<MTLBuffer>* bufs, const NSUInteger* offs, uint32_t count,
                      uint32_t bi, const void* args, size_t args_len) {
    [enc setComputePipelineState:pso];
    if (use_baked) {
      mtl4->bind_baked(bufs, offs, count, bi, args, args_len);
    } else {
      for (uint32_t i = 0; i < count; i++) {
        if (i == bi) [enc setBytes:args length:args_len atIndex:i];
        else [enc setBuffer:bufs[i] offset:(offs ? offs[i] : 0u) atIndex:i];
      }
    }
  };

  id<MTLComputeCommandEncoder> e;
  if (df2_fuse && df2_nL > 0) {
    struct { uint32_t H; float eps; } era{H, df2_eps};
    e = rc.op("df2.emb_rms");
    const id<MTLBuffer> bufs[7] = {embed.b, df2_ids, df2_L[0].attn_norm.b, df2_h, df2_h_norm, df2_frag, nil};
    const NSUInteger offs[7] = {embed.off, 0, df2_L[0].attn_norm.off, 0, 0, 0, 0};
    bind_df2(e, k_df2_embed_rms, bufs, offs, 7u, 6u, &era, sizeof era);
    [e dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  } else {
    struct { uint32_t H; } ea{H};
    e = rc.op("df2.emb");
    const id<MTLBuffer> bufs[4] = {embed.b, df2_ids, df2_h, nil};
    const NSUInteger offs[4] = {embed.off, 0, 0, 0};
    bind_df2(e, k_df2_embed, bufs, offs, 4u, 3u, &ea, sizeof ea);
    [e dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  struct { uint32_t H, row_off, write_f32, write_frag; float eps; uint32_t use_acc; } ra{H, 0u, 1u, 1u, df2_eps, 0u};
  struct { uint32_t H, group_size, stage, B; } ca0{H, df2_conv_gs, 0u, block}, ca1{H, df2_conv_gs, 1u, block};
  static const bool conv4 = dankattn::env_b("DANKATTN_DF2_CONV4", true);
  const bool vector_conv = conv4 && H > 512u && H % 32u == 0 && df2_conv_gs % 4u == 0;
  const MTLSize conv_grid = MTLSizeMake(B, vector_conv ? (H + 511u) / 512u : 1u, 1);
  const MTLSize conv_threads = MTLSizeMake(vector_conv ? 128u : 256u, 1, 1);
  auto project_conv = [&](const Lin& w, const Raw& base, bool mlp) -> id<MTLBuffer> {
    // Packed tap scratch is idle after df2.fc. The next commit repacks it.
    if (k_df2_project_conv && B <= 8 && w.K == H && w.N == 4 * (H / df2_conv_gs) &&
        w.bits == 8 && w.gs == 128 && w.sgs == 8 && w.ksplit == 1 &&
        df2_taps_frag.length >= 16u * H * 2 && k_df2_project_conv.maxTotalThreadsPerThreadgroup >= 512) {
      struct { uint32_t rows, group_size, block; } args{B, df2_conv_gs, block};
      e = rc.op(mlp ? "df2.mconv0" : "df2.aconv0");
      const id<MTLBuffer> bufs[8] = {w.w, w.s, df2_frag, df2_h_norm, base.b, df2_dyn, df2_taps_frag, nil};
      const NSUInteger offs[8] = {w.woff, w.soff, 0, 0, base.off, 0, 0, 0};
      bind_df2(e, k_df2_project_conv, bufs, offs, 8u, 7u, &args, sizeof args);
      [e dispatchThreadgroups:MTLSizeMake(w.N / 128, 2, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
      return df2_taps_frag;
    }
    mm(rc, mlp ? "df2.mconv" : "df2.aconv", w, df2_frag, df2_dyn, B);
    e = rc.op(mlp ? "df2.mc0" : "df2.conv0");
    const id<MTLBuffer> bufs[7] = {df2_h_norm, df2_dyn, base.b, df2_h, df2_h, df2_frag, nil};
    const NSUInteger offs[7] = {0, 0, base.off, 0, 0, 0, 0};
    bind_df2(e, k_df2_conv, bufs, offs, 7u, 6u, &ca0, sizeof ca0);
    [e dispatchThreadgroups:conv_grid threadsPerThreadgroup:conv_threads];
    return df2_frag;
  };
  // With a full tile of scratch, RoPE can address all lanes at once.
  // Attention still binds each lane's own ring and sees a zero-based block.
  static const bool lane_tile = dankattn::env_b("DANKATTN_LANE_DF2_TILE", true);
  const bool tiled = lane_tile && count > 1 && count <= 8 &&
                     B <= ((df2_width_mode & Df2Width::LONG) ? VMAX : df2_block);
  const bool all_split = tiled && std::all_of(batch.begin(), batch.end(),
      [](const Df2Lane& lane) { return lane.model->df2_ctx_pos > 128u; });
  struct Df2Conv1RmsArgs { uint32_t H, group_size, B, rms_row_off, rms_rows, write_f32, write_frag; float eps; };
  for (uint32_t l = 0; l < df2_nL; l++) {
    auto& dl = df2_L[l];
    if (!df2_fuse) {
      e = rc.op("df2.rms");
      const id<MTLBuffer> bufs[6] = {df2_h, dl.attn_norm.b, df2_h_norm, df2_frag, nil, acc_buf};
      const NSUInteger offs[6] = {0, dl.attn_norm.off, 0, 0, 0, 0};
      bind_df2(e, k_df2_rms, bufs, offs, 6u, 4u, &ra, sizeof ra);
      [e dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    id<MTLBuffer> attn_input = project_conv(dl.attn_conv_kproj, dl.attn_conv_base, false);
    mm(rc, "df2.qkv", dl.qkv, attn_input, df2_qkv, B);
    // Each lane owns one block of Q/K/V and split partials. With private
    // scratch, synchronize once per phase across the batch. The output
    // fragment is shared, with disjoint rows even for mixed context lengths.
    static const bool parallel_lanes = dankattn::env_b("DANKATTN_LANE_DF2_ATTN", true);
    const bool parallel = tiled || (parallel_lanes && count > 1);
    auto rope = [&](uint32_t i, bool barrier) {
      Model& m = batch.empty() ? *this : *batch[i].model;
      Model& scratch = parallel && !tiled ? m : *this;
      const uint32_t row0 = i * block;
      const NSUInteger qkv_off = size_t(row0) * (df2_nh + 2u * df2_nkv) * df2_hd * sizeof(float);
      struct { uint32_t nh, nkv, hd, pos0[8]; float eps, rope_theta; uint32_t use_acc; } qa{
          df2_nh, df2_nkv, df2_hd, {m.df2_ctx_pos + pos_off}, df2_eps, df2_rope_theta, use_acc};
      if (tiled) for (uint32_t j = 1; j < count; ++j) qa.pos0[j] = batch[j].model->df2_ctx_pos;
      e = rc.op("df2.qkv_r", barrier);
      {
        const id<MTLBuffer> bufs[8] = {df2_qkv, dl.q_norm.b, dl.k_norm.b, scratch.df2_Q, scratch.df2_K_blk, scratch.df2_V_blk, nil, acc_buf};
        const NSUInteger offs[8] = {qkv_off, dl.q_norm.off, dl.k_norm.off, 0, 0, 0, 0, 0};
        bind_df2(e, k_df2_qkv_rope, bufs, offs, 8u, 6u, &qa, sizeof qa);
      }
      [e dispatchThreadgroups:MTLSizeMake(block, df2_nh + df2_nkv, tiled ? count : 1u) threadsPerThreadgroup:MTLSizeMake(df2_hd, 1, 1)];
    };
    auto attention = [&](uint32_t i, bool reduce, bool barrier) {
      Model& m = batch.empty() ? *this : *batch[i].model;
      Model& scratch = parallel && !tiled ? m : *this;
      const bool split = m.df2_ctx_pos + (gpu_acc ? VMAX : 0u) > 128u;
      if (reduce && !split) return false;
      struct { uint32_t row0, nh, nkv, hd, ctx_len, cap, window, n_splits, use_acc; } aa{
          i * block, df2_nh, df2_nkv, df2_hd, m.df2_ctx_pos, df2_cap, df2_window, split ? 8u : 1u, use_acc};
      // Offset only shared scratch. Each partial has 128 values plus max and sum.
      const NSUInteger row = tiled ? i * block : 0u;
      const NSUInteger q = row * df2_nh * df2_hd * sizeof(float);
      const NSUInteger kv = row * df2_nkv * df2_hd * 2u;
      const NSUInteger part = row * df2_nh * 8u * 130u * sizeof(float);
      const NSUInteger offs[8] = {q, 0, 0, kv, kv, split ? part : 0u, 0, 0};
      if (reduce) {
        e = rc.op("df2.ared", barrier);
        {
          const id<MTLBuffer> bufs[3] = {scratch.df2_apart, df2_o_frag, nil};
          const NSUInteger red_offs[3] = {part, 0, 0};
          bind_df2(e, k_df2_attn_reduce, bufs, red_offs, 3u, 2u, &aa, sizeof aa);
        }
        [e dispatchThreadgroups:MTLSizeMake(all_split ? B : block, df2_nh, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      } else if (split) {
        e = rc.op("df2.attn", barrier);
        {
          const id<MTLBuffer> bufs[8] = {scratch.df2_Q, m.df2_L[l].k_cache, m.df2_L[l].v_cache, scratch.df2_K_blk, scratch.df2_V_blk, scratch.df2_apart, nil, acc_buf};
          bind_df2(e, k_df2_attn_split, bufs, tiled ? offs : nullptr, 8u, 6u, &aa, sizeof aa);
        }
        [e dispatchThreadgroups:MTLSizeMake(block, df2_nh / 4u, aa.n_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else {
        e = rc.op("df2.attn", barrier);
        {
          const id<MTLBuffer> bufs[8] = {scratch.df2_Q, m.df2_L[l].k_cache, m.df2_L[l].v_cache, scratch.df2_K_blk, scratch.df2_V_blk, df2_o_frag, nil, acc_buf};
          bind_df2(e, k_df2_attn, bufs, tiled ? offs : nullptr, 8u, 6u, &aa, sizeof aa);
        }
        [e dispatchThreadgroups:MTLSizeMake(block, df2_nh / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
      return true;
    };
    if (parallel) {
      for (uint32_t i = 0; i < (tiled ? 1u : count); ++i) rope(i, i == 0);
      for (uint32_t i = 0; i < count; ++i) attention(i, false, i == 0);
      bool first = true;
      for (uint32_t i = 0; i < (all_split ? 1u : count); ++i)
        if (attention(i, true, first)) first = false;
    } else {
      for (uint32_t i = 0; i < count; ++i) {
        rope(i, true);
        attention(i, false, true);
        attention(i, true, true);
      }
    }

    mm(rc, "df2.o", dl.o, df2_o_frag, df2_o_out, B);
    if (df2_fuse) {
      Df2Conv1RmsArgs cra{H, df2_conv_gs, block, 0u, block, 1u, 1u, df2_eps};
      e = rc.op("df2.c1_mrms");
      const id<MTLBuffer> bufs[8] = {df2_o_out, df2_dyn, dl.attn_conv_base.b, df2_h, dl.mlp_norm.b, df2_h_norm, df2_frag, nil};
      const NSUInteger offs[8] = {0, 0, dl.attn_conv_base.off, 0, dl.mlp_norm.off, 0, 0, 0};
      bind_df2(e, k_df2_conv1_rms, bufs, offs, 8u, 7u, &cra, sizeof cra);
      [e dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      e = rc.op("df2.conv1");
      const id<MTLBuffer> bufs[7] = {df2_o_out, df2_dyn, dl.attn_conv_base.b, df2_h, df2_h, df2_frag, nil};
      const NSUInteger offs[7] = {0, 0, dl.attn_conv_base.off, 0, 0, 0, 0};
      bind_df2(e, k_df2_conv, bufs, offs, 7u, 6u, &ca1, sizeof ca1);
      [e dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      e = rc.op("df2.mrms");
      const id<MTLBuffer> bufs2[6] = {df2_h, dl.mlp_norm.b, df2_h_norm, df2_frag, nil, acc_buf};
      const NSUInteger offs2[6] = {0, dl.mlp_norm.off, 0, 0, 0, 0};
      bind_df2(e, k_df2_rms, bufs2, offs2, 6u, 4u, &ra, sizeof ra);
      [e dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    id<MTLBuffer> mlp_input = project_conv(dl.mlp_conv_kproj, dl.mlp_conv_base, true);
    id<MTLComputePipelineState> gu_p =
        dl.mlp_gu.bits == 4 ? (dl.mlp_gu.gs == 64 ? k_mm_w4g64_epi3 : k_mm_w4g128_epi3)
                            : (dl.mlp_gu.gs == 64 ? k_mm_w8g64_epi3 : k_mm_w8g128_epi3);
    mm(rc, "df2.gu", dl.mlp_gu, mlp_input, df2_tmp, B, 0, 0, 0, gu_p, 0, 1.0f, true, 0, df2_gu_frag, nil, nil, df2_I);
    mm(rc, "df2.dn", dl.mlp_dn, df2_gu_frag, df2_dn_out, B);

    if (df2_fuse) {
      const bool last = (l + 1u == df2_nL);
      const Raw& nw = last ? df2_norm : df2_L[l + 1u].attn_norm;
      Df2Conv1RmsArgs cra{H, df2_conv_gs, block, last ? 1u : 0u, last ? gamma : block, last ? 0u : 1u, 1u, df2_eps};
      e = rc.op(last ? "df2.mc1_fnorm" : "df2.mc1_rms");
      const id<MTLBuffer> bufs[8] = {df2_dn_out, df2_dyn, dl.mlp_conv_base.b, df2_h, nw.b, df2_h_norm, df2_frag, nil};
      const NSUInteger offs[8] = {0, 0, dl.mlp_conv_base.off, 0, nw.off, 0, 0, 0};
      bind_df2(e, k_df2_conv1_rms, bufs, offs, 8u, 7u, &cra, sizeof cra);
      [e dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
      e = rc.op("df2.mc1");
      const id<MTLBuffer> bufs[7] = {df2_dn_out, df2_dyn, dl.mlp_conv_base.b, df2_h, df2_h, df2_frag, nil};
      const NSUInteger offs[7] = {0, 0, dl.mlp_conv_base.off, 0, 0, 0, 0};
      bind_df2(e, k_df2_conv, bufs, offs, 7u, 6u, &ca1, sizeof ca1);
      [e dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
  }

  if (!df2_fuse) {
    // Final norm on draft rows 1..gamma -> df2_frag [gamma, H]
    struct { uint32_t H, row_off, write_f32, write_frag; float eps; uint32_t use_acc; } nra{H, 1u, 0u, 1u, df2_eps, 0u};
    e = rc.op("df2.fnorm");
    const id<MTLBuffer> bufs[6] = {df2_h, df2_norm.b, df2_h_norm, df2_frag, nil, acc_buf};
    const NSUInteger offs[6] = {0, df2_norm.off, 0, 0, 0, 0};
    bind_df2(e, k_df2_rms, bufs, offs, 6u, 4u, &nra, sizeof nra);
    [e dispatchThreadgroups:MTLSizeMake(gamma, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }

  const Lin* head = has_draft_head ? &mtp_head : &lm_head;
  mm(rc, "df2.head", *head, df2_frag, logits, proposals);
  const bool mapped = (head == &mtp_head) && has_sub_head;
  if (df2_has_sel) {
    const uint32_t n_blk = (head->N <= 32768u) ? 16u : 64u;
    struct { uint32_t V_valid, V_pad, mapped, n_blk; } tka{head->N, head->N, mapped ? 1u : 0u, n_blk};
    e = rc.op("df2.tk1");
    {
      const id<MTLBuffer> bufs[4] = {logits, df2_pv, df2_pi, nil};
      bind_df2(e, k_df2_topk16_p1, bufs, nullptr, 4u, 3u, &tka, sizeof tka);
    }
    [e dispatchThreadgroups:MTLSizeMake(proposals, n_blk, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    // df2.hsel reads df2_frag (ready before df2.head) and writes df2_hsel; overlaps df2.tk1 with no barrier.
    mm(rc, "df2.hsel", df2_sel_hproj, df2_frag, df2_hsel, proposals, 0, 0, 0, nil, 0, 1.0f, !df2_fuse);

    if (!df2_sub_merge) {
      e = rc.op("df2.tk2");
      const id<MTLBuffer> bufs[6] = {df2_pv, df2_pi, df2_tv, df2_ti, (mapped ? sub_ids.b : df2_ti), nil};
      const NSUInteger offs[6] = {0, 0, 0, 0, (mapped ? sub_ids.off : 0), 0};
      bind_df2(e, k_df2_topk16_p2, bufs, offs, 6u, 5u, &tka, sizeof tka);
      [e dispatchThreadgroups:MTLSizeMake(proposals, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    for (uint32_t i = 0; i < count; i++) {
      Model& m = batch.empty() ? *this : *batch[i].model;
      const uint32_t anchor = batch.empty() ? anchor_tok : batch[i].anchor;
      const NSUInteger off = size_t(i) * gamma * sizeof(float);
      const float inv_t = m.temp > 0.0f ? (1.0f / m.temp) : -1.0f;
      // DANKATTN_DF2_GUMBEL=0: the selector's own (uncoupled) noise hash, as before 2026-12-05
      static const uint32_t coupled = !(getenv("DANKATTN_DF2_GUMBEL") && atoi(getenv("DANKATTN_DF2_GUMBEL")) == 0);
      // DANKATTN_DF2_SEL_SCALE: selector scores times this before the noise. The packed scores are under-dispersed against the
      // target's logits: on 110 SPEED-Bench prompts at T=1 (2026-12-05) 1.25-2.0 all beat 1.0, 1.5 gave 2.59 -> 2.74 tok/round
      static const float sel_scale = getenv("DANKATTN_DF2_SEL_SCALE") ? float(atof(getenv("DANKATTN_DF2_SEL_SCALE"))) : 1.5f;
      struct { uint32_t gamma, anchor_tok, pos0, seed0, seed1; float inv_temp, softcap; uint32_t coupled; float scale; uint32_t use_acc; } sa{
          gamma, anchor, m.df2_ctx_pos + pos_off + 1u, uint32_t(m.sample_seed), uint32_t(m.sample_seed >> 32), inv_t, df2_softcap, coupled, sel_scale, use_acc};
      // The first selector waits for top-k and hsel. Subsequent lanes have
      // private token/score buffers and disjoint diagnostic ID ranges.
      e = rc.op("df2.sel", !tiled || i == 0);
      if (df2_sub_merge) {
        // Each proposal owns 16 sorted lists of 16, and 16 diagnostic IDs.
        const id<MTLBuffer> bufs[11] = {df2_pv, df2_pi, df2_hsel, df2_sel_pred_cb.b, df2_sel_succ_cb.b,
                                       m.amax_i, nil, m.df2_sel_dbg, acc_buf, sub_ids.b, df2_ti};
        const NSUInteger offs[11] = {off * 256u, off * 256u, off * 256u, df2_sel_pred_cb.off,
                                     df2_sel_succ_cb.off, 0, 0, 0, 0, sub_ids.off, off * 16u};
        bind_df2(e, k_df2_select, bufs, offs, 11u, 6u, &sa, sizeof sa);
      } else {
        const id<MTLBuffer> bufs[9] = {df2_tv, df2_ti, df2_hsel, df2_sel_pred_cb.b, df2_sel_succ_cb.b, m.amax_i, nil, m.df2_sel_dbg, acc_buf};
        const NSUInteger offs[9] = {off * 16u, off * 16u, off * 256u, df2_sel_pred_cb.off, df2_sel_succ_cb.off, 0, 0, 0, 0};
        bind_df2(e, k_df2_select, bufs, offs, 9u, 6u, &sa, sizeof sa);
      }
      [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    return;
  }
  ArgArgs ga{gamma, 1, head->N};
  e = rc.op("df2.argmax");
  [e setComputePipelineState:k_argmax];
  [e setBuffer:logits offset:0 atIndex:0];
  [e setBuffer:amax_i offset:0 atIndex:1];
  [e setBuffer:amax_v offset:0 atIndex:2];
  [e setBuffer:amax_m offset:0 atIndex:4];
  [e setBytes:&ga length:sizeof ga atIndex:3];
  [e dispatchThreadgroups:MTLSizeMake(gamma, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  if (temp > 0.0f) {
    SampleArgs sa{
        gamma, head->N, temp, top_p, top_k, uint32_t(sample_seed), uint32_t(sample_seed >> 32), df2_ctx_pos + 1u,
        mapped ? 1u : 0u, 0u, min_p};
    encode_sample(rc, "df2.sample", logits, amax_i, &sa, sizeof sa, mapped ? sub_ids.b : logits, mapped ? sub_ids.off : 0,
                  &sa, sizeof sa, gamma, sa.N);
  }
  if (mapped) {
    e = rc.op("df2.map");
    [e setComputePipelineState:k_map_ids];
    [e setBuffer:amax_i offset:0 atIndex:0];
    [e setBuffer:sub_ids.b offset:sub_ids.off atIndex:1];
    [e setBytes:&gamma length:4 atIndex:2];
    [e dispatchThreads:MTLSizeMake(gamma, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
  }
}

// A joint verify defers up to two MTP pairs to the next round. When a
// request ends or is about to feed a forced span, keep their hidden rows
// locally before the driver is reused. Complete them only on continuation,
// with the actual next token. No GPU work is needed on retirement.
void Model::keep_mtp_tail(const Model& driver, size_t pending) {
  if (!pending || has_df2 || !mtp_synced) return;
  if (pending > 2 || acc_src0 + pending > VMAX || uint64_t(mtp_lane_origin) + mtp_pos + pending != pos)
    mtl::die("inconsistent pending MTP rows");
  const size_t row = size_t(H) * HC * 4;
  std::memcpy(static_cast<uint8_t*>(h_tgt.contents) + VMAX * row,
              static_cast<const uint8_t*>(driver.lane_h_tgt.contents) + acc_src0 * row, pending * row);
  mtp_boundary = {pos, UINT32_MAX, uint32_t(pending)};
}

uint32_t Model::feed(const std::vector<uint32_t>& toks, bool with_mtp, SpecStats* st, size_t remaining,
                     PleSlice* ple, std::span<const uint32_t> next, uint32_t mtp_next) {
  const bool need_last = dankattn::qwen_pf::need_last(remaining, with_mtp, has_df2, mtp_next);
  // New prompts and forced spans invalidate a pending lane proposal, even if
  // they happen to end at the same position with the same sampled anchor.
  df2_lane_pos = UINT32_MAX;
  if (with_mtp && !has_df2 && !toks.empty()) {
    const auto prep = dankattn::qwen_pf::resume_mtp(pos, toks.front(), mtp_synced, mtp_lane_origin, mtp_pos, mtp_boundary);
    mtp_lane_origin = prep.origin;
    mtp_pos = prep.written;
    if (prep.replay) {
      // Restore the correct pair(s) before the first new row consumes
      // their K/V. A sequential cut already has the right successor.
      double ms;
      const auto pairs = dankattn::qwen_pf::mtp_inputs(history, pos - prep.replay, prep.replay, toks.front());
      mtp_forward(pairs, mtp_boundary.pending ? h_tgt : h_last_row, mtp_boundary.pending ? VMAX : 0,
                  &ms, /*cache_only=*/true, mtp_boundary.matmul);
      if (st) st->prefill_ms += ms;
    }
  } else {
    mtp_lane_origin = 0;
  }
  static const bool PRE_ROWS = !(getenv("DANKATTN_PRE_ROWS") && atoi(getenv("DANKATTN_PRE_ROWS")) == 0);
  uint32_t last = with_mtp && !has_df2 && !need_last ? mtp_next : 0;
  size_t i = 0;
  dispatch_group_t grp = nil;
  std::shared_ptr<std::vector<uint16_t>> nx;
  pre_frag_M = 0;
  if (ple && ple->group) {
    const auto start = std::chrono::steady_clock::now();
    dispatch_group_wait(ple->group, DISPATCH_TIME_FOREVER);
    t_ngwait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    // Lane count can change the cap. Never change the scheduled cut to fit a prediction.
    if (ple->start == pos && ple->rows == toks.size()) {
      pre_frag.swap(*ple->data);
      pre_frag_M = ple->rows;
    }
    ple->group = nil;
    ple->data.reset();
  }
  while (i < toks.size()) {
    // chunks end on MP-aligned positions so checkpoints land on CKPT multiples
    const size_t room = MP - pos % MP;
    std::vector<uint32_t> c(toks.begin() + i, toks.begin() + std::min(toks.size(), i + room));
    // the n-gram rows of this chunk were fetched while the previous one ran; start the next
    // chunk's fetch now (random reads from the SSD-resident table, ~45 us per token when cold)
    if (grp) {
      const auto tw0 = std::chrono::steady_clock::now();
      dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
      t_ngwait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
      grp = nil;
      pre_frag.swap(*nx);
      pre_frag_M = uint32_t(c.size());
    }
    const size_t i2 = i + c.size();
    const bool across = ple && ngram && i2 == toks.size() && !next.empty() && c.size() >= ngram->ngram_size - 1u;
    if (PRE_ROWS && ngram && (i2 < toks.size() || across)) {
      // Don't spend half the cold SSD fault budget on tile 1 while the GPU waits
      // for tile 0. Finish tile 0 first, then hide tile 1 behind its GPU work.
      // Leave small alignment tails on the normal async decode path.
      static const bool first = !(getenv("DANKATTN_PF_FIRST") && atoi(getenv("DANKATTN_PF_FIRST")) == 0);
      const bool priority = !pre_frag_M && first && i == 0 && (across || c.size() >= 512) && !dec(uint32_t(c.size()));
      if (priority) {
        const auto start = std::chrono::steady_clock::now();
        auto hist = dankattn::prompt_window(history, c.data(), c.size(), ngram->ngram_size);
        ngram->rows_frag(hist, uint32_t(c.size()), (uint16_t*)ple_e.contents, !across);
        pre_frag.clear();
        pre_frag_M = uint32_t(c.size());
        const double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        t_host += elapsed;
        if (getenv("DANKATTN_HOST_DBG")) fprintf(stderr, "host M=%u: ple(first) %.2f ms\n", pre_frag_M, elapsed);
      }
      const uint32_t m2 = across ? uint32_t(next.size()) : uint32_t(std::min<size_t>(MP, toks.size() - i2));
      // At a serving cut the current slice already contains the entire
      // hash prefix. Copy only that suffix and the predicted prompt rows.
      auto hist2 = std::make_shared<std::vector<uint32_t>>(across
          ? dankattn::prompt_window(c, next.data(), m2, ngram->ngram_size)
          : dankattn::prompt_window(history, toks.data() + i, c.size() + m2, ngram->ngram_size));
      nx = std::make_shared<std::vector<uint16_t>>(size_t((m2 + 15) / 16 * 16) * (ngram->ngram_size - 1) * ngram->heads_per * ngram->dim);
      grp = dispatch_group_create();
      const NgramTable* tab = ngram;
      auto out = nx;
      const bool exclusive = !across && (priority || (first && i != 0));
      dispatch_group_async(grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ tab->rows_frag(*hist2, m2, out->data(), exclusive); });
      if (across) {
        ple->group = grp;
        ple->data = nx;
        ple->start = pos + uint32_t(c.size());
        ple->rows = m2;
      }
    }
    double ms;
    static const bool pf_fuse_df2 = dankattn::env_b("DANKATTN_PF_FUSE_DF2", true);
    const bool need_h_tgt = with_mtp && !has_df2;
    // Only elide complete dispatches. Keep the original commit shape
    // for any slice contributing even one row to the final window.
    const bool do_df2_commit =
        with_mtp && has_df2 && !dankattn::qwen_pf::overwrite_ring(remaining, df2_window) && i2 + df2_window >= toks.size();
    const bool fused_df2 = do_df2_commit && pf_fuse_df2;
    // Every non-final chunk has a known successor, including shifted MTP input.
    // Small decode tiles still need the mixer to materialize the final streams.
    auto out = forward(c, 0, &ms, nullptr, nullptr,
                       need_last && i2 == toks.size() ? Output::PrefillLast : Output::PrefillState,
                       need_h_tgt, fused_df2);
    if (need_last && i2 == toks.size()) {
      last = out.back();
      last_feed_row = uint32_t(out.size() - 1);
    }
    if (st) st->prefill_ms += ms;
    if (with_mtp) {
      if (has_df2) {
        if (do_df2_commit) {
          if (!fused_df2) {
            df2_commit(uint32_t(c.size()), 0, &ms);
            if (st) st->prefill_ms += ms;
          }
        } else {
          df2_ctx_pos += uint32_t(c.size());
          df2_valid_len = 0;
        }
      } else {
        for (uint32_t r = 0; r < c.size(); r += MP / HC) {
          const uint32_t m = std::min<uint32_t>(MP / HC, uint32_t(c.size()) - r);
          auto t = dankattn::qwen_pf::mtp_inputs(toks, i + r, m, last);
          const bool cache_only = !need_last || i + r + m < toks.size();
          auto d = mtp_forward(t, h_tgt, r, &ms, cache_only);
          if (r + m == c.size())
            mtp_boundary = {pos, t.back(), 0, {dense_path(m * HC), dense_path(m)}};
          if (st) st->prefill_ms += ms;
          if (!cache_only) {
            seed = d.back();
            copy_mtp_to_seed(m - 1);
          }
        }
      }
    }
    if (!with_mtp && has_df2) df2_valid_len = 0;
    i += c.size();
    if (pos % CKPT == 0) save_ckpt();
  }
  mtp_synced = with_mtp && !has_df2;
  if (!mtp_synced) mtp_boundary = {};
  // Never publish a provisional ring to a fork or a cache writer.
  df2_synced = with_mtp && has_df2 && !remaining;
  return last;
}

// Tolerant acceptance (DANKATTN_TOL), one verify row: may draft c stand in for g, the token the target
// emitted? p(c)/p(g) = exp(z_c - z_g), so the test is a logit difference, scaled by the temperature
// (the sampling distribution at T is p^(1/T)). A stop token (eos or any of the request's stops) is
// never a near-tie in either direction. A sampled row also needs c inside sample_rows' own support
// (the K highest logits, ties to the lower index, then the top-p prefix at T): a wide window
// (high T) or g near the support's edge would otherwise emit a token the request excludes.
static bool tol_ok(const float* lg, size_t NV, uint32_t g, uint32_t c, float tol, bool stop, float temp, float top_p,
                   uint32_t top_k, float min_p) {
  if (tol <= 0.0f || c >= NV || g >= NV || !std::isfinite(lg[c]) || !std::isfinite(lg[g])) return false;
  if (lg[g] - lg[c] > tol * (temp > 0.0f ? temp : 1.0f)) return false;
  // DANKATTN_TOL_TRACE=1: log each near-tie refused for a stop token or for falling outside the support
  static const bool trace = getenv("DANKATTN_TOL_TRACE") != nullptr;
  if (stop) {
    if (trace) fprintf(stderr, "dankattn: tol refused stop (draft %u, target %u)\n", c, g);
    return false;
  }
  if (temp <= 0.0f) return true;
  const uint32_t K = std::min<uint32_t>(top_k ? top_k : 64u, 64u);
  float tv[64];
  uint32_t ti[64], n = 0;
  auto ahead = [](float za, uint32_t ia, float zb, uint32_t ib) { return za > zb || (za == zb && ia < ib); };
  for (uint32_t v = 0; v < NV; v++) {
    const float z = lg[v];
    if (!std::isfinite(z) || (n == K && !ahead(z, v, tv[n - 1], ti[n - 1]))) continue;
    uint32_t j = n < K ? n++ : K - 1;
    for (; j > 0 && ahead(z, v, tv[j - 1], ti[j - 1]); j--) { tv[j] = tv[j - 1]; ti[j] = ti[j - 1]; }
    tv[j] = z; ti[j] = v;
  }
  if (n && min_p > 0.0f) {
    const float threshold = tv[0] / temp + std::log(min_p);
    while (n > 1 && tv[n - 1] / temp < threshold) --n;
  }
  uint32_t at = n;
  for (uint32_t i = 0; i < n; i++)
    if (ti[i] == c) { at = i; break; }
  bool in = at < n;
  if (in) {
    const float mx = tv[0] / temp;
    float den = 0.0f, cum = 0.0f;
    for (uint32_t i = 0; i < n; i++) den += std::exp(tv[i] / temp - mx);
    for (uint32_t i = 0; i < at && in; i++)  // sample_rows keeps the prefix up to the first cumulative >= top_p
      in = (cum += std::exp(tv[i] / temp - mx) / den) < top_p;
  }
  if (!in && trace) fprintf(stderr, "dankattn: tol refused support (draft %u rank %u of K %u, T %.3g, top_p %.3g)\n", c, at, K, temp, top_p);
  return in;
}

// Slot serving installs its live guard for the duration of generate, including
// continuations. Preview a copy so only the output callback advances it.
thread_local const dankattn::sched::LoopGuard* burst_guard = nullptr;
thread_local uint32_t burst_guard_limit = 0;

// Continue the conversation with `prompt`: reuses everything already fed when prompt
// extends it, else starts over. Greedy; emits through cb (return false to stop).
// The return count excludes the token that makes cb stop. Serving counts
// delivered non-stop tokens separately, including a loop-guard trigger.
// With spec, block-4 MTP speculation; the emitted tokens are identical either way.
uint32_t Model::generate(const std::vector<uint32_t>& prompt, uint32_t max_new, bool spec,
                         const std::function<bool(uint32_t)>& cb, SpecStats* st, bool refill_df2) {
  spec = spec && (has_mtp || has_df2);
  ExactHook* const xh = exact_hook;
  if (xh && !(spec && has_df2)) mtl::die("generate: exact speculation needs DFlash2");
  struct LpGuard {  // grammar / exact hooks sample from whole rows on the host
    bool& f;
    bool old;
    ~LpGuard() { f = old; }
  } lp_guard{lp_full, lp_full};
  if (xh) lp_full = true;
  const auto tg0 = std::chrono::steady_clock::now();
  size_t reuse = 0;
  const size_t vcap = vis_reuse_cap;  // set_vision: an image differs from what this conversation holds
  vis_reuse_cap = SIZE_MAX;
  // A borrowed text checkpoint can only seed an ordinary, uninterrupted
  // feed that writes a complete draft window before the first proposal.
  const bool refill = refill_df2 && has_df2 && spec && !xh && !vspans.empty() &&
                      pos == history.size() && prompt.size() >= size_t(pos) + df2_window;
  if (prompt.size() > history.size() && history.size() <= vcap && std::equal(history.begin(), history.end(), prompt.begin()) &&
      (!spec || refill || (has_df2 ? df2_synced : mtp_synced && !mtp_lane_origin))) {
    reuse = history.size();
    if (refill) { df2_ctx_pos = pos; df2_valid_len = 0; }
  } else {
    // longest common prefix; resume from the last recurrent-state checkpoint inside it
    size_t common = 0;
    while (common < history.size() && common < prompt.size() - 1 && common < vcap && history[common] == prompt[common]) common++;
    if (common >= CKPT) {  // a branch point: later prefills keep the checkpoint just below it
      branch_pts.erase(std::remove(branch_pts.begin(), branch_pts.end(), common), branch_pts.end());
      branch_pts.push_back(common);
      if (branch_pts.size() > ckpt_pins) branch_pts.erase(branch_pts.begin());
    }
    // A masked sampling anchor is verified separately and cannot refill the ring here.
    const size_t feed_end = prompt.size() - size_t(xh && !xh->observe);
    const size_t resume = spec && has_df2 ? draft_checkpoint(common, feed_end) : common;
    if ((!spec || has_df2 || (mtp_synced && !mtp_lane_origin)) && resume > 0 && restore_ckpt(resume)) {
      reuse = pos;
    } else {
      reset();
    }
  }
  if (st) st->reused = uint32_t(reuse);
  std::vector<uint32_t> suffix(prompt.begin() + reuse, prompt.end());
  if (pos + suffix.size() + max_new + 8 > cap) mtl::die("generate: KV capacity exceeded");
  const auto tf0 = std::chrono::steady_clock::now();
  const double th_0 = t_host, te_0 = t_encode;
  // exact speculation: the prompt's last token is the first anchor (fed by the first verify), so even the
  // first reply token is sampled by the hook under its mask
  uint32_t x = 0;
  if (xh && !xh->observe) {
    if (suffix.empty()) mtl::die("generate: empty suffix");
    if (suffix.size() > 1) feed(std::vector<uint32_t>(suffix.begin(), suffix.end() - 1), spec, st);
    x = suffix.back();
  } else {
    x = feed(suffix, spec, st);
  }
  if (getenv("DANKATTN_PFT"))
    fprintf(stderr, "prefill: setup %.0f ms; %zu tokens, wall %.0f ms, GPU %.0f ms, host prep %.0f ms, encode %.0f ms\n",
            std::chrono::duration<double, std::milli>(tf0 - tg0).count(), suffix.size(),
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count(), st ? st->prefill_ms : 0.0,
            t_host - th_0, t_encode - te_0);
  uint32_t n = 0;
  if (xh && xh->observe) {
    // DFlash2 commits hidden states without touching the target logits.
    xh->sample(logits, size_t(last_feed_row) * vocab * sizeof(float), nullptr, pos, 0);
    if (xh->cancelled()) return n;
    xh->lp(0, x);
  }
  if ((!xh || xh->observe) && (!cb(x) || ++n >= max_new)) return n;
  if (!spec) {
    n += plain_decode(x, max_new - n, cb, st);
    mtp_synced = false;
    return n;
  }
  // Each round: [commit of the last verify, MTP accept call, K-1 chained draft calls], then
  // the CPU builds the candidate chain and the verify of up to VMAX rows follows. K adapts to
  // recent acceptance: deep when drafts keep landing (code), shallow when they don't (prose).
  //
  // Hybrid chain: a verify step costs ~13 ms fixed plus ~1.1 ms per row, so rows past the MTP
  // drafts are nearly free. The chain starts with the MTP drafts and continues from the place
  // the current tail last occurred in the context (Lookup). Where both propose a token and
  // disagree, the source with the higher measured acceptance wins. The verify and commit are
  // unchanged, so the emitted tokens are identical to plain decoding whatever the chain holds.
  uint32_t a_prev = 0, keep_prev = 0;
  std::vector<uint32_t> t_acc;
  double acc_rate = 0.7;  // EMA of per-draft acceptance
  const auto loop_t0 = std::chrono::steady_clock::now();
  struct LoopWall {  // wall time of the speculation loop, whichever way it exits
    SpecStats* st; std::chrono::steady_clock::time_point t0;
    ~LoopWall() { if (st) st->wall_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }
  } loop_wall{st, loop_t0};
  static const bool LK_ON = !(getenv("DANKATTN_LK") && atoi(getenv("DANKATTN_LK")) == 0);
  static const bool DF2_SCHED = !(getenv("DANKATTN_DF2_SCHED") && atoi(getenv("DANKATTN_DF2_SCHED")) == 0);
  static const bool DF2_CHAIN = !(getenv("DANKATTN_DF2_CHAIN") && atoi(getenv("DANKATTN_DF2_CHAIN")) == 0);
  static const double DF2_CHAIN_TH = getenv("DANKATTN_DF2_CHAIN_TH") ? atof(getenv("DANKATTN_DF2_CHAIN_TH")) : 0.55;
  Df2Width width{DF2_SCHED && !xh ? df2_width_mode & (DF2_CHAIN ? 3u : Df2Width::SHORT) : 0u};
  const uint32_t trained = df2_block - 1u;
  float dprob[16] = {};      // this round's DFlash2 selector probability per draft position
  double draft_ms_last = 0;  // this round's draft GPU ms (realised throughput for the scheduler)
  static const double PMIN = getenv("DANKATTN_PMIN") ? atof(getenv("DANKATTN_PMIN")) : 0.15;
  const bool row_cost_on = width.mode && dankattn::env_b("DANKATTN_DF2_ROW_COST", true);
  const bool price_lookup = row_cost_on && !getenv("DANKATTN_PMIN");
  Df2RowCost row_cost;
  auto choose_width = [&](const float* prob, uint32_t count) {
    if (!row_cost_on) return df2_sched.choose(prob, count);
    return row_cost.choose(count, df2_sched.lam, [&](uint32_t i) {
      return df2_sched.q[std::min(i, 3u)][Df2Sched::bin(prob[i])];
    });
  };
  // Burst speculative editing (DANKATTN_BURST_EDIT=0 restores legacy SMIN=48 streak behavior):
  // Forward-cursor tracking and AIMD sizing over predictions or conversation history.
  // Verify stores one shared PLE activation table and one GDN input per layer.
  const bool burst_prefix = has_df2 && ple_layers.size() <= 1 &&
                            dankattn::env_b("DANKATTN_BURST_PREFIX", true);
  static const bool BURST_EDIT = !(getenv("DANKATTN_BURST_EDIT") && atoi(getenv("DANKATTN_BURST_EDIT")) == 0);
  static const bool SMIN_SET = getenv("DANKATTN_STREAK_MIN") != nullptr;
  static const uint32_t SMIN = SMIN_SET ? uint32_t(atoi(getenv("DANKATTN_STREAK_MIN"))) : (BURST_EDIT ? 16u : 48u);
  lk.enabled = BURST_EDIT;
  lk.hist_smin = SMIN;
  lk.good = 0;
  lk.cooldown = 0;
  lk.bursts_seen = 0;
  lk.burst_bet = 32;
  if (!lk.has_prediction()) {
    lk.cursor_src = Lookup::SRC_NONE;
    lk.cursor_pos = Lookup::NONE;
    lk.cursor_age = 0;
  }
  // Only a completed, uncommitted verify owns rows. Clear ownership as
  // soon as the commit is encoded, before any control read can fail.
  bool pending = false;
  uint32_t last_mtp_row = UINT32_MAX;
  auto cut_round = [&](const uint32_t* tokens, uint32_t accepted) {
    accepted = cut_accept(tokens, accepted, n, max_new);
    if (burst_guard && burst_guard_limit) {
      auto preview = *burst_guard;
      for (uint32_t i = 0; i < accepted; ++i)
        if (preview.push(tokens[i], burst_guard_limit)) return i;
    }
    return accepted;
  };
  auto is_stop = [&](uint32_t t) { return t == eos || std::find(stop_ids.begin(), stop_ids.end(), t) != stop_ids.end(); };
  auto settle = [&] {    // commit the last verify and feed its accept pairs to the drafter
    if (has_df2) {
      Rec rs;
      begin(rs, nullptr);
      encode_commit(rs, a_prev + 1);
      encode_df2_commit(rs, a_prev + 1, 0);
      pending = false;
      finish(rs, nullptr);
      return;
    }
    ensure_kv_cap(size_t(mtp_pos) + t_acc.size(), size_t(pos) + a_prev + 1);
    commit(a_prev + 1);
    pending = false;
    Rec rs;
    begin(rs, nullptr);
    for (uint32_t r = 0; r < MAXM; r++) ((uint32_t*)nsel_mtp.contents)[r] = 0xFFFFFFFFu;
    encode_mtp(rs, uint32_t(t_acc.size()), t_acc.data(), h_tgt, keep_prev, 1, 0);
    finish(rs, nullptr);
    last_mtp_row = a_prev;
    seed = ((const uint32_t*)draft_out.contents)[0];
  };
  bool stopped = false;
  static const bool SINGLE_SYNC = !(getenv("DANKATTN_SINGLE_SYNC") && atoi(getenv("DANKATTN_SINGLE_SYNC")) == 0);
  bool have_draft = false;
  std::vector<uint32_t> pre_d;
  float pre_dprob[16] = {};
  uint32_t pre_K = 0, pre_Keff = 0;
  std::deque<uint32_t> forced_q;      // exact: forced tokens (OPFF) already emitted, not yet fed
  std::vector<uint32_t> after_mask;   // exact: the mask for the token after the forced span
  // The last forced token can be the next anchor even with an empty queue.
  // An unrestricted (empty) mask still belongs to that verify.
  bool after_mask_pending = false;
  while (n < max_new) {
    if (!xh && LK_ON && (lk.has_prediction() || SMIN > 0) && max_new - n >= 16) {
      lk.sync_history(history);
      std::vector<uint32_t> tail(history.end() - std::min<size_t>(history.size(), Lookup::MAXLEN), history.end());
      tail.push_back(x);
      const auto bp = lk.plan_burst(tail, max_new - n, SROWS);
      if (bp.fire) {
        if (pending) settle();
        const auto& src_buf = lk.buf_of(bp.src);
        std::vector<uint32_t> v{x};
        v.reserve(bp.rows);
        for (uint32_t i = 0; i + 1 < bp.rows && bp.pos + i < src_buf.size(); i++) {
          const uint32_t tok_i = src_buf[bp.pos + i];
          if (tok_i == dankattn::FlatNgramIndex::SENTINEL || tok_i >= vocab) break;
          v.push_back(tok_i);
          if (is_stop(tok_i)) break;
        }
        // The boundary token must be predicted by the last committed input.
        // Trim before dispatch so both wide commit and partial replay obey it.
        v.resize(1u + cut_round(v.data() + 1, uint32_t(v.size() - 1)));
        const uint32_t nr = uint32_t(v.size());
        const uint32_t min_burst = lk.has_prediction() ? 16u : 24u;
        if (nr >= min_burst) {
          const auto ts0 = std::chrono::steady_clock::now();
          // Mode 1 leaves recurrent state untouched. Commit only confirmed inputs
          // from the wide step, including the row predicting the first mismatch.
          // Mode 0 snapshots each chunk and re-feeds a partially confirmed chunk.
          // DANKATTN_BURST_CHUNK=256 restores the one-pass prefill-path burst: faster on copied text, not exact.
          // Default chunk: MAXM rows as one wide step (dense matmuls as parallel 16-row blocks, each expert's rows gathered
          // into 16-row tiles: per-row arithmetic of one-row decode, at about the prefill kernels' cost per row).
          static const uint32_t BCH = getenv("DANKATTN_BURST_CHUNK")
                                          ? std::min<uint32_t>(SROWS, std::max(1, atoi(getenv("DANKATTN_BURST_CHUNK"))))
                                          : uint32_t(fused_layout ? MAXM : VMAX);
          const uint32_t chunk = burst_prefix ? std::min(BCH, MAXM) : BCH;
          double ms = 0, ms2 = 0;
          uint32_t a = 0, nt = 0, fed = 0;
          for (uint32_t off = 0;;) {
            const uint32_t m = std::min(chunk, nr - off);
            Checkpoint s0{};
            if (!burst_prefix) s0 = snapshot();
            double msc = 0;
            want_all = m > MAXM;
            wide = m <= MAXM;
            const std::vector<uint32_t> g = forward(std::vector<uint32_t>(v.begin() + off, v.begin() + off + m), burst_prefix ? 1 : 0, &msc);
            want_all = false;
            ms += msc;
            fed += m;
            uint32_t k = 0;  // row off + k is the first whose argmax does not confirm the next burst token in this chunk
            while (k + 1 < m && g[k] == v[off + k + 1]) k++;
            const bool more = k + 1 == m && off + m < nr && g[k] == v[off + m];  // every row confirmed; burst goes on
            a = off + k;
            nt = g[k];
            if (burst_prefix || k + 1 == m) {
              double msd = 0;
              if (burst_prefix) {
                // KV beyond k is outside pos and will be overwritten. Replay only
                // GDN and PLE state, alongside the matching prefix of DF2 taps.
                Rec rs;
                begin(rs, nullptr);
                commit_overlap = dankattn::env_b("DANKATTN_COMMIT_OVL", true);
                encode_commit(rs, k + 1);
                encode_df2_commit(rs, k + 1, 0);
                commit_overlap = false;
                msd = finish(rs, nullptr);
              } else if (has_df2) {
                df2_commit(m, 0, &msd);
              } else {
                std::vector<uint32_t> t(v.begin() + off + 1, v.begin() + off + m);
                t.push_back(more ? v[off + m] : g[k]);
                const auto d = mtp_forward(t, h_tgt, 0, &msd);
                last_mtp_row = m - 1;
                seed = d.back();
                copy_mtp_to_seed(m - 1);
              }
              ms2 += msd;
              if (!burst_prefix) ckpt_pool.push_back(s0.blob);
              if (more) { off += m; continue; }
              break;
            }
            rollback(s0);
            ckpt_pool.push_back(s0.blob);
            SpecStats tmp;
            // the re-fed rows (up to BCH - 1) stay on the decode kernels: wide is still set from the chunk
            const uint32_t last = feed(std::vector<uint32_t>(v.begin() + off, v.begin() + a + 1), true, &tmp);
            ms2 += tmp.prefill_ms;
            if (last != nt) {  // exactness broken: continue from the re-fed (committed) state instead of exiting
              fprintf(stderr, "dankattn: WARNING streak re-feed gave token %u where the chunk gave %u (exactness broken)\n", last, nt);
              nt = last;
            }
            break;
          }
          wide = false;
          lk.on_burst_result(bp.src, bp.pos, nr, a, SROWS, bp.len);
          if (st) {
            st->verify_ms += ms + ms2;
            st->rounds++;
            st->rows += fed;
            st->drafted += nr - 1;
            st->accepted += a;
            st->lk_proposed += nr - 1;
            st->lk_tested += std::min(a + 1, nr - 1);
            st->lk_accepted += a;
            st->streak_chunks++;
            st->streak_fail += a + 1 != nr;
            if (getenv("DANKATTN_TRACE"))
              fprintf(stderr, "TRACE burst src %u rows %u accepted %u next_bet %u %s\n",
                      uint32_t(bp.src), nr, a, lk.burst_bet, a + 1 == nr ? "ok" : burst_prefix ? "PREFIX" : "ROLLBACK");
            st->streak_tokens += a + 1;
            st->streak_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
          }
          x = nt;
          have_draft = false;
          width = Df2Width{width.mode};
          bool go = true;
          for (uint32_t k = 0; k < a && go; k++) go = cb(v[k + 1]) && ++n < max_new;
          if (go) go = cb(nt) && ++n < max_new;
          if (!go) { stopped = true; break; }
          continue;
        }
      }
    }
    static const bool conflog = getenv("DANKATTN_CONFLOG") != nullptr;
    static const bool trace = getenv("DANKATTN_TRACE") != nullptr;
    static const uint32_t KLO = dankattn::qwen_pf::mtp_count(getenv("DANKATTN_KLO"), 3, 1);
    static const double KTH = getenv("DANKATTN_KTH") ? atof(getenv("DANKATTN_KTH")) : 0.8;
    // Confidence-adaptive chain (DANKATTN_CONF=0 disables): each draft's argmax margin (best logit
    // minus runner-up) maps to an acceptance estimate through conf_rate, calibrated online.
    // While the chain so far is likely to survive, more drafts are chained in a follow-up
    // command buffer; verify rows whose cumulative estimate falls below CTH are not spent.
    static const bool CONF_ON = !(getenv("DANKATTN_CONF") && atoi(getenv("DANKATTN_CONF")) == 0);
    static const bool CONF_ALL = getenv("DANKATTN_CONF_ALL") != nullptr;
    static const double CTH = getenv("DANKATTN_CTH") ? atof(getenv("DANKATTN_CTH")) : 0.15;
    static const double XTH = getenv("DANKATTN_XTH") ? atof(getenv("DANKATTN_XTH")) : 0.40;
    static const uint32_t XN = dankattn::qwen_pf::mtp_count(getenv("DANKATTN_XN"), 2);
    static const uint32_t KMAX = dankattn::qwen_pf::mtp_count(getenv("DANKATTN_KMAX"), 13);
    // rows past the reply's remaining room can never be emitted, and near the slot's capacity they would
    // write K/V and draft-head rows past its end: the chain holds at most EMAX tokens after x
    const uint32_t EMAX = std::min<uint32_t>(VMAX - 1, max_new - n - 1);
    static FILE* dlog = getenv("DANKATTN_DLOG") ? fopen(getenv("DANKATTN_DLOG"), "a") : nullptr;
    static const bool dconf = getenv("DANKATTN_DCONF") != nullptr;
    // The second pass reuses the selector buffers. Keep both segments
    // for diagnostics, which already disable GPU prefetch.
    float diag_scores[16 * 17];
    uint32_t diag_ids[16 * 16];
    auto capture = [&](uint32_t first_row, uint32_t count) {
      if (!dlog && !dconf) return;
      memcpy(diag_scores + first_row * 17, df2_sel_dbg.contents, count * 17 * sizeof(float));
      memcpy(diag_ids + first_row * 16, df2_ti.contents, count * 16 * sizeof(uint32_t));
    };
    uint32_t K = 0, Keff = 0, appended = 0;
    std::vector<uint32_t> d;
    bool conf = false, m0ok = false;
    const float* dmg = (const float*)draft_m.contents;
    if (has_df2) {
      if (have_draft) {
        have_draft = false;
        K = std::min<uint32_t>(pre_K, std::max<uint32_t>(1u, EMAX));
        d.assign(pre_d.begin(), pre_d.begin() + K);
        for (uint32_t p = 0; p < K; p++) dprob[p] = pre_dprob[p];
        Keff = std::min<uint32_t>(pre_Keff, K);
        appended = K - 1;
        if (st) st->drafts_made += K;
      } else {
        K = width.gamma(trained, EMAX);
        // DANKATTN_DPROF=N: per-op GPU time of the commit + draft command buffer, printed every N rounds (profiled rounds run slower)
        static const uint32_t dprof_n = getenv("DANKATTN_DPROF") ? uint32_t(atoi(getenv("DANKATTN_DPROF"))) : 0;
        static std::map<std::string, double> dprof;
        static uint32_t dprof_rounds = 0;
        Rec rc;
        begin(rc, dprof_n ? &dprof : nullptr);
        // DANKATTN_COMMIT_OVL=0: the trunk replay layers, the drafter's context commit and its five K/V layers serialized again
        static const bool covl = !(getenv("DANKATTN_COMMIT_OVL") && atoi(getenv("DANKATTN_COMMIT_OVL")) == 0);
        if (pending) {
          commit_overlap = covl;
          encode_commit(rc, a_prev + 1);
          encode_df2_commit(rc, a_prev + 1, 0);
          pending = false;
          commit_overlap = false;
        }
        encode_df2_draft(rc, x, K);
        double dms = finish(rc, dprof_n ? &dprof : nullptr);
        if (dprof_n && ++dprof_rounds % dprof_n == 0) {
          std::vector<std::pair<double, std::string>> v;
          double tot = 0;
          for (auto& [k, ms] : dprof) { v.push_back({ms / dprof_rounds, k}); tot += ms / dprof_rounds; }
          std::sort(v.rbegin(), v.rend());
          fprintf(stderr, "DPROF %u rounds, sum of ops %.3f ms/round:", dprof_rounds, tot);
          for (auto& [ms, k] : v) fprintf(stderr, " %s %.3f", k.c_str(), ms);
          fprintf(stderr, "\n");
        }
        const uint32_t* dd = (const uint32_t*)amax_i.contents;
        d.assign(dd, dd + K);
        Keff = K;
        if (df2_has_sel) capture(0, K);
        if (DF2_SCHED && df2_has_sel) {
          const float* sd = (const float*)df2_sel_dbg.contents;
          for (uint32_t p = 0; p < K; p++) {
            const float* s = sd + p * 17;
            float mx = -1e30f, z = 0.0f;
            for (int k = 0; k < 16; k++) mx = std::max(mx, s[k]);
            for (int k = 0; k < 16; k++) z += expf(s[k] - mx);
            dprob[p] = (p < trained ? 1.0f : 0.85f) * (expf(s[uint32_t(s[16])] - mx) / z);
          }
          Keff = choose_width(dprob, K);
          if (DF2_CHAIN && width.can_chain(K, trained) && Keff == K && EMAX > K) {
            double P_surv = 1.0;
            bool stop_seen = false;
            for (uint32_t p = 0; p < K; p++) {
              P_surv *= df2_sched.q[std::min<uint32_t>(p, 3)][Df2Sched::bin(dprob[p])];
              stop_seen |= is_stop(d[p]);
            }
            if (!stop_seen && P_surv >= DF2_CHAIN_TH) {
              const uint32_t K2 = std::min<uint32_t>(df2_block - 1u, EMAX - K);
              Rec rc2;
              begin(rc2, nullptr);
              encode_df2_draft(rc2, d[K - 1], K2, nil, K);
              dms += finish(rc2, nullptr);
              capture(K, K2);
              const uint32_t* dd2 = (const uint32_t*)amax_i.contents;
              for (uint32_t p = 0; p < K2; p++) d.push_back(dd2[p]);
              for (uint32_t p = 0; p < K2; p++) {
                const float* s = sd + p * 17;
                float mx = -1e30f, z = 0.0f;
                for (int k = 0; k < 16; k++) mx = std::max(mx, s[k]);
                for (int k = 0; k < 16; k++) z += expf(s[k] - mx);
                dprob[K + p] = 0.85f * (expf(s[uint32_t(s[16])] - mx) / z);
              }
              K += K2;
              Keff = choose_width(dprob, K);
              if (st) st->ext_batches++;
            }
          }
          draft_ms_last = dms;
        }
        if (st) st->draft_ms += dms;
        appended = K - 1;
        if (st) st->drafts_made += K;
      }
    } else {
      K = std::min<uint32_t>(acc_rate > KTH ? MAXD : KLO, std::max<uint32_t>(1, EMAX));
      m0ok = pending;  // draft 0's margin is known only when this round's accept call produced it
      // only where the head is unsure (K = KLO): at high acceptance the fixed deep chain is already
      // right and the estimates only cost rows
      conf = CONF_ON && (CONF_ALL || K == KLO);
      // The previous verify wrote accepted rows ahead of pos. Preserve
      // them if the bundled MTP calls cross the allocation boundary.
      const size_t accepted_end = size_t(pos) + (pending ? a_prev + 1 : 0);
      ensure_kv_cap(size_t(mtp_pos) + (pending ? t_acc.size() : 0) + (K ? K - 1 : 0), accepted_end);
      Rec rc;
      begin(rc, nullptr);
      for (uint32_t r = 0; r < MAXM; r++) ((uint32_t*)nsel_mtp.contents)[r] = 0xFFFFFFFFu;
      if (pending) {
        encode_commit(rc, a_prev + 1);
        pending = false;
        encode_mtp(rc, uint32_t(t_acc.size()), t_acc.data(), h_tgt, keep_prev, 1, 0);
      } else {
        ((uint32_t*)draft_out.contents)[0] = seed;
        ((uint32_t*)mtp_ids[2].contents)[0] = seed;
      }
      for (uint32_t k = 1; k < K; k++) encode_mtp(rc, 1, nullptr, seed_h, 0, int(k + 1), int(k));
      double dms = finish(rc, nullptr);
      const uint32_t* dd = (const uint32_t*)draft_out.contents;
      auto pc = [&](uint32_t i) { return conf && (i > 0 || m0ok) ? conf_rate[conf_bin(dmg[i])] : acc_rate; };
      if (conf) {
        double P = 1.0;
        bool stop_seen = false;
        for (uint32_t i = 0; i < K; i++) { P *= pc(i); stop_seen |= is_stop(dd[i]); }
        while (!stop_seen && P > XTH && dankattn::qwen_pf::mtp_can_extend(K, XN, KMAX, VMAX, EMAX)) {
          ensure_kv_cap(size_t(mtp_pos) + XN);
          Rec rx;
          begin(rx, nullptr);
          for (uint32_t r = 0; r < MAXM; r++) ((uint32_t*)nsel_mtp.contents)[r] = 0xFFFFFFFFu;
          const uint32_t last = dd[K - 1];
          for (uint32_t j = 0; j < XN; j++) encode_mtp(rx, 1, j == 0 ? &last : nullptr, seed_h, 0, int(j + 1), int(K + j));
          dms += finish(rx, nullptr);
          for (uint32_t j = 0; j < XN; j++) { P *= pc(K + j); stop_seen |= is_stop(dd[K + j]); }
          K += XN;
          if (st) st->ext_batches++;
        }
      }
      if (st) st->draft_ms += dms;
      d.assign(dd, dd + K);
      appended = K - 1;
      Keff = K;  // leading drafts worth a verify row
      if (conf) {
        double P = 1.0;
        for (uint32_t i = 0; i < K; i++) {
          P *= pc(i);
          if (i > 0 && P < CTH) { Keff = i; break; }
        }
      }
      if (st) st->drafts_made += K;
    }
    // exact speculation: the anchor's control message (after drafting, so the front end works meanwhile)
    std::vector<uint32_t> xmask;
    if (xh && !after_mask_pending) {
      bool ff = false;
      if (!xh->ctrl(ff, xmask)) { stopped = true; break; }
      if (ff) {  // a forced span: emitted now, fed by this and the next verifies, then a mask follows
        bool go = true;
        for (uint32_t t : xmask) {
          forced_q.push_back(t);
          if (!(go = cb(t) && ++n < max_new)) break;
        }
        if (!go) { stopped = true; break; }
        bool ff2 = false;
        if (!xh->ctrl(ff2, after_mask) || ff2) { stopped = true; break; }
        after_mask_pending = true;
        xmask.clear();
      }
    }
    const bool forced_round = after_mask_pending;
    const bool sched = has_df2 && DF2_SCHED && df2_has_sel && !forced_round;
    auto pc = [&](uint32_t i) {
      if (sched) return df2_sched.q[std::min<uint32_t>(i, 3)][Df2Sched::bin(dprob[i])];
      return conf && (i > 0 || m0ok) ? conf_rate[conf_bin(dmg[i])] : acc_rate;
    };

    // candidate chain c (rows 1..E of the verify); src: 0 MTP, 1 lookup, 2 both agree
    auto th0 = std::chrono::steady_clock::now();
    std::vector<uint32_t> c, clen, mpos;
    std::vector<uint8_t> src;
    std::vector<Lookup::Source> msrc;
    uint32_t jd = 0;  // leading chain tokens equal to the MTP drafts
    if (forced_round) {
      while (!forced_q.empty() && c.size() < EMAX) {
        c.push_back(forced_q.front());
        forced_q.pop_front();
      }
      src.assign(c.size(), 3);
      clen.assign(c.size(), 0);
      msrc.assign(c.size(), Lookup::SRC_NONE);
      mpos.assign(c.size(), Lookup::NONE);
    } else if (LK_ON) {
      lk.sync_history(history);
      std::vector<uint32_t> tail(history.end() - std::min<size_t>(history.size(), Lookup::MAXLEN), history.end());
      tail.push_back(x);
      auto mlk = lk.find(tail);
      bool mtp_ok = true;
      double p = 1.0;
      const double lookup_min = price_lookup && sched ? row_cost.price(df2_sched.lam) : PMIN;
      while (c.size() < EMAX) {
        const uint32_t i = uint32_t(c.size());
        const bool hm = mtp_ok && i < Keff;
        const bool hl = lk.can_advance(mlk) && lk.token_at(mlk) < vocab;
        if (!hm && !hl) break;
        const uint32_t ltok = hl ? lk.token_at(mlk) : 0u;
        const double pl = hl ? lk.rate_of(mlk.src, mlk.len) : 0.0;
        uint32_t t;
        uint8_t s;
        Lookup::Source used_src = Lookup::SRC_NONE;
        uint32_t used_pos = Lookup::NONE;
        const double pm = hm ? pc(i) : 0.0;
        if (hm && hl && d[i] == ltok) { t = d[i]; s = 2; used_src = mlk.src; used_pos = mlk.pos; p *= std::max(pm, pl); }
        else if (hm && (!hl || pl <= pm)) { t = d[i]; s = 0; p *= pm; }
        else {
          t = ltok; s = 1; used_src = mlk.src; used_pos = mlk.pos; p *= pl;
          if (hm && st) st->lk_override++;
          mtp_ok = false;
        }
        if (i >= Keff && p < lookup_min) break;
        if (jd == i && i < K && t == d[i]) jd++;
        c.push_back(t);
        src.push_back(s);
        clen.push_back(mlk.len);
        msrc.push_back(used_src);
        mpos.push_back(used_pos);
        tail.push_back(t);
        if (is_stop(t)) break;
        if (hl && ltok == t) { mlk.pos++; mlk.len++; }
        else mlk = lk.find(tail);
      }
    } else {
      const uint32_t ne = std::min(Keff, EMAX);
      c.assign(d.begin(), d.begin() + ne);
      src.assign(ne, 0);
      clen.assign(ne, 0);
      msrc.assign(ne, Lookup::SRC_NONE);
      mpos.assign(ne, Lookup::NONE);
      jd = ne;
    }
    if (xh && !forced_round && !c.empty() && !xmask.empty() && std::find(xmask.begin(), xmask.end(), c[0]) == xmask.end()) {
      c.clear();  // the first draft is not allowed here: verify the anchor alone
      src.clear();
      clen.clear();
      jd = 0;
    }
    const bool probed = xh && xh->constrained && !forced_round && !c.empty();
    if (probed) xh->probe(c);  // the front end computes the drafts' masks while the GPU verifies
    std::vector<std::vector<uint32_t>> pm;
    bool pm_ready = false;
    bool xh_unrestricted = false;
    if (xh && xh->fuse_unrestricted && !forced_round && xmask.empty()) {
      if (probed) {
        if (!xh->probe_masks(pm)) { stopped = true; break; }
        pm_ready = true;
        xh_unrestricted = pm.size() == c.size();
        for (size_t r = 0; xh_unrestricted && r < pm.size(); r++)
          if (!pm[r].empty()) xh_unrestricted = false;
      } else {
        xh_unrestricted = true;
      }
    }
    const uint32_t E = uint32_t(c.size()), MV = E + 1;
    std::vector<uint32_t> v{x};
    v.insert(v.end(), c.begin(), c.end());
    static double tA = 0, tB = 0, tC = 0; static int tn = 0;
    auto tq0 = std::chrono::steady_clock::now();
    tA += std::chrono::duration<double, std::milli>(tq0 - th0).count();
    memcpy(ids.contents, v.data(), MV * 4);
    nsel = nsel_trunk;
    set_rope(pos, MV, 0);
    auto tq1 = std::chrono::steady_clock::now();
    tB += std::chrono::duration<double, std::milli>(tq1 - tq0).count();
    for (uint32_t r = 0; r < MV; r++) ((uint32_t*)nsel_trunk.contents)[r] = 0xFFFFFFFFu;
    // DANKATTN_ASYNC_ROWS=0 turns it off. The verify's n-gram rows (random reads from a ~32 GB SSD-resident table, ~1 ms
    // a round when cold) are fetched on another thread while the host encodes and the GPU runs the
    // layers before the first PLE layer, which waits for ple_event
    static const bool ASYNC_ROWS = !(getenv("DANKATTN_ASYNC_ROWS") && !atoi(getenv("DANKATTN_ASYNC_ROWS")));
    dispatch_group_t rows_grp = nil;
    pending_toks = v;
    if (ngram) {  // no table without PLE layers (dense Qwen4)
      // the rows hash at most ngram_size tokens back: the history's tail is enough once it is longer
      // than that (same rows as the whole history)
      auto hist = std::make_shared<std::vector<uint32_t>>(
          dankattn::prompt_window(history, v.data(), v.size(), ngram->ngram_size));
      if (ASYNC_ROWS) {
        const uint64_t val = ++ple_counter;
        ple_wait = val;
        rows_grp = dispatch_group_create();
        const NgramTable* tab = ngram;
        uint16_t* dst = (uint16_t*)ple_e.contents;
        id<MTLSharedEvent> evt = ple_event;
        dispatch_group_async(rows_grp, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
          tab->rows_frag(*hist, MV, dst);
          evt.signaledValue = val;
        });
      } else {
        ngram->rows_frag(*hist, MV, (uint16_t*)ple_e.contents);
      }
    }
    tC += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq1).count();
    if (getenv("DANKATTN_HOSTT") && ++tn % 50 == 0) fprintf(stderr, "host/round: chain %.3f ms, rope %.3f ms, ngram %.3f ms\n", tA / tn, tB / tn, tC / tn);
    t_host += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - th0).count();
    if (!cache_fits(pos + MV)) mtl::die("verify: KV capacity exceeded");
#ifdef DANKATTN_RETENTION_BENCH
    // Both verify paths leave pos logical. Only j accepted rows advance
    // pos on commit, so the next physical append overwrites rejected rows.
    prepare_trunk_kv(MV, VMAX);
#else
    ensure_kv_cap(std::min<size_t>(cap, size_t(pos) + std::max(MV, VMAX)));
#endif
    static const float TOL_ENV = getenv("DANKATTN_TOL") ? float(atof(getenv("DANKATTN_TOL"))) : 0.0f;
    const float TOL = (tol_off || xh) ? 0.0f : TOL_ENV;
    static const uint32_t dprof_n_chk = getenv("DANKATTN_DPROF") ? uint32_t(atoi(getenv("DANKATTN_DPROF"))) : 0;
    const bool fuse_round = SINGLE_SYNC && has_df2 && df2_has_sel && (!xh || xh_unrestricted) && TOL == 0.0f && !dlog && !dconf &&
                            !dprof_n_chk && !forced_round && mtl4 && mtl4->enabled && (max_new - n > 1u) &&
                            stop_ids.size() <= 8;
    if (sched) width.observe(Keff);
    if (fuse_round) {
      // At least one token will be emitted. Acceptance decides the actual
      // remaining room later, when the host consumes this prefetched draft.
      const uint32_t K_next = width.mode ? width.gamma(trained, max_new - n - 2u) : trained;
      Rec rv;
      begin(rv, nullptr);
      encode_trunk(rv, MV, 1, pos);
      Df2AccArgs aa{
          E, K_next + 1u, df2_ctx_pos, df2_mask_id, max_new - n, think_left ? think_left() : 0xFFFFFFFFu, think_end_id, eos,
          uint32_t(stop_ids.size()), {}};
      for (size_t i = 0; i < stop_ids.size(); i++) aa.stops[i] = stop_ids[i];
      id<MTLComputeCommandEncoder> ea = rv.op("df2.accept");
      [ea setComputePipelineState:k_df2_gpu_accept];
      {
        const id<MTLBuffer> abufs[5] = {ids, amax_i, df2_gpu_acc, df2_ids, nil};
        mtl4->bind_baked(abufs, nullptr, 5u, 4u, &aa, sizeof aa);
      }
      [ea dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      const uint64_t acc_target = ++df2_acc_val;
      rv.mtl4_e = mtl4->flush_and_signal(df2_acc_ev, acc_target, /*record_mid_ts=*/true);
      static const bool covl = !(getenv("DANKATTN_COMMIT_OVL") && atoi(getenv("DANKATTN_COMMIT_OVL")) == 0);
      commit_overlap = covl;
      encode_commit(rv, MV, df2_gpu_acc);
      encode_df2_commit(rv, MV, 0, df2_gpu_acc);
      commit_overlap = false;
      encode_df2_draft(rv, 0, K_next, df2_gpu_acc);
      t_encode += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - enc_t0).count();
      mtl::last_use().store(mtl::now_s());
      uint64_t fb_upto = 0;
      const uint64_t ev_target = mtl4->commit_deferred(fb_upto);
      rv.mtl4_e = nil;
      rv.mtl4 = nullptr;

      // Wake as soon as verify + gpu_accept finish; GPU immediately runs commit + df2_commit + df2_draft in parallel.
      while (df2_acc_ev.signaledValue < acc_target) {
        mtl4->check_fb_error();
        [df2_acc_ev waitUntilSignaledValue:acc_target timeoutMS:100];
      }
      if (rows_grp) {
        dispatch_group_wait(rows_grp, DISPATCH_TIME_FOREVER);
        ple_wait = 0;
      }
      const uint32_t* accp = (const uint32_t*)df2_gpu_acc.contents;
      const uint32_t a = accp[0], j = accp[1], nt = accp[2], new_df2_pos = accp[3];
      pos += j;
      df2_valid_len = dankattn::qwen_pf::advance_valid(
          df2_valid_len, new_df2_pos >= df2_ctx_pos ? new_df2_pos - df2_ctx_pos : 0, df2_cap);
      df2_ctx_pos = new_df2_pos;
      history.insert(history.end(), pending_toks.begin(), pending_toks.begin() + j);
      if (trace) {
        std::string pat;
        for (uint32_t i = 0; i < E; i++) pat += src[i] == 0 ? 'm' : src[i] == 1 ? 'L' : 'b';
        fprintf(stderr, "TRACE round K %u rows %u accepted %u chain %s good %u\n", K, MV, a, pat.c_str(), lk.good);
      }
      {
        uint32_t tested = 0, ok = 0;
        for (uint32_t i = 0; i < K && i <= a && i <= jd; i++) {
          const bool gd = i < a ? (i < jd) : (nt == d[i]);
          tested++;
          ok += gd;
          if (!gd) break;
        }
        if (tested) acc_rate = 0.7 * acc_rate + 0.3 * (double(ok) / double(tested));
      }
      for (uint32_t i = 0; i < E && i <= a; i++) {
        if (src[i] != 1) continue;
        lk.update_rate(msrc[i], clen[i], i < a);
        if (st) { st->lk_tested++; st->lk_accepted += i < a; }
      }
      if (st) for (uint32_t i = 0; i < E; i++) st->lk_proposed += src[i] == 1;
      lk.on_verify_round(E, a, msrc.data(), mpos.data());
      pending = false;
      a_prev = a;
      x = nt;
      if (xh && probed && a) xh->accept(a);
      bool go = true;
      for (uint32_t k = 0; k < a && go; k++) go = cb(c[k]) && ++n < max_new;
      if (go) go = cb(nt) && ++n < max_new;
      if (go && LK_ON) lk.sync_history(history);  // overlapped with GPU commit + df2_draft

      double tot_ms = 0.0, vms_split = 0.0;
      mtl4->wait_deferred(ev_target, fb_upto, &tot_ms, &vms_split);
      const double vms = (vms_split > 0.0 && vms_split <= tot_ms) ? vms_split : tot_ms;
      const double dms = std::max(0.0, tot_ms - vms);
      if (st) { st->verify_ms += vms; st->draft_ms += dms; st->rounds++; st->drafted += E; st->rows += MV; st->accepted += a; }
      if (sched) {
        df2_sched.learn(dprob, std::min(Keff, jd), a);
        df2_sched.observe(MV, vms);
        if (row_cost_on) row_cost.observe(MV, vms);
        df2_sched.lam = 0.95 * df2_sched.lam + 0.05 * (double(a + 1) / std::max(1e-3, vms + draft_ms_last));
      }
      if (!go) break;
      const uint32_t* dd = (const uint32_t*)amax_i.contents;
      pre_d.assign(dd, dd + K_next);
      pre_K = K_next;
      pre_Keff = K_next;
      if (DF2_SCHED) {
        const float* sd = (const float*)df2_sel_dbg.contents;
        for (uint32_t p = 0; p < K_next; p++) {
          const float* s = sd + p * 17;
          float mx = -1e30f, z = 0.0f;
          for (int k = 0; k < 16; k++) mx = std::max(mx, s[k]);
          for (int k = 0; k < 16; k++) z += expf(s[k] - mx);
          pre_dprob[p] = (p < trained ? 1.0f : 0.85f) * (expf(s[uint32_t(s[16])] - mx) / z);
        }
        pre_Keff = choose_width(pre_dprob, K_next);
        draft_ms_last = dms;
        const uint32_t EMAX_next = std::min<uint32_t>(VMAX - 1, max_new - n - 1);
        if (DF2_CHAIN && width.can_chain(K_next, trained) && pre_Keff == K_next && EMAX_next > K_next) {
          double P_surv = 1.0;
          bool stop_seen = false;
          for (uint32_t p = 0; p < K_next; p++) {
            P_surv *= df2_sched.q[std::min<uint32_t>(p, 3)][Df2Sched::bin(pre_dprob[p])];
            stop_seen |= is_stop(pre_d[p]);
          }
          if (!stop_seen && P_surv >= DF2_CHAIN_TH) {
            const uint32_t K2 = std::min<uint32_t>(df2_block - 1u, EMAX_next - K_next);
            Rec rc2;
            begin(rc2, nullptr);
            encode_df2_draft(rc2, pre_d[K_next - 1], K2, nil, K_next);
            const double dms2 = finish(rc2, nullptr);
            if (st) st->draft_ms += dms2;
            const uint32_t* dd2 = (const uint32_t*)amax_i.contents;
            for (uint32_t p = 0; p < K2; p++) pre_d.push_back(dd2[p]);
            for (uint32_t p = 0; p < K2; p++) {
              const float* s = sd + p * 17;
              float mx = -1e30f, z = 0.0f;
              for (int k = 0; k < 16; k++) mx = std::max(mx, s[k]);
              for (int k = 0; k < 16; k++) z += expf(s[k] - mx);
              pre_dprob[K_next + p] = 0.85f * (expf(s[uint32_t(s[16])] - mx) / z);
            }
            pre_K = K_next + K2;
            pre_Keff = choose_width(pre_dprob, pre_K);
            draft_ms_last = dms + dms2;
            if (st) st->ext_batches++;
          }
        }
      }
      have_draft = true;
      if (on_round_yield && (!has_yield_work || has_yield_work())) on_round_yield();
      if (handoff_now) break;
      continue;
    }
    Rec rv;
    begin(rv, nullptr);
    encode_trunk(rv, MV, 1, pos);
    const double vms = finish(rv, nullptr);
    if (rows_grp) {  // the GPU passed the PLE wait, so the fetch is done; no later step waits
      dispatch_group_wait(rows_grp, DISPATCH_TIME_FOREVER);
      ple_wait = 0;
    }
    if (st) { st->verify_ms += vms; st->rounds++; st->drafted += E; st->rows += MV; }
    std::vector<uint32_t> g(MV);
    memcpy(g.data(), amax_i.contents, MV * 4);
    uint32_t a = 0;
    bool nt_forced = false;  // exact: nt is a forced token already emitted
    if (xh) {
      if ((probed && !pm_ready && !xh->probe_masks(pm)) || xh->cancelled()) { pending = true; a_prev = 0; stopped = true; break; }
      const uint32_t p0 = pos;
      const size_t row_b = size_t(vocab) * 4;
      if (forced_round) {
        a = E;
        if (!forced_q.empty()) {
          g[a] = forced_q.front();
          forced_q.pop_front();
          nt_forced = true;
        } else {
          g[a] = xh->sample(logits, size_t(E) * row_b, &after_mask, p0 + 1 + E, E);
          after_mask_pending = false;
        }
      } else {
        uint32_t n_cand = 1u;
        while (n_cand <= E && (!xh->constrained || n_cand <= pm.size())) n_cand++;
        auto mask_at = [&](uint32_t r) -> const std::vector<uint32_t>* {
          if (!xh->constrained) return nullptr;
          return r == 0 ? &xmask : &pm[r - 1];
        };
        std::vector<uint32_t> g_batch;
        bool tried_batch = false, used_batch = false;
        for (uint32_t r = 0;; r++) {
          const auto* allow = mask_at(r);
          // The trunk already sampled g[r] with this row's seed. A later
          // mask must never switch an unrestricted row to a different RNG.
          // Defer the exact dispatch until a row actually needs it.
          if (!xh->fuse_unrestricted || (allow && !allow->empty())) {
            if (!tried_batch && r + 1 < n_cand) {
              tried_batch = true;
              std::vector<const std::vector<uint32_t>*> allows(n_cand);
              for (uint32_t i = 0; i < n_cand; ++i) allows[i] = mask_at(i);
              used_batch = xh->sample_batch(logits, vocab, allows, p0 + 1, n_cand, g_batch);
            }
            g[r] = used_batch && r < g_batch.size() && g_batch[r] < vocab
                ? g_batch[r] : xh->sample(logits, size_t(r) * row_b, allow, p0 + 1 + r, r);
          }
          if (xh->cancelled()) break;
          if (r < E && g[r] == c[r] && (!xh->constrained || r < pm.size()) && !is_stop(g[r])) continue;
          a = r;
          break;
        }
      }
      if (xh->cancelled()) { pending = true; a_prev = 0; stopped = true; break; }
    }
    // Tolerant acceptance (DANKATTN_TOL > 0, greedy only, off by default): a draft that is not the
    // target's top token is still accepted when the target scores it within TOL logits of the
    // top. The output then differs from strict greedy decoding only at such near-ties.
    // DANKATTN_TOL > 0 accepts a draft that is not the target's token when the target's own logits
    // score it within a likelihood ratio of the token it did emit: p(c)/p(g) = exp(z_c - z_g), so
    // the softmax denominator cancels and the test is a logit difference. At temperature T the
    // sampling distribution is p^(1/T), so the window scales with T. A greedy row has g = argmax,
    // which makes this exactly the logit-margin rule measured on 2026-11-15.
    if (!xh) {
      const float* lg = (const float*)logits.contents;
      const size_t NV = lm_head.N;
      while (a < E) {
        if (c[a] == g[a]) { a++; continue; }
        // A stop token is never a near-tie: tolerating one would cut the reply short (draft is a stop)
        // or run past a natural stop (the top is one). eos alone is not enough: chat turns end on
        // <|im_end|>, a request stop, while the pack's eos is <|endoftext|>.
        const bool stop = is_stop(c[a]) || is_stop(g[a]);
        if (TOL > 0.0f && tol_ok(lg + size_t(a) * NV, NV, g[a], c[a], TOL, stop, temp, top_p, top_k, min_p)) {
          if (st) st->tol_accepted++;
          a++;
          continue;
        }
        break;
      }
      a = cut_round(c.data(), a);
    }
    const uint32_t nt = g[a];
    if (st) st->accepted += a;
    if (sched) {
      df2_sched.learn(dprob, std::min(Keff, jd), a);
      df2_sched.observe(MV, vms);
      if (row_cost_on) row_cost.observe(MV, vms);
      df2_sched.lam = 0.95 * df2_sched.lam + 0.05 * (double(a + 1) / std::max(1e-3, vms + draft_ms_last));
    }
    // DANKATTN_DLOG=<file>: one line per DFlash2 round for offline policy analysis (the emitted stream is the target's
    // own samples, so later rounds give the true token at every drafted position):
    // R <anchor pos> <K> <Keff> <rows> <accepted> <nt> | <chain> | per position p < K: <pick> <16 candidate ids> <16 scores>
    if (dlog && has_df2 && df2_has_sel && !forced_round) {
      const float* sd = diag_scores;
      const uint32_t* ci = diag_ids;
      fprintf(dlog, "R %u %u %u %u %u %u |", pos, K, Keff, MV, a, nt);
      for (uint32_t i = 0; i < E; i++) fprintf(dlog, " %u%c", c[i], src[i] == 0 ? 'm' : src[i] == 1 ? 'L' : 'b');
      fprintf(dlog, " |");
      for (uint32_t p = 0; p < K; p++) {
        fprintf(dlog, " %u", uint32_t(sd[p * 17 + 16]));
        for (int k = 0; k < 16; k++) fprintf(dlog, " %u", ci[p * 16 + k]);
        for (int k = 0; k < 16; k++) fprintf(dlog, " %.3f", sd[p * 17 + k]);
      }
      fprintf(dlog, " | %.3f %.3f", vms, draft_ms_last);
      // DANKATTN_DLOG_TGT=1: the target's 20 highest logits (id, logit) of every verify row (row r predicts anchor + 1 + r)
      static const bool dlog_tgt = getenv("DANKATTN_DLOG_TGT") != nullptr;
      if (dlog_tgt) {
        const float* lg = (const float*)logits.contents;
        const size_t NV = lm_head.N;
        fprintf(dlog, " |");
        for (uint32_t r = 0; r < MV; r++) {
          const float* row = lg + size_t(r) * NV;
          float tv[20]; uint32_t ti[20]; uint32_t n = 0;
          for (uint32_t v = 0; v < NV; v++) {
            const float z = row[v];
            if (n == 20 && z <= tv[19]) continue;
            uint32_t j = n < 20 ? n++ : 19;
            for (; j > 0 && z > tv[j - 1]; j--) { tv[j] = tv[j - 1]; ti[j] = ti[j - 1]; }
            tv[j] = z; ti[j] = v;
          }
          for (uint32_t k = 0; k < n; k++) fprintf(dlog, " %u:%.4f", ti[k], tv[k]);
          fprintf(dlog, " ;");
        }
      }
      fprintf(dlog, "\n");
      fflush(dlog);
    }
    if (dconf && has_df2 && df2_has_sel && !forced_round) {
      // per draft position p <= a (its predecessor was right, so the selector was conditioned correctly):
      // softmax prob of the pick over the 16 selector scores, margin to the runner-up, and the rank of the
      // target's token among the candidates by score (-1: not among the 16)
      const float* sd = diag_scores;
      const uint32_t* ci = diag_ids;
      for (uint32_t p = 0; p < K && p <= a && p <= jd; p++) {
        const float* s = sd + p * 17;
        const uint32_t pick = uint32_t(s[16]);
        float mx = -1e30f, sec = -1e30f, z = 0.0f;
        for (int k = 0; k < 16; k++) mx = std::max(mx, s[k]);
        for (int k = 0; k < 16; k++) { z += expf(s[k] - mx); if (k != int(pick)) sec = std::max(sec, s[k]); }
        int rank = -1;
        for (int k = 0; k < 16; k++)
          if (ci[p * 16 + k] == g[p]) { rank = 0; for (int j = 0; j < 16; j++) rank += s[j] > s[k]; }
        fprintf(stderr, "DCONF %u %u %.5f %.4f %d %d\n", p, a, expf(s[pick] - mx) / z, s[pick] - sec, rank, int(g[p] == d[p]));
      }
    }
    if (trace) {
      std::string pat;
      for (uint32_t i = 0; i < E; i++) pat += src[i] == 0 ? 'm' : src[i] == 1 ? 'L' : 'b';
      fprintf(stderr, "TRACE round K %u rows %u accepted %u chain %s good %u\n", K, MV, a, pat.c_str(), lk.good);
    }
    // per-draft MTP acceptance over the drafts whose outcome is known: d[i] is conditioned on
    // d[0..i-1], so it counts only while the chain followed the drafts (i <= jd); the true
    // token at row a is nt.
    {
      uint32_t tested = 0, ok = 0;
      for (uint32_t i = 0; i < K && i <= a && i <= jd; i++) {
        const bool good = i < a ? (i < jd) : (nt == d[i]);
        // draft margin, outcome, and the target's own margin at the position the draft was judged
        if (conflog) fprintf(stderr, "CONF %u %.4f %d %.4f\n", i, ((const float*)draft_m.contents)[i], int(good), ((const float*)amax_m.contents)[i]);
        if (i > 0 || m0ok) { double& cr = conf_rate[conf_bin(dmg[i])]; cr = 0.95 * cr + 0.05 * (good ? 1.0 : 0.0); }
        tested++;
        ok += good;
        if (!good) break;
      }
      if (tested) acc_rate = 0.7 * acc_rate + 0.3 * (double(ok) / double(tested));
    }
    // lookup acceptance by match length, over lookup-only tokens that were actually tested
    for (uint32_t i = 0; i < E && i <= a; i++) {
      if (src[i] != 1) continue;
      lk.update_rate(msrc[i], clen[i], i < a);
      if (st) { st->lk_tested++; st->lk_accepted += i < a; }
    }
    if (st) for (uint32_t i = 0; i < E; i++) st->lk_proposed += src[i] == 1;
    lk.on_verify_round(E, a, msrc.data(), mpos.data());
    pending = true;
    a_prev = a;
    if (!has_df2) {
      // MTP cache: the chained calls appended pairs for d[0..K-2]; keep those that were accepted
      uint32_t keep = 0;
      if (!dankattn::qwen_pf::rewind_mtp_pos(false, mtp_pos, appended, a, jd, keep))
        mtl::die("mtp_pos underflow");
      t_acc.clear();
      for (uint32_t k = keep; k < a; k++) t_acc.push_back(c[k]);
      t_acc.push_back(nt);
      keep_prev = keep;
    }
    x = nt;
    bool go = true;
    if (xh) {
      // A cancelled verify retains only the already delivered anchor.
      if (xh->cancelled()) { a_prev = 0; stopped = true; break; }
      if (probed && a) xh->accept(a);
      if (!forced_round)
        for (uint32_t k = 0; k < a && go; k++) {
          if (xh->cancelled()) { a_prev = k; go = false; break; }
          xh->lp(k, c[k]);
          go = cb(c[k]) && ++n < max_new;
          if (!go) a_prev = k;
        }
      if (xh->cancelled()) go = false;
      if (go && !nt_forced) { xh->lp(a, nt); go = cb(nt) && ++n < max_new; }
      if (!go) break;
      if (on_round_yield && (!has_yield_work || has_yield_work())) {
        if (pending) settle();
        on_round_yield();
      }
      if (handoff_now) break;
      continue;
    }
    for (uint32_t k = 0; k < a && go; k++) go = cb(c[k]) && ++n < max_new;
    if (go) go = cb(nt) && ++n < max_new;
    if (!go) break;
    if (on_round_yield && (!has_yield_work || has_yield_work())) {
      if (pending) settle();
      on_round_yield();
    }
    if (handoff_now) break;
  }
  // settle: commit the last verify and feed the accept pairs so the state is consistent
  (void)stopped;
  if (pending) settle();
  // A later request can extend the committed target prefix but choose
  // a different next token. Preserve the last hidden once at retirement.
  if (last_mtp_row != UINT32_MAX && mtp_synced && mtp_boundary.end != pos) {
    const size_t row = size_t(H) * HC * 4;
    std::memcpy(h_last_row.contents, static_cast<const uint8_t*>(h_tgt.contents) + last_mtp_row * row, row);
    mtp_boundary = {pos, x};
  }
  return n;
}

// Lanes through the MTP head: lane k's rows are toks[k] with its pre-mixer streams at src[k] (buffer, row).
// One pass over the concatenated rows (at most MAXM); the MTP attention runs per lane on that lane's own
// MTP cache at its own mtp_pos, so every row's bits are those of encode_mtp on that lane alone. Each lane's
// last row leaves its pre-mixer streams in seed[k] (the next chained draft reads them). Called on the
// driver; returns each lane's last-row draft token.
std::vector<uint32_t> Model::mtp_lanes(const std::vector<Model*>& lanes, const std::vector<std::vector<uint32_t>>& toks,
                                       const std::vector<std::pair<id<MTLBuffer>, uint32_t>>& src,
                                       const std::vector<id<MTLBuffer>>& seed, double* gpu_ms) {
  if (lanes.empty() || lanes.size() > size_t(NSLOT)) mtl::die("mtp_lanes: 1..NSLOT lanes");
  uint32_t M = 0;
  jl.clear();
  for (size_t k = 0; k < lanes.size(); k++) {
    Model* m = lanes[k];
    const uint32_t Ml = uint32_t(toks[k].size());
    m->ensure_kv_cap(size_t(m->mtp_pos) + Ml);
    if (Ml == 0 || size_t(VMAX) * (m->kv_cap / ratio) * 4 > scores.length)
      mtl::die("mtp_lanes: empty lane, insufficient scratch or full");
    jl.push_back({m, M, Ml, m->mtp_pos, int(k)});
    M += Ml;
  }
  if (M > VMAX) mtl::die("mtp_lanes: more than VMAX rows");
  nsel = nsel_mtp;
  for (uint32_t r = 0; r < M; r++) ((uint32_t*)nsel_mtp.contents)[r] = 0xFFFFFFFFu;
  for (auto& ln : jl) {
    memcpy((uint32_t*)ids.contents + ln.row0, toks[size_t(ln.slot)].data(), ln.M * 4);
    set_rope(ln.p0, ln.M, ln.slot);
  }
  rope = rope_slot[0];
  rope_blk = rope_blk_slot[0];
  if (lane_batch) lanes_tables();
  Rec rc;
  begin(rc, nullptr);
  // Gather the pending lane_h_tgt rows or individual lane seeds into
  // ordinary scratch. No extra buffer or copy is needed for interleaving.
  for (auto& ln : jl) copy(rc, src[size_t(ln.slot)].first, src[size_t(ln.slot)].second, h_tgt, ln.row0, ln.M, H * HC);
  EmbArgs ea{M, H, 1};
  id<MTLComputeCommandEncoder> e = rc.op("embed");
  [e setComputePipelineState:k_embed];
  [e setBuffer:ids offset:0 atIndex:0];
  [e setBuffer:embed.b offset:embed.off atIndex:1];
  [e setBuffer:erows offset:0 atIndex:2];
  [e setBytes:&ea length:sizeof ea atIndex:3];
  [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  struct { uint32_t D, K, src_stride, src_row0; } ra{H, H, H, 0}, rh{H * HC, H, H * HC, 0};
  e = rc.op("rms_frag");
  [e setComputePipelineState:k_rms_frag];
  [e setBuffer:erows offset:0 atIndex:0];
  [e setBuffer:mtp_norm_emb.b offset:mtp_norm_emb.off atIndex:1];
  [e setBuffer:xf offset:0 atIndex:2];
  [e setBytes:&ra length:sizeof ra atIndex:3];
  [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  mm(rc, "mm.mtp.fc", mtp_fc_emb, xf, pe, M);
  e = rc.op("rms_frag");
  [e setComputePipelineState:k_rms_frag];
  [e setBuffer:h_tgt offset:0 atIndex:0];
  [e setBuffer:mtp_norm_hid.b offset:mtp_norm_hid.off atIndex:1];
  [e setBuffer:hnf offset:0 atIndex:2];
  [e setBytes:&rh length:sizeof rh atIndex:3];
  [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
  mm(rc, "mm.mtp.fc", mtp_fc_hid, hnf, ph, M * HC);
  struct { uint32_t H, HC; } fa{H, HC};
  e = rc.op("mtp_fuse");
  [e setComputePipelineState:k_mtp_fuse];
  [e setBuffer:pe offset:0 atIndex:0];
  [e setBuffer:ph offset:0 atIndex:1];
  [e setBuffer:h offset:0 atIndex:2];
  [e setBytes:&fa length:sizeof fa atIndex:3];
  [e dispatchThreads:MTLSizeMake(H * HC, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  uint32_t pending = 0;
  encode_layer(rc, mtp, M, jl[0].p0, 0, pending);
  // drafts sample like the verify will: each row with its lane's settings at the position it predicts
  prepare_sampling_rows(2);
  lane_rows = true;
  encode_head(rc, mtp_mix_dn, mtp_mix_up, mtp_mix_norm, M, pending, jl[0].p0 + 1, has_draft_head ? &mtp_head : nullptr);
  lane_rows = false;
  row_samp.clear();
  copy(rc, h, 0, mtp_h, 0, M, H * HC);
  for (auto& ln : jl) copy(rc, mtp_h, ln.row0 + ln.M - 1, seed[size_t(ln.slot)], 0, 1, H * HC);
  const double ms = finish(rc, nullptr);
  if (gpu_ms) *gpu_ms = ms;
  std::vector<uint32_t> out(lanes.size());
  for (auto& ln : jl) {
    out[size_t(ln.slot)] = ((const uint32_t*)amax_i.contents)[ln.row0 + ln.M - 1];
    ln.m->mtp_pos += ln.M;
  }
  jl.clear();
  return out;
}

// --- joint speculation -----------------------------------------------------------------------
// One round of joint speculation over the live lanes, mirroring generate()'s strict MTP chain per lane:
// (1) per lane, the accept call over the pairs its last verify settled (none in a lane's first round: its
// prefill's MTP pass already gave the first draft), then K-1 chained single drafts; (2) one joint verify
// of [x, drafts] for every lane; (3) per lane, accept the matching drafts, commit, roll back the MTP cache
// entries of rejected drafts. The emitted tokens are the verify's own argmax, so they equal plain greedy
// decoding whatever the drafts are; the drafts only decide how many tokens a round yields.
//
void Model::spec_lanes_round(Model& drv, const std::vector<Model*>& lanes, std::vector<uint32_t>& x,
                             std::vector<std::vector<uint32_t>>& acc, std::vector<std::vector<uint32_t>>& out,
                             std::vector<bool>& live, uint32_t n, SpecStats* st,
                             const std::function<uint32_t(uint32_t, const std::vector<uint32_t>&)>* cut) {
  const uint32_t NL = uint32_t(lanes.size());
  std::vector<uint32_t> live_k;
  for (uint32_t k = 0; k < NL; k++)
    if (live[k]) live_k.push_back(k);
  const uint32_t NA = uint32_t(live_k.size());
  // chain depth per lane: 1, 2, 4, 8 (at most MAXD) while the whole chain keeps landing; the verify of
  // every live lane's [x, drafts] must fit one joint step
  std::vector<uint32_t> K(NL, 0);
  double dms_pre = 0;
  // DFlash2 lanes (DANKATTN_LANE_DF2, default on): a lane whose drafter ring holds every committed position drafts with
  // DFlash2 (its own ring and sampler, the shared drafter weights), the others with the MTP chain below. The drafts only
  // decide how many tokens a round yields: acceptance is the same seeded per-row rule, so a reply is the same tokens.
  static const bool DF2L = !(getenv("DANKATTN_LANE_DF2") && atoi(getenv("DANKATTN_LANE_DF2")) == 0);
  std::vector<bool> use2(NL, false);
  const uint32_t gam = has_df2 ? df2_block - 1u : 0u;
  // Above this cutoff, keep the batched MTP policy. Only one proposal per
  // lane fits at eight streams, even when all draft projections run together.
  static const uint32_t DF2_MAX = uint32_t(std::max(0, dankattn::env_i("DANKATTN_LANE_DF2_MAX", 4)));
  for (uint32_t k : live_k) use2[k] = DF2L && gam && NA <= DF2_MAX && lanes[k]->df2_lane_ok();
  for (uint32_t k : live_k) {
    uint32_t kk = std::min<uint32_t>(1u << std::min<uint32_t>(lanes[k]->spec_level, 3), MAXD);
    while (kk > 1 && uint64_t(NA) * (kk + 1) > VMAX) kk >>= 1;
    K[k] = kk;
  }
  if (!NA) return;
  if (uint64_t(NA) * 2 > VMAX) mtl::die("spec_lanes_round: too many lanes for one joint verify");
  // DF2 prefill only initializes its own ring. A handoff, plain interruption or
  // crossing the lane cutoff can leave no valid MTP seed. Verify the anchor
  // alone once. Its real (hidden, next token) pair starts a fresh suffix.
  for (uint32_t k : live_k) {
    Model& m = *lanes[k];
    if (!use2[k] && acc[k].empty() && (m.has_df2 ? lane_mtp_cold : !m.mtp_synced)) {
      m.mtp_lane_origin = m.pos;
      m.mtp_pos = 0;
      m.mtp_synced = !m.has_df2;
      m.mtp_boundary = {};
      K[k] = 0;
    }
  }
  const uint32_t cap = std::min(gam, VMAX / NA - 1u);
  static const bool fused = !(getenv("DANKATTN_DF2_FUSE") && atoi(getenv("DANKATTN_DF2_FUSE")) == 0);
  const bool batch = lane_df2_batch && drv.lane_df2_batch && fused && drv.df2_has_sel && NA > 1;
  const uint32_t width = batch ? cap : gam;
  auto draft = [&](Rec& rc, const std::vector<uint32_t>& keys) {
    if (batch && keys.size() > 1) {
      Df2Lane group[VMAX];
      for (size_t i = 0; i < keys.size(); i++) group[i] = {lanes[keys[i]], x[keys[i]]};
      drv.encode_df2_draft(rc, 0, width, nil, 0, {group, keys.size()});
    } else {
      for (uint32_t k : keys) lanes[k]->encode_df2_draft(rc, x[k], width);
    }
  };
  auto take = [&](const std::vector<uint32_t>& keys) {
    for (uint32_t k : keys) lanes[k]->df2_lane_take(x[k], width);
    // Diagnostic only. Re-run the original full, independent blocks on the
    // very same rings, even on anchors following a partial acceptance.
    static const bool check = getenv("DANKATTN_LANE_DF2_CHECK") && atoi(getenv("DANKATTN_LANE_DF2_CHECK"));
    if (!check || !batch || keys.size() < 2) return;
    std::vector<float> scores(keys.size() * width * 17);
    Rec ref;
    drv.begin(ref, nullptr);
    for (size_t i = 0; i < keys.size(); i++) {
      const uint32_t k = keys[i];
      memcpy(scores.data() + i * width * 17, lanes[k]->df2_sel_dbg.contents, width * 17 * sizeof(float));
      lanes[k]->encode_df2_draft(ref, x[k], gam);
    }
    drv.finish(ref, nullptr);
    for (size_t i = 0; i < keys.size(); i++) {
      const Model& m = *lanes[keys[i]];
      if (memcmp(m.df2_lane_d.data(), m.amax_i.contents, width * sizeof(uint32_t)) ||
          memcmp(scores.data() + i * width * 17, m.df2_sel_dbg.contents, width * 17 * sizeof(float)))
        mtl::die("DFlash2 joint draft differs from serial");
    }
    fprintf(stderr, "DFlash2 checked %zu lanes x %u proposals\n", keys.size(), width);
  };
  {  // Fresh anchors after prefill, handoff, forced tokens, or a larger share than last round.
    std::vector<uint32_t> fresh;
    for (uint32_t k : live_k) {
      const Model& m = *lanes[k];
      if (use2[k] && !(m.df2_lane_pos == m.pos && m.df2_lane_anchor == x[k] && m.df2_lane_d.size() >= width))
        fresh.push_back(k);
    }
    if (!fresh.empty()) {
      Rec rc;
      drv.begin(rc, nullptr);
      draft(rc, fresh);
      dms_pre = drv.finish(rc, nullptr);
      take(fresh);
    }
    // chain length: the lane's own scheduler over its selector probabilities, within its share of the joint verify
    for (uint32_t k : live_k)
      if (use2[k]) {
        K[k] = lanes[k]->df2_sched.choose(lanes[k]->df2_lane_p, cap);
      }
  }
  std::vector<std::vector<uint32_t>> d(NL);
  for (uint32_t k : live_k) {
    if (use2[k]) d[k].assign(lanes[k]->df2_lane_d.begin(), lanes[k]->df2_lane_d.begin() + K[k]);
    else d[k].assign(K[k], 0);
  }
  const size_t W = size_t(H) * HC;
  double dms = dms_pre;
  // each draft pass is one batched MTP step over the lanes that draft in it (mtp_lanes)
  static const bool SERIAL = getenv("DANKATTN_MTP_SERIAL") != nullptr;  // A/B: the lanes' MTP calls one by one
  auto draft_pass = [&](uint32_t j) {  // j = 0: accept calls, else chained single j
    std::vector<Model*> ml;
    std::vector<std::vector<uint32_t>> mt;
    std::vector<std::pair<id<MTLBuffer>, uint32_t>> ms;
    std::vector<id<MTLBuffer>> seed;
    std::vector<uint32_t> ran;
    for (uint32_t k : live_k) {
      if (use2[k] || j >= K[k] || (j == 0 && acc[k].empty())) continue;  // first round: the prefill drafted d[k][0]
      Model& m = *lanes[k];
      if (SERIAL) m.ensure_kv_cap(size_t(m.mtp_pos) + (j ? 1 : acc[k].size()));
      ml.push_back(&m);
      mt.push_back(j == 0 ? acc[k] : std::vector<uint32_t>{d[k][j - 1]});
      ms.push_back(j == 0 ? std::pair{drv.lane_h_tgt, m.acc_src0} : std::pair{m.seed_h_lane[k], 0u});
      seed.push_back(m.seed_h_lane[k]);
      ran.push_back(k);
    }
    if (ran.empty()) return;
    if (!SERIAL) {
      double ms_ = 0;
      auto o = drv.mtp_lanes(ml, mt, ms, seed, &ms_);
      dms += ms_;
      for (size_t i = 0; i < ran.size(); i++) d[ran[i]][j] = o[i];
      return;
    }
    Rec rc;
    drv.begin(rc, nullptr);
    for (size_t i = 0; i < ran.size(); i++) {
      Model& m = *ml[i];
      for (uint32_t r = 0; r < MAXM; r++) ((uint32_t*)m.nsel_mtp.contents)[r] = 0xFFFFFFFFu;
      const uint32_t Mk = uint32_t(mt[i].size());
      m.encode_mtp(rc, Mk, mt[i].data(), ms[i].first, ms[i].second, 1, -1, m.mtp_lane_origin);
      m.copy(rc, m.mtp_h, Mk - 1, seed[i], 0, 1, uint32_t(W));
    }
    dms += drv.finish(rc, nullptr);
    for (size_t i = 0; i < ran.size(); i++)
      d[ran[i]][j] = ((const uint32_t*)ml[i]->amax_i.contents)[mt[i].size() - 1];
  };
  for (uint32_t k : live_k)
    if (!use2[k] && K[k] && acc[k].empty()) d[k][0] = lanes[k]->seed;
  for (uint32_t j = 0; j < MAXD; j++) draft_pass(j);
  if (st) { st->draft_ms += dms; st->rounds++; }

  // ---- one joint verify: x then the lane's drafts
  std::vector<Model*> L;
  std::vector<std::vector<uint32_t>> tk;
  std::vector<uint32_t> row0(NL, 0);
  uint32_t M = 0;
  for (uint32_t k : live_k) {
    std::vector<uint32_t> t{x[k]};
    t.insert(t.end(), d[k].begin(), d[k].end());
    row0[k] = M;
    M += uint32_t(t.size());
    L.push_back(lanes[k]);
    tk.push_back(std::move(t));
  }
  double vms = 0;
  drv.forward_lanes(L, tk, 1, nullptr, &vms);
  if (st) { st->verify_ms += vms; st->rows += M; st->drafted += M - NA; }

  // ---- accept, commit, emit
  std::vector<uint32_t> g((const uint32_t*)drv.amax_i.contents, (const uint32_t*)drv.amax_i.contents + M);
  Rec rc_commit;  // every lane's commit in one command buffer
  drv.begin(rc_commit, nullptr);
  static const bool lane_overlap = dankattn::env_b("DANKATTN_LANE_COMMIT_OVL", true);
  drv.commit_overlap = lane_overlap;
  drv.gdn_commit_started = false;
  std::vector<Model*> c2_lanes;
  std::vector<uint32_t> c2_row0, c2_n, c2_k;
  uint32_t c2_tok = 0;
  for (size_t i = 0; i < live_k.size(); i++) {
    const uint32_t k = live_k[i];
    Model& m = *lanes[k];
    const auto& t = tk[i];
    uint32_t a = 0;
    // Tolerant acceptance, the same rule as generate_spec's (DANKATTN_TOL, greedy lanes only): a draft
    // that is not this lane's top token is still accepted when the lane's own verify logits score
    // it within TOL of the top. The lane's logits and amax_v are the rows of this round's verify,
    // which has already completed; the commit encoded below does not touch them.
    static const float TOL_L_ENV = getenv("DANKATTN_TOL") ? float(atof(getenv("DANKATTN_TOL"))) : 0.0f;
    const float TOL_L = m.tol_off ? 0.0f : TOL_L_ENV;
    const size_t NVL = drv.lm_head.N;
    auto lane_stop = [&](uint32_t t) { return t == m.eos || std::find(m.stop_ids.begin(), m.stop_ids.end(), t) != m.stop_ids.end(); };
    while (a < K[k]) {
      if (t[a + 1] == g[row0[k] + a]) { a++; continue; }
      if (TOL_L > 0.0f) {
        const uint32_t row = row0[k] + a, cand = t[a + 1];
        const float* lg = (const float*)drv.logits.contents + size_t(row) * NVL;
        const bool stop = lane_stop(cand) || lane_stop(g[row]);
        if (tol_ok(lg, NVL, g[row], cand, TOL_L, stop, m.temp, m.top_p, m.top_k, m.min_p)) {
          a++; if (st) st->tol_accepted++; continue;
        }
      }
      break;
    }
    uint32_t nt = g[row0[k] + a];
    if (cut && *cut) {
      std::vector<uint32_t> e(t.begin() + 1, t.begin() + 1 + a);
      e.push_back(nt);
      a = std::max<uint32_t>(1, std::min<uint32_t>((*cut)(k, e), a + 1)) - 1;
      nt = e[a];  // A tolerant draft at the cut can differ from the verify argmax.
    }
    // Only pay to maintain an idle drafter when it recently produced a draft.
    // Never charge a sustained wide batch that started on MTP.
    const bool track = !use2[k] && m.df2_lane_pos <= m.pos && m.pos - m.df2_lane_pos < lane_df2_keep &&
                       DF2L && m.df2_lane_ok();
    m.encode_commit_lane(rc_commit, drv, row0[k], a + 1);  // also appends x and the accepted drafts to history
    if (use2[k] || track) {
      c2_lanes.push_back(&m); c2_row0.push_back(row0[k]); c2_n.push_back(a + 1);
    }
    if (use2[k]) {
      c2_k.push_back(k);
      m.df2_sched.learn(m.df2_lane_p, K[k], a);
      m.df2_sched.observe(M, vms);
      c2_tok += a + 1;
      m.mtp_synced = false;
      acc[k].clear();
    } else {
      m.spec_level = (K[k] && a == K[k]) ? std::min<uint32_t>(m.spec_level + 1, 3) : 0;
      const uint32_t appended = K[k] ? K[k] - 1 : 0;
      uint32_t keep = 0;
      if (!dankattn::qwen_pf::rewind_mtp_pos(false, m.mtp_pos, appended, a, appended, keep))
        mtl::die("mtp_pos underflow");
      acc[k].assign(t.begin() + 1 + keep, t.begin() + 1 + a);
      acc[k].push_back(nt);
      m.acc_src0 = row0[k] + keep;
    }
    for (uint32_t r = 1; r <= a + 1 && live[k]; r++) {
      const uint32_t tok = r <= a ? t[r] : nt;
      out[k].push_back(tok);
      if (out[k].size() >= n || tok == m.eos) live[k] = false;
    }
    x[k] = nt;
    if (st) st->accepted += a;
  }
  // DFlash2 lanes: the rings take this round's rows, then each live lane drafts the next round from its new anchor,
  // in the same command buffer (one wait per round)
  std::vector<uint32_t> drafted;
  if (!c2_lanes.empty()) {
    drv.encode_df2_commit_lanes(rc_commit, c2_lanes, c2_row0, c2_n);
    for (uint32_t k : c2_k) if (live[k]) drafted.push_back(k);
    draft(rc_commit, drafted);
  }
  drv.commit_overlap = false;
  drv.gdn_commit_started = false;
  const double cms = drv.finish(rc_commit, nullptr);
  if (st) st->commit_ms += cms;
  take(drafted);
  static const bool trace = getenv("DANKATTN_LANE_TRACE") && atoi(getenv("DANKATTN_LANE_TRACE"));
  if (trace) fprintf(stderr, "lane_trace %u %u %zu %u %.6f %.6f %.6f\n", NA, M, c2_k.size(), c2_tok, dms, vms, cms);
  // value of a row: the round's tokens per ms (the joint verify's rows serve every lane)
  if (!c2_k.empty()) {  // an added row costs every lane's tokens: price it at the aggregate rate
    const double lamv = double(c2_tok) / std::max(1e-3, vms + cms);
    for (uint32_t k : c2_k) lanes[k]->df2_sched.lam = 0.95 * lanes[k]->df2_sched.lam + 0.05 * lamv;
  }
}

std::vector<std::vector<uint32_t>> Model::generate_spec_lanes(Model& drv, const std::vector<Model*>& lanes,
                                                             const std::vector<std::vector<uint32_t>>& prompts,
                                                             uint32_t n, SpecStats* st) {
  const uint32_t NL = uint32_t(lanes.size());
  if (!NL || prompts.size() != NL) mtl::die("generate_spec_lanes: lanes/prompts mismatch");
  if (!has_mtp) mtl::die("generate_spec_lanes: pack has no MTP head");
  if (NL > uint32_t(NSLOT) || NL * 2 > VMAX) mtl::die("generate_spec_lanes: at most VMAX/2 lanes");
  std::vector<std::vector<uint32_t>> out(NL), acc(NL);
  std::vector<uint32_t> x(NL, 0);
  std::vector<bool> live(NL, true);
  for (uint32_t k = 0; k < NL; k++) {
    // as generate() on a fresh slot: prefill with the MTP pass, whose last row drafts the first token
    Model& m = *lanes[k];
    m.reset();
    x[k] = m.feed(prompts[k], true, st);
    memcpy(m.seed_h_lane[k].contents, m.seed_h.contents, size_t(H) * HC * 4);
    m.spec_level = 0;
    out[k].push_back(x[k]);
    if (out[k].size() >= n || x[k] == m.eos) live[k] = false;
  }
  for (uint32_t guard = 0; guard < 1000000; guard++) {
    if (std::none_of(live.begin(), live.end(), [](bool b) { return b; })) break;
    spec_lanes_round(drv, lanes, x, acc, out, live, n, st);
  }
  for (auto* m : lanes) m->mtp_synced = false;
  return out;
}

std::vector<uint32_t> Model::generate_spec(const std::vector<uint32_t>& prompt, uint32_t n, SpecStats* st) {
  reset();
  std::vector<uint32_t> out;
  generate(prompt, n, true, [&](uint32_t t) { out.push_back(t); return true; }, st);
  return out;
}

void Model::copy_mtp_to_seed(uint32_t row) {
  memcpy(seed_h.contents, (const float*)mtp_h.contents + size_t(row) * H * HC, size_t(H) * HC * 4);
}

}  // namespace qwen
