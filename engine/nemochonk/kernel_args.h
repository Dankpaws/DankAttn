// NemoChonk dispatch ABI. Compile with MTLMathModeSafe and precise functions.
// Row-major FP32 activations (including mm2 outputs), FP32 streams, BF16 weights,
// FP32 logits/biases. Frag outputs require round_up(M,16) rows. For mm2 use
// fixed K partitions across M, red=1 then red=2 separated by a buffer barrier.
#ifndef DANKATTN_NEMOCHONK_KERNEL_ARGS_H
#define DANKATTN_NEMOCHONK_KERNEL_ARGS_H
#ifdef __METAL_VERSION__
typedef uint NcUint;
#else
#include <cstdint>
using NcUint = std::uint32_t;
#endif

// Buffer order below. Launch exact grids. TG sizes are fixed across M.
// nc_bf16_verify_five and nc_mxfp8_mm_five use the respective verify
// layouts below with M=5 and exactly one threadgroup along the row axis.
// nc_bf16_mm (M=1) or nc_bf16_verify (M>1), K divisible by 256.
// (x, w:bf16, y, args) (N/4,ceil(M/4)) groups of 128.
// x is already rounded to BF16. fp32 keeps the accumulator without a BF16 store rounding.
// nc_w8_prefill stores BF16 directly when fp32 is zero (wqkv and wo_gate).
struct NcBf16Args {
  NcUint N, K, M, fp32;
};

// nc_mxfp8_mm(frag:bf16, w:uint4, scales:u8, y, args)
// (N/16,ceil(M/4)) groups of 128. N and K are multiples of 32.
struct NcMxArgs {
  NcUint N, K, M;
};

// nc_embed_repeat(ids:u32, table:bf16, streams)  threads (3072,M)
// nc_wide_read_rmsnorm(streams, read, norm, out)  M groups of 256
// nc_wide_read_rmsnorm_frag(streams, read, norm, out, frag:bf16)  same grid
// nc_wide_read_rmsnorm_mxfp8(streams, read, norm, out, frag:bf16, keep_x:uint)  same grid
// nc_wide_write_read_rmsnorm[_frag|_mxfp8](streams, read, norm, out, update,
//   shared, write, retention, [frag:bf16,] flags:uint2)  M groups of 256
// flags = (add shared, keep out when emitting frag).
// nc_wide_write_read_moe(streams, read, norm, out, update, shared, write, retention,
//   frag:bf16, short_read, short_norm, shortcut, flags:uint2) M groups of 256
// flags = (add shared, emit MX fragment). Both outputs are FP32 rows.
// nc_wide_write_read_moe_pf uses the same bindings with two BF16
// fragments at 8 and 11. flags.y also emits row-major x for the indexer.
// nc_raw_gdp_pf(frag:bf16, decay:bf16, beta:bf16, yd, yb, M:uint)
// (3,ceil(M/64)) groups of 128. K=3072, N=24+72.
// nc_raw_pf(x, w:bf16, y, args)  (ceil(N/24),ceil(M/32)) groups of 128, K=3072, N divisible by 4
struct NcRawArgs {
  NcUint N, M;
};

// ReLU _pf variants, nc_mxfp8_quant_act_pf and nc_frag_pf (x, frag:bf16, args)
// (K/32,ceil(rows/16)) groups of 64. rows includes expert expansion.
struct NcFragArgs {
  NcUint K, rows;
};
// nc_relu2_mxfp8_frag(x, frag:bf16, K:u32)  (K/128,M) groups of 128
// nc_mxfp8_quant_act(x, bytes:u8, scales:f16, qdq:bf16, args)
//   (ceil(K/128),M) groups of 128. K divisible by 32. Always bind all outputs.
//   Scale exponent saturates at the f16 limits [-24,15]. Zero blocks use 1.
struct NcQuantArgs {
  NcUint K, frag;  // 0 row-major, 1 frag_off, 2 expert ReLU followed by frag_off
};

// nc_moe_router_scores(shortcut, gate:bf16, logits[M,512]) (512,M) groups of 32.
// nc_moe_router_top10_single(logits, biases, weights, slots) M=1, one group of 32.
// nc_moe_router_top10_plan(logits, biases, weights, slots, roff, rcnt, rlist, cidx, wtile, ind, args)
//   One group of 512 for M=2..16. M=2..4 skips wtile only.
// Prefill uses mmp logits followed by two dispatches:
// nc_moe_router_top10(logits, biases, ids:u32, weights) M groups of 512
// nc_moe_plan_lists(ids, slots, nslots, roff, rcnt, rlist, cidx, args, wtile, ind)
//   One group of 512. All buffers uint. slots/roff/rcnt[512], nslots[1],
//   rlist/cidx/wtile[M*10], ind[6] (two dispatches at byte offsets 0,12).
//   mmpg rm=1, ldx=0 for W1, ldx=2 for W2. Use the same tile_rows for both.
// Both combine and ogate write FP32 rows for decode or BF16 fragments when packed.
// nc_moe_combine_rmsnorm(experts[M*10,768], cidx, weights, norm, out, flags:uint2)
//   M groups of 256. flags = (packed, direct rank order). Only M=1 bypasses cidx.
// nc_mtp_concat_norm_mxfp8(table:bf16, h, norm_e, norm_h, frag:bf16, ids:u32)
//   (2,M) groups of 256. Gather table[ids[m]] during normalization.
// nc_bf16_lmhead_argmax(x, w:bf16, partials, args) VOCAB/16 groups of 128.
// nc_argmax_final(partials, token) one group of 256.
// nc_argmax_logits(logits, partials) (256,M) groups of 256.
// nc_argmax_logits_final(partials, tokens) M groups of 256.
enum : NcUint { NC_LM_PARTS = 262144 / 16, NC_LOGIT_PARTS = 256 };
// Compact active draft rows, then scatter their winners into packed lane spans.
struct NcDraftBatch {
  NcUint count, indexed, N, K;
  NcUint src[4], dst[4];
};
struct NcWinner { NcUint key, token; };

// Order IEEE float bits as unsigned integers, including subnormals. Both
// zeros tie. A sequential max_element ignores NaNs except at token zero.
static inline NcWinner nc_candidate(NcUint bits, NcUint token) {
  NcUint mag = bits & 0x7fffffffu;
  if (mag > 0x7f800000u) return {token == 0 ? 0xffffffffu : 0u, token};
  if (!mag) bits = 0;
  return {bits & 0x80000000u ? ~bits : bits ^ 0x80000000u, token};
}
static inline NcWinner nc_best(NcWinner a, NcWinner b) {
  return b.key > a.key || (b.key == a.key && b.token < a.token) ? b : a;
}

// nc_fourth_gate(margins, gate) one thread per possible indirect dispatch.
// Metal reads three packed uints per grid (uint3 would have a 16-byte stride).
enum : NcUint { NC_FOURTH_GRIDS = 64 };
struct NcGrid { NcUint x, y, z; };
struct NcFourthGate {
  NcGrid indirect[NC_FOURTH_GRIDS], requested[NC_FOURTH_GRIDS];
  NcUint count, threshold, drafted;
};

// The threshold is positive. Compare FP32 bits to preserve subnormals and
// reject negative values, infinities and NaNs even under flush-to-zero.
static inline bool nc_margin_passes(NcUint gap, NcUint threshold) {
  return gap >= threshold && gap < 0x7f800000u;
}

// Disjoint partitions. Equal maxima give a zero margin, even across tiles.
struct NcPair { NcWinner first; NcUint second; };
static inline NcPair nc_merge_pair(NcPair a, NcPair b) {
  NcUint loser = a.first.key < b.first.key ? a.first.key : b.first.key;
  NcUint second = a.second > b.second ? a.second : b.second;
  return {nc_best(a.first,b.first), loser > second ? loser : second};
}
static inline NcUint nc_score_bits(NcUint key) {
  return key & 0x80000000u ? key ^ 0x80000000u : ~key;
}

// nc_mxfp4_moe_single(w, scales, frag, y, slots, args) M=1 direct (N/32,10) groups of 128.
// nc_mxfp4_moe_mm(w, scales, frag, y, slots, roff, rcnt, rlist, wtile, args)
//   (N/32, sum ceil(rcnt/4)) indirect groups of 128, tile_rows=4.
// W2 (down=1) writes row-major FP32. W1 (down=0) uses the _relu_frag
// variants with identical bindings and writes compact BF16 fragments to y.
struct NcMx4Args {
  NcUint N, K, down, M;
};

struct NcPlanArgs {
  NcUint M, topk, E, tile_rows, gx_gu, gx_dn;  // topk=10, E=512
};

// One contiguous sequence per dispatch. Zero both histories on slot reset.
// nc_gdp_conv_silu_gates(raw, conv:bf16, ring, mixed, decay, beta_logits,
//   A_log, dt_bias, g, beta, input, args)  16896/128 + M groups of 32.
//   For M=1 pass BF16 decay/beta weights instead of logits and launch 96 gate groups.
// nc_gdp_decode_step_ogate(mixed, g, beta, state, gate, norm:bf16, out, args)
//   24 groups of 1024. M <= NC_GDP_MAXM, out[M,1536] rounded to BF16 in FP32.
// nc_gdp_conv_silu(raw, conv:bf16, ring[slots,3,16896], mixed, args)
//   16896 threads. raw/mixed [M,16896], Q|K|V. ring indexed by position % 3.
// Both tiled convolutions use NcGdpConvArgs. raw is BF16 for large W8 batches.
// nc_gdp_conv_silu_pf (same buffers) (16896/128,ceil(M/16)) groups of 32.
// nc_gdp_conv_silu_gates_pf(raw, conv:bf16, ring, mixed:bf16, decay,
//   beta_logits, A_log, dt_bias, gates, args) (16896/128+16,ceil(M/16))
//   groups of 32. Q,K normalized. gates[M,24,4] = exp(g), beta0..2.
// nc_gdp_prefill_chunk(mixed:bf16, gates, state, o, args) (24,8) groups of 128.
//   o is BF16 for M > NC_GDP_MAXM, otherwise FP32.
// nc_gdp_prep_gates(mixed, decay, beta_logits, A_log, dt_bias, g, beta, args)
//   (24,M) groups of 128. Normalizes Q,K in place. g[M,24], beta[M,24,3].
// nc_gdp_decode_step / nc_gdp_prefill_chunk_db(mixed, g, beta, state, o, args)
//   (24,16) groups of 128.
//   state[slots,24,64,128], o[M,1536].
// nc_gdp_ogate_norm(o, gate, norm, out, NcGdpNormArgs) (24,M) groups of 32.
enum : NcUint { NC_CONV_TILE = 16, NC_GDP_MAXM = 16, NC_GDP_PREFIXES = 4 };
// Long verification borrows the unused prefill tail of mixed after MAXM
// FP32 rows. Only proper prefixes beyond the last snapshot need records.
// BF16 raw and normalized keys are already rounded. The FP32 residual
// multipliers are the exact operands of the three sequential FMAs.
enum : NcUint {
  NC_GDP_TAPE_ROWS = NC_GDP_MAXM - 1 - NC_GDP_PREFIXES,
  NC_GDP_TAPE_OFFSET = NC_GDP_MAXM * 16896  // floats
};
#ifdef __METAL_VERSION__
typedef bfloat NcTapeBf;
#else
using NcTapeBf = std::uint16_t;
#endif
struct NcGdpTapeRow {
  NcTapeBf raw[16896];
  NcTapeBf key[72][128];
  float error[72][64];
  float scale[24];
};
static inline NcUint nc_gdp_tape_index(NcUint layer, NcUint t) {
  return layer * NC_GDP_TAPE_ROWS + (t - NC_GDP_PREFIXES);
}

// nc_gdp_replay_tape(mixed, state, ring, args) (96+99,layers) groups
// of 128. M is keep, slot is the fourth prefix base, pos is verify start.
struct NcGdpArgs {
  NcUint M, slot, pos, dst;  // read slot, absolute start position, write slot
  NcUint prefix_stride;      // layers per bank, zero disables prefix stores
};

struct NcGdpConvArgs {
  NcGdpArgs seq;
  NcUint raw_bf16;
};
struct NcGdpNormArgs {
  NcUint packed, readout_bf16, gate_bf16;
};

// Per-lane GDP descriptor. Verification packs 1..5 rows per lane.
struct NcLaneGdp {
  NcUint read_slot;   // base GDP bank offset (multiple of ng)
  NcUint write_slot;  // dst GDP bank offset (multiple of ng)
  NcUint pos;         // absolute token position for this lane
  NcUint row, width;
  NcUint extra[3]; // GDP destinations for prefixes 3..5
};
struct NcGdpLanesArgs {
  NcUint B;           // active lanes (1..NC_GDP_MAXM)
  NcUint cache;       // GDP layer index within bank (0..ng-1)
  NcUint max_width, pad;
  NcLaneGdp lanes[NC_GDP_MAXM];
};

// The saved bank precedes dst. Nonfinal prefixes follow dst, wrapping
// at most once and preserving the layer offset within the bank.
static inline NcUint nc_gdp_prefix_slot(NcUint dst, NcUint stride, NcUint keep) {
  const NcUint end = (2 + NC_GDP_PREFIXES) * stride;
  const NcUint slot = dst + keep * stride;
  return slot < end ? slot : slot - end;
}

struct NcLoraArgs {
  NcUint N, K, M, R, row_mask;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(NcBf16Args) == 16);
static_assert(sizeof(NcMxArgs) == 12);
static_assert(sizeof(NcQuantArgs) == 8);
static_assert(sizeof(NcMx4Args) == 16);
static_assert(sizeof(NcPlanArgs) == 24);
static_assert(sizeof(NcGdpArgs) == 20);
static_assert(sizeof(NcGdpConvArgs) == 24);
static_assert(sizeof(NcGdpNormArgs) == 12);
static_assert(sizeof(NcLaneGdp) == 32);
static_assert(sizeof(NcGdpLanesArgs) == 16 + NC_GDP_MAXM * 32);
static_assert(sizeof(NcLoraArgs) == 20);
#endif
#endif
