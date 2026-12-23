#ifndef NEMOCHONK_DSA_ARGS_H
#define NEMOCHONK_DSA_ARGS_H
#ifdef __METAL_VERSION__
typedef uint nc_u32;
#else
#include <cstdint>
using nc_u32 = uint32_t;
#endif

// Contiguous chunks, p0 = absolute cache position of local row 0. All
// activations, partials and scales are row-major float32 unless specified.
// Dispatch counts below are threadgroups, with threads per group after '/'.
// Bind buffers in listed order, followed by the indicated constant struct.
struct NcNormArgs { nc_u32 width; };  // 3072 Q or 128 K (round result to BF16)
struct NcDsaArgs { nc_u32 p0, fp8; }; // fp8=1 trunk, 0 MTP
enum { NC_IDX_SG = 4, NC_IDX_BQ = 4 * NC_IDX_SG, NC_IDX_BK = 32, NC_IDX_KPANELS = 4,
       NC_IDX_TILE_K = NC_IDX_BK * NC_IDX_KPANELS, NC_IDX_ITEMS = 8,
       NC_PAGE_SHIFT = 8, NC_PAGE_SIZE = 1u << NC_PAGE_SHIFT,
       NC_PAGE_MASK = NC_PAGE_SIZE - 1u, NC_MAX_PAGES = 4096u };
struct NcIndexArgs {
  nc_u32 p0, first, stride, width, rows, parts; // first = local query offset of this slab
};
// Per-lane descriptor for batched AR/MTP DSA decode (1-2 rows per lane, B <= 16).
struct NcLaneDsa {
  nc_u32 pos;      // logical position before storing this lane's token
  nc_u32 lane_id;  // logical lane index (0..15) into page_table[lane_id * NC_MAX_PAGES]
};
struct NcDsaLanesArgs {
  nc_u32 B, fp8, stride, width, parts, pad;
  NcLaneDsa lanes[16];
};
struct NcVitArgs { nc_u32 rows, cols; }; // patch grid
struct NcLinearArgs { nc_u32 M, N, K; };

#ifndef __METAL_VERSION__
static_assert(sizeof(NcDsaArgs)==8 && sizeof(NcIndexArgs)==24 && sizeof(NcNormArgs)==4);
static_assert(sizeof(NcLaneDsa)==8 && sizeof(NcDsaLanesArgs)==24 + 16*8);
static_assert(sizeof(NcVitArgs)==8 && sizeof(NcLinearArgs)==12);
constexpr unsigned NC_ASPLIT = 16, NC_TOPK = 2048;
constexpr unsigned NC_PART_FLOATS = 16 * NC_ASPLIT * 258; // per query
// nc_layernorm_f32 M/128: x, BF16 w,b, y, NcNormArgs
// nc_idx_key_store M/32: ki,ki8,ks,NcDsaArgs (no query needed)
// nc_idx_fp8_quant_store M/32: qi,ki,qi8,ki8,qs,ks,NcDsaArgs
//   Q [M,4,128], K input [M,128], K cache [cap,128], scales per 128.
// nc_kv_store_fp8 (M,4)/32: k,v,K,V,Kscale,Vscale,NcDsaArgs
// nc_kv_store_bf16 M/256: k,v,K,V,NcDsaArgs. K,V [cap,256].
// Index bindings: qi8,ki8,qs,ks,wi,selected,scratch,NcIndexArgs
//   selected uint32[M,2048], scratch uint32[R,stride], width >= p0+first+R.
//   stride = 2*width + 3 + 257*parts (scores, half-width scores and IDs, metadata).
//   nc_idx_scores (ceil(width/128),ceil(R/16))/128 or nc_idx_scores_small (ceil(width/128) for one row, ceil(width/32) otherwise)/256
//   nc_idx_hist (parts,R)/256, nc_idx_cut R/256, nc_idx_compact (parts,R)/256
//   nc_idx_score_topk2048 R/(1024 or 256)
// nc_dsa_decode (M,8,16)/256 or nc_dsa_prefill M/128:
//   q,K,V,Kscale,Vscale,selected,dst,NcDsaArgs (dummy scales for BF16).
//   q and final out [M,16,256]. Decode dst is partials [M,16,16,258].
// nc_dsa_merge (M,16)/256: partials,MXFP8 QDQ BF16 fragments (K=4096).
#endif
#endif
