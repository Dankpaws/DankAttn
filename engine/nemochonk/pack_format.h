// NemoChonk pack v1. Little endian. All offsets absolute, 16-byte aligned.
// manifest.json: engine="nemochonk", format_version=1, n_blocks=40,
// n_layers_packed counts complete blocks. block_table[] uses mixer, mix_sub,
// ffn, ffn_sub (null for missing FFN). files[file] names the shard.
// overlays.{mtp,vision} are filenames or null. provenance.source_sha256 and
// pack_sha256 map basenames to hex digests. Each shard is self-describing.
#pragma once
#include <cstdint>

namespace nemochonk {
namespace pack {
constexpr char magic[] = "NEMOPK01";
constexpr uint32_t version = 1;
enum Bits : uint32_t { BF16 = 16, F32 = 32, MXFP4 = 41, MXFP8 = 80 };

struct Header {
    char magic[8];
    uint32_t format_version, tensor_count;
    uint64_t table_offset, file_bytes; // TensorDesc[tensor_count] at table_offset
};

struct TensorDesc {
    char name[64]; // NUL-terminated ASCII
    uint32_t bits, gs, rank, experts;
    uint32_t shape[4]; // logical, zero-padded on right. Experts: [E,N,K]
    uint64_t off, bytes, soff, sbytes, aux_off, aux_bytes;
};
static_assert(sizeof(Header) == 32 && sizeof(TensorDesc) == 144, "pack v1 ABI");

// JSON tensors[] mirrors TensorDesc (rank implicit), plus file/sfile indices,
// N, K, dtype, kind, source and aux_dtype. Absent byte ranges have offset 0.
// MXFP4/8: off = mm2 register codes [E,N/32,K/32,lane,16 or 32 bytes].
// Each MXFP4 word stores lane elements 0..3 low, 4..7 high. Both formats
// use soff = half scales [E,N/32,K/32,32]. aux_off = exact UE8M0 in the
// same order. Decode as float bits uint32_t(e)<<23. Half underflows on
// this model. Use aux_off for reference precision.
// BF16/F32: off = exact row-major data. For aligned BF16 projections with
// aux_bytes != 0, aux_off = mm2 WBITS=16 register-direct FP16 (lossy).
// Never bind row-major BF16 to stock mm2, which uses as_type<half4>.
// GDP wqkv and qkv_conv concatenate Q,K,V rows. patch_conv is [N,C,H,W].
//
// Canonical names. Prefix block suffixes with b%02u. (00..39).
constexpr const char* globals[] = {"embed.weight", "final.read_logit", "final.norm", "output.weight"};
constexpr const char* residual[] = {
    "attn_read_logit", "attn_norm", "attn_write_logit", "attn_ret_logit",
    "ffn_read_logit", "ffn_norm", "ffn_write_logit", "ffn_ret_logit"};
constexpr const char* gdp[] = {
    "gdp.wqkv", "gdp.wo_gate", "gdp.w_decay", "gdp.w_beta", "gdp.qkv_conv",
    "gdp.a_log", "gdp.dt_bias", "gdp.o_norm", "gdp.wo"};
constexpr const char* dense[] = {"dense.w1", "dense.w2"};
constexpr const char* shortcut[] = {"moe.short_read_logit", "moe.short_norm"};
// Also used with prefix mtp.
constexpr const char* mqa[] = {
    "mqa.wq", "mqa.wk", "mqa.wv", "mqa.wo", "idx.q_in_norm_w", "idx.q_in_norm_b",
    "idx.wq_b", "idx.wk", "idx.k_norm_w", "idx.k_norm_b", "idx.weights_proj"};
constexpr const char* moe[] = {
    "moe.gate", "moe.router_biases", "moe.down_proj", "moe.up_proj", "moe.expert_norm",
    "moe.shared_w1", "moe.shared_w2", "moe.experts_w1", "moe.experts_w2"};
constexpr const char* mtp[] = {
    "mtp.norm_e", "mtp.norm_h", "mtp.linear", "mtp.attn_norm", "mtp.short_norm",
    "mtp.ffn_norm", "mtp.out_norm"};
constexpr const char* vision[] = {
    "vit.patch_conv", "vit.ln_pre", "vit.pre_proj_norm", "vit.merging_layer", "vit.w_in", "vit.w_out"};
// Prefix with vit.l%02u. (00..29).
constexpr const char* vision_layer[] = {
    "attn_norm", "wq", "wk", "wv", "wo", "ffn_norm", "w1", "w3", "w2"};
} // namespace pack
} // namespace nemochonk
