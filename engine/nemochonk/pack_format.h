// NemoChonk pack v1. Little endian. All offsets absolute, 16-byte aligned.
// manifest.json: engine="nemochonk", format_version=1, n_blocks=40,
// n_layers_packed counts complete blocks. block_table[] uses mixer, mix_sub,
// ffn, ffn_sub (null for missing FFN). files[file] names the shard.
// overlays.{mtp,vision,mtp_lmhead,gdp_q8} are filenames or null. provenance.source_sha256 and
// pack_sha256 map basenames to hex digests. Each shard is self-describing.
#pragma once
#include <cstdint>
#include <string_view>

namespace nemochonk {
namespace pack {
constexpr char magic[] = "NEMOPK01";
constexpr uint32_t version = 1;
enum Bits : uint32_t { W8 = 8, BF16 = 16, F32 = 32, MXFP4 = 41, MXFP8 = 80,
                       HEAD_MXFP4 = 42, HEAD_NF4 = 43, HEAD_W4 = 44 };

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
// Standalone requires=["gdp_w8a16"] uses gdp_w8 at the canonical trunk
// names bNN.gdp.{wqkv,wo_gate,wo}, without BF16 or mm2 auxiliary data.
// It cannot be combined with a GDP overlay.
// Optional pack-gdp-q8-00.bin follows the trunk. Each packed GDP block
// contributes gdp_q8.bNN.gdp.{wqkv,wo_gate,wo} in that order, with
// row-major int8 and half scales (W8) or tiled MXFP8 codes, half scales
// and UE8M0. Drop gdp_q8. on binding.
struct GdpLayout {
    uint32_t bits, gs;
    bool exact_scales;
    constexpr bool matches(const TensorDesc& d, uint64_t off, uint64_t elements) const {
        const uint64_t groups = elements / gs;
        const uint64_t end = off + elements + 2 * groups;
        return d.bits == bits && d.gs == gs && d.off == off && d.bytes == elements &&
               d.soff == off + elements && d.sbytes == 2 * groups &&
               d.aux_off == (exact_scales ? end : 0) && d.aux_bytes == (exact_scales ? groups : 0);
    }
};
constexpr GdpLayout gdp_w8{W8, 64, false};
constexpr GdpLayout gdp_mxfp8{MXFP8, 32, true};

enum class GdpMode { Invalid, Bf16, Standalone, Overlay };
constexpr GdpMode gdp_mode(bool prime, std::string_view quant) {
    if (quant.empty()) return prime ? GdpMode::Standalone : GdpMode::Bf16;
    if (quant=="0" || quant=="bf16") return prime ? GdpMode::Invalid : GdpMode::Bf16;
    if (quant=="1" || quant=="auto" || quant=="w8")
        return prime ? GdpMode::Standalone : GdpMode::Overlay;
    if (!prime && quant=="mxfp8") return GdpMode::Overlay;
    return GdpMode::Invalid;
}

constexpr uint32_t shortlist_size(std::string_view mode) {
    if (mode=="16k" || mode=="union16k" || mode=="shortlist16k") return 16384;
    if (mode=="32k" || mode=="union32k" || mode=="shortlist32k") return 32768;
    if (mode=="64k" || mode=="union64k" || mode=="shortlist64k") return 65536;
    return 0;
}
//
// Optional pack-mtp-lmhead-00.bin contains only mtp.output_q4 [VOCAB,D].
// HEAD_* are row-major, never mm2. off: even K low nibble, odd high.
// soff: one scale per 32 consecutive values (UE8M0 for E2M1, else half).
// NF4 indexes server/nemochonk_pack.py:NF4. W4 decodes as (code-8)*scale.
// HEAD_MXFP4, HEAD_NF4 and HEAD_W4 select the q4, nf4 and w4 kernels respectively.
// Buffers 0..4: float4 x, uint4 codes, uchar/half scales, NcWinner/NcPair
// partials, NcBf16Args{VOCAB,D,1,1}. VOCAB/16 groups of 128 threads.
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
