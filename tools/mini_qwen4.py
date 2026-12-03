"""Small random Qwen4-family checkpoints (HF names, f32 safetensors) for exactness tests
before real Qwen4 weights exist. Like tools/mini_model.py, every linear weight is int codes
times an f16 scale with a +-qmax code in each group, so convert/pack.py reproduces it exactly
and the HF reference (tools/golden_hf.py) is the model the engine runs, up to activation
rounding.

  python tools/mini_qwen4.py VARIANT GATE OUT [--layers N] [--base CONFIG_OR_MANIFEST]

VARIANT  exp    qwen4_exp (Qwen3.8-Flash-Next) shapes from --base, MoE, no PLE
         moe    the same text config under model_type qwen4_moe
         dense  qwen4: transformers' Qwen4TextConfig defaults (H 2048, 32 GDN value heads,
                16 indexer heads, SwiGLU intermediate 12288), no MoE, no PLE
GATE     sigmoid | silu | unset   GDN output gate (output_gate_type); unset falls back to
         hidden_act (silu) in transformers, the case the engine used to get wrong
--layers  decoder layers (default 4: three GDN, one indexed attention)
--base    a Flash-Next config.json or pack manifest.json (exp/moe only)

exp/moe also get an MTP head (one attention layer + MoE), as tools/mini_model.py does;
dense gets none, since no dense Qwen4 MTP layout is published yet.
"""
import argparse, json, os
import numpy as np
import torch
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("variant", choices=["exp", "moe", "dense"])
ap.add_argument("gate", choices=["sigmoid", "silu", "unset"])
ap.add_argument("out")
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--base", default=os.path.expanduser("~/models/opus-v1/manifest.json"))
ap.add_argument("--experts", type=int, default=16)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
nl = args.layers
ROPE = {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
        "mrope_section": [11, 11, 10], "mrope_interleaved": True}

if args.variant == "dense":
    # transformers' Qwen4TextConfig defaults (merge commit e5f7ee3), written out so the
    # fixture does not change if those defaults do
    tc = dict(model_type="qwen4_text", vocab_size=248320, hidden_size=2048, num_attention_heads=16,
              num_key_value_heads=2, head_dim=256, hidden_act="silu", max_position_embeddings=32768,
              rms_norm_eps=1e-6, attention_bias=False, attention_dropout=0.0, tie_word_embeddings=False,
              linear_conv_kernel_dim=4, linear_key_head_dim=128, linear_value_head_dim=128,
              linear_num_key_heads=16, linear_num_value_heads=32, hc_count=4, hc_lowrank=320,
              indexer_n_heads=16, indexer_kv_heads=1, indexer_head_dim=256, indexer_budget=2048,
              indexer_compress_ratio=4, intermediate_size=12288, eos_token_id=248046, pad_token_id=248044,
              rope_parameters=dict(ROPE))
    top = "qwen4"
else:
    base = json.load(open(args.base))
    tc = dict(base["config"] if "config" in base and "tensors" in base else base.get("text_config", base))
    for k in ["mtp", "mtp_num_hidden_layers", "mtp_use_dedicated_embeddings", "mamba_ssm_dtype",
              "full_attention_interval", "dtype"]:
        tc.pop(k, None)
    tc["num_experts"] = args.experts
    tc["ple_layer_ids"] = []
    tc["model_type"] = "qwen4_exp_text" if args.variant == "exp" else "qwen4_moe_text"
    top = "qwen4_exp" if args.variant == "exp" else "qwen4_moe"
tc["num_hidden_layers"] = nl
# the real checkpoints name indexed layers "full_attention" (transformers maps it)
tc["layer_types"] = ["linear_attention" if (i + 1) % 4 else "full_attention" for i in range(nl)]
if args.gate == "unset":
    tc.pop("output_gate_type", None)
else:
    tc["output_gate_type"] = args.gate
cfg = {"model_type": top, "architectures": [{"qwen4": "Qwen4ForConditionalGeneration", "qwen4_moe": "Qwen4MoeForConditionalGeneration",
       "qwen4_exp": "Qwen4ExpForConditionalGeneration"}[top]], "text_config": tc, "tie_word_embeddings": False,
       "mini": {"variant": args.variant, "gate": args.gate, "seed": args.seed}}
json.dump(cfg, open(os.path.join(args.out, "config.json"), "w"), indent=1)

rng = np.random.default_rng(args.seed)
H, HC, R = tc["hidden_size"], tc["hc_count"], tc["hc_lowrank"]


def qweight(N, K, bits, gs, std, pow2=False):
    qmax = 7 if bits == 4 else 127
    q = rng.integers(-qmax, qmax + 1, size=(N, K // gs, gs))
    pos = rng.integers(0, gs, size=(N, K // gs))
    sign = np.where(rng.random((N, K // gs)) < 0.5, -1, 1)
    np.put_along_axis(q, pos[..., None], (sign * qmax)[..., None], -1)
    s = (std * np.sqrt(3) / qmax * (0.5 + rng.random((N, K // gs)))).astype(np.float16).astype(np.float32)
    if pow2:  # bf16-exact products (experts are loaded as bf16 by the converter)
        s = np.exp2(np.round(np.log2(s))).astype(np.float32)
    return torch.from_numpy((q * s[..., None]).reshape(N, K).astype(np.float32))


def vec(n, scale=0.1):
    return torch.from_numpy((rng.standard_normal(n) * scale).astype(np.float32))


T = {}
pre = "model.language_model."
T[pre + "embed_tokens.weight"] = torch.from_numpy(rng.standard_normal((tc["vocab_size"], H)).astype(np.float32)).bfloat16().float()


def hc(p, combine=True):
    T[p + "hc_norm.weight"] = vec(H * HC)
    T[p + "input_mix_weight_down.weight"] = qweight(R, H * HC, 8, 128, 0.02)
    T[p + "input_mix_weight_up.weight"] = qweight(H * HC, R, 8, 64, 0.05)
    if combine:
        T[p + "block_inject_weight.weight"] = qweight(HC, H * HC, 8, 128, 0.02)


nk, nv, dk, dv = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"], tc["linear_value_head_dim"]
nh, nkv, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
inh, ihd = tc["indexer_n_heads"], tc["indexer_head_dim"]


def attn(a):
    T[a + "q_proj.weight"] = qweight(nh * hd * 2, H, 8, 128, 0.03)
    T[a + "k_proj.weight"] = qweight(nkv * hd, H, 8, 128, 0.03)
    T[a + "v_proj.weight"] = qweight(nkv * hd, H, 8, 128, 0.03)
    T[a + "o_proj.weight"] = qweight(H, nh * hd, 8, 128, 0.02)
    T[a + "indexer.index_qk_proj.weight"] = qweight((inh + 1) * ihd, H, 8, 128, 0.03)
    for k, d in [("q_norm", hd), ("k_norm", hd), ("indexer.q_layernorm", ihd), ("indexer.k_layernorm", ihd)]:
        T[a + k + ".weight"] = vec(d)


def ffn(m):
    if args.variant == "dense":
        I = tc["intermediate_size"]
        T[m + "gate_proj.weight"] = qweight(I, H, 8, 128, 0.03)
        T[m + "up_proj.weight"] = qweight(I, H, 8, 128, 0.03)
        T[m + "down_proj.weight"] = qweight(H, I, 8, 128, 0.02)
        return
    E, I = tc["num_experts"], tc["moe_intermediate_size"]
    T[m + "gate.weight"] = qweight(E, H, 8, 128, 0.05)
    T[m + "shared_expert.gate_proj.weight"] = qweight(I, H, 8, 128, 0.03)
    T[m + "shared_expert.up_proj.weight"] = qweight(I, H, 8, 128, 0.03)
    T[m + "shared_expert.down_proj.weight"] = qweight(H, I, 8, 128, 0.03)
    T[m + "shared_expert_gate.weight"] = qweight(1, H, 8, 128, 0.03)
    T[m + "experts.gate_up_proj"] = torch.stack([qweight(2 * I, H, 4, 128, 0.03, True) for _ in range(E)])
    T[m + "experts.down_proj"] = torch.stack([qweight(H, I, 4, 128, 0.03, True) for _ in range(E)])


for L in range(nl):
    p = f"{pre}layers.{L}."
    hc(p + "attn_hyper_connection.")
    hc(p + "mlp_hyper_connection.")
    if tc["layer_types"][L] == "linear_attention":
        a = p + "linear_attn."
        T[a + "in_proj_qkv.weight"] = qweight(2 * nk * dk + nv * dv, H, 8, 128, 0.03)
        T[a + "in_proj_z.weight"] = qweight(nv * dv, H, 8, 128, 0.03)
        T[a + "in_proj_b.weight"] = qweight(nv, H, 8, 128, 0.03)
        T[a + "in_proj_a.weight"] = qweight(nv, H, 8, 128, 0.03)
        T[a + "out_proj.weight"] = qweight(H, nv * dv, 8, 128, 0.02)
        T[a + "conv1d.weight"] = torch.from_numpy((rng.standard_normal((2 * nk * dk + nv * dv, 1, 4)) * 0.3).astype(np.float32))
        T[a + "A_log"] = torch.from_numpy(np.log(rng.uniform(1, 16, nv)).astype(np.float32))
        T[a + "dt_bias"] = torch.ones(nv)
        T[a + "norm.weight"] = 1 + vec(dv)
    else:
        attn(p + "self_attn.")
    ffn(p + "mlp.")
hc(pre + "hyper_connection_mixer.", combine=False)
if args.variant != "dense":
    mp = "mtp.layers.0."
    hc(mp + "attn_hyper_connection.")
    hc(mp + "mlp_hyper_connection.")
    attn(mp + "self_attn.")
    ffn(mp + "mlp.")
    hc("mtp.hyper_connection_mixer.", combine=False)
    T["mtp.fc_embedding.weight"] = qweight(H, H, 8, 128, 0.03)
    T["mtp.fc_hidden.weight"] = qweight(H, H, 8, 128, 0.03)
    T["mtp.pre_fc_norm_embedding.weight"] = vec(H)
    T["mtp.pre_fc_norm_hidden.weight"] = vec(H * HC)
T["lm_head.weight"] = qweight(tc["vocab_size"], H, 8, 128, 0.02)
save_file({k: v.contiguous() for k, v in T.items()}, os.path.join(args.out, "model.safetensors"))
json.dump({"weight_map": {k: "model.safetensors" for k in T}}, open(os.path.join(args.out, "model.safetensors.index.json"), "w"))
print("wrote", len(T), "tensors to", args.out)
