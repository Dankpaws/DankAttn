"""Pack RadixArk/Qwen4-35B-A3B-Dflash2 as a standalone overlay (pack-df2-00.bin + dflash2_manifest.json)
inside an existing DankAttn Qwen4 pack directory (coexists with native MTP head).

Usage:
  python3 convert/pack_dflash2.py /path/to/Qwen4-35B-A3B-Dflash2 /path/to/pack-w4g64-cal-dh
"""
import argparse
import json
import os
import sys
import time
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack as P  # noqa: E402
from tools.check_pack import check
from tools.pack_install import conversion

torch.set_grad_enabled(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="Qwen4-35B-A3B-Dflash2 checkpoint dir (config.json + model.safetensors)")
    ap.add_argument("out", help="DankAttn pack dir to write pack-df2-00.bin + dflash2_manifest.json into")
    ap.add_argument("--bits", type=int, default=4, choices=[4, 8], help="Main projection bits (fc/qkv/o/mlp, default 4)")
    ap.add_argument("--gs", type=int, default=64, choices=[64, 128], help="Main projection group size (default 64)")
    ap.add_argument("--with-selector", action="store_true", help="Also pack candidate_selector codebooks (+254 MB bf16)")
    args = ap.parse_args()

    t0 = time.time()
    with open(os.path.join(args.src, "config.json")) as config:
        cfg = json.load(config)
    dc = cfg["dflash_config"]

    def validate(stage):
        check(stage)
        check(stage, "dflash2_manifest.json")

    with conversion(args.out, validate) as stage:
        with open(os.path.join(args.out, "manifest.json")) as f:
            target = json.load(f)
            v_valid = int(target["config"]["vocab_size"])
            if (target.get("format") != "opus-pack-v0" or v_valid <= 0
                    or cfg["hidden_size"] != target["config"]["hidden_size"]
                    or cfg.get("vocab_size", v_valid) < v_valid):
                raise ValueError("DFlash2 incompatible with target trunk")
        W = P.Writer(stage, max_file=8 << 30)
        try:
            write_overlay(args, cfg, dc, v_valid, W)
        finally:
            W.close()
        mb = sum((stage / name).stat().st_size for name in W.files) / 1e6
    print(f"Packed Qwen4 DFlash2 overlay: {mb:.1f} MB ({W.files}) in {time.time() - t0:.1f}s", flush=True)


def write_overlay(args, cfg, dc, v_valid, W):

    def _open_df2():
        if W.cur:
            W.cur.close()
        name = f"pack-df2-{len(W.files):02d}.bin"
        W.files.append(name)
        W.cur = open(os.path.join(W.out, name), "xb")
        W.size = 0

    W._open = _open_df2

    def raw_f32(name, t):
        W.raw(name, t.float().contiguous().numpy(), dtype="f32")

    def raw_bf16(name, t):
        W.raw(name, t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy(), dtype="bf16")

    st_path = os.path.join(args.src, "model.safetensors")
    with safe_open(st_path, framework="pt", device="cpu") as f:
        if args.with_selector:
            projection = "candidate_selector.hidden_projection.weight"
            pred = "candidate_selector.predecessor_codebook"
            succ = "candidate_selector.successor_codebook"
            missing = {projection, pred, succ}.difference(f.keys())
            if missing:
                raise ValueError(f"--with-selector: missing required tensors: {', '.join(sorted(missing))}")
            if dc.get("selector_rank", 256) != 256 or dc.get("selector_top_k", 16) != 16:
                raise ValueError("selector requires rank 256 and top-k 16")
            if f.get_slice(projection).get_shape() != [256, cfg["hidden_size"]]:
                raise ValueError(f"invalid selector projection: {projection}")
            for key in (pred, succ):
                shape = f.get_slice(key).get_shape()
                if len(shape) != 2 or shape[0] < v_valid or shape[1] != 256:
                    raise ValueError(f"{key}: expected at least {v_valid} rows and 256 channels")
        W.linear("df2.fc", f.get_tensor("fc.weight").float(), args.bits, args.gs)
        raw_f32("df2.hidden_norm", f.get_tensor("hidden_norm.weight"))
        raw_f32("df2.norm", f.get_tensor("norm.weight"))

        for l in range(cfg["num_hidden_layers"]):
            p = f"layers.{l}"
            dp = f"df2.L{l}"
            raw_f32(f"{dp}.attn_norm", f.get_tensor(f"{p}.input_layernorm.weight"))
            raw_f32(f"{dp}.mlp_norm", f.get_tensor(f"{p}.post_attention_layernorm.weight"))
            raw_f32(f"{dp}.q_norm", f.get_tensor(f"{p}.self_attn.q_norm.weight"))
            raw_f32(f"{dp}.k_norm", f.get_tensor(f"{p}.self_attn.k_norm.weight"))

            q = f.get_tensor(f"{p}.self_attn.q_proj.weight").float()
            k = f.get_tensor(f"{p}.self_attn.k_proj.weight").float()
            v = f.get_tensor(f"{p}.self_attn.v_proj.weight").float()
            W.linear(f"{dp}.attn.qkv", torch.cat([q, k, v], dim=0), args.bits, args.gs)
            W.linear(f"{dp}.attn.kv", torch.cat([k, v], dim=0), 8, 128)
            W.linear(f"{dp}.attn.o", f.get_tensor(f"{p}.self_attn.o_proj.weight").float(), args.bits, args.gs)

            raw_f32(f"{dp}.attn_conv.base", f.get_tensor(f"{p}.attention_conv.base_kernel"))
            W.linear(f"{dp}.attn_conv.kproj", f.get_tensor(f"{p}.attention_conv.kernel_projection.weight").float(), 8, 128)

            g = f.get_tensor(f"{p}.mlp.gate_proj.weight").float()
            u = f.get_tensor(f"{p}.mlp.up_proj.weight").float()
            gu = torch.cat([g, u], dim=0)[P.gu_rows(g.shape[0])]
            W.linear(f"{dp}.mlp.gu", gu, args.bits, args.gs)
            W.linear(f"{dp}.mlp.dn", f.get_tensor(f"{p}.mlp.down_proj.weight").float(), args.bits, args.gs)

            raw_f32(f"{dp}.mlp_conv.base", f.get_tensor(f"{p}.mlp_conv.base_kernel"))
            W.linear(f"{dp}.mlp_conv.kproj", f.get_tensor(f"{p}.mlp_conv.kernel_projection.weight").float(), 8, 128)

        if args.with_selector:
            W.linear("df2.sel.hproj", f.get_tensor(projection).float(), 8, 128)
            raw_bf16("df2.sel.pred_cb", f.get_tensor(pred)[:v_valid])
            raw_bf16("df2.sel.succ_cb", f.get_tensor(succ)[:v_valid])

    rp = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    man = {
        "format": "dankattn-qwen4-dflash2-v1",
        "dflash2_config": {
            "num_hidden_layers": cfg["num_hidden_layers"],
            "hidden_size": cfg["hidden_size"],
            "intermediate_size": cfg["intermediate_size"],
            "num_attention_heads": cfg["num_attention_heads"],
            "num_key_value_heads": cfg["num_key_value_heads"],
            "head_dim": cfg["head_dim"],
            "sliding_window": cfg["sliding_window"],
            "rope_theta": rp.get("rope_theta", cfg.get("rope_theta", 10000000.0)),
            "rms_norm_eps": cfg.get("rms_norm_eps", 1e-6),
            "block_size": dc["block_size"],
            "mask_token_id": dc["mask_token_id"],
            "conv_kernel_size": dc["conv_kernel_size"],
            "conv_group_size": dc["conv_group_size"],
            "selector_rank": dc.get("selector_rank", 256),
            "selector_top_k": dc.get("selector_top_k", 16),
            "final_logit_softcapping": dc.get("final_logit_softcapping"),
            "target_layer_ids": dc["target_layer_ids"],
            "has_selector": all(k in W.tensors for k in ("df2.sel.hproj", "df2.sel.pred_cb", "df2.sel.succ_cb")),
        },
        "vocab_valid": v_valid,
        "files": W.files,
        "tensors": W.tensors,
    }
    with open(W.out / "dflash2_manifest.json", "w") as f:
        json.dump(man, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
