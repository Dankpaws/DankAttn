"""Qwen4 (qwen4_moe / qwen4_exp) vision tower -> standalone DankAttn vision sub-pack.

  python3 convert/pack_vision.py <bf16 ckpt> <pack>/vision

The engine loads <pack>/vision/manifest.json when it exists (a symlink works), so one vision
sub-pack serves every text pack of the same checkpoint and the text pack itself is never touched.

Env: QWEN4_VIT_BITS (8), QWEN4_VIT_GS (64; g128 measured a 0.963-cosine outlier token, g64 0.996).

Layout (W = register-direct mm2/mmp weight, R = raw). Patch order everywhere is the HF
processor's: merge windows (t, h/2, w/2, 2, 2) outermost, so the merger reads 4 consecutive rows.
  V.patch.w       W  N=1152, K=1536  Conv3d [1152, 3, 2, 16, 16] flattened (c, t, y, x)
  V.patch.b       R f32  [1152]
  V.pos_embed     R bf16 [2304, 1152] 48x48 learned grid (bilinear, align_corners=True)
  V{i}.ln1.w/b    R f32  [1152]        LayerNorm eps 1e-6
  V{i}.attn.qkv   W  N=3456, K=1152    rows q | k | v
  V{i}.attn.qkv.b R f32  [3456]
  V{i}.attn.o     W  N=1152, K=1152
  V{i}.attn.o.b   R f32  [1152]
  V{i}.ln2.w/b    R f32  [1152]
  V{i}.mlp.fc1    W  N=4352, K=1152    (4304 zero-padded; gelu_tanh(0) = 0)
  V{i}.mlp.fc1.b  R f32  [4352]
  V{i}.mlp.fc2    W  N=1152, K=4352    (K zero-padded)
  V{i}.mlp.fc2.b  R f32  [1152]
  V.merge.ln.w/b  R f32  [1152]        LayerNorm eps 1e-6, per patch before the 2x2 concat
  V.merge.fc1     W  N=4608, K=4608
  V.merge.fc1.b   R f32  [4608]
  V.merge.fc2     W  N=out_hidden, K=4608
  V.merge.fc2.b   R f32  [out_hidden]
"""
import json, math, os, sys, time
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import convert.pack as P  # noqa: E402
from tools import pack_install  # noqa: E402

torch.set_grad_enabled(False)


def main(src, out):
    with pack_install.in_place(out, vision=True):
        _write(src, out)


def _write(src, out):
    t0 = time.time()
    idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
    cfg = json.load(open(os.path.join(src, "config.json")))
    vc = cfg["vision_config"]
    tc = cfg.get("text_config", cfg)
    if vc.get("deepstack_visual_indexes"):
        sys.exit("pack_vision: deepstack towers are not supported")
    pre = next(p for p in ("model.visual.", "visual.") if p + "pos_embed.weight" in idx)
    handles = {}

    def T(name, dtype=torch.float32):
        f = idx[pre + name]
        if f not in handles:
            handles[f] = safe_open(os.path.join(src, f), framework="pt")
        return handles[f].get_tensor(pre + name).to(dtype)

    bits = int(os.environ.get("QWEN4_VIT_BITS", "8"))
    gs = int(os.environ.get("QWEN4_VIT_GS", "64"))
    H, I, nl, nh = vc["hidden_size"], vc["intermediate_size"], vc["depth"], vc["num_heads"]
    ps, tps, merge = vc["patch_size"], vc["temporal_patch_size"], vc["spatial_merge_size"]
    out_h = vc["out_hidden_size"]
    npos = vc["num_position_embeddings"]
    side = int(round(math.sqrt(npos)))
    assert side * side == npos
    if out_h != tc["hidden_size"]:
        sys.exit(f"pack_vision: out_hidden_size {out_h} != text hidden_size {tc['hidden_size']}")
    I_pad = gs * math.ceil(I / gs)
    os.makedirs(out, exist_ok=True)
    W = P.Writer(out)
    rel = {}
    print(f"pack_vision: {nl} blocks, H={H}, I={I}->{I_pad}, out={out_h}, W{bits}g{gs}", flush=True)

    def lin(name, w, rows=None):
        assert w.shape[0] % 32 == 0 and w.shape[1] % gs == 0, f"{name}: bad shape {tuple(w.shape)}"
        rel[name] = W.linear(name, w.contiguous(), bits, gs, rows=rows)

    lin("V.patch.w", T("patch_embed.proj.weight").reshape(H, -1))
    W.raw("V.patch.b", T("patch_embed.proj.bias").numpy())
    W.raw("V.pos_embed", T("pos_embed.weight", torch.bfloat16).contiguous().view(torch.uint16).numpy(), dtype="bf16")
    for i in range(nl):
        p, d = f"blocks.{i}.", f"V{i}"
        for a, b in (("norm1", "ln1"), ("norm2", "ln2")):
            W.raw(f"{d}.{b}.w", T(p + a + ".weight").numpy())
            W.raw(f"{d}.{b}.b", T(p + a + ".bias").numpy())
        lin(d + ".attn.qkv", T(p + "attn.qkv.weight"), rows={"q": [0, H], "k": [H, 2 * H], "v": [2 * H, 3 * H]})
        W.raw(d + ".attn.qkv.b", T(p + "attn.qkv.bias").numpy())
        lin(d + ".attn.o", T(p + "attn.proj.weight"))
        W.raw(d + ".attn.o.b", T(p + "attn.proj.bias").numpy())
        f1w, f1b, f2w = T(p + "mlp.linear_fc1.weight"), T(p + "mlp.linear_fc1.bias"), T(p + "mlp.linear_fc2.weight")
        if I_pad > I:
            f1w = torch.cat([f1w, torch.zeros(I_pad - I, H)], 0)
            f1b = torch.cat([f1b, torch.zeros(I_pad - I)], 0)
            f2w = torch.cat([f2w, torch.zeros(H, I_pad - I)], 1)
        lin(d + ".mlp.fc1", f1w)
        W.raw(d + ".mlp.fc1.b", f1b.numpy())
        lin(d + ".mlp.fc2", f2w)
        W.raw(d + ".mlp.fc2.b", T(p + "mlp.linear_fc2.bias").numpy())
        if (i + 1) % 9 == 0:
            print(f"  V{i} done ({time.time() - t0:.1f}s)", flush=True)
    W.raw("V.merge.ln.w", T("merger.norm.weight").numpy())
    W.raw("V.merge.ln.b", T("merger.norm.bias").numpy())
    lin("V.merge.fc1", T("merger.linear_fc1.weight"))
    W.raw("V.merge.fc1.b", T("merger.linear_fc1.bias").numpy())
    lin("V.merge.fc2", T("merger.linear_fc2.weight"))
    W.raw("V.merge.fc2.b", T("merger.linear_fc2.bias").numpy())
    W.close()

    rp = tc.get("rope_parameters") or tc.get("rope_scaling") or {}
    man = dict(
        format="dankattn-qwen4-vision-v1",
        source=dict(repo=os.environ.get("DANKATTN_SOURCE_REPO", ""), revision=os.environ.get("DANKATTN_SOURCE_REV", "")),
        files=W.files, tensors=W.tensors, rel_mse=rel,
        vision=dict(
            layers=nl, hidden_size=H, intermediate_size=I, intermediate_padded=I_pad, num_heads=nh,
            head_dim=H // nh, patch_size=ps, temporal_patch_size=tps, spatial_merge_size=merge,
            pos_side=side, out_hidden_size=out_h, eps=1e-6, rope_theta=10000.0, bits=bits, gs=gs,
            image_token_id=int(cfg["image_token_id"]), video_token_id=int(cfg["video_token_id"]),
            vision_start_token_id=int(cfg["vision_start_token_id"]),
            vision_end_token_id=int(cfg["vision_end_token_id"]),
            mrope_section=list(rp.get("mrope_section", [11, 11, 10])),
            mrope_interleaved=bool(rp.get("mrope_interleaved", True)),
        ),
    )
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    nbytes = sum(os.path.getsize(os.path.join(out, f)) for f in W.files)
    print(f"done in {time.time() - t0:.1f}s: {W.files} {nbytes / 1e6:.1f} MB, "
          f"rel_mse mean {sum(rel.values()) / len(rel):.3e} max {max(rel.values()):.3e}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
