"""Qwen4 vision tower: f32 reference on the BF16 checkpoint vs the packed W8 tower, plus a golden
file for the Metal encoder.

  python3 qwen4/ref/vision_golden.py <bf16 ckpt> <vision pack> <out golden.bin> [image.png] [H W]

Without an image a fixed synthetic one is used. The image is resized to exactly H x W (multiples of 32,
default 448 x 640) so this tests the tower, not the resize (the preprocessor has its own test).

Golden layout (little endian): b"QVG1", u32 t, h, w (patch grid), u32 out_hidden,
pixels bf16 [t*h*w, 3*2*16*16] (merge-window order), ref f32 [t*h*w/4, out], w8 f32 [same].
"""
import json, os, struct, sys
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "convert"))
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("hy4_vision_golden", os.path.join(HERE, "..", "..", "hy4", "ref", "vision_golden.py"))
_hy4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_hy4)
unpack_w, load_raw = _hy4.unpack_w, _hy4.load_raw  # hy4's W8 pack reader

torch.set_grad_enabled(False)
PS, TPS, MS = 16, 2, 2


def synth_image(H, W):
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    r = 127 + 127 * np.sin(x / 23.0) * np.cos(y / 31.0)
    g = 255 * (((x // 40) + (y // 40)) % 2)
    b = 255 * np.clip((x + y) / (H + W), 0, 1)
    img = np.stack([r, g, b], -1)
    img[H // 4:H // 2, W // 3:W // 2] = [250, 20, 20]
    return img.clip(0, 255).astype(np.uint8)


def to_patches(img_u8):
    """HWC uint8 (H, W multiples of 32) -> pixel_values [h*w, 1536] in merge-window order, f32."""
    x = img_u8.astype(np.float32) / 255.0
    x = (x - 0.5) / 0.5
    x = np.repeat(x.transpose(2, 0, 1)[None], TPS, 0)  # [tps, C, H, W]
    H, W = img_u8.shape[:2]
    h, w = H // PS, W // PS
    x = x.reshape(1, TPS, 3, h // MS, MS, PS, w // MS, MS, PS)
    # (t, hm, wm, my, mx, C, tps, py, px)
    x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return torch.from_numpy(np.ascontiguousarray(x.reshape(h * w, 3 * TPS * PS * PS))), (1, h, w)


def merge_order(a, t, h, w):
    """[t*h*w, ...] raster -> merge-window order."""
    rest = a.shape[1:]
    return a.reshape(t, h // MS, MS, w // MS, MS, *rest).permute(0, 1, 3, 2, 4, *range(5, 5 + len(rest))).reshape(t * h * w, *rest)


def pos_interp(emb, side, t, h, w):
    hi = torch.linspace(0, side - 1, h, dtype=torch.float64)
    wi = torch.linspace(0, side - 1, w, dtype=torch.float64)
    hf, wf = hi.floor().long(), wi.floor().long()
    hc, wc = (hf + 1).clamp(max=side - 1), (wf + 1).clamp(max=side - 1)
    dh, dw = (hi - hf)[:, None], (wi - wf)[None, :]
    E = lambda a, b: emb[(a[:, None] * side + b[None, :]).reshape(-1)].double().reshape(h, w, -1)
    p = (E(hf, wf) * ((1 - dh) * (1 - dw))[..., None] + E(hf, wc) * ((1 - dh) * dw)[..., None]
         + E(hc, wf) * (dh * (1 - dw))[..., None] + E(hc, wc) * (dh * dw)[..., None])
    return merge_order(p.float().reshape(h * w, -1).repeat(t, 1), t, h, w)


def rope_cs(t, h, w, hd, theta):
    inv = 1.0 / (theta ** (torch.arange(0, hd // 2, 2, dtype=torch.float64) / (hd // 2)))
    hp = torch.arange(h)[:, None].expand(h, w).reshape(-1, 1)
    wp = torch.arange(w)[None, :].expand(h, w).reshape(-1, 1)
    hw = merge_order(torch.cat([hp, wp], 1), 1, h, w).repeat(t, 1).double()
    f = torch.cat([hw[:, :1] * inv, hw[:, 1:] * inv], 1)
    f = torch.cat([f, f], 1)
    return f.cos().float(), f.sin().float()


def rot(x, c, s):  # x [S, nh, hd]
    x1, x2 = x.chunk(2, -1)
    return x * c[:, None] + torch.cat([-x2, x1], -1) * s[:, None]


def tower(P, vc, pix, thw, act_bf16):
    t, h, w = thw
    H, nh, hd, eps = vc["hidden_size"], vc["num_heads"], vc["head_dim"], vc["eps"]
    A = (lambda z: z.bfloat16().float()) if act_bf16 else (lambda z: z)
    x = F.linear(A(pix), P("V.patch.w"), P("V.patch.b"))
    x = x + pos_interp(P("V.pos_embed"), vc["pos_side"], t, h, w)
    c, s = rope_cs(t, h, w, hd, vc["rope_theta"])
    N = h * w
    for i in range(vc["layers"]):
        d = f"V{i}"
        xn = F.layer_norm(x, (H,), P(d + ".ln1.w"), P(d + ".ln1.b"), eps)
        qkv = F.linear(A(xn), P(d + ".attn.qkv"), P(d + ".attn.qkv.b")).view(-1, 3, nh, hd)
        q, k, v = rot(qkv[:, 0], c, s), rot(qkv[:, 1], c, s), qkv[:, 2]
        o = torch.cat([F.scaled_dot_product_attention(q[f * N:(f + 1) * N].transpose(0, 1), k[f * N:(f + 1) * N].transpose(0, 1),
                                                      v[f * N:(f + 1) * N].transpose(0, 1)).transpose(0, 1) for f in range(t)])
        x = x + F.linear(A(o.reshape(-1, H)), P(d + ".attn.o"), P(d + ".attn.o.b"))
        xn = F.layer_norm(x, (H,), P(d + ".ln2.w"), P(d + ".ln2.b"), eps)
        m = F.gelu(F.linear(A(xn), P(d + ".mlp.fc1"), P(d + ".mlp.fc1.b")), approximate="tanh")
        x = x + F.linear(A(m), P(d + ".mlp.fc2"), P(d + ".mlp.fc2.b"))
    xn = F.layer_norm(x, (H,), P("V.merge.ln.w"), P("V.merge.ln.b"), eps).reshape(-1, 4 * H)
    y = F.gelu(F.linear(A(xn), P("V.merge.fc1"), P("V.merge.fc1.b")))
    return F.linear(A(y), P("V.merge.fc2"), P("V.merge.fc2.b"))


def ckpt_params(src, vc):
    idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
    pre = next(p for p in ("model.visual.", "visual.") if p + "pos_embed.weight" in idx)
    hs = {}

    def T(n):
        f = idx[pre + n]
        if f not in hs:
            hs[f] = safe_open(os.path.join(src, f), framework="pt")
        return hs[f].get_tensor(pre + n).float()

    I, Ip, H = vc["intermediate_size"], vc["intermediate_padded"], vc["hidden_size"]
    m = {"V.patch.w": T("patch_embed.proj.weight").reshape(H, -1), "V.patch.b": T("patch_embed.proj.bias"),
         "V.pos_embed": T("pos_embed.weight"), "V.merge.ln.w": T("merger.norm.weight"), "V.merge.ln.b": T("merger.norm.bias"),
         "V.merge.fc1": T("merger.linear_fc1.weight"), "V.merge.fc1.b": T("merger.linear_fc1.bias"),
         "V.merge.fc2": T("merger.linear_fc2.weight"), "V.merge.fc2.b": T("merger.linear_fc2.bias")}
    for i in range(vc["layers"]):
        p, d = f"blocks.{i}.", f"V{i}"
        m.update({d + ".ln1.w": T(p + "norm1.weight"), d + ".ln1.b": T(p + "norm1.bias"),
                  d + ".ln2.w": T(p + "norm2.weight"), d + ".ln2.b": T(p + "norm2.bias"),
                  d + ".attn.qkv": T(p + "attn.qkv.weight"), d + ".attn.qkv.b": T(p + "attn.qkv.bias"),
                  d + ".attn.o": T(p + "attn.proj.weight"), d + ".attn.o.b": T(p + "attn.proj.bias"),
                  d + ".mlp.fc1": F.pad(T(p + "mlp.linear_fc1.weight"), (0, 0, 0, Ip - I)),
                  d + ".mlp.fc1.b": F.pad(T(p + "mlp.linear_fc1.bias"), (0, Ip - I)),
                  d + ".mlp.fc2": F.pad(T(p + "mlp.linear_fc2.weight"), (0, Ip - I)),
                  d + ".mlp.fc2.b": T(p + "mlp.linear_fc2.bias")})
    return m.__getitem__


def pack_params(pack):
    man = json.load(open(os.path.join(pack, "manifest.json")))
    bufs = [open(os.path.join(pack, f), "rb").read() for f in man["files"]]
    cache = {}

    def P(n):
        if n not in cache:
            t = man["tensors"][n]
            cache[n] = unpack_w(bufs, t) if t["kind"] == "w" else load_raw(bufs, t)
        return cache[n]
    return P, man["vision"]


def stats(name, a, b):
    cos = F.cosine_similarity(a, b, dim=-1)
    rel = ((a - b).norm() / b.norm()).item()
    print(f"{name}: rel_err {rel:.3e}  cos mean {cos.mean():.6f} min {cos.min():.6f}  max|d| {(a - b).abs().max():.3e}", flush=True)


def main():
    src, pack, out = sys.argv[1:4]
    Pq, vc = pack_params(pack)
    if len(sys.argv) > 4 and sys.argv[4] != "-":
        from PIL import Image
        Hh, Ww = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (448, 640)
        img = np.asarray(Image.open(sys.argv[4]).convert("RGB").resize((Ww, Hh), Image.BICUBIC))
    else:
        Hh, Ww = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (448, 640)
        img = synth_image(Hh, Ww)
    pix, thw = to_patches(img)
    pix_bf = pix.bfloat16().float()  # what the engine receives
    torch.set_num_threads(16)
    ref = tower(ckpt_params(src, vc), vc, pix_bf, thw, act_bf16=False)
    w8 = tower(Pq, vc, pix_bf, thw, act_bf16=True)
    print(f"grid {thw} -> {ref.shape[0]} tokens x {ref.shape[1]}")
    stats("W8 pack (bf16 acts) vs BF16 ckpt f32", w8, ref)
    with open(out, "wb") as f:
        f.write(b"QVG1" + struct.pack("<4I", *thw, ref.shape[1]))
        f.write(pix.bfloat16().view(torch.uint16).numpy().tobytes())
        f.write(ref.numpy().astype(np.float32).tobytes())
        f.write(w8.numpy().astype(np.float32).tobytes())
    print("wrote", out)


if __name__ == "__main__":
    main()
