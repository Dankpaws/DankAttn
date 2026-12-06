"""Qwen4 VL golden: BF16 f32 logits for a prompt with one image, plus the engine's inputs.

  python3 qwen4/ref/golden_vl.py <bf16 ckpt> <golden.py dir> <out dir> [image.png] [H W] [--no-ref]

<golden.py dir> holds the text-only oracle (golden.py: f32 CPU, one layer at a time). This script runs the
same layers with the image's tower output (vision_golden.tower on the BF16 checkpoint, rounded to bf16 as
HF's masked_scatter into bf16 inputs_embeds does) in place of the <|image_pad|> embeddings, and HF
get_rope_index positions (interleaved MRoPE) for every rope, the QSA block keys included.

Writes to <out dir>: ids.bin (u32), pix768.bin (bf16 [gh*gw][768] merge-window patches, the protocol's
frame layout), meta.json (tok_off, grid, n), ref.f16 ([T][V] logits).
"""
import json, math, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vision_golden as VG  # noqa: E402

torch.set_grad_enabled(False)


def make_image(H, W):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (W, H), (245, 240, 225))
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, W - 20, H - 20], outline=(30, 60, 160), width=6)
    d.ellipse([40, H - 170, 170, H - 40], fill=(200, 40, 40))
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 120)
    except OSError:
        font = ImageFont.load_default(size=120)
    d.text((W // 2 - 220, H // 2 - 80), "7391", fill=(10, 10, 10), font=font)
    return np.asarray(img)


def pos3_rows(T, tok_off, n, hm, wm):
    p = torch.zeros(T, 3, dtype=torch.long)
    delta = 0
    for t in range(T):
        if t < tok_off:
            p[t] = t
        elif t < tok_off + n:
            i, s = t - tok_off, tok_off
            p[t] = torch.tensor([s, s + i // wm, s + i % wm])
        else:
            delta = max(hm, wm) - n
            p[t] = t + delta
    return p


def rope3(cfg, pos3, dim, sec=(11, 11, 10)):
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    half = dim // 2
    j = torch.arange(half)
    d = torch.zeros(half, dtype=torch.long)
    d[(j % 3 == 1) & (j < 3 * sec[1])] = 1
    d[(j % 3 == 2) & (j < 3 * sec[2])] = 2
    f = pos3.double()[:, d] * inv[None, :]
    emb = torch.cat([f, f], -1)
    return emb.cos().float(), emb.sin().float()


def forward_vl(G, root, ids, vis_rows, tok_off, pos3, log=print):
    cfg = G.Cfg(root)
    W = G.Weights(root)
    pre = "model.language_model."
    cos, sin = rope3(cfg, pos3, cfg.rotary_dim)
    emb = torch.stack([W._h(W.map[pre + "embed_tokens.weight"]).get_slice(pre + "embed_tokens.weight")[int(i)] for i in ids]).float()
    emb[tok_off:tok_off + vis_rows.shape[0]] = vis_rows
    h = emb.repeat(1, cfg.hc_count)
    t0 = time.time()
    for L in range(cfg.num_hidden_layers):
        p = f"{pre}layers.{L}."
        if (L + 1) in cfg.ple_layer_ids:
            h = h + G.ple(W, p + "ple.", h, ids, cfg, cfg.ple_layer_ids.index(L + 1))
        x, inj = G.gated_residual(W, p + "attn_hyper_connection.", h, cfg)
        if cfg.layer_types[L] == "linear_attention":
            o = G.gdn(W, p + "linear_attn.", x, cfg)
        else:
            o = G.attention(W, p + "self_attn.", x, cos, sin, cfg)
        h = G.inject(h, o, inj)
        x, inj = G.gated_residual(W, p + "mlp_hyper_connection.", h, cfg)
        h = G.inject(h, G.moe(W, p + "mlp.", x, cfg), inj)
        log(f"layer {L:2d} {time.time() - t0:.0f}s")
    x = G.gated_residual(W, pre + "hyper_connection_mixer.", h, cfg, combine=False)
    return x @ W.get("lm_head.weight").T


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    src, gdir, out = args[:3]
    os.makedirs(out, exist_ok=True)
    Hh, Ww = (int(args[4]), int(args[5])) if len(args) > 5 else (448, 640)
    if len(args) > 3 and args[3] != "-":
        from PIL import Image
        img = np.asarray(Image.open(args[3]).convert("RGB").resize((Ww, Hh), Image.BICUBIC))
    else:
        img = make_image(Hh, Ww)
        from PIL import Image
        Image.fromarray(img).save(os.path.join(out, "image.png"))
    pix, (t, gh, gw) = VG.to_patches(img)  # [gh*gw][1536] (c, t, y, x), both t the same frame
    pix768 = pix.view(-1, 3, 2, 256)[:, :, 0, :].reshape(-1, 768)
    pix768.bfloat16().view(torch.uint16).numpy().tofile(os.path.join(out, "pix768.bin"))
    n, hm, wm = gh * gw // 4, gh // 2, gw // 2

    from tokenizers import Tokenizer
    tp = os.environ.get("QWEN4_TOKENIZER") or os.path.join(src, "tokenizer.json")
    tok = Tokenizer.from_file(tp)
    sid = lambda s: tok.token_to_id(s)
    head = tok.encode("<|im_start|>user\n", add_special_tokens=False).ids + [sid("<|vision_start|>")]
    question = os.environ.get("QWEN4_VL_Q", "What number is written in the image, and what shapes do you see? Answer briefly.")
    answer = os.environ.get("QWEN4_VL_A", "The number written in the image is 7391. There is a red circle in the lower left corner "
                                          "and a blue rectangular border around the whole picture.")
    tail = tok.encode(f"{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{answer}", add_special_tokens=False).ids
    tok_off = len(head)
    ids = head + [sid("<|image_pad|>")] * n + [sid("<|vision_end|>")] + tail
    np.asarray(ids, dtype=np.uint32).tofile(os.path.join(out, "ids.bin"))
    json.dump(dict(tok_off=tok_off, gh=gh, gw=gw, n=n, T=len(ids), image_pad=sid("<|image_pad|>")),
              open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(f"T={len(ids)} image tokens {n} at {tok_off} (grid {gh}x{gw})", flush=True)
    if "--no-ref" in sys.argv:
        return
    torch.set_num_threads(16)
    vc = json.load(open(os.path.join(src, "config.json")))["vision_config"]
    vcp = dict(layers=vc["depth"], hidden_size=vc["hidden_size"], num_heads=vc["num_heads"],
               head_dim=vc["hidden_size"] // vc["num_heads"], eps=1e-6, pos_side=int(math.isqrt(vc["num_position_embeddings"])),
               rope_theta=10000.0, intermediate_size=vc["intermediate_size"], intermediate_padded=vc["intermediate_size"])
    vis = VG.tower(VG.ckpt_params(src, vcp), vcp, pix.bfloat16().float(), (t, gh, gw), act_bf16=False)
    vis = vis.bfloat16().float()
    sys.path.insert(0, gdir)
    import golden as G
    ids_t = torch.tensor(ids, dtype=torch.long)
    pos3 = pos3_rows(len(ids), tok_off, n, hm, wm)
    lg = forward_vl(G, src, ids_t, vis, tok_off, pos3, log=lambda s: print(s, flush=True))
    lg.half().numpy().tofile(os.path.join(out, "ref.f16"))
    lp = torch.log_softmax(lg.double(), -1)
    a = tok_off + n + 1
    nll = -lp[a:-1].gather(1, ids_t[a + 1:, None]).mean().item()
    print(f"ref: nll after image {nll:.4f}", flush=True)


if __name__ == "__main__":
    main()
