"""BF16 golden reference for Qwen4-35B-A3B, f32 on CPU, one layer at a time.

Follows transformers' Qwen4 modeling semantics op for op (text path only), without a
cache: a whole prompt is processed as one sequence. GatedDeltaNet uses the exact
recurrent form, QSA selects blocks with the same rule as the HF indexer, and every
reduction runs in f32 (f64 where noted). This is the fidelity oracle every pack is
measured against, not a fast path.
"""
import json, math, os, sys, time
import torch
import torch.nn.functional as F
from safetensors import safe_open

torch.set_grad_enabled(False)


class Stats:
    """Per-input-channel second moments (sum x^2, count) of every linear's input, for
    importance-weighted quantization. Keys follow the pack's tensor names."""

    def __init__(self):
        self.s, self.n = {}, {}

    def add(self, key, x):
        x = x.double()
        if key not in self.s:
            self.s[key] = torch.zeros(x.shape[-1], dtype=torch.float64)
            self.n[key] = 0
        self.s[key] += (x * x).reshape(-1, x.shape[-1]).sum(0)
        self.n[key] += x.reshape(-1, x.shape[-1]).shape[0]

    def add_expert(self, key, e, x, E):
        if key not in self.s:
            self.s[key] = torch.zeros(E, x.shape[-1], dtype=torch.float64)
            self.n[key] = torch.zeros(E, dtype=torch.int64)
        self.s[key][e] += (x.double() ** 2).sum(0)
        self.n[key][e] += x.shape[0]


STATS = None
torch.set_num_threads(os.cpu_count())

MASK64 = (1 << 64) - 1


class Weights:
    def __init__(self, root):
        self.root = root
        idx = json.load(open(os.path.join(root, "model.safetensors.index.json")))
        self.map = idx["weight_map"]
        self.handles = {}

    def _h(self, f):
        if f not in self.handles:
            self.handles[f] = safe_open(os.path.join(self.root, f), framework="pt")
        return self.handles[f]

    def has(self, name):
        return name in self.map

    def get(self, name, dtype=torch.float32):
        t = self._h(self.map[name]).get_tensor(name)
        return t.to(dtype) if dtype is not None else t

    def slice_rows(self, name, rows):
        """Gather rows of a 2-D tensor without materialising the whole thing."""
        sl = self._h(self.map[name]).get_slice(name)
        return torch.stack([sl[int(r)] for r in rows]) if len(rows) else None


class Cfg:
    def __init__(self, root):
        c = json.load(open(os.path.join(root, "config.json")))
        t = c["text_config"]
        self.__dict__.update(t)
        self.output_gate_type = t.get("output_gate_type") or t["hidden_act"]
        self.eos = t["eos_token_id"][0] if isinstance(t["eos_token_id"], list) else t["eos_token_id"]
        rp = t["rope_parameters"]
        self.rope_theta = rp["rope_theta"]
        self.rotary_dim = int(t["head_dim"] * rp["partial_rotary_factor"])
        self.ple_layer_ids = t.get("ple_layer_ids") or []
        self.seed = t.get("seed", 1234)


def rms(x, w=None, eps=1e-6, group=None, plus_one=True):
    shp = x.shape
    if group:
        x = x.reshape(*shp[:-1], -1, group)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    x = x.reshape(shp)
    if w is None:
        return x
    return x * (1.0 + w) if plus_one else x * w


def rope_cos_sin(cfg, positions, dim):
    # positions: int64 [T]; angles computed in f64 from exact integer positions
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    f = positions.to(torch.float64)[:, None] * inv[None, :]
    emb = torch.cat([f, f], -1)
    return emb.cos().float(), emb.sin().float()


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], -1)


def apply_rope(x, cos, sin):
    # x [T, H, D], cos/sin [T, R]
    r = cos.shape[-1]
    xr, xp = x[..., :r], x[..., r:]
    xr = xr * cos[:, None, :] + rotate_half(xr) * sin[:, None, :]
    return torch.cat([xr, xp], -1)


# ---------------------------------------------------------------- hyper-connections
def gated_residual(W, p, h, cfg, combine=True, key=None):
    hn = rms(h, W.get(p + "hc_norm.weight"), cfg.rms_norm_eps, group=cfg.hidden_size)
    if STATS is not None and key:
        STATS.add(key + ".dn", hn)
    mw = F.silu(hn @ W.get(p + "input_mix_weight_down.weight").T / cfg.hc_count)
    if STATS is not None and key:
        STATS.add(key + ".up", mw)
    mw = torch.sigmoid(mw @ W.get(p + "input_mix_weight_up.weight").T)
    T = h.shape[0]
    mixed = (mw.view(T, cfg.hc_count, -1) * hn.view(T, cfg.hc_count, -1)).mean(1)
    if not combine:
        return mixed
    inj = 2 * torch.sigmoid(hn @ W.get(p + "block_inject_weight.weight").T / cfg.hc_count)
    return mixed, inj


def inject(h, o, inj):
    T = h.shape[0]
    return h + (o[:, None, :] * inj[:, :, None]).reshape(T, -1)


# ---------------------------------------------------------------- PLE n-gram
def splitmix64(v):
    v = (v + 0x9E3779B97F4A7C15) & MASK64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & MASK64
    return (v ^ (v >> 31)) & MASK64


def is_prime(v):
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    for d in range(3, math.isqrt(v) + 1, 2):
        if v % d == 0:
            return False
    return True


def nth_prime_after(start, count):
    p = start
    for _ in range(count):
        p += 1
        while not is_prime(p):
            p += 1
    return p


def to_signed64(v):
    v &= MASK64
    return v - (1 << 64) if v >= (1 << 63) else v


def ngram_meta(cfg, ple_index):
    heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
    sizes, offs, tot = [], [], 0
    for h in range(heads):
        s = nth_prime_after(cfg.ngram_vocab_size_base - 1, ple_index * heads + h + 1)
        sizes.append(s)
        offs.append(tot)
        tot += s
    mmax = ((1 << 63) - 1) // max(cfg.vocab_size, 1)
    half = max(1, mmax // 2)
    base = cfg.seed + 10007 * ple_index
    mult = [2 * (splitmix64((base + 0x9E3779B97F4A7C15 * (i + 1)) & MASK64) % half) + 1 for i in range(cfg.ngram_size)]
    return sizes, offs, mult


def shift_ignore_eos(ids, shift, eos):
    # ids int64 [L]
    if shift == 0:
        return ids
    L = ids.shape[0]
    pos = torch.arange(L)
    eos_pos = torch.where(ids == eos, pos, torch.full_like(pos, -1))
    prev_incl = torch.cummax(eos_pos, 0).values
    prev = torch.cat([torch.tensor([-1]), prev_incl[:-1]])
    seg_start = prev + 1
    pis = pos - seg_start
    src = pos - shift
    shifted = ids[src.clamp_min(0)]
    valid = (pis >= shift) & (src >= 0)
    return torch.where(valid, shifted, torch.full_like(ids, eos))


def ngram_ids(cfg, ple_index, ids):
    sizes, offs, mult = ngram_meta(cfg, ple_index)
    ctx = cfg.ngram_size - 1
    hist = torch.cat([torch.full((ctx,), cfg.eos, dtype=torch.long), ids.long()])
    sh = [shift_ignore_eos(hist, s, cfg.eos) for s in range(cfg.ngram_size)]
    m = torch.tensor([to_signed64(x) for x in mult], dtype=torch.long)
    blocks = []
    for n in range(2, cfg.ngram_size + 1):
        a, b = (n - 2) * cfg.heads_per_ngram, (n - 1) * cfg.heads_per_ngram
        mixed = sh[0] * m[0]  # int64 wrap-around, as torch does
        for p in range(1, n):
            mixed = torch.bitwise_xor(mixed, sh[p] * m[p])
        hs = torch.tensor(sizes[a:b], dtype=torch.long)
        blocks.append(torch.remainder(mixed[:, None], hs[None, :]) + torch.tensor(offs[a:b], dtype=torch.long)[None, :])
    return torch.cat(blocks, -1)[ctx:]  # [T, 16]


def ple(W, p, h, ids, cfg, ple_index):
    nid = ngram_ids(cfg, ple_index, ids)  # [T, 16]
    rows_per_shard = None
    names = sorted([k for k in W.map if k.startswith(p + "ple_embedding.ngram_embedding.shard_")],
                   key=lambda k: int(k.split("shard_")[1].split(".")[0]))
    sl0 = W._h(W.map[names[0]]).get_slice(names[0])
    rows_per_shard = sl0.get_shape()[0]
    flat = nid.reshape(-1)
    emb = torch.empty(flat.shape[0], sl0.get_shape()[1])
    for i, r in enumerate(flat.tolist()):
        s, o = divmod(r, rows_per_shard)
        emb[i] = W._h(W.map[names[s]]).get_slice(names[s])[o].float()
    T = h.shape[0]
    e = emb.view(T, -1)  # [T, 2560]
    if STATS is not None:
        STATS.add(f"L{cfg.ple_layer_ids[ple_index] - 1}.ple.kv", e)
    H, C = cfg.hidden_size, cfg.hc_count
    key = rms(e @ W.get(p + "key_proj.weight").T, W.get(p + "norm_key.weight"), cfg.rms_norm_eps, group=H).view(T, C, H)
    val = e @ W.get(p + "value_proj.weight").T
    q = rms(h, W.get(p + "norm_query.weight"), cfg.rms_norm_eps, group=H).view(T, C, H)
    gate = (key * q).sum(-1, keepdim=True) / math.sqrt(H)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gv = torch.sigmoid(gate) * val[:, None, :]  # [T, C, H]
    gvn = rms(gv.reshape(T, -1), W.get(p + "norm_conv.weight"), cfg.rms_norm_eps, group=H)
    gv = gv.reshape(T, -1)
    k = cfg.ple_conv_kernel_size
    dil = cfg.ngram_size
    w = W.get(p + "conv1d.weight")  # [C*H, 1, k]
    xin = F.pad(gvn.T[None], ((k - 1) * dil, 0))
    conv = F.silu(F.conv1d(xin, w, groups=C * H, dilation=dil))[0].T
    return gv + conv


# ---------------------------------------------------------------- GatedDeltaNet
def gdn(W, p, x, cfg, key=None):
    T = x.shape[0]
    if STATS is not None and key:
        STATS.add(key + ".in", x)
    nk, nv, dk, dv = cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
    qkv = x @ W.get(p + "in_proj_qkv.weight").T  # [T, 2*nk*dk + nv*dv]
    z = (x @ W.get(p + "in_proj_z.weight").T).view(T, nv, dv)
    b = x @ W.get(p + "in_proj_b.weight").T
    a = x @ W.get(p + "in_proj_a.weight").T
    w = W.get(p + "conv1d.weight")  # [C, 1, 4]
    kz = w.shape[-1]
    qkv = F.silu(F.conv1d(F.pad(qkv.T[None], (kz - 1, 0)), w, groups=qkv.shape[1]))[0].T
    q, k, v = torch.split(qkv, [nk * dk, nk * dk, nv * dv], -1)
    q, k, v = q.view(T, nk, dk), k.view(T, nk, dk), v.view(T, nv, dv)
    beta = torch.sigmoid(b)
    g = -W.get(p + "A_log").exp() * F.softplus(a + W.get(p + "dt_bias"))
    r = nv // nk
    q, k = q.repeat_interleave(r, 1), k.repeat_interleave(r, 1)
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    q = q / math.sqrt(dk)
    S = torch.zeros(nv, dk, dv)
    out = torch.empty(T, nv, dv)
    for t in range(T):
        S = S * g[t].exp()[:, None, None]
        kv = (S * k[t][:, :, None]).sum(1)
        delta = (v[t] - kv) * beta[t][:, None]
        S = S + k[t][:, :, None] * delta[:, None, :]
        out[t] = (S * q[t][:, :, None]).sum(1)
    nw = W.get(p + "norm.weight")
    o = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps)
    o = nw * o * torch.sigmoid(z) if cfg.output_gate_type == "sigmoid" else nw * o * F.silu(z)
    if STATS is not None and key:
        STATS.add(key + ".out", o.reshape(T, -1))
    return o.reshape(T, -1) @ W.get(p + "out_proj.weight").T


# ---------------------------------------------------------------- QSA attention
def qsa_select(W, p, x, cos, sin, cfg):
    """Boolean [T, T] mask of the keys each query may use (HF indexer rule)."""
    T = x.shape[0]
    hd, nh, cr = cfg.indexer_head_dim, cfg.indexer_n_heads, cfg.indexer_compress_ratio
    qk = x @ W.get(p + "indexer.index_qk_proj.weight").T
    q, kr = torch.split(qk, [nh * hd, hd], -1)
    q = rms(q.view(T, nh, hd), W.get(p + "indexer.q_layernorm.weight"), cfg.rms_norm_eps)
    q = apply_rope(q, cos, sin)
    nb = T // cr
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
    if nb == 0:
        return causal
    pooled = kr[: nb * cr].view(nb, cr, hd).mean(1)
    pooled = rms(pooled, W.get(p + "indexer.k_layernorm.weight"), cfg.rms_norm_eps)
    starts = torch.arange(nb) * cr
    bk = apply_rope(pooled[:, None, :], cos[starts], sin[starts])[:, 0]  # [nb, hd]
    scores = torch.relu(torch.einsum("thd,bd->thb", q, bk)).sum(1) / math.sqrt(hd)  # [T, nb]
    topk = cfg.indexer_budget // cr
    mask = torch.zeros(T, T, dtype=torch.bool)
    for t in range(T):
        ncb = (t + 1) // cr
        if ncb > 0:
            sel = scores[t, :ncb].topk(min(topk, ncb)).indices
            tok = (sel[:, None] * cr + torch.arange(cr)[None]).reshape(-1)
            mask[t, tok] = True
        mask[t, ncb * cr : t + 1] = True
    return mask & causal


def attention(W, p, x, cos, sin, cfg, key=None):
    T = x.shape[0]
    if STATS is not None and key:
        STATS.add(key + ".in", x)
    nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    sel = qsa_select(W, p, x, cos, sin, cfg)
    qg = (x @ W.get(p + "q_proj.weight").T).view(T, nh, 2 * hd)
    q, gate = qg[..., :hd], qg[..., hd:].reshape(T, -1)
    q = rms(q, W.get(p + "q_norm.weight"), cfg.rms_norm_eps)
    k = rms((x @ W.get(p + "k_proj.weight").T).view(T, nkv, hd), W.get(p + "k_norm.weight"), cfg.rms_norm_eps)
    v = (x @ W.get(p + "v_proj.weight").T).view(T, nkv, hd)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    rep = nh // nkv
    k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    s = torch.einsum("thd,shd->hts", q, k) / math.sqrt(hd)
    s = s.masked_fill(~sel[None], float("-inf"))
    a = torch.softmax(s, -1)
    o = torch.einsum("hts,shd->thd", a, v).reshape(T, -1)
    o = o * torch.sigmoid(gate)
    if STATS is not None and key:
        STATS.add(key + ".o", o)
    return o @ W.get(p + "o_proj.weight").T


# ---------------------------------------------------------------- MoE
def moe(W, p, x, cfg, route_log=None, key=None):
    T = x.shape[0]
    if STATS is not None and key:
        STATS.add(key + ".in", x)
    logits = x @ W.get(p + "gate.weight").T
    probs = torch.softmax(logits, -1)
    top_v, top_i = probs.topk(cfg.num_experts_per_tok, -1)
    top_v = top_v / top_v.sum(-1, keepdim=True)
    if route_log is not None:
        route_log.append(top_i.clone())
    gu_name, dn_name = p + "experts.gate_up_proj", p + "experts.down_proj"
    gu_s = W._h(W.map[gu_name]).get_slice(gu_name)
    dn_s = W._h(W.map[dn_name]).get_slice(dn_name)
    out = torch.zeros(T, x.shape[1])
    for e in top_i.unique().tolist():
        tok, slot = torch.where(top_i == e)
        gu = gu_s[e].float()  # [1280, 2560]
        dn = dn_s[e].float()  # [2560, 640]
        h = x[tok] @ gu.T
        gt, up = h.chunk(2, -1)
        if STATS is not None and key:
            STATS.add_expert(key + ".gu", e, x[tok], cfg.num_experts)
            STATS.add_expert(key + ".dn", e, F.silu(gt) * up, cfg.num_experts)
        y = (F.silu(gt) * up) @ dn.T
        out.index_add_(0, tok, y * top_v[tok, slot, None])
    sh = F.silu(x @ W.get(p + "shared_expert.gate_proj.weight").T) * (x @ W.get(p + "shared_expert.up_proj.weight").T)
    if STATS is not None and key:
        STATS.add(key + ".sdown", sh)
    sh = sh @ W.get(p + "shared_expert.down_proj.weight").T
    sh = torch.sigmoid(x @ W.get(p + "shared_expert_gate.weight").T) * sh
    return out + sh


# ---------------------------------------------------------------- model
def forward(root, ids, capture=None, log=print, *, stats_only=False):
    """Teacher-forced forward over token ids [T]; returns f32 logits [T, V].

    stats_only skips loading the vocabulary projection and returns None.
    capture: optional dict; filled with per-layer inputs for calibration
    ("L{i}.attn_in", "L{i}.mlp_in" -> [T, H] mixed inputs) and routing.
    """
    cfg = Cfg(root)
    W = Weights(root)
    pre = "model.language_model."
    T = ids.shape[0]
    pos = torch.arange(T)
    cos, sin = rope_cos_sin(cfg, pos, cfg.rotary_dim)
    emb = torch.stack([W._h(W.map[pre + "embed_tokens.weight"]).get_slice(pre + "embed_tokens.weight")[int(i)] for i in ids]).float()
    h = emb.repeat(1, cfg.hc_count)
    t0 = time.time()
    for L in range(cfg.num_hidden_layers):
        p = f"{pre}layers.{L}."
        if (L + 1) in cfg.ple_layer_ids:
            h = h + ple(W, p + "ple.", h, ids, cfg, cfg.ple_layer_ids.index(L + 1))
        x, inj = gated_residual(W, p + "attn_hyper_connection.", h, cfg, key=f"L{L}.ahc")
        if capture is not None:
            capture[f"L{L}.attn_in"] = x.clone()
        if cfg.layer_types[L] == "linear_attention":
            o = gdn(W, p + "linear_attn.", x, cfg, key=f"L{L}.gdn")
        else:
            o = attention(W, p + "self_attn.", x, cos, sin, cfg, key=f"L{L}.attn")
        h = inject(h, o, inj)
        x, inj = gated_residual(W, p + "mlp_hyper_connection.", h, cfg, key=f"L{L}.mhc")
        if capture is not None:
            capture[f"L{L}.mlp_in"] = x.clone()
        o = moe(W, p + "mlp.", x, cfg, route_log=capture.setdefault("routes", []) if capture is not None else None,
                key=f"L{L}.moe")
        h = inject(h, o, inj)
        log(f"layer {L:2d} {cfg.layer_types[L][:6]} |h|={h.norm(dim=-1).mean():.2f} {time.time() - t0:.0f}s")
    x = gated_residual(W, pre + "hyper_connection_mixer.", h, cfg, combine=False, key="mix")
    if capture is not None:
        capture["final"] = x.clone()
    if STATS is not None:
        STATS.add("lm_head", x)
    if stats_only:
        return None
    return x @ W.get("lm_head.weight").T


if __name__ == "__main__":
    from tokenizers import Tokenizer

    root = sys.argv[1]
    text = open(sys.argv[2]).read() if len(sys.argv) > 2 else "The quick brown fox jumps over the lazy dog. " * 4
    tok = Tokenizer.from_file(os.environ.get("QWEN4_TOKENIZER") or os.path.join(root, "tokenizer.json"))
    ids = torch.tensor(tok.encode(text).ids[:512], dtype=torch.long)
    logits = forward(root, ids)
    lp = torch.log_softmax(logits.double(), -1)
    nll = -lp[:-1].gather(1, ids[1:, None]).mean().item()
    top1 = (logits[:-1].argmax(-1) == ids[1:]).float().mean().item()
    print(f"tokens={len(ids)} nll={nll:.4f} top1={top1:.3f}")
    torch.save({"ids": ids, "logits": logits}, sys.argv[3] if len(sys.argv) > 3 else "/tmp/golden.pt")
