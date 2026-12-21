"""BF16 Qwen3.8-Flash-Next (qwen4_exp), Qwen4-MoE or dense Qwen4 -> DankAttn pack
(manifest format "opus-pack-v0": a frozen identifier that published packs carry).

Dense Qwen4 replaces each layer's MoE with a SwiGLU (L<i>.ffn.gu / .ffn.dn, W8 g128 unless
DANKATTN_FFN_BITS says otherwise); everything else is shared by all three.

Every linear weight becomes register-direct int4/int8 codes with f16 group scales (see
convert/layout.py). Projections that share an input are concatenated into one matrix so
the engine issues one matmul per input. Precision plan v0 (pinned in the manifest):
  routed experts      W4 g128   (clip-searched RTN)
  everything dense    W8 g128 (g64 where K = 320)
  embed_tokens        bf16 rows
  small vectors       f32
The PLE n-gram table is not packed here (v0 reads it from SSD; see manifest "ngram").
"""
import argparse
from contextlib import closing
from pathlib import Path
import shutil
import json, math, os, re, sys, time
import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from convert.layout import pack_codes, pack_scales
from convert.overlay import layout as supported_layout, replacement
from tools.check_pack import check_launch
from tools.pack_install import conversion


def _env(k, d=None):
    """DANKATTN_<k>, else the pre-2026-12 spelling OPUS_<k>."""
    return os.environ.get("DANKATTN_" + k, os.environ.get("OPUS_" + k, d))

torch.set_num_threads(os.cpu_count())
PAGE = 16384


CLIPS_V0 = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75)
CLIPS_V1 = tuple(1.0 - 0.025 * i for i in range(9))
CLIPS_V1_W8 = (1.0, 0.975, 0.95)
IMP = None  # importance stats: {key: (sum x^2, count)} from ref/calibrate.py


def load_calibration(path, allow_missing=False):
    if path is None:
        return None
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or not all(isinstance(data.get(k), dict) for k in ("s", "n")):
        raise ValueError("expected calibration dictionaries s and n")
    if not data["s"] or data["s"].keys() != data["n"].keys():
        raise ValueError("empty or mismatched calibration keys")
    for key, s in data["s"].items():
        n = data["n"][key]
        if (not isinstance(key, str) or not key or not isinstance(s, torch.Tensor)
                or not s.is_floating_point() or s.ndim not in (1, 2) or not s.numel()
                or not torch.isfinite(s).all() or (s < 0).any()):
            raise ValueError(f"{key}: invalid calibration moments")
        if s.ndim == 1:
            valid = type(n) is int and 0 < n <= 2**63 - 1
        else:
            valid = (isinstance(n, torch.Tensor) and n.shape == s.shape[:1]
                     and n.dtype in (torch.int32, torch.int64) and (n >= 0).all()
                     and (n > 0).any() and not s[n == 0].any())
        if not valid:
            raise ValueError(f"{key}: invalid calibration counts")
    return dict(s=data["s"], n=data["n"], allow_missing=allow_missing, used=set(), missing=set())


def importance(key, K, experts=None, stats=None):
    if stats is None:
        # Legacy Hy4 callers supply a partial global dictionary. Qwen passes
        # only validated, writer-local calibration data.
        if IMP is None or key not in IMP["s"]:
            return None
        stats = IMP
    if key not in stats["s"]:
        if not stats.get("allow_missing", False):
            raise ValueError(f"{key}: missing calibration statistics (use --allow-missing-stats to skip)")
        if "missing" in stats:
            stats["missing"].add(key)
            print(f"warning: uncalibrated {key}", file=sys.stderr)
        return None
    s, n = stats["s"][key], stats["n"][key]
    per_expert = experts is not None and (experts > 1 or "used" in stats)
    if s.shape != ((experts, K) if per_expert else (K,)):
        raise ValueError(f"{key}: incompatible calibration dimensions {tuple(s.shape)}")
    if "used" in stats:
        stats["used"].add(key)
    if per_expert:
        m = (s / n.clamp_min(1).double()[:, None]).float()
        # experts with no calibration rows fall back to the layer's mean importance
        empty = n == 0
        layer = (s.sum(0) / n.double().sum().clamp_min(1)).float()
        if empty.any():
            m[empty] = layer
        # few calibration rows per expert: blend with the layer-wide moments by row count
        wgt = (n.float() / (n.float() + 32.0))[:, None]
        m = wgt * m + (1 - wgt) * layer[None, :]
    else:
        m = (s / max(int(n), 1)).float()
    mean = m.mean(-1, keepdim=True)
    if not torch.isfinite(mean).all():
        raise ValueError(f"{key}: calibration mean overflow")
    m = m / mean.clamp_min(1e-30)
    if not torch.isfinite(m).all():
        raise ValueError(f"{key}: non-finite calibration weights")
    return m + 1e-3  # keep every channel slightly weighted


def hc_up_rows(H, HC):
    """Row order for hc.up: each 32-row fragment holds 8 channels x HC streams (s*8 + j),
    so the matmul epilogue can mix the streams of a channel without leaving the fragment."""
    order = []
    for f in range(H // 8):
        for st in range(HC):
            for j in range(8):
                order.append(st * H + 8 * f + j)
    return torch.tensor(order)


def gu_rows(I):
    """Row order for expert gate|up: fragment f holds gate rows 16f.. and up rows 16f..,
    so silu(gate) * up is computed inside the fragment."""
    order = []
    for f in range(I // 16):
        order += list(range(16 * f, 16 * f + 16)) + list(range(I + 16 * f, I + 16 * f + 16))
    return torch.tensor(order)


def tquant(w, bits, gs, clip=True, imp=None):
    """torch version of layout.quantize. w f32 [N, K] -> (int8 codes [N, K], f32 scales [N, G]).
    imp: optional per-input-channel importance [K] (or [N, K]); the clip search then
    minimises the importance-weighted squared error (diagonal-Hessian proxy)."""
    N, K = w.shape
    qmax, qmin = (7, -8) if bits == 4 else ((31, -32) if bits == 6 else (127, -128))
    g = w.reshape(N, K // gs, gs)
    amax = g.abs().amax(-1).clamp_min(1e-12)

    def stored(scale):
        result = scale.clamp_min(2**-24).half().float()
        if not torch.isfinite(result).all():
            raise ValueError("non-finite weight or FP16 scale overflow")
        return result

    best = stored(amax / qmax)
    wi = None
    if imp is not None:
        wi = (imp if imp.dim() == 2 else imp[None, :].expand(N, K)).reshape(N, K // gs, gs)
    if clip:
        berr = None
        clips = (CLIPS_V1 if bits == 4 else CLIPS_V1_W8) if imp is not None else (CLIPS_V0 if bits == 4 else (1.0,))
        for r in clips:
            s = best if r == 1 else stored(amax * r / qmax)
            q = torch.clamp(torch.round(g / s[..., None]), qmin, qmax)
            d2 = (q * s[..., None] - g) ** 2
            err = (d2 * wi).sum(-1) if wi is not None else d2.sum(-1)
            if not torch.isfinite(err).all():
                raise ValueError("non-finite quantization error")
            if berr is None:
                berr, best = err, s
            else:
                m = err < berr
                berr = torch.where(m, err, berr)
                best = torch.where(m, s, best)
    q = torch.clamp(torch.round(g / best[..., None]), qmin, qmax).to(torch.int8)
    return q.reshape(N, K), best


class Writer:
    def __init__(self, out, max_file=8 << 30, stats=None):
        self.stats = stats
        self.out, self.max_file = out, max_file
        self.files, self.cur, self.size = [], None, 0
        self.tensors = {}
        os.makedirs(out, exist_ok=True)

    def _open(self):
        if self.cur:
            self.cur.close()
        name = f"pack-{len(self.files):02d}.bin"
        self.files.append(name)
        self.cur = open(os.path.join(self.out, name), "xb")
        self.size = 0

    def put(self, data: bytes):
        if self.cur is None or self.size + len(data) > self.max_file:
            self._open()
        pad = (-self.size) % PAGE
        if pad:
            self.cur.write(b"\0" * pad)
            self.size += pad
        off = self.size
        self.cur.write(data)
        self.size += len(data)
        return len(self.files) - 1, off

    def raw(self, name, arr, dtype="f32"):
        a = np.ascontiguousarray(arr.astype(np.float32) if dtype == "f32" else arr)
        if dtype == "bf16":
            words = a.view(np.uint16).reshape(-1)
            for start in range(0, words.size, 1 << 20):
                if ((words[start:start + (1 << 20)] & 0x7f80) == 0x7f80).any():
                    raise ValueError(f"{name}: non-finite BF16 weight")
        elif not np.isfinite(a).all():
            raise ValueError(f"{name}: non-finite raw weight")
        f, o = self.put(a.tobytes())
        self.tensors[name] = dict(kind="raw", dtype=dtype, shape=list(a.shape), file=f, off=o, bytes=a.nbytes)

    def linear(self, name, w, bits, gs, n_pad=None, experts=1, rows=None, imp_key=None):
        """w: torch f32 [experts * N, K]. Codes then scales, one record."""
        EN, K = w.shape
        N = EN // experts
        if n_pad and n_pad > N:
            assert experts == 1
            w = torch.cat([w, torch.zeros(n_pad - N, K)], 0)
            N = n_pad
        if bits == 16:
            half = w.half()
            if not torch.isfinite(half).all():
                raise ValueError(f"{name}: non-finite FP16 weight")
            codes = pack_codes(half.numpy(), 16)
            fc, oc = self.put(codes.tobytes())
            self.tensors[name] = dict(kind="w", N=N, K=K, bits=16, gs=32, experts=experts,
                                      file=fc, off=oc, bytes=codes.nbytes, sfile=fc, soff=0, sbytes=0,
                                      rows=rows or {})
            err = half.float() - w
            return float(err.pow(2).sum() / w.pow(2).sum().clamp_min(1e-30))
        q, s = tquant(w, bits, gs, imp=importance(imp_key or name, K, stats=self.stats))
        codes = pack_codes(q.numpy(), bits)
        sc = pack_scales(s.numpy())
        fc, oc = self.put(codes.tobytes())
        fs, os_ = self.put(sc.tobytes())
        self.tensors[name] = dict(kind="w", N=N, K=K, bits=bits, gs=gs, experts=experts,
                                  file=fc, off=oc, bytes=codes.nbytes, sfile=fs, soff=os_, sbytes=sc.nbytes,
                                  rows=rows or {})
        err = (q.float().reshape(EN if experts > 1 else N, K // gs, gs) * s[..., None]).reshape(-1, K) - w
        return float(err.pow(2).sum() / w.pow(2).sum().clamp_min(1e-30))

    def linear_experts(self, name, w3, bits, gs, chunk=64, imp_key=None):
        """w3: torch bf16 [E, N, K], quantized `chunk` experts at a time to bound memory.
        Codes of all experts are contiguous (expert e at e * N*K*bits/8), then scales."""
        E, N, K = w3.shape
        cb = N * K * bits // 8
        assert (chunk * cb) % PAGE == 0
        if self.cur is None or self.size + E * cb + PAGE > self.max_file:
            self._open()
        scs, num, den, first = [], 0.0, 0.0, None
        imp_all = importance(imp_key or name, K, experts=E, stats=self.stats)
        for e0 in range(0, E, chunk):
            w = w3[e0:e0 + chunk].float().reshape(-1, K)
            imp = None
            if imp_all is not None:
                ce = min(chunk, E - e0)
                imp = imp_all[e0:e0 + ce][:, None, :].expand(ce, N, K).reshape(-1, K)
            q, s = tquant(w, bits, gs, imp=imp)
            f, o = self.put(pack_codes(q.numpy(), bits).tobytes())
            first = (f, o) if first is None else first
            scs.append(pack_scales(s.numpy()))
            err = (q.float().reshape(-1, K // gs, gs) * s[..., None]).reshape(-1, K) - w
            num += float(err.pow(2).sum()); den += float(w.pow(2).sum())
        sc = np.concatenate(scs)
        fs, os_ = self.put(sc.tobytes())
        self.tensors[name] = dict(kind="w", N=N, K=K, bits=bits, gs=gs, experts=E, file=first[0], off=first[1],
                                  bytes=E * cb, sfile=fs, soff=os_, sbytes=sc.nbytes, rows={})
        return num / max(den, 1e-30)

    def close(self):
        if self.cur:
            self.cur.close()
        if self.stats is not None:
            used, missing = len(self.stats["used"]), len(self.stats["missing"])
            print(f"calibration coverage: {used}/{used + missing} quantized tensors", flush=True)


def guess_repo(src):
    """Hub id for the manifest: from a Hugging Face cache path (models--Org--Name/snapshots/<rev>), else the
    directory name. DANKATTN_SOURCE_REPO / DANKATTN_SOURCE_REV override both guesses."""
    m = re.search(r"models--([^/]+)--([^/]+)/snapshots/", os.path.abspath(src))
    return f"{m.group(1)}/{m.group(2)}" if m else os.path.basename(os.path.normpath(src))


def guess_rev(src):
    m = re.search(r"/snapshots/([0-9a-f]{40})", os.path.abspath(src))
    return m.group(1) if m else "unknown"


def finalize(src, out):
    """Install assets from the same checkpoint, after optional PLE conversion."""
    src = Path(src)
    with conversion(out, lambda stage: check_launch(stage, "qwen")) as stage:
        manifest = json.loads((Path(out) / "manifest.json").read_text())
        config = json.loads((src / "config.json").read_text())["text_config"]
        if any(manifest["config"].get(k) != config.get(k) for k in ("vocab_size", "hidden_size", "num_hidden_layers")):
            raise ValueError("asset checkpoint does not match trunk configuration")
        for name in ("tokenizer.json", "chat_template.jinja"):
            asset = src / "tokenizer-compat" / name
            shutil.copyfile(asset if asset.is_file() else src / name, stage / name)


def main(src, out, calibration=None, allow_missing=False):
    stats = load_calibration(calibration, allow_missing)
    t0 = time.time()
    with replacement(out) as (stage, _), closing(Writer(stage, stats=stats)) as writer:
        write_trunk(src, stage, writer)
    print("done", time.time() - t0, "s")


def write_trunk(src, out, W):
    t0 = time.time()
    idx = json.loads((Path(src) / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = json.loads((Path(src) / "config.json").read_text())
    tc = cfg["text_config"]
    handles = {}

    def T(name, dtype=torch.float32):
        f = idx[name]
        if f not in handles:
            handles[f] = safe_open(os.path.join(src, f), framework="pt")
        return handles[f].get_tensor(name).to(dtype)

    rel = {}
    H, HC, R = tc["hidden_size"], tc["hc_count"], tc["hc_lowrank"]
    pre = "model.language_model."
    # qwen4 (dense SwiGLU) vs qwen4_exp / qwen4_moe (routed experts); the attention, GDN and
    # hyper-connection layers are the same code in transformers for all three
    dense = "num_experts" not in tc
    assert not (dense and tc.get("ple_layer_ids")), "dense Qwen4 with PLE layers is not a known layout"
    ffn_bits = int(_env("FFN_BITS", "8"))
    dbits = int(_env("DENSE_BITS", "8"))  # 8 (W8) or 16 (native FP16 dense weights)
    dgs = int(_env("DENSE_GS", "128"))  # W8 dense group size (64 halves hc/GDN gate error)
    # per-group override of DENSE_BITS, e.g. DENSE_BITS_MAP="gdn.in=8,lm_head=8,hc.up=16". Groups are the pack
    # tensors: gdn.in gdn.out attn.in attn.o moe.in moe.sdown hc.dn hc.up ple.kv lm_head (hc.* covers ahc, mhc, mix)
    groups = ("gdn.in", "gdn.out", "attn.in", "attn.o", "moe.in", "moe.sdown", "hc.dn", "hc.up", "ple.kv", "lm_head")
    bmap = {}
    for item in filter(None, (x.strip() for x in _env("DENSE_BITS_MAP", "").split(","))):
        g, _, b = item.partition("=")
        if g not in groups or b not in ("8", "16"):
            raise ValueError(f"DENSE_BITS_MAP: bad entry {item!r}")
        bmap[g] = int(b)
    gb = lambda g: bmap.get(g, dbits)
    lm_bits = int(_env("LMHEAD_BITS", str(gb("lm_head"))))
    # Writer.linear canonicalizes native half to gs=32. DENSE_GS itself
    # always denotes the group size for quantized projections.
    supported_layout("qwen", "dense", 8, dgs, "DENSE_GS")
    settings = [("DENSE_BITS", dbits, dgs), ("FFN_BITS", ffn_bits, 128), ("LMHEAD_BITS", lm_bits, 128)]
    settings.extend((g, gb(g), 64 if g == "hc.up" else dgs) for g in groups if g != "lm_head")
    for group, bits, gs in settings:
        supported_layout("qwen", "dense", bits, 32 if bits == 16 else gs, group)
    eb, egs = supported_layout("qwen", "expert", _env("EXPERT_BITS", "4"), _env("EXPERT_GS", "128"),
                               "EXPERT_BITS/EXPERT_GS")
    w8 = {x.strip() for x in _env("EXPERT_W8", "").split(",") if x.strip()}
    valid = {f"{i}{suffix}" for i in range(tc["num_hidden_layers"]) for suffix in ("", "gu", "dn")}
    if w8 - valid or (dense and w8):
        raise ValueError(f"invalid EXPERT_W8 layers: {sorted(w8)}")
    any16 = any(gb(g) == 16 for g in groups) or lm_bits == 16 or (dense and ffn_bits == 16)
    act_dtype = _env("ACT_DTYPE", "fp16" if any16 else "bf16")
    # GDN output gate: transformers uses output_gate_type, else hidden_act. Written out so the
    # engine reads one key (Flash-Next sets sigmoid; Qwen4 configs may leave it unset = silu).
    gate = tc.get("output_gate_type") or tc["hidden_act"]
    assert gate in ("sigmoid", "silu"), f"unsupported GDN output gate {gate}"
    tc = dict(tc, output_gate_type=gate)

    def hc(dst, p):
        dn = T(p + "input_mix_weight_down.weight")
        rows = {"down": [0, R]}
        if (p + "block_inject_weight.weight") in idx:
            dn = torch.cat([dn, T(p + "block_inject_weight.weight")], 0)
            rows["inject"] = [R, R + HC]
        rel[dst + ".dn"] = W.linear(dst + ".dn", dn, gb("hc.dn"), dgs, n_pad=32 * math.ceil(dn.shape[0] / 32), rows=rows)
        rel[dst + ".up"] = W.linear(dst + ".up", T(p + "input_mix_weight_up.weight")[hc_up_rows(H, HC)], gb("hc.up"), 64)
        W.raw(dst + ".norm", T(p + "hc_norm.weight").numpy())

    E = T(pre + "embed_tokens.weight", torch.bfloat16)
    W.raw("embed", E.view(torch.int16).numpy(), dtype="bf16")
    del E
    for L in range(tc["num_hidden_layers"]):
        p = f"{pre}layers.{L}."
        d = f"L{L}"
        hc(d + ".ahc", p + "attn_hyper_connection.")
        hc(d + ".mhc", p + "mlp_hyper_connection.")
        if tc["layer_types"][L] == "linear_attention":
            a = p + "linear_attn."
            ws = [T(a + "in_proj_qkv.weight"), T(a + "in_proj_z.weight"), T(a + "in_proj_b.weight"), T(a + "in_proj_a.weight")]
            n = [x.shape[0] for x in ws]
            rows = {"qkv": [0, n[0]], "z": [n[0], n[0] + n[1]], "b": [sum(n[:2]), sum(n[:3])], "a": [sum(n[:3]), sum(n)]}
            cat = torch.cat(ws, 0)
            rel[d + ".gdn.in"] = W.linear(d + ".gdn.in", cat, gb("gdn.in"), dgs, n_pad=32 * math.ceil(cat.shape[0] / 32), rows=rows)
            rel[d + ".gdn.out"] = W.linear(d + ".gdn.out", T(a + "out_proj.weight"), gb("gdn.out"), dgs)
            W.raw(d + ".gdn.conv", T(a + "conv1d.weight").reshape(-1, 4).numpy())
            W.raw(d + ".gdn.A_log", T(a + "A_log").numpy())
            W.raw(d + ".gdn.dt_bias", T(a + "dt_bias").numpy())
            W.raw(d + ".gdn.norm", T(a + "norm.weight").numpy())
        else:
            a = p + "self_attn."
            ws = [T(a + "q_proj.weight"), T(a + "k_proj.weight"), T(a + "v_proj.weight"), T(a + "indexer.index_qk_proj.weight")]
            n = [x.shape[0] for x in ws]
            rows = {"qg": [0, n[0]], "k": [n[0], sum(n[:2])], "v": [sum(n[:2]), sum(n[:3])], "idx": [sum(n[:3]), sum(n)]}
            cat = torch.cat(ws, 0)
            rel[d + ".attn.in"] = W.linear(d + ".attn.in", cat, gb("attn.in"), dgs, n_pad=32 * math.ceil(cat.shape[0] / 32), rows=rows)
            rel[d + ".attn.o"] = W.linear(d + ".attn.o", T(a + "o_proj.weight"), gb("attn.o"), dgs)
            for k in ["q_norm", "k_norm", "indexer.q_layernorm", "indexer.k_layernorm"]:
                W.raw(d + ".attn." + k, T(a + k + ".weight").numpy())
        m = p + "mlp."
        if dense:
            # Qwen4 dense SwiGLU: [gate; up] in plain halves (the engine's ffn_act reads gate at
            # j and up at I + j), down separate. Bits via DANKATTN_FFN_BITS (default W8 g128 like the
            # other dense weights; the real-model precision plan is still open).
            gu = torch.cat([T(m + "gate_proj.weight"), T(m + "up_proj.weight")], 0)
            rel[d + ".ffn.gu"] = W.linear(d + ".ffn.gu", gu, ffn_bits, 128, imp_key=d + ".ffn.gu")
            rel[d + ".ffn.dn"] = W.linear(d + ".ffn.dn", T(m + "down_proj.weight"), ffn_bits, 128)
            print(f"layer {L:2d} done {time.time() - t0:6.0f}s  ffn rel.err gu {rel[d + '.ffn.gu']:.2e} dn {rel[d + '.ffn.dn']:.2e}", flush=True)
            continue
        ws = [T(m + "gate.weight"), T(m + "shared_expert.gate_proj.weight"), T(m + "shared_expert.up_proj.weight"),
              T(m + "shared_expert_gate.weight")]
        n = [x.shape[0] for x in ws]
        cat = torch.cat(ws, 0)
        rows = {"router": [0, n[0]], "sgate_proj": [n[0], sum(n[:2])], "sup": [sum(n[:2]), sum(n[:3])], "sgate": [sum(n[:3]), sum(n)]}
        rel[d + ".moe.in"] = W.linear(d + ".moe.in", cat, gb("moe.in"), dgs, n_pad=32 * math.ceil(cat.shape[0] / 32), rows=rows)
        rel[d + ".moe.sdown"] = W.linear(d + ".moe.sdown", T(m + "shared_expert.down_proj.weight"), gb("moe.sdown"), dgs)
        bgu = 8 if (str(L) in w8 or f"{L}gu" in w8) else eb
        bdn = 8 if (str(L) in w8 or f"{L}dn" in w8) else eb
        rel[d + ".moe.gu"] = W.linear_experts(d + ".moe.gu", T(m + "experts.gate_up_proj", torch.bfloat16)[:, gu_rows(tc["moe_intermediate_size"])], bgu, egs)
        rel[d + ".moe.dn"] = W.linear_experts(d + ".moe.dn", T(m + "experts.down_proj", torch.bfloat16), bdn, egs)
        if (L + 1) in (tc.get("ple_layer_ids") or []):
            q = p + "ple."
            kv = torch.cat([T(q + "key_proj.weight"), T(q + "value_proj.weight")], 0)
            rel[d + ".ple.kv"] = W.linear(d + ".ple.kv", kv, gb("ple.kv"), dgs, rows={"key": [0, HC * H], "value": [HC * H, HC * H + H]})
            for k in ["norm_key", "norm_query", "norm_conv"]:
                W.raw(d + ".ple." + k, T(q + k + ".weight").numpy())
            W.raw(d + ".ple.conv", T(q + "conv1d.weight").reshape(-1, tc["ple_conv_kernel_size"]).numpy())
        print(f"layer {L:2d} done {time.time() - t0:6.0f}s  experts rel.err gu {rel[d + '.moe.gu']:.2e} dn {rel[d + '.moe.dn']:.2e}", flush=True)
    hc("mix", pre + "hyper_connection_mixer.")
    rel["lm_head"] = W.linear("lm_head", T("lm_head.weight"), lm_bits, 128)
    source = dict(repo=_env("SOURCE_REPO") or guess_repo(src), revision=_env("SOURCE_REV") or guess_rev(src))
    if "mini" in cfg:  # tools/mini_qwen4.py fixture
        source = dict(repo="mini_qwen4", revision=json.dumps(cfg["mini"], sort_keys=True))
    overrides = (" with " + ", ".join(f"{g} W{b}" for g, b in sorted(bmap.items()))) if bmap else ""
    default_prec = (f"ffn W{ffn_bits}g128 clip-RTN; other dense W{dbits}g{dgs} (hc.up g64); embed bf16; vectors f32; activations {act_dtype}" if dense
                    else f"experts W{_env('EXPERT_BITS', '4')}g{_env('EXPERT_GS', '128')} clip-RTN (W8: {_env('EXPERT_W8', 'none')}); dense W{dbits}g{dgs}{overrides} (hc.up g64, lm_head W{lm_bits}); embed bf16; vectors f32; activations {act_dtype}")
    layout = {"hc_up": "streams_interleaved_8"}
    if dense:
        layout["ffn_gu"] = "gate_then_up"
    else:
        layout["moe_gu"] = "gate_up_interleaved_16"
    man = dict(format="opus-pack-v0", source=source, model_type=cfg.get("model_type", "qwen4_exp"),
               precision=_env("PRECISION", default_prec),
               config=tc, files=W.files, tensors=W.tensors, rel_mse=rel, layout=layout)
    if act_dtype != "bf16":
        man["act_dtype"] = act_dtype
    # features an engine must implement to run this pack (engine/model.mm refuses unknown ones)
    has_w16 = any(isinstance(t, dict) and t.get("bits") == 16 for t in W.tensors.values())
    req = (["act_fp16"] if act_dtype == "fp16" else []) + (["w16"] if has_w16 else [])
    if req:
        man["requires"] = req
    with (out / "manifest.json").open("x") as f:
        json.dump(man, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src")
    parser.add_argument("out")
    parser.add_argument("calibration", nargs="?")
    parser.add_argument("--allow-missing-stats", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if args.finalize:
        finalize(args.src, args.out)
    else:
        main(args.src, args.out, args.calibration, args.allow_missing_stats)
