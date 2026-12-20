"""Pack the PLE n-gram table of a BF16 Qwen4-family checkpoint into the SSD table the engine reads
(engine/ngram.mm): MLX-style 4-bit affine rows, groups of 32 along the head dim, bf16 scale and bias
per group (w = scale * q + bias), 8 codes per uint32 little-nibble-first. Writes one file per shard,
ngram-000.bin ... (codes, scales, biases, each page-aligned), and ngram.json (shard offsets + hash
constants) into the pack directory.

  python -P tools/ngram_pack.py CKPT PACK_DIR [PLE_LAYER] [--bf16] [--one-file] [--bits=8 [--inline]]

--bits=8: 8-bit affine codes (same groups, bf16 scale and bias; 1 byte per code), about half the BF16 table. Its quality
cost on Qwen4-35B-A3B was not measurable (wikitext 6x512 paired, 2026-12-09), against +0.013 KL for 4-bit. --inline
stores each row's scales and biases beside its codes (one page per cold row). Both declare requires ["ngram_q8"]
(plus "ngram_inline").

One file per shard because macOS serializes page faults per file: a cold prefill faults ~16 random rows per
token across the table, and on a single 12.8 GB file those faults queue in the kernel (cold 8K-token prefill,
W4 table, M5 Ultra 2026-12-09: 2.3 s with one file vs 1.65 s split, engine fault cap on both; 7.7 s with neither).
--one-file writes the older single ngram.bin. tools/ngram_split.py splits an existing one byte for byte.

--bf16 writes no ngram.bin: ngram.json points the engine at the checkpoint's own BF16 shards inside its
safetensors files (absolute paths, so the checkpoint must stay where it is), exact and with no extra disk.
Such a table declares requires=["ngram_bf16"]; engines that predate it misread it, newer ones check.

The hash constants are computed by convert/ngram_consts.py (the transformers rule) and checked
against the buffers the checkpoint ships (layer_multipliers, ngram_heads_offsets,
ngram_heads_vocab_sizes), so a rule change upstream fails here instead of silently mis-indexing.
Reports the table's relative MSE from quantization.
"""
import json, os, sys, time
import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tools import pack_install
from convert.ngram_consts import ngram_meta

GROUP = 32
PAGE = 16384
BF16 = "--bf16" in sys.argv
ONE_FILE = "--one-file" in sys.argv
INLINE = "--inline" in sys.argv
BITS = 4
for a in sys.argv:
    if a.startswith("--bits="):
        BITS = int(a.split("=", 1)[1])
assert BITS in (4, 8), "--bits=4 or --bits=8"
assert not INLINE or BITS == 8, "--inline is an 8-bit layout"
sys.argv = [a for a in sys.argv if a not in ("--bf16", "--one-file", "--inline") and not a.startswith("--bits=")]
QMAX = (1 << BITS) - 1
src, out = os.path.abspath(sys.argv[1]), sys.argv[2]
cfg = json.load(open(os.path.join(src, "config.json")))
tc = cfg["text_config"]
ple_ids = tc.get("ple_layer_ids") or []
assert len(ple_ids) == 1, f"one PLE layer supported, config has {ple_ids}"
L = int(sys.argv[3]) if len(sys.argv) > 3 else ple_ids[0] - 1  # same (L + 1) rule as convert/pack.py
idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
pre = f"model.language_model.layers.{L}.ple.ple_embedding."
handles = {}


def get(name):
    f = idx[name]
    if f not in handles:
        handles[f] = safe_open(os.path.join(src, f), framework="pt")
    return handles[f].get_tensor(name)


# hash constants: the rule, then the checkpoint's own buffers must agree
sizes, offs, mult = ngram_meta(tc, 0)
ck = {k: get(pre + k).tolist() for k in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")}
assert ck["ngram_heads_vocab_sizes"] == sizes, ("head sizes differ", ck["ngram_heads_vocab_sizes"][:3], sizes[:3])
assert ck["ngram_heads_offsets"] == offs, "head offsets differ"
assert [int(m) for m in ck["layer_multipliers"]] == mult, ("multipliers differ", ck["layer_multipliers"], mult)
print("hash constants match the checkpoint:", len(sizes), "heads, sizes", sizes[:2], "...", flush=True)

names = sorted([k for k in idx if k.startswith(pre + "ngram_embedding.shard_")],
               key=lambda k: int(k.split("shard_")[1].split(".")[0]))
assert len(names) == tc.get("split_ngram_parts", len(names)), (len(names), tc.get("split_ngram_parts"))
heads = (tc["ngram_size"] - 1) * tc["heads_per_ngram"]
dim = tc["ple_embed_dim"] // heads
assert dim % GROUP == 0 and dim % 8 == 0, dim


def st_offset(name):
    """Byte offset of a BF16 [rows, dim] tensor's data inside its safetensors file, checked."""
    fp = os.path.join(src, idx[name])
    with open(fp, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(n))
    t = hdr[name]
    assert t["dtype"] == "BF16" and len(t["shape"]) == 2 and t["shape"][1] == dim, (name, t["dtype"], t["shape"])
    a, b = t["data_offsets"]
    assert b - a == t["shape"][0] * dim * 2, (name, a, b)
    return fp, 8 + n + a, t["shape"][0]


with pack_install.in_place(out):
    os.makedirs(out, exist_ok=True)
    if BF16:
        shards = []
        for n in names:
            fp, off, R = st_offset(n)
            shards.append(dict(file=fp, rows=R, w=off))
        assert len({s["rows"] for s in shards}) == 1, "non-uniform shards"
        assert shards[0]["rows"] * len(shards) >= offs[-1] + sizes[-1], "table smaller than the hash range"
        eos = tc["eos_token_id"][0] if isinstance(tc["eos_token_id"], list) else tc["eos_token_id"]
        json.dump(dict(ngram_size=tc["ngram_size"], heads_per_ngram=tc["heads_per_ngram"], dim=dim, group=GROUP, eos=eos,
                       head_sizes=sizes, head_offsets=offs, mult=mult, shards=shards, bits=16, requires=["ngram_bf16"],
                       source=dict(layer=L, bits=16, rel_mse=0.0)), open(os.path.join(out, "ngram.json"), "w"))
        print(f"done: {len(shards)} BF16 shards x {shards[0]['rows']} rows, dim {dim}, read in place from {src}")
        sys.exit(0)
    shards, files, num, den, t0 = [], [], 0.0, 0.0, time.time()
    fh = None


    def put(b):
        pos = fh.tell()
        fh.write(b)
        pad = (-fh.tell()) % PAGE
        if pad:
            fh.write(b"\0" * pad)
        return pos


    try:
        for i, n in enumerate(names):
            fname = "ngram.bin" if ONE_FILE else f"ngram-{i:03d}.bin"
            if fh is None or fh.name != os.path.join(out, fname):
                if fh is not None:
                    fh.close()
                fh = open(os.path.join(out, fname), "wb")
                files.append(fh.name)
            w = get(n).float()  # [rows, dim]
            R = w.shape[0]
            assert w.shape[1] == dim, (n, w.shape)
            g = w.view(R, dim // GROUP, GROUP)
            lo, hi = g.amin(-1), g.amax(-1)
            # scale and bias are stored in bf16, so quantize against the rounded values
            s = ((hi - lo) / QMAX).clamp_min(1e-12).bfloat16().float()
            b = lo.bfloat16().float()
            q = ((g - b[..., None]) / s[..., None]).round().clamp(0, QMAX)
            deq = (s[..., None] * q + b[..., None]).bfloat16().float()  # the engine's bf16(scale*q + bias)
            num += float((deq - g).pow(2).sum()); den += float(g.pow(2).sum())
            rec = dict(file=fname, rows=R)  # relative: engine resolves it against ngram.json's directory
            if BITS == 8 and INLINE:
                # one record per row: bf16 scale[G], bf16 bias[G], uint8 code[dim] (4 + 4 groups + 128 codes = 144 B for
                # Qwen4), so a cold row is one page fault instead of three (codes, scales, biases in separate regions)
                G = dim // GROUP
                rows = np.concatenate([s.bfloat16().view(torch.int16).numpy().view(np.uint8).reshape(R, 2 * G),
                                       b.bfloat16().view(torch.int16).numpy().view(np.uint8).reshape(R, 2 * G),
                                       q.to(torch.uint8).numpy().reshape(R, dim)], axis=1)
                rec["w"] = put(np.ascontiguousarray(rows).tobytes())
            else:
                if BITS == 8:
                    codes = q.to(torch.uint8).numpy().reshape(R, dim)  # one byte per code, in dim order
                else:
                    qi = q.to(torch.int64).view(R, dim // 8, 8)
                    word = torch.zeros(R, dim // 8, dtype=torch.int64)
                    for k in range(8):
                        word |= qi[..., k] << (4 * k)
                    codes = word.to(torch.int32).numpy().astype("<u4")
                rec["w"] = put(codes.tobytes())
                rec["s"] = put(s.bfloat16().view(torch.int16).numpy().tobytes())
                rec["b"] = put(b.bfloat16().view(torch.int16).numpy().tobytes())
            shards.append(rec)
            if i % 16 == 15 or i == len(names) - 1:
                print(f"shard {i + 1}/{len(names)} rows {R} {time.time() - t0:.0f}s rel.mse {num / den:.3e}", flush=True)
    finally:
        if fh is not None:
            fh.close()
    assert len({s["rows"] for s in shards}) == 1, "non-uniform shards"
    assert shards[0]["rows"] * len(shards) >= offs[-1] + sizes[-1], "table smaller than the hash range"
    eos = tc["eos_token_id"][0] if isinstance(tc["eos_token_id"], list) else tc["eos_token_id"]
    json.dump(dict(ngram_size=tc["ngram_size"], heads_per_ngram=tc["heads_per_ngram"], dim=dim, group=GROUP, eos=eos,
                   head_sizes=sizes, head_offsets=offs, mult=mult, shards=shards,
                   **(dict(bits=8, requires=["ngram_q8"] + (["ngram_inline"] if INLINE else []),
                           layout="inline" if INLINE else "regions") if BITS == 8 else {}),
                   source=dict(layer=L, bits=BITS, rel_mse=num / den)), open(os.path.join(out, "ngram.json"), "w"))
    print(f"done: {len(shards)} shards x {shards[0]['rows']} rows in {len(files)} file(s), dim {dim}, "
          f"{sum(os.path.getsize(f) for f in files) / 2**30:.2f} GiB, "
          f"rel.mse {num / den:.3e}, {time.time() - t0:.0f}s")
