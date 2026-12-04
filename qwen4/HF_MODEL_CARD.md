---
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
license: apache-2.0
library_name: dankattn
pipeline_tag: text-generation
tags:
  - apple-silicon
  - metal
  - moe
  - 4-bit
  - speculative-decoding
  - mtp
  - dankattn
---

# Qwen4-35B-A3B (DankAttn Pack: `pack-qwen4-35b-w4g64-cal`)

Pre-packed weights for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`qwen4_moe`) formatted for the [DankAttn](https://github.com/Dankpaws/DankAttn) Metal 4 inference engine on Apple Silicon.

Includes the full 40-layer hybrid text decoder (30 Gated DeltaNet linear-attention layers + 10 Qwen Sparse Attention `kv8` layers, 4-stream Hyper-Connections, 256-expert top-8 MoE + shared expert), the native **Multi-Token Prediction (MTP)** drafter overlay (`pack-mtp-00.bin`), the SSD-resident 4-bit Per-Layer N-gram Embedding (PLE) table (`ngram.bin` + `ngram.json`), `manifest.json`, `tokenizer.json`, and `chat_template.jinja`. The weights are repacked into DankAttn's register-direct Metal 4 format (`pack-*.bin`), so they do not load in Transformers, MLX, or llama.cpp.

## Quantization & Pack Layout

Mixed-precision quantization calibrated with importance-weighted clip search (`calib-2048.pt`) so the full model + native MTP speculation fits inside **32 GB Apple Silicon unified memory**:

- **Routed MoE experts (40 layers + MTP, 256 experts, top-8, `moe_inter=512`)**: DankAttn **W4-g64** (4-bit symmetric int4, group size 64, importance-calibrated clip-searched RTN)
- **Dense projections (GDN, QSA, routers, shared experts, Hyper-Connections, `lm_head`)**: DankAttn **W8-g128** (`hc.up` at `g64`)
- **MTP draft `lm_head`**: DankAttn **W4-g128**
- **Token embeddings (`embed_tokens`) & norms/vectors**: BF16 / f32
- **PLE n-gram embedding table (~20.5B params, layer 2)**: **4-bit g32 affine** (`11.9 GiB` on SSD, mmapped with a 128 MB lock-free RAM row cache — **0 GiB wired GPU RAM**)
- **KV caches**: runtime `kv8` on the 10 QSA layers (only 2 KV heads × 256 head dim = `10.75 KB/tok`)
- **Vision tower**: omitted (text-only engine)

### Quality & Determinism (vs BF16 Reference)

Measured on 5 × 512-token held-out docs + code sequences against the PyTorch f32/BF16 reference (`8a7f6cc`):

- **Mean KL**: **`0.065`** (`0.054 / 0.075 / 0.092 / 0.041 / 0.063`) — down from `0.072` uncalibrated, with worst-case KL cut from `8.3` → `2.3–2.9`
- **Top-1 agreement**: **`90.7%`**
- **Bit-exactness**: `vtest` (4 & 16 rows) `0.000e+00` max logit diff; `ptest` (chunk 16 vs 2048) bit-identical; `spec` 256/256 identical to plain greedy; 4-lane `jtest` 132/132 exact

## Hardware & Memory Requirements

- **Apple Silicon with Metal 4 / `MetalPerformancePrimitives`** (M5 Ultra Mac Studio 96 GB & Base M5 MacBook Pro 32 GB).
- **Unified Memory**: **~21.3 GB** mapped weights + ~2 GB GPU state at 64k–128k context (**fits 32 GB unified memory**).
- **Storage**: **~32 GB** on local SSD (`~20 GB` trunk + MTP + `11.9 GiB` `ngram.bin`).

## Quickstart

```sh
# 1. Install DankAttn (compiles Metal 4 binaries in ~4s)
curl -fsSL https://raw.githubusercontent.com/Dankpaws/DankAttn/main/install.sh | sh

# 2. Download this pack (~32 GB)
dankattn pull qwen4-35b

# 3. Run OpenAI-compatible server (auto-sizes context for 32 GB vs 64 GB+ Macs)
dankattn run qwen4-35b
# or background daemon:
dankattn serve qwen4-35b start
dankattn serve qwen4-35b smoke
```

## Benchmarks

Measured on `pack-qwen4-35b-w4g64-cal` (DankAttn Metal 4 `DANKATTN_MTL4=1`, `OPUS_NG_CACHE_MB=128`, `kv8`, native MTP + 3-gram lookup speculation; bit-identical `score` hash `ea150c2d649a20cd` on both machines):

### Apple M5 Ultra Mac Studio (96 GB)

| Workload | Result | Notes |
| :--- | :---: | :--- |
| Live HTTP `:8343` 800-tok code (end-to-end) | **183.9–185.6 tok/s wall** | `cap=131072`, MTP + lookup ON, TTFT ~24 ms |
| Plain Decode `M=1` (`prof`, ctx=256) | **113.3 tok/s GPU** (`8.824 ms/step`) | `M=4`: `10.67 ms`, `M=8`: `11.80 ms` |
| MTP Draft Call (`mprof`) | **0.661 ms/draft** | Native 1-layer full-attn MTP head |
| CLI Speculative (`ids512` / `ids_e1` / `code_low`) | **174.6 / 412.0 / 425.0 tok/s wall** | 256/256 exact greedy match vs plain |
| 4-Lane Joint Speculation (`jtest`, `spec=1`) | **296.1 tok/s aggregate** | `74.0 tok/s/lane`, 132/132 exact |
| Prefill (`ptest`, chunk 2048) | **2,328 tok/s GPU** | Bit-identical to chunk 16 |
| Startup (`:8343` cold load) | **3 s** | `21.3 GB` mapped |

### Apple M5 MacBook Pro (32 GB, stock macOS `wired_limit_mb=0`)

| Workload | Result | Notes |
| :--- | :---: | :--- |
| `vtest` (16 rows) & `score` (512 tok) | **16/16 `0.000e+00`** | Hash `ea150c2d649a20cd` (matches M5 Ultra) |
| Plain Decode (`spec` plain) | **29.9–30.0 tok/s wall** | `M=1` `prof`: `17.73 ms`, `M=4`: `28.03 ms` |
| CLI Speculative (`ids512` / `code_low`, 128 tok) | **42.7 / 91.3 tok/s wall** | 128/128 exact greedy match vs plain |
| Startup (CLI cold load) | **0.4–0.6 s** | `21.3 GB` mapped, zero `sudo sysctl` needed |

## Attribution & License

Derived from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Alibaba Qwen Team), repacked into DankAttn mixed-precision format (W4-g64 calibrated routed experts, W8-g128 dense/attention/unembed, 4-bit g32 SSD-resident PLE n-gram table). Licensed under **Apache 2.0** (matching upstream). The DankAttn engine itself is MIT-licensed.
