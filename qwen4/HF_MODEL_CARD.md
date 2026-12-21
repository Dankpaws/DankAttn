---
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
license: apache-2.0
library_name: dankattn
pipeline_tag: image-text-to-text
tags:
  - apple-silicon
  - metal
  - moe
  - 4-bit
  - vision
  - multimodal
  - speculative-decoding
  - mtp
  - dflash2
  - dankattn
---

# Qwen4-35B-A3B (DankAttn Pack: `pack-qwen4-35b-w4g64-cal` — 32 GB+ Macs)

Pre-packed weights for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`qwen4_moe`) formatted for the [DankAttn](https://github.com/Dankpaws/DankAttn) Metal 4 inference engine on Apple Silicon (requires DankAttn **`v2026.12.06+`** for native vision + faster DFlash2; older builds ignore `vision/` and remain text-only).

Includes the full 40-layer hybrid text decoder (30 Gated DeltaNet linear-attention layers + 10 Qwen Sparse Attention `kv8` layers, 4-stream Hyper-Connections, 256-expert top-8 MoE + shared expert), the native **MTP** drafter (`pack-mtp-00.bin`), the **32K-token W4 sub draft head** (`pack-dh-00.bin`), the standalone **`RadixArk/Qwen4-35B-A3B-Dflash2`** overlay drafter (`pack-df2-00.bin` + `dflash2_manifest.json`, drafts up to 8 tokens in one 5-layer pass), the SSD-resident 4-bit PLE n-gram table (`ngram.bin` + `ngram.json`), `manifest.json`, `tokenizer.json`, and `chat_template.jinja`.

> DankAttn [actively maintains](https://github.com/Dankpaws/DankAttn#models) this W4 pack for
> 32 GB Macs and [Prime](https://huggingface.co/Dankpaws/Qwen4-35B-A3B-DankAttn-Prime) for 64 GB+ Macs.
> Prime is the main development target. The original [W8 pack](https://huggingface.co/Dankpaws/Qwen4-35B-A3B-DankAttn-w8)
> is a separate [legacy download](https://github.com/Dankpaws/DankAttn/blob/main/docs/support.md#legacy-packs).

## Quantization & Pack Layout

Mixed-precision quantization calibrated with importance-weighted clip search (`calib-2048.pt`) for the **32 GB Apple Silicon** profile:

- **Routed MoE experts (40 layers + MTP, 256 experts, top-8, `moe_inter=512`)**: DankAttn **W4-g64** (4-bit symmetric int4, group size 64, importance-calibrated clip-searched RTN)
- **Dense projections (GDN, QSA, routers, shared experts, Hyper-Connections, `lm_head`)**: DankAttn **W8-g128** (`hc.up` at `g64`)
- **Speculative drafters**: **`RadixArk/Qwen4-35B-A3B-Dflash2`** W4-g64 + selector overlay (`pack-df2-00.bin`, auto-selected by default via `DANKATTN_DRAFTER=auto|dflash2|mtp|none`; engines before 2026-12-06 read `OPUS_DRAFTER`) + native MTP (`pack-mtp-00.bin`), both paired with the **32K-token W4 sub draft head** (`pack-dh-00.bin`, 33 MB)
- **Token embeddings (`embed_tokens`) & norms/vectors**: BF16 / f32
- **PLE n-gram embedding table (~20.5B params, layer 2)**: **4-bit g32 affine** (`11.9 GiB` on SSD, mmapped with a 128 MB lock-free RAM row cache — **0 GiB wired GPU RAM**)
- **KV caches**: runtime `kv8` on the 10 QSA layers (`10.75 KB/tok`)
- **Burst Speculative Editing**: enabled by default (`DANKATTN_BURST_EDIT=1`, `DANKATTN_LK=1`). Spots verbatim spans from conversation history, `<think>` blocks, or explicit OpenAI `prediction` / `speculate_buffers` inputs and verifies 32–256 rows at once through the prefill path. Set `DANKATTN_BURST_EDIT=0` to restore legacy streak thresholds or `DANKATTN_LK=0` to disable lookup/burst completely.
- **Vision tower**: **included** as a standalone W8-g64 sub-pack (`vision/`, 471 MB, 27 blocks, out 2048). DankAttn `v2026.12.06+` loads it automatically when present (`DANKATTN_VISION=0` skips it); older builds ignore `vision/` and run text-only.

### Quality & Determinism (vs BF16 Reference)

Historical results first recorded in `a33fd57` unless otherwise specified. Measured on 5 × 512-token held-out docs + code sequences against the PyTorch f32/BF16 reference:

- **5 × 512 docs + code, mean KL**: **`0.065`** (`0.054 / 0.075 / 0.092 / 0.041 / 0.063`) — worst-case KL `2.3–2.9` (vs `8.3` uncalibrated)
- **Top-1 agreement**: **`90.7%`**
- **Full wikitext-2 test set, 24 × 512, decode path (against an f32 reference of the BF16 weights, `v2026.12.05`, `b3ed4e5`)**: mean KL **`0.0986`**, top-1 **`87.4%`** (the docs + code set above is an easier, shorter sample)
- **Same-build checks** on M5 Ultra (`b3ed4e5`) matched 110/110 replies with speculation on versus off at both `T=0` and `T=1.0`. Fast prefill can differ from decode. The engine uses different split-K tables for Ultra/Max and smaller GPUs, so score hashes can differ. Compare against a trusted baseline for the same GPU, build, settings and pack.

## Hardware & Memory Requirements

- **Apple Silicon with Metal 4 / `MetalPerformancePrimitives`** (M5 MacBook Pro 32 GB, M5 Ultra Mac Studio 96 GB).
- **Unified memory** at `fb3e2ad` starts with about 21.7 GB of mapped weights. The CLI selects 65,536 tokens on a 32 GB Mac, 262,144 on 64 GB and 1,048,576 on 96 GB or more. Extra lanes are opt-in. Available wired memory determines what fits.
- **32 GB Macs** may need smaller prefill buffers at 64K–128K. The build defaults to 2,048 rows on these machines. From the source tree, use `DANKATTN_MP=512 sh build.sh qwen4` (legacy compiler flag `-DOPUS_MP=512`) or reduce `--cap`. A 128K context is an override with no guaranteed fit.
- **Storage**: **~33.0 GB** on local SSD (`~20.6 GB` trunk + MTP + draft head + DFlash2 + `471 MB` `vision/` + `11.9 GiB` `ngram.bin`).

## Quickstart

Check the [hardware notes](https://github.com/Dankpaws/DankAttn#hardware) first. M4 Max has a known
Qwen4 correctness issue. See [SSD cache settings](https://github.com/Dankpaws/DankAttn/blob/main/docs/install.md#ssd-prefix-cache-storage)
to control retention of unencrypted conversation prefixes.

```sh
# 1. Install DankAttn (v2026.12.06+)
curl -fsSL https://raw.githubusercontent.com/Dankpaws/DankAttn/main/install.sh | sh

# 2. Download this pack (~33.0 GB, includes vision/)
dankattn pull qwen4-35b

# 3. Run OpenAI-compatible server (auto-sizes context for 32 GB vs 64 GB+ Macs)
dankattn run qwen4-35b
```

## Historical benchmarks (`v2026.12.05`, `b3ed4e5`, M5 Ultra 96 GB, protocol v0.3)

Medians over 110 SPEED-Bench prompts at `T=1.0`, one request at a time; full runs with raw logs at [bench.dankpaws.com](https://bench.dankpaws.com/).

| Workload | Result | Notes |
| :--- | :---: | :--- |
| Speculative decode (DFlash2 + 3-gram lookup) | **237.8 tok/s** | `2.75` tokens per verify round; 110/110 identical to plain decode |
| Plain decode | **123.8 tok/s** | `122.5` at 1K context, `112.0` at 100K |
| Prefill 8K / 32K / 100K | **8,193 / 7,993 / 7,518 tok/s** | |
| 2 / 4 / 8 concurrent streams (aggregate) | **225.8 / 220.4 / 211.9 tok/s** | one decode slot; streams queue |
| Native 1M context (`cap=1,048,576` + 4 × 32K lanes) | **~48 GiB total system wired** | `DANKATTN_KV8=1` (`OPUS_KV8=1` before 2026-12-06), ~38 GiB headroom on a 96 GB Mac Studio |

## Attribution & License

Derived from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Alibaba Qwen Team) and [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (RadixArk). Licensed under **Apache 2.0** (matching upstream). The DankAttn engine itself is MIT-licensed.
