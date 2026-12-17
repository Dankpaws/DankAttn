---
base_model: mistralai/NemoChonk-Nano-95B-A7B-Preview
base_model_relation: quantized
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
library_name: dankattn
pipeline_tag: image-text-to-text
tags:
  - apple-silicon
  - metal
  - moe
  - mxfp4
  - mxfp8
  - vision
  - multimodal
  - speculative-decoding
  - mtp
  - dankattn
---

# NemoChonk-Nano-95B-A7B-Preview (DankAttn Day-0 Pack — 96 GB+ Macs)

> **Day-0 Pack Notice:** This is the initial **Day-0** DankAttn pack for [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), published on release day (2026-12-17). Pack layout, size, and engine kernels are actively being optimized — expect potential pack format refinements, smaller disk/wired footprints, and full benchmark-suite measurements to follow.

Pre-packed native-precision weights for [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) formatted for the [DankAttn](https://github.com/Dankpaws/DankAttn) Metal 4 inference engine on Apple Silicon.

Includes the full 40-block hybrid text decoder (32 Gated DeltaProduct linear-attention blocks + 8 DSA sparse multi-query attention blocks with per-layer FP8 top-2048 indexers, 3-stream wide residuals, 28 latent MoE blocks with 512 routed experts top-10 + shared expert, 4 dense FFNs), the native depth-3 **MTP** speculative drafter (`pack-mtp-00.bin`), the standalone **Pixtral ViT** + 2×2 patch-merger vision overlay (`pack-vision-00.bin`), `manifest.json`, `params.json`, and `tekken.json` (Tekken v15).

## Quantization & Pack Layout

Preserves the checkpoint's native serving precision (no re-quantization of routed experts, no GPTQ):

- **Routed MoE experts (28 layers + MTP, 512 experts, top-10, latent 768 → hidden 4096)**: Native **MXFP4** (E2M1, group size 32, exact UE8M0 power-of-two scales)
- **Sparse-MQA (`wq/wk/wv/wo`), indexer `wq_b`, dense FFNs, shared experts, MTP linear/MQA/shared**: Native **MXFP8** (E4M3FN, group size 32, exact UE8M0 power-of-two scales matching checkpoint `qscale_weight`)
- **GDP recurrent mixers, latent `down_proj`/`up_proj`, indexer `wk`/`weights_proj`, embeddings, `lm_head`, norms, Pixtral ViT overlay**: **BF16** (FP32 router logits/biases, GDP decay/beta, and wide-residual FMA)
- **KV caches**: Runtime FP8 (128-group power-of-two scales) on the 8 trunk DSA sparse-MQA layers (`~4 KB/tok` + `~1 KB/tok` FP8 indexer K cache); BF16 KV on the MTP block
- **Speculative decoding**: Native depth-3 MTP (`pack-mtp-00.bin`) with 3-gram prefix lookup when the overlay is absent

### Preliminary Quality & Determinism (Day-0, vs PyTorch FP32 Golden Reference)

Measured on Mac Studio (M5 Ultra, 96 GB) against the standalone PyTorch FP32 golden reference (`compare_fixtures.py`):

| Prompt | Rows | KL(golden ‖ DankAttn) | PyTorch BF16 Reference | Top-1 Agree | Top-20 Overlap |
|---|---:|---:|---:|---:|---:|
| `raw_paris` | 20 | **2.42e-3** | 3.6e-3 | **95.0%** | 95.3% |
| `raw_code` | 26 | **3.78e-3** | 4.8e-3 | **100.0%** | 96.4% |
| `chat_primes` | 24 | 2.06e-2 | 1.1e-2 | 91.7% | 94.2% |
| `long_3k` (DSA top-2048 active) | last 8 / all 3,072 | **4.39e-2** | 4.0e-2 | **100.0% / 99.35%** | 94.1% |

- **Bit-exactness:** Full 40-block `vtest` (`M=1` vs `M=16`) and `pfcheck` both **`0.000e+00` PASS**.
- Full held-out perplexity, vision fixture parity, and multi-workload benchmark suites are **TBD** (in progress).

## Hardware & Memory Requirements

- **Apple Silicon with Metal 4 / `MetalPerformancePrimitives`** (Mac Studio M5 Ultra 96 GB recommended; `iogpu.wired_limit_mb=90112`).
- **Unified Memory (Day-0 pack):** **~72.1 GiB** wired estimate at `cap=4096` (~80.3 GiB at native 1M context with both overlays). *Note: This Day-0 pack currently includes redundant FP16 compatibility buffers (~12.5 GiB) that are slated for cleanup in a follow-up pack revision.*
- **Storage:** **~70 GiB** on SSD (`pack-00.bin`..`pack-17.bin` + `pack-mtp-00.bin` + `pack-vision-00.bin`).

## Quickstart

```sh
# 1. Build DankAttn with NemoChonk support (feat/nemochonk or next release)
sh build.sh nemochonk

# 2. Download this pack
hf download Dankpaws/NemoChonk-Nano-95B-A7B-Preview-DankAttn --local-dir ./nemochonk-pack

# 3. Start OpenAI / Anthropic-compatible server on :8345
NEMOCHONK_PACK=./nemochonk-pack NEMOCHONK_CAP=16384 server/nemochonk_serve.sh start
```

Requires a Tekken v15 loader (`mistral-common==2.0.0rc1` or `tiktoken`) alongside the DankAttn server dependencies. Install `opencv-python-headless` for vision. Supports `reasoning_effort` (`low`, `high` default, `max`) and separates `reasoning_content` / Anthropic thinking blocks automatically.

## Preliminary Day-0 Speeds (M5 Ultra 96 GB, `feat/nemochonk`)

Early Day-0 bring-up and Wave-3 kernel numbers (full protocol v0.4 benchmark suite and additional optimizations in progress):

| Workload | Day-0 Result | Notes |
| :--- | :---: | :--- |
| Speculative decode (MTP depth-3, 128 tok) | **90.5 tok/s** | 1.71× vs AR; 79.5% draft acceptance (89/112) |
| Plain AR decode (128 tok) | **53.0 tok/s** | 18.5 ms/tok GPU |
| Prefill (3,072 tok, DSA active) | **2,555.9 tok/s** | `PFM=512` + `mmp` + `nc_dsa_prefill` (up from 387.6 tok/s initial baseline) |

## Attribution & License

Derived from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral × NVIDIA). Licensed under the **Mistral 5 Ecosystem Open-Weight License** (see [LICENSE.md](LICENSE.md)). The DankAttn engine itself is MIT-licensed.
