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

# NemoChonk-Nano-95B-A7B-Preview (DankAttn Prime)

[`Dankpaws/NemoChonk-Nano-95B-A7B-Preview-DankAttn-Prime`](https://huggingface.co/Dankpaws/NemoChonk-Nano-95B-A7B-Preview-DankAttn-Prime)
is the pack selected by `dankattn pull nemochonk` at `fb3e2ad`. It adapts
[Mistral's preview checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
for the [DankAttn](https://github.com/Dankpaws/DankAttn) Metal 4 engine on Apple Silicon.

Includes the full 40-block hybrid text decoder (32 Gated DeltaProduct linear-attention blocks + 8 DSA sparse multi-query attention blocks with per-layer FP8 top-2048 indexers, 3-stream wide residuals, 28 latent MoE blocks with 512 routed experts top-10 + shared expert, 4 dense FFNs), the native **MTP** speculative drafter (`pack-mtp-00.bin`), the standalone **Pixtral ViT** + 2×2 patch-merger vision overlay (`pack-vision-00.bin`), `manifest.json`, `params.json`, and `tekken.json` (Tekken v15).

## Quantization & Pack Layout

Prime v2 quantizes selected projections. Logits and generated tokens can differ from the original Day-0 pack.

- **W8A16** covers the 32 GDP blocks’ QKV, output gate and output projections, the target head and 28 trunk MoE latent down/up projection pairs. Each group of 64 inputs uses signed int8 codes and one FP16 scale.
- **Routed MoE experts (28 layers + MTP, 512 experts, top-10, latent 768 → hidden 4096)**: Native **MXFP4** (E2M1, group size 32, exact UE8M0 power-of-two scales)
- **Sparse-MQA (`wq/wk/wv/wo`), indexer `wq_b`, dense FFNs, shared experts, MTP linear/MQA/shared**: Native **MXFP8** (E4M3FN, group size 32, exact UE8M0 power-of-two scales matching checkpoint `qscale_weight`)
- **Indexer `wk`/`weights_proj`, embeddings, norms, Pixtral ViT overlay**: **BF16** (FP32 router logits/biases, GDP decay/beta, and wide-residual FMA)
- **KV caches**: Runtime FP8 (128-group power-of-two scales) on the 8 trunk DSA sparse-MQA layers (`~4 KB/tok` + `~1 KB/tok` FP8 indexer K cache); BF16 KV on the MTP block
- **Speculative decoding** uses suffix lookup and the MTP overlay. Solo MTP defaults to three drafts. The W8 head can serve both shortlist drafting and full-vocabulary verification.

The optional `nemochonk/convert/strip_mx_fp16_scales.py SOURCE DEST` removes redundant FP16 scales from trunk MX tensors while retaining exact UE8M0 scales and copying overlays unchanged. Use a new destination and check it with `python3 nemochonk/convert/verify_pack.py --pack DEST`.

## Quickstart

Use a Metal 4 Apple Silicon Mac with sufficient wired memory for the pack, scratch and KV pages. Start with a smaller context on a 96 GB machine. The architectural limit is 1,048,576 tokens.

```sh
# With DankAttn installed at fb3e2ad
dankattn pull nemochonk
dankattn run nemochonk --cap 16384
```

The default port is 8345. Automatic serving budgets up to eight lanes.
Paged lanes share a pool of 256-token KV pages through copy-on-write.
Radix checkpoints deduplicate matching prompt and assistant states by
token history and speculation mode, with active references pinned.
Shortest remaining prefill (SRPF) scheduling interleaves prompt slices
with decode and ages waiting work. Keep each worker within one trust domain.
Automatic serving allows up to four lanes to draft together, with one
proposal per lane by default in a group. `DANKATTN_NC_RESUME=0` disables
checkpoint reuse.

## Verification and performance

At `fb3e2ad`, the default bit-exact optimizations include pipelined W8
prefill, GDP wave prefill, dense fusion and MXFP8/MXFP4 lookup-table
optimizations. Index matrix scoring remains opt-in
(`DANKATTN_NC_INDEX_MPP=0`) because it changes reduction order.

The [release checks](https://github.com/Dankpaws/DankAttn/blob/release/2026-12-20-rc/nemochonk/ARCHITECTURE_AND_PERF.md#release-checks)
cover final prefill and next-step logits (`pfcheck-large`), batched versus
isolated decode (`lanecheck`) and single-slot checkpoint restoration
(`resumecheck`). Byte comparison requires a saved reference and
`DANKATTN_NC_PFCHECK_STRICT=1`.

### Prime NC1 overnight (`6e7abb5` / PR `#126`, M5 Ultra 96 GB)

Single-lane NC1 overnight run (`nemochonk-pack-prime-v2`, `LANES=1`, `MTP_LMHEAD=32k`, `FOURTH_MARGIN=0`, 2,305 requests, 0 errors, **440/440** identical across `T=0` and `T=1`):

- **`spec-on` decode median:** **168.53 tok/s** (`1.97` tok/round; +2.3% vs `164.76` on `c2915c6`)
- **`spec-off` decode median:** **129.72 tok/s** (+4.3% vs `124.36` on `c2915c6`)
- **Prefill ladder (1K / 8K / 32K / 100K):** **5,195 / 5,906 / 5,720 / 5,200 tok/s** (+10.1% to +13.4% vs `c2915c6`)
- **Decode ladder (1K / 8K / 32K / 100K):** **128.13 / 118.39 / 116.25 / 110.98 tok/s** (+3.4% to +4.2% vs `c2915c6`)
- **Peak wired:** 79.11–79.51 GB

### Historical Day-0 results (`fa9e3a0`, M5 Ultra 96 GB)

These figures describe the original native pack. Prime changes weight precision and requires its own comparison.

| Workload | Day-0 Result | Notes |
| :--- | :---: | :--- |
| Speculative decode (MTP depth-3, 128 tok) | **90.5 tok/s** | 1.71× vs AR; 79.5% draft acceptance (89/112) |
| Plain AR decode (128 tok) | **53.0 tok/s** | 18.5 ms/tok GPU |
| Prefill (3,072 tok, DSA active) | **2,555.9 tok/s** | `PFM=512` + `mmp` + `nc_dsa_prefill` |

Measured on Mac Studio (M5 Ultra, 96 GB) against the standalone PyTorch FP32 golden reference (`compare_fixtures.py`):

| Prompt | Rows | KL(golden ‖ DankAttn) | PyTorch BF16 Reference | Top-1 Agree | Top-20 Overlap |
|---|---:|---:|---:|---:|---:|
| `raw_paris` | 20 | **2.42e-3** | 3.6e-3 | **95.0%** | 95.3% |
| `raw_code` | 26 | **3.78e-3** | 4.8e-3 | **100.0%** | 96.4% |
| `chat_primes` | 24 | 2.06e-2 | 1.1e-2 | 91.7% | 94.2% |
| `long_3k` (DSA top-2048 active) | last 8 / all 3,072 | **4.39e-2** | 4.0e-2 | **100.0% / 99.35%** | 94.1% |

- **Bit-exactness:** Full 40-block `vtest` (`M=1` vs `M=16`) and `pfcheck` both **`0.000e+00` PASS**.

## Attribution & License

Derived from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (Mistral × NVIDIA). Licensed under the **Mistral 5 Ecosystem Open-Weight License** (see [LICENSE.md](LICENSE.md)). The DankAttn engine itself is MIT-licensed.
