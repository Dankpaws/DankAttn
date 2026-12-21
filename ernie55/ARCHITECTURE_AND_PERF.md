# ERNIE-5.5-Flash-Preview in DankAttn: Architecture & Performance

> **Legacy pack.** ERNIE is outside routine release testing. Avoid `v2026.12.10` for ERNIE because it can return incorrect output. See [legacy packs](../docs/support.md#legacy-packs) for version guidance and the [split-K fix](https://github.com/Dankpaws/DankAttn/pull/54).

This document covers the Metal 4 implementation, memory budget, measured M5 Ultra benchmarks, and key kernel/hardware lessons for `engine/ernie55/` (`ERNIE-5.5-Flash-Preview`, `ernie5_5_moe`).

**Reproducibility at `fb3e2ad`.** Prefill chunks above 16 rows can
produce different logits across runs, even with greedy decoding.
`E5_EXACT=1` aligns decode and verification for 1–16 rows. It cannot
make a longer prefill reproducible. See [determinism and exactness](#determinism-and-exactness).

## Architecture Overview

- **43 layers** (`H=4096`, 4-stream Sinkhorn mHC residual mixing with 20 Sinkhorn-Knopp iterations per sublayer):
  - **37 HCA layers**: sliding-window attention (`win=128`, the pack manifest's `window` / config `sliding_window`; the 1,152-row ring is 128 + one 1,024-row prefill chunk) + C128 compressed-KV memory (`cr=128`), 64 heads × 512 dim (`nope=448`, `rdim=64`), VHA + inverse RoPE (`8` output groups × `1024` rank).
  - **6 DSA layers** (every 7th layer: L7, L14, L21, L28, L35, L42): DeepSeek-style sparse latent attention (`idx_topk=2048` + `win=128`), 64 heads, `kv8` (int8 symmetric per-64-dim latent + bf16 RoPE).
- **FFN / MoE**:
  - **L0**: Dense SiTU-GLU MLP (`I=14336`, W8-g128).
  - **L1–L42**: 512 routed experts (top-10, `moe_I=2048`, `moe_lat=2048`) + shared SiTU-GLU expert (`beta=4.0`, `lbeta=25.0`).
  - L1 experts are W4-g64; L2–L21 experts are W2-g32 NF2 and L22–L42 experts are W2-g64 NF2 (13-clip NF2 RTN).
- **Output head**: `lm_head` (`vocab=201216`, W8-g128) + MultiMax quadratic head.
- **Speculative decoding**: 3-gram prompt-lookup decoding (PLD, `k_draft=7`) is enabled by default in `server/ernie55_server.py` (disable with `--no-spec`; enable in CLI `gen`/`suite` with `E5_SPEC=1`).

## Memory Footprint (`cap=262144`)

What decides whether ERNIE runs well is the IOAccelerator allocation total (ioreg `Alloc system memory`) against
`iogpu.wired_limit_mb=90112` (94.49 GB): over it, the wired collector pages weights out and back every step.
Weights + state alone (87.5 GiB = 94.0 GB) understate it by ~1 GB (system baseline ~0.9 GB, Metal 4 runtime ~0.25 GB).

| Build (M5 Ultra, macOS 27.0.1, measured 2026-12-03) | Peak alloc | 4k decode wall |
| :--- | ---: | ---: |
| `d4e4657`, 262K, Metal 4 (default) | **95.43 GB** | **7.8 tok/s** (16.7 ms GPU, 128 ms wall), OOM after a few requests |
| `d4e4657`, 262K, Metal 3 | 95.18 GB | 62.5 tok/s |
| `d4e4657`, 131K | 94.38 GB (94.72 under the protocol run) | 64.2 tok/s |
| embedding offload, 262K | **93.74 GB** | 64.1 tok/s |
| embedding offload, 262K + 2 side lanes x 16K (idle server) | 93.58 GB | |

**Embedding offload (`E5_EMBED_SSD`, default on):** the 1.65 GB bf16 embedding table starts `pack-00.bin` and ends on a
page boundary, so that shard maps as two pieces: the table as plain page-cached memory (rows copied into `emb_rows`
each step, read by `e5_embed` through `iota_buf`) and the rest as the wired GPU buffer. Logits byte-identical
(`score eval_144` sha1 `2254030f…` before and after).

## Historical performance (recorded in `486cf99`, M5 Ultra, 96 GB)

| Benchmark | Pre-Opt | Optimized | Notes |
| :--- | :---: | :---: | :--- |
| 4k prefill (`p5_needle4k`, 3,866 tok) | 1,603 tok/s GPU | **1,797–1,804 tok/s GPU** | `PREFILL_M=1024` (1,776 tok/s wall) |
| 16k prefill (`p6_needle16k`, 15,864 tok) | 1,517 tok/s GPU (705 wall) | **1,682–1,687 tok/s GPU** (**1,677 wall**) | 2.38x wall prefill speedup |
| 4k decode `M=1` | 15.74 ms / 63.6 tok/s | **15.24 ms / 65.6 tok/s** | `mm1` pipelined W8 + double-buffered W2 |
| 16k decode `M=1` | 16.21 ms / 61.7 tok/s (56.6 wall) | **15.75 ms / 63.5 tok/s** (**59.4 wall**) | 2-CB decode + branchless `e5_hca_attn_m1` |
| 4k decode `E5_SPEC=1` | — | **87.1 tok/s GPU** (**80.4 wall**) | Fused `wo_a EPI=5` + `M<=8` split-K attn |
| 16k decode `E5_SPEC=1` | — | **84.1 tok/s GPU** (**78.0 wall**) | `k_draft=7` 3-gram PLD |
| `eval_144` NLL / PPL | 1.5320 / 4.6276 | **1.4795 / 4.3907** | `0.000000` run-to-run max abs diff |

## Key Optimizations & M5 Ultra Roofline

1. **Prefill (`PREFILL_M=1024`)**:
   - Compact `COMP_RING=256` per-layer compressor ring + shared prefill scratch (-116 MB), phase-aliased `iq_h = mmpart`, and trimmed scratch buffers keep `state = 2.03 GiB` safely under macOS's 88 GiB wired limit.
   - `bf16` HCA Q/O buffers, scale-folded `(P * Ks) @ V_int8` in DSA attention, positive-scale factoring + `bf16` `iq_h` in DSA indexer, and fused inject+Gram+`matmul2d` in `e5_mhc_pre_mma`.
2. **Decode `M=1` Roofline**:
   - Active weight bytes per token: **~9.97 GB** (`lm_head` alone saturates **1,030–1,040 GB/s** → **9.6 ms** pure DRAM floor).
   - ~600 serialized compute dispatches/token × ~5.5 µs ramp/drain floor = **~3.3 ms**, plus attention/mHC/routing/VHA = **~2.4 ms** → **15.24 ms** measured.
   - Continuous cross-group W8 software pipelining + 2-deep double-buffered W2 in `mm1`, exact 64-TG (1.0-wave) 3-mix `e5_mhc_part`, branchless 2-loop `e5_hca_attn_m1` with fused Q-RMSNorm+RoPE, 64-TG `e5_hca_vha_invrope_m1`, barrier-free 1-SG `e5_route_topk_pack_m1`, and 2-CB decode (`flush_cb` at `lid == 21`).
3. **Speculative Verify (`M=2..8`)**:
   - Fused `wo_a` gate×sigmoid + `frag_a` pack (`EPI=5`) directly in `mm2`, plus split-K FlashDecoding (`e5_hca_attn_mma_split`, `e5_dsa_attn_mma_split`) and `e5_mhc_part` extended to `M <= 8` so 7-draft (`M=8`) verify steps saturate all 64 GPU cores.
4. **Ruled-Out Experiments (avoid repeating)**:
   - `half4` W8 `mm1` overflows on ERNIE outlier activations (`|x| > 128` → NaN); keep `float4`.
   - `mm1` split-K (both atomic `seq_cst` and non-atomic `mm1_red`) and atomic single-kernel `e5_mhc_m1_fused` all regressed vs Metal's near-free in-encoder `MTLBarrierScopeBuffers`.
   - `W2_BIT` bitwise decode in `mm1` regressed vs `W2_LUT256` constant-memory lookup.

## Serving

At `fb3e2ad`, constrained lanes wait independently for mask and forced-token controls with a five-second deadline. Other ready lanes can continue.

Ported from Hy4 / Inkling2 (`engine/ernie55/serve.inc`):

- **Conversation slots:** slot 0 (main, `E5_CAP`) + `E5_SIDE_LANES` side lanes (default 2 x `E5_SIDE_CAP` 16384,
  +0.17 GB each). A continuation (>= 256 shared tokens) goes to its slot; a new conversation goes to slot 0 if slot 0
  holds < 4,096 tokens, else an empty, then least recently used side lane; a prompt with a prefix file covering more
  than memory goes back to slot 0.
- **Rollback:** the sliding ring holds the last 1,152 positions and the compressor ring the last 256 (`e5_comp_ring_store`
  writes a prefill chunk's rows after `e5_hca_compress` read the ring); `can_truncate()` checks both, with floors raised
  on every rollback. Further back, host-memory checkpoints (`E5_CKPTS`, default 8 per slot, ~14–24 MB each: the last
  128 sliding rows + the open block's compressor rows of 37 HCA layers) taken after each prefill and each reply.
- **SSD prefix cache** for slot 0 (`E5_PCACHE`, default `<tree>/pcache_e5`; `E5_PCACHE_GB` 40, `E5_PCACHE_FREE_GB` 15):
  ~5.1 KB/token + one checkpoint (24k tokens: 0.15 GB, 43 ms). Saved when slot 0 is about to drop > 4,096 tokens and on
  a clean stop.
- **Joint verify:** 2+ plain decoding lanes run one `step_lanes()` (LANES kernel variants: per-row slot via lane tables
  of buffer addresses, per-row position); compression is dispatched per slot segment.
- **Sampling** is per (seed, position) Gumbel-max (`core/sample.h`), so speculation never changes what a request samples
  from given logits; constrained (OPMK/OPFF + SPEC_PROBE/OPSM), logprobs and penalty requests speculate too.
- **Loop guard** (`E5_LOOP_GUARD`, default 1024, 0 = off): ends a reply whose last N tokens repeat with a period <= 64.
  2026-11-24's "PAD flood" was the model spelling `<|ERNIE_PAD|>` in ordinary tokens 7,951 times, not token 0.
- **Thinking floor** (`E5_MIN_THINK`, default 4): no `</ernie:think>` in the first 4 thinking tokens (the server now
  passes thinking mode with an unreachable budget when none is set).

## Determinism and exactness

The historical checks below were documented in `2a84757`.

- `e5_dsa_idx_topk` placed its 2,048 picks in atomic-arrival order, so DSA attention summed in a varying order and
  decode past 2,176 positions was not reproducible. The picks are now bitonic-sorted (decode +1.2%, prefill −1.1% at 16k;
  `E5_UNSORTED_TOPK=1` restores the old order). `ctest`/`ptest` restored bit-exactly at 2,500 positions after that.
- **Open:** prefill chunks of > 16 rows are not reproducible run to run (pre-existing; old binary, Metal 3 too; a
  1,000-token prompt flips a near-tie at greedy token 9 in ~1 of 4 runs). Commit+wait after every op makes it
  deterministic; syncing after the MoE plan or any one group of ops does not; `E5_OLD_HCA=1` "fixes" it only because
  that path writes f32 where the next kernel reads bf16. Not located yet.
- **`E5_EXACT=1`** routes every 1..16-row step through one kernel path (mm2, batched MoE, split attention with S=8,
  one mHC path): `vtest` 16 rows and `ltest` joint lanes then matched single-row decode bit for bit (default: max |diff| up
  to 3.7, argmax flips). Cost: decode 15.4 → 20.5 ms (−33%), mostly the batched MoE path at one row and mm2 vs mm1.
  Off by default.

## Long-context prefill (recorded in `2a84757`, M=1024 chunk, `E5_PROF=1 E5_PROF_FROM=<pos>`)

| Chunk at | Total | DSA indexer | HCA attn | MoE |
| :--- | ---: | ---: | ---: | ---: |
| 32k (before / after sub-batch sizing) | 708 / 670 ms | 92.7 / 55.8 | 77.5 | 237 |
| 100k (before / after) | 1,014 / 934 ms | 306 / 227 | 168.5 | 237 |

The indexer's top-k ran one threadgroup per row, 16 rows per dispatch; rows per sub-batch are now sized to what
`idx_sc` holds at the current length (bit-identical, `E5_IDX_SUB_FIXED=1` restores 16): prefill 32k 1,578 → 1,643,
100k 1,289 → 1,377 tok/s. Remaining levers: `e5_dsa_idx_score_mma` re-reads the row's 64x128 query per 32-key tile
(~121 ms/chunk at 100k); `e5_hca_attn_mma` streams keys per row instead of sharing tiles across rows (168 ms/chunk at 100k).

## CLI & Environment Variables

- Tests (server stopped): `vtest <ids> [K]` (K one-row steps vs one K-row step), `ctest <ids> [n]` (checkpoint restore),
  `ptest <ids> <file> [n]` (prefix file round trip), `ltest <idsA> <idsB> [K]` (joint lanes vs single-slot steps),
  `rtest <ids> [chunk]` (one-chunk vs chunked prefill; not bit-exact while prefill is nondeterministic).
- `dankattn pull ernie55` — download `Dankpaws/ERNIE-5.5-Flash-Preview-DankAttn-w2-g32`
- `dankattn serve ernie55 start|stop|status|smoke|logs` — manage `:8343` OpenAI-compatible daemon
- `E5_PACK` — override pack directory
- `E5_PORT` — override HTTP port (default `8343`)
- `E5_CAP` — override context capacity (default `262144`)
- `E5_DRAFT_K` — max 3-gram PLD draft length (default `7`)
- `E5_SPEC=1` — enable 3-gram PLD in offline `gen` / `suite` CLI modes (server has it ON by default; pass `--no-spec` to disable)
- `E5_PROF=1|2` — print per-op GPU profiling breakdown (`E5_PROF_FROM=<pos>`: only steps from that position)
- Serving: `E5_SIDE_LANES`, `E5_SIDE_CAP`, `E5_CKPTS`, `E5_PCACHE*`, `E5_JOINT`, `E5_LOOP_GUARD`, `E5_MIN_THINK`, `E5_SPEC_CONSTRAINED`; numerics: `E5_EMBED_SSD`, `E5_EXACT`, `E5_UNSORTED_TOPK`, `E5_IDX_SUB_FIXED` (see above)
