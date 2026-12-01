# Changelog

## v2026.12.01-rc2 (release candidate, not published)

### Engine Core & Metal 4
- **Metal 4 runtime overlap & stall removal (`engine/core/mtl4.h`, `engine/hy4/hy4.mm`):** double-buffered `(cbuf, allocs, cbs)` into 2 step slots so `commit_async()` overlaps GPU execution with CPU encoding instead of stalling in `begin()`; switched intra-step `flush()` to GPU-only `id<MTLEvent>`; added batched `copy_buffers()` with post-blit barrier elision (cutting Hy4 prefill blit barriers from 4–6 to 2); pre-allocated `MTL4CommitOptions` and moved the default `fb_level == 0` error check to an atomic flag (zero per-commit allocations, zero mutex/CV tail wait on `commit_and_wait()`, and no hang on GPU fault).
- **Sampling stability (`engine/kernels/sampling.metal`, `engine/core/sample.h`, `engine/kernels/ernie55.metal`):** switched GPU `gumbel()` and CPU `gumbel_noise()` to 23-bit rounding (eliminating the ~1-in-84 `+inf` draw at 200k vocab, matching `ops.metal`), and added `isnan()` guards to `fkey` and `e5_fkey`.
- **Penalty sampling (`engine/core/proto.h`, `engine/core/scheduler.h`):** replaced $O(N_{\text{gen}}^2)$ per-token `seen_toks` map rebuilds and 800 KB vector allocations with incremental `seen_counts` and a `thread_local` scratch buffer.
- **`engine/core/` consolidation:** migrated `model.mm`, `hy4.mm`, and `ernie55.mm` onto `dankattn::mmap_file()` + shared `ResidencyKeeper` (`iv > 0` guard, `mtl::last_use()`, `check_wired_limit()`, removing Inkling2's duplicate `unwired_rs`); extracted `dankattn::pcache::AsyncCache` into `engine/core/pcache.h` so Inkling2 gets non-blocking async SSD prefix save/restore while side lanes decode; enabled `MTL4CounterHeap` `prof_mark()` profiling in Inkling2 and ERNIE-5.5; removed dead `sched::sample_masked_or_logprobs*` and duplicate `Mtl4Runtime::fb_now()`.

### Serving
- **Non-blocking constrained decoding & I/O (`server/engine_frontend.py`, `server/*_server.py`, `server/anthropic_compat.py`):** added `get_vocab_masker_async()`, offloaded `ConstrainedDriver` mask/FF computation to a FIFO-serialized worker pool off `_demux`, and offloaded `eng.submit_async()` (`ensure_awake()` + `stdin.write()`) and `tok.encode()` off the asyncio event loop.

## v2026.12.01-rc1 (release candidate, not published)

### Hy4 engine
- **`HY4_XMASK` + `HY4_ROUTE2` on by default (`engine/hy4/config.h`, `engine/hy4/hy4.mm`):** `XMASK` zero-fills MoE operand rows past M or not routed; `ROUTE2` routes with a merge-tree top-k + simdgroup tail (same picks, order and weights; 15.6 → 6.9 µs per dispatch in isolation). Bit-identical to the previous kernels (calib2048 score bytes unchanged); in production since 2026-11-28. `HY4_XMASK=0 HY4_ROUTE2=0` restores the old path without a rebuild.
- **Per-format `PF` / `TGSG` knobs and exact-slot split rows (`engine/hy4/hy4.mm`):** tuning knobs, defaults unchanged.
- **Profiling modes (CLI only, off in serving):** `moegap` (MoE gap probes, overlap bound `gudn.conc`), `opgap` (per-op removal cost and ops per step), barrier audit `DANKATTN_AUDIT`. Microbenchmarks `bench/natp.mm`, `bench/natq.mm`, `bench/route_lat.mm`, `bench/audit_refl.mm`; rejected fusions kept as `bench/rejected-*.patch`. Findings in `hy4/ARCHITECTURE_AND_PERF.md`.
- **Opt-in, off by default:** `HY4_SAM=1` suffix-automaton lookup drafts; benches `bench/moe_hybrid_bench.mm`, `bench/sam_vs_3gram.mm`, `tools/vq4_eval.py`.
- **EXPERIMENT, off by default, not exact: `HY4_TOL`** near-tie draft acceptance on verify rows. Output departs from plain decoding at the first substitution. Not for default use or published benchmarks.

### Inkling 2
- **Score mode (`engine/inkling2/main.mm`):** every position's logits, for KL against the f32 reference.

### Serving
- **Crash resume (`server/engine_frontend.py`):** in-flight requests are held and resumed on the restarted engine after an engine crash; a second crash on the same request returns an error. `DANKATTN_RESUME=0` restores the old 503.

## v2026.11.28.1 (fix)

- **Metal 4 stalls and silent GPU errors with MoE drafters (`engine/core/mtl4.h`, `engine/hy4/hy4.mm`):** with the `dfly2-b6` drafter, `HY4_DFLY_UNWIRED` defaulted on and every pack file went into a queue-attached residency set that is not kept resident. Under the Metal 4 default this made one submit roughly every second wait 0.7–1.0 s before the GPU started it, and some drafts failed with `MTL4CommandQueueErrorTimeout`. The logged `verify ms` (GPU time) did not show the waits. Under Metal 4 the auto default now wires the drafter (about 1.9 GB more wired memory); `HY4_DFLY_UNWIRED=1` still forces it, with a warning. Only an explicitly unwired drafter goes into that set; vision-only files run on the Metal 3 queue. Metal 4 command-buffer errors were silent (Metal 4 reports them only to a commit feedback handler): every commit now carries one, and a failed command buffer stops the engine like the Metal 3 `cb.error` path. `DANKATTN_MTL4_FB=1` logs submits that waited more than 50 ms to start, `=2` every one (timing metadata only). Logits are unchanged: calib2048 score bytes identical before/after on both packs. `DANKATTN_MTL4=0` remains the Metal 3 fallback.

## v2026.11.28

### Engine Core & Refactoring
- **Shared C++ runtime (`engine/core/`):** extracted `env.h`, `pack.h`, `runtime.h`, `proto.h`, `cli.h`, `sample.h`, `pcache.h`, and `scheduler.h`, deduplicating `Lin`, `Raw`, `jload`, `parse_json`, `mmap_file`, `host_now`, `new_sample_buffer`, `Rec`, `PrefixCache`, the `OPUS`/`OPCX`/`OPMK` reader/inbox/cancel/mask-queue loop, adaptive prefill chunking, masked/logprobs sampling, and CLI helpers across Hy4, Inkling2, ERNIE-5.5, and Flash-Next.
- **Unified multi-engine build (`build.sh`):** `sh build.sh [all|hy4|inkling2|ernie55|flash|bench]` builds all four engines and GPU unit tests from one script; per-model `build_*.sh` wrappers delegate to it.
- **Modular Metal shaders (`engine/mtl.h`, `engine/kernels/mm2_epilogues.metal`, `engine/kernels/sampling.metal`):** added recursive local `#include "..."` expansion in `mtl::slurp()`, split model-specific epilogues (`EPI=1..5`, `epi3_regs`) out of `engine/kernels/mm2.metal`, and consolidated GPU top-k/top-p/min-p sampling into `engine/kernels/sampling.metal`.
- **Default Metal 4 command encoding (`engine/core/mtl4.h`, `DANKATTN_MTL4=1` default, `DANKATTN_MTL4=0` rollback):** `MTL4CommandQueue` + 16-deep serialized `MTL4CommandBuffer` ring (`flush()` early-commit with `signalEvent`/`waitForEvent`, encoder-tracked `_dispatched` barrier scoping with `MTL4VisibilityOptionNone` intra-encoder barriers, `add_unwired_buffers()` for unwired drafter/vision files) + pre-baked static `MTL4ArgumentTable` cache (`bind_baked()` across `mm`/`mm1`/`mmp`/`mmpg`) + `MTL4CounterHeap` GPU timestamp profiling (`gpu_ms` + native Metal 4 `dprof`) across ERNIE-5.5 (`auto_barrier=false` with scoped barriers), Hy4 (`step()` + DFly2 `draft()`), and Inkling2 (`step_core()` + `mtp_commit`/`draft`/`mtp_commit_lanes`/`draft_lanes`). Verified on M5 Ultra: Hy4 `0` diff `vtest`, `200/200` greedy match, `95.8` vs `92.4 tok/s` on `ids12k` (+3.7%), `127.1–131.7` vs `126.1 tok/s` on `chat_code_no_think`, zero 13 ms queue spikes; ERNIE-5.5 bit-exact on `p3_code` and `p5_needle4k` with `1,820.4` vs `1,780.9 tok/s` wall 4k prefill (+2.2%).
- **Unified Python chat frontend (`server/engine_frontend.py`):** consolidated `parse_chat_params`, `find_stop_cut`, `finish_reason_of`, `make_sse_chunk`, `make_usage`, and `run_chat_completion` across `hy4_server.py`, `ernie55_server.py`, `inkling2_server.py`, and `dankattn_server.py`.

### Shader Cache, Quantization & Paged KV
- **Disk-cached `MTLBinaryArchive` (`engine/mtl.h`):** caches compiled Metal pipeline states in `~/Library/Caches/DankAttn/metallib` keyed by device, OS, source hash, and defines (`DANKATTN_SHADER_CACHE=0` to disable), cutting warm Hy4 server startup to ~1.5–7s.
- **`W3` and `MXFP4` quantization tiers (`engine/kernels/mm2.metal`, `convert/layout.py`, `bench/quant_test.mm`):** added `WBITS=3` (`gs=64/128`, 12 B/lane) and `WBITS=41` (`MXFP4`, E2M1, `gs=32`) kernels, packing layouts, and GPU unit tests verified bit-exact (`0.000e+00` error across `mm1`/`mm2`/`mmp`, `M1==M16` `0` bit diffs).
- **Lossless Paged KV + Radix Prefix Tree (`engine/core/kv_radix.h`, `bench/kv_radix_test.mm`):** 128-token block-table pool with refcounted zero-copy prefix sharing, LRU leaf eviction, and `paged_kv` prefix cache save/restore; wired into Hy4 behind opt-in `HY4_PAGED_KV=1` (`0.000e+00` diff on `vtest`/`ntest 4`/`calib2048`).
- **Opt-in TurboQuant 4-bit KV compression (`HY4_KV4=1`, `engine/kernels/hy4.metal`, `engine/hy4/`):** hybrid Rademacher + `H_32` Walsh-Hadamard + 16-level Lloyd-Max Gaussian quantization on the 512-dim MLA latent (`kv_nope`) with 8-bit `k_rope` (`368 B/row` vs `640 B` `kv8` and `1152 B` `bf16` — 42.5% smaller than `kv8`, 68% smaller than `bf16`; cuts 131k-cap Hy4 state from `1.83 GB` → `1.39 GB`/slot). `Q` is rotated once before the key loop and `O` is inverse-rotated once after `h4_attn_merge` (zero Hadamard ops in the hot attention loop); verified bit-exact `0 diff` on `vtest` (M3, `DANKATTN_MTL4=1`, `HY4_PAGED_KV=1`), `400/400` exact greedy match on `spec`, and `KL=0.150` / `88.5%` top-1 vs `bf16` at 12k context.
- **Adaptive prefill chunking:** scales prefill chunk size dynamically based on available memory headroom.
- **Hy4 MoE split tuning & bandwidth probe (`engine/hy4/hy4.mm`, `bench/moe_bw.mm`):** added `bench/moe_bw.mm` (`sh build.sh bench`) to benchmark grouped MoE W4 unpack and geometry on M5 Ultra (confirming stock ALU unpack beats 256/16-entry LUTs and hits ~988 GB/s at `M=16`), added missing `moe_dn` `gs=128` (`sgs=1, ksplit=2`) override and bumped `moe_gu` `gs=64` to `sgs=4, ksplit=1`, cutting Hy4 12k decode/verify latency from `19.85 / 28.23 / 33.66 ms` to `19.58 / 27.90 / 33.25 ms` GPU (`1 / 5 / 8` rows, bit-exact `0` diffs on `vtest`).

### API & Serving
- **Anthropic Messages API (`server/anthropic_compat.py`):** native `/v1/messages` (non-streaming + SSE streaming) and `/v1/messages/count_tokens` registered automatically across all DankAttn servers.
- **Zero-dependency structured outputs with Jump-Forward Decoding (`server/json_schema_dfa.py`, `OPMK` + `OPFF`):** `response_format: {"type": "json_schema", ...}` with first-character bucketed `VocabMasker`, engine-side `OPMK` logit masking, and `JsonSchemaDFA.forced_prefix()` + `OPFF` batched jump-forward decoding (skips decode steps on deterministic JSON syntax, keys, `const`, and single-value `enum` spans across Hy4, ERNIE-5.5, and Inkling2).
- **Zero-copy UMA + GPU `OPMK`/logprobs sampling (`engine/core/sample.h`, `engine/core/gpu_sample.h`, `engine/kernels/sampling.metal`, `bench/sample_test.mm`):** eliminated the per-token 800 KB logits copy, extra 1-row prefill step, and 1.6 MB `partial_sort` allocation on `OPMK`/logprobs requests across Hy4, ERNIE-5.5, and Inkling2 (stack top-K + `-24` tail cut on direct UMA `logits_buf.contents`; optional GPU bitmask kernel `dank_sample_masked_lp` behind `DANKATTN_GPU_SAMPLE=1`, verified bit-exact in `sample_test`).
- **Single-port multi-model router (`server/router.py`):** serves multiple DankAttn engines behind one port with on-demand backend switching.
- **Consolidated pack auto-detection (`hy4/serve_hy4.sh`):** auto-detects `models/pack-dfly2b6` vs `models/pack-v4-h128-w6` and sets matching `HY4_CAP` / `HY4_SIDE_CAP`.

## v2026.11.26

### Hy4 DFly2-B6 & Inkling2 DFlash2
- **Hy4 DFly2-B6 drafter:** added `DFly2-B6` LatentMoE + Attention-Conditioned speculative drafter, made `HY4_QOS=1` default, and added bit-exact audit logging.
- **Inkling-2-Mini DFlash2:** added `DFlash2` block-diffusion drafter overlay, split-K SWA-2048 attention, and updated `v2026.11.26` model cards/docs.
- **ERNIE-5.5 docs:** corrected quantization description to hybrid `W2-g32`/`W2-g64` NF2 RTN.

## v2026.11.25

### Hy4 Engine & `pack-v4-h128-w6`
- **New default Hy4 pack (`Dankpaws/Hy4-flash-DankAttn-v4-h128-w6`, 119 GB):** saves ~32 GB of SSD storage over `v3` (`151 GB`) while maintaining held-out quality parity (`81.9%` WikiText-2 top-1 vs BF16 golden). Legacy `pack-g64-gptq-v3` remains available via `dankattn pull hy4-v3` (and an optional `u4-engram` revision on Hugging Face).
- **`u4_g32` 4-bit Engram table (`h4_eng_rows_q4`, `hy4/convert/build_engram.py`):** compresses `engram.bin` from `59.0 GiB` (`96 B/row` FP8) to **`36.9 GiB` (`60 B/row` affine `u4_g32`)**.
- **Block-128 Walsh-Hadamard rotation (`h4_wht128_pf`, `h4_wht128_dec`) & mixed-bit `moe.dn`:** adds `moe_dn_had: 128` support (`W4g128` + `W6g128@[1, 40, 41]`) with vectorized `bfloat4` loads/stores, 4-SG prefill TGs (`3.08 ms`/1024-row chunk), and `ctz(mask)` active-row decode dispatch (0-diff bit-exact).
- **Engram I/O acceleration (`engine/hy4/hy4.mm`):**
  - Lock-free 128 MB userspace direct-mapped row cache (`HY4_ENG_CACHE_MB`, seqlock per 68 B slot, ~1M hot `u4_g32` rows).
  - Sorted deduplicated `pread`s (`HY4_ENG_DEDUP=1`) eliminating redundant reads within a batch/chunk.
  - Dedicated `F_NOCACHE` prefill file descriptor (`HY4_ENG_PF_NOCACHE=1`) preventing long-context prefill Engram reads from evicting model weight pages.
  - Measured on M5 Ultra (`pack-v4-h128-w6`): **+3.2% 64k prefill** (`1,651 → 1,704 tok/s` wall) and **−31% to −64% Engram wait** in speculative decode (`0.58–0.95 ms/round`).
- **Speculation, kernels & serving:** fan-out-aware adaptive draft length (`HY4_DRAFT_ADAPT`), auto `HY4_SPLIT_TAB` per Apple Silicon tier, fused `EPI=5` & `mm1_h4_swiglu` in `engine/kernels/mm2.metal`, and `--idle-unload` support in `server/hy4_server.py` / `bin/dankattn`.

### Security & Hardening (All Engines & Servers)
- **HTTP front-end security (`server/engine_frontend.py` + all servers):** `Host`/`Origin` allowlist (`--allow-host` / `DANKATTN_ALLOW_HOSTS`), 128 MB request body cap (`413 Payload Too Large`), filtered `chat_template_kwargs`, and constant-time bearer auth.
- **Vision SSRF protection (`server/vision_preproc.py`):** public-IP-only remote image fetching with redirect, byte-size, and per-request image count limits.
- **Manifest & runtime safety (`engine/mtl.h`, `hy4`, `inkling2`, `ernie55`, `model.mm`):** manifest filename path-traversal validation (`check_pack_filename`), bounds-checked buffer offsets (`checked_file`), `0700` prefix cache directories, `posix_spawn` for `curl` in `ernie55.mm`, vendored `server/ernie_chat/` (`--trust-remote-code` opt-in), and `torch.load(..., weights_only=True)` across conversion scripts.

## v2026.11.23
- Added one-liner `install.sh` and unified `dankattn` CLI (`pull`, `run`, `serve`, `doctor`, `update`).
- Added ERNIE-5.5-Flash-Preview (`engine/ernie55/`) and Inkling-2-Mini (`engine/inkling2/`) Metal 4 engines.

## v2026.11.22
- Added `update.sh` one-liner updater and README Updating section.
