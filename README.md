# DankAttn

Fast local inference on Apple Silicon — without giving up correctness to get there.

[Install](#get-started) · [Benchmarks](https://bench.dankpaws.com/) · [API](docs/api.md) · [Releases](https://github.com/Dankpaws/DankAttn/releases) · [Support](docs/support.md) · [Contribute](CONTRIBUTING.md)

![DankAttn](assets/dankattn-hero.jpg)

Local AI inference tends to get tuned for the screenshot: quantize harder, skip the checks, post the tokens-per-second number. Few verify whether the model still produces the same output after every optimization.

DankAttn is a Metal 4 inference engine written in Objective-C++ and Metal, with an OpenAI- and Anthropic-compatible server. Every optimization has to preserve output correctness before it lands. Speed comes from things that don't trade away quality: hand-written Metal kernels, register-direct memory layouts, exact continuous batching, and speculative decoding that verifies every token.

## The rails

- **Exact speculation:** Draft tokens (DFlash2, MTP, PLE n-gram, burst edit) are verified against the target model with per-position seeded sampling. Turning speculation on produces the same tokens as turning it off, at any temperature.
- **Exact batching:** Concurrent requests sharing the GPU produce the same tokens each request would produce alone, including grammar-constrained tool calls and logprobs.
- **Measured quantization:** Pre-packed models are measured against full-precision references (KL divergence, top-1 agreement, and expected acceptance rate) with raw logs published on [bench.dankpaws.com](https://bench.dankpaws.com/).
- **Strict Metal arithmetic:** Kernels compile with strict floating-point modes and an on-demand regression gate on Apple Silicon.
- **Documented dead ends:** Rejected kernels and precision-degrading experiments are kept out of releases and written down alongside the wins.

## Models

DankAttn actively maintains three production packs. A correctness regression in any active pack blocks a release.

| Pack | Unified memory | CLI name | Notes |
| :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B Prime** | 64 GB+ | `qwen4-35b-prime` | Flagship precision: W8-g64 experts & input projections, FP16 dense weights, 8-bit PLE table, native 1M context on 96 GB. |
| **Qwen4-35B-A3B W4** | 32 GB+ | `qwen4-35b` | Compact W4-g64 pack for 32–48 GB Macs and maximum single-stream decode throughput. |
| **NemoChonk Prime** (95B-A7B) | 96 GB+ | `nemochonk` | Supported flagship large-model MoE (exited experimental status in `v2026.12.20`), port `:8345`, [`Dankpaws/NemoChonk-Nano-95B-A7B-Preview-DankAttn-Prime`](https://huggingface.co/Dankpaws/NemoChonk-Nano-95B-A7B-Preview-DankAttn-Prime). |

Memory recommendations reflect the [automatic profiles](docs/install.md). Check [hardware support](#hardware) before downloading (**Qwen4 is disabled by default on M4 Max** due to [Issue #11](https://github.com/Dankpaws/DankAttn/issues/11)).

**Retired / legacy packs:** **Hy4-flash** (`hy4`, `hy4-v3`) is retired as of `v2026.12.20` and is no longer supported going forward (alongside the original Qwen4 W8, Inkling-2-Mini, and ERNIE-5.5-Flash-Preview). Existing CLI names and historical results remain available for reference. See [NemoChonk architecture, opt-in flags, and benchmarks](nemochonk/ARCHITECTURE_AND_PERF.md) and the [optional OpenCode plugin](integrations/opencode/README.md).

On NemoChonk, `dankattn run nemochonk` selects up to eight lanes from available memory
and batches requests as they arrive. Lanes share a paged KV pool and reuse
common prefixes through copy-on-write Radix checkpoints. Check `lanes_capacity` at `/v1/metrics`.
The in-memory prefix cache is shared by clients of that process. Use separate
workers for separate trust domains. Set `DANKATTN_NC_LANES=1` to restore the
single-slot server. An explicit `--lanes` on `run` or `serve start` overrides
the environment. See [memory and scheduling](nemochonk/ARCHITECTURE_AND_PERF.md#concurrent-serving)
and the [synthetic agent benchmark](bench/nc_concurrent.md). Set
`DANKATTN_NC_TIMINGS=1` on a test server to include per-token delivery times
and verification counters in streaming chat usage.

**Legacy packs:** `qwen4-35b-w8`, `inkling2` (Inkling-2-Mini), and `ernie55` (ERNIE-5.5-Flash-Preview) remain available in the CLI and source tree for existing installs, but are no longer routinely tested or updated. See [docs/support.md](docs/support.md#legacy-packs).

## Benchmarks

### NemoChonk Prime

The [`v2026.12.18` report](https://github.com/Dankpaws/DankAttn/commit/c2915c6) (`c2915c6`, M5 Ultra, 96 GB) recorded **199.4 tok/s** without speculation and **248.5 tok/s** with one MTP draft token per lane. These are aggregate HTTP rates for two concurrent requests with a 32K shortlist.

On December 20, 2026, NemoChonk Prime build `6e7abb5` (PR `#126`, merged into `release/2026-12-20-rc` at `c9cf72a`) ran the full NC1 overnight suite on a 96 GB M5 Ultra Mac Studio (`nemochonk-pack-prime-v2`, `LANES=1`, `MTP_LMHEAD=32k`, `FOURTH_MARGIN=0`, 110 SPEED-Bench prompts, 2,305 requests, 0 errors, **440/440** exact across `T=0` and `T=1`):

| Metric | `c2915c6` (`v2026.12.18`) | `6e7abb5` (`#126`) | Change |
|---|---:|---:|---:|
| `spec-on` decode median (tok/s) | 164.76 | **168.53** | +2.3% |
| `spec-off` decode median (tok/s) | 124.36 | **129.72** | +4.3% |
| Prefill ladder 1K / 8K / 32K / 100K (tok/s) | 4,580 / 5,268 / 5,134 / 4,724 | **5,195 / 5,906 / 5,720 / 5,200** | +10.1% to +13.4% |
| Decode ladder 1K / 8K / 32K / 100K (tok/s) | 123.02 / 113.86 / 112.06 / 107.34 | **128.13 / 118.39 / 116.25 / 110.98** | +3.4% to +4.2% |

### Qwen4

On December 16, 2026, [Qwen4 build b827413](docs/benchmarks/qwen4-rc1.md) ran the 110 SPEED-Bench prompts on a 96 GB M5 Ultra Mac Studio with a 64-core GPU. Each figure averages the two launch orders. Plain and speculative text matched on every prompt at both tested temperatures in both orders.

| Pack | Plain tok/s | Speculative tok/s | Speedup |
|---|---:|---:|---:|
| Qwen4-35B-A3B Prime | 138.6 | 258.1 | 1.86× |
| Qwen4-35B-A3B W4 | 142.0 | 282.7 | 1.99× |

These are single-request decode rates. See [results by launch order and limits](docs/benchmarks/qwen4-rc1.md) for long conversations, concurrent delivery gaps and tool failures.

### Earlier measurements

Dated Protocol v0.3 runs on a 96 GB M5 Ultra Mac Studio (64-core GPU): median decode throughput across 110 SPEED-Bench prompts, one request at a time. Every link opens the full run record, exact build SHA, settings, and raw logs on [bench.dankpaws.com](https://bench.dankpaws.com/).

| Active pack | Plain (tok/s) | Speculative (tok/s) | Speculation parity | Measured |
| :--- | ---: | ---: | :--- | :--- |
| **Qwen4-35B-A3B Prime** (original precision) | **142.54** | **276.16** | 110/110 exact (`T=0`, `T=1.0`) | [Dec 13, 2026](https://bench.dankpaws.com/run/2026-12-13-qwen4-35b-w8mix-cp-m5-ultra-six-off-153032z.html) |
| **Qwen4-35B-A3B W4** | **146.94** | **296.07** | 110/110 exact (`T=0`, `T=1.0`) | [Dec 13, 2026](https://bench.dankpaws.com/run/2026-12-13-qwen4-35b-w4g64-cal-dh-df2-m5-ultra-overnight-085532z.html) |
| **Hy4-flash v4** (220B MoE) | **55.31** | **95.91** | 110/110 exact (`T=0`, `T=0.9`) | [Dec 3, 2026](https://bench.dankpaws.com/run/2026-12-03-hy4-flash-v4-h128-w6-m5-ultra.html) |

All three runs completed with zero errors. The Dec 13 Qwen4 runs measured pre-release build `b2d25f3` (Prime with the six experimental precision switches off, matching the original precision shipped in `v2026.12.13`; see [release notes](https://github.com/Dankpaws/DankAttn/releases/tag/v2026.12.13)). Speculation parity holds the pack fixed; for quantization quality vs. full precision, see [Prime's 8-bit comparison](docs/benchmarks/qwen4-8bit-comparison.md) and [Hy4's measurements](hy4/HF_MODEL_CARD.md).

## Built for coding agents and long sessions

- **Sub-second long-context resume:** SSD prefix caching saves both the main model and DFlash2 drafter state, resuming a 227K-token conversation in **0.6 s** in [PR #37](https://github.com/Dankpaws/DankAttn/pull/37) (35.7 s without caching on `e6932fc`).
- **Multi-agent pools on one Mac:** On a 96 GB M5 Ultra, a 1M Qwen4 Prime pool shares cache space across a lead chat, up to three 250K-token worker conversations, and five short lanes ([prefill & lane controls](docs/qwen4-prefill-lanes.md#long-conversations)).
- **Burst speculative editing:** Pass the original file via the standard OpenAI `prediction` field (or multi-file `speculate_buffers`) to verify unchanged spans in parallel — historical [edit benchmarks](https://bench.dankpaws.com/edits.html) recorded **719–1,055 tok/s** on copy-heavy Qwen4 edits while staying bit-exact ([API docs](docs/api.md#predicted-outputs--burst-speculative-editing)).
- **Batched tool calling & structured output:** Grammar masks, penalties, logprobs, multi-hole `/v1/infill`, and `/v1/parallel` share a forward pass while preserving per-request sampling rules.

## Get started

Requires an Apple Silicon Mac with Metal 4, Xcode Command Line Tools, and **Python 3.11+**. The installer tracks the latest tagged release by default. This README follows the source tree. See the [changelog](CHANGELOG.md) for changes since the last release.

On Qwen4 root-model startup, the engine checks the GPU's BF16 and INT8 cooperative matrix layouts and stops if either is incompatible. The probe does not validate the FP16 layout used by W16 dense kernels, and the standalone `vtower` command bypasses it. This guard is not an M4 port.

```sh
curl -fsSL https://raw.githubusercontent.com/Dankpaws/DankAttn/main/install.sh | sh
dankattn models
dankattn pull qwen4-35b-prime
dankattn run qwen4-35b-prime
```

On 32 GB or 48 GB Macs, substitute `qwen4-35b` in both commands. Both Qwen4 packs expose the same OpenAI API model ID:

```sh
curl http://127.0.0.1:8344/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Write a Python function that reverses a string."}]}'
```

- **SSD prefix caching:** Enabled by default for Qwen4 text prefixes of 4,096+ tokens (unencrypted on disk, shared 40 GB budget). Set `DANKATTN_PCACHE=0` before launch to disable it. See [storage and cleanup](docs/install.md#ssd-prefix-cache-storage).
- **Maintenance:** Run `dankattn doctor` to verify installs and shards, or `dankattn update` to upgrade. If an older install reports local changes after a download, see [install recovery](docs/install.md#recovering-an-older-release-install).

## Hardware

Hardware status applies to the tested chip, model, and code path. Experimental paths require explicit opt-in and correctness verification on target hardware; paths known to produce silent wrong output remain disabled by default. Community results cover the listed commit and date, with [no ongoing testing obligation](CONTRIBUTING.md#hardware--verification-requirements).

| Mac | Status | Evidence |
| :--- | :--- | :--- |
| **M5 Ultra (96 GB)** | On-demand Studio gate for selected packs | [Studio gate runs](https://github.com/Dankpaws/DankAttn/actions/workflows/studio-gate.yml) |
| **M5** | Qwen4 sparse-attention selector verified (both paths vs. CPU and real Prime block IDs) | `8cdd998`, Dec 12, 2026 |
| **M4 Max** | **Qwen4 serving disabled by default** since `v2026.12.13`. Routed-MoE prefill can change greedy output across identical prompts. For validation only, set `DANKATTN_ALLOW_UNVERIFIED_M4_MAX=1`. See [#11](https://github.com/Dankpaws/DankAttn/issues/11), [#12](https://github.com/Dankpaws/DankAttn/pull/12), [#13](https://github.com/Dankpaws/DankAttn/pull/13). | M4 Max, Dec 9, 2026 ([#11](https://github.com/Dankpaws/DankAttn/issues/11)) |
| **Other Apple Silicon** | Unverified — [reports](https://github.com/Dankpaws/DankAttn/issues/new/choose) welcome | — |

The CLI sizes Prime to 128K context on 64 GB Macs (not yet hardware-verified on a 64 GB machine).

## Going deeper

- [Qwen4-35B-A3B](qwen4/HF_MODEL_CARD.md) — pack layouts, quality, speculation, and flags
- [Qwen4-35B-A3B Prime vs. oMLX & mlx-serve](docs/benchmarks/qwen4-8bit-comparison.md) — 8-bit quality and throughput comparison
- [Qwen4 engine measurements](docs/benchmarks/qwen4-engine.md) & [prefill / lane controls](docs/qwen4-prefill-lanes.md) — decode, multi-stream, and 1M pool behavior
- [Hy4-flash](hy4/HF_MODEL_CARD.md) & [architecture notes](hy4/ARCHITECTURE_AND_PERF.md) — 220B MoE pack, per-op profiles, and rejected experiments
- [NemoChonk 95B-A7B](nemochonk/ARCHITECTURE_AND_PERF.md) & [HF model card](nemochonk/HF_MODEL_CARD.md) — hybrid GDP + DSA engine, paged serving, opt-in `DANKATTN_NC_*` flags, and [OpenCode title plugin](integrations/opencode/README.md)
- [API reference](docs/api.md) — OpenAI & Anthropic endpoints, `prediction` / `speculate_buffers`, `/v1/infill`, `/v1/parallel`
- [Install and tuning](docs/install.md) — memory profiles, wired-memory limits, SSD prefix cache storage
- [Support policy](docs/support.md) — active vs. legacy packs and how new packs are evaluated
- [Development](docs/development.md) · [Discussions](https://github.com/Dankpaws/DankAttn/discussions) · [Security](SECURITY.md)
