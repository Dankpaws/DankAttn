# DankAttn

Fast local inference on Apple Silicon. Without giving up correctness to get there.

![DankAttn](assets/dankattn-hero.jpg)

Local AI inference tends to get tuned for the screenshot. Quantize harder, skip the
checks, post the tokens-per-second number. Few are checking whether the model
still says what it would have said at one quarter of the bits.

DankAttn works the other way around. An optimization has to show that it doesn't change
the output before it's allowed to make anything faster. The speed comes from things
that don't cost quality: hand-written Metal kernels, careful memory layout, batching,
and speculative decoding that checks every token.

## The rails

- Speculation is exact. Draft tokens are checked against the full model, and
  sampling is seeded per position. This means turning speculation on gives you the same
  text you'd get with it off (at any temperature!).
- Batching is exact. Four requests sharing the GPU get the same tokens each would
  have gotten alone.
- Quantization gets measured. Every pre-packed model is compared against the
  original BF16 weights and the gap is published. For example, Inkling-2-Mini scores 86.2% on MMLU. The BF16 reference on SGLang scores 86.0%.
- Kernels compile with Metal's strict floating-point modes so results don't drift
  between runs or batch sizes.
- Regression tests check all of the above before a change lands.
- Ideas that didn't pan out are written down too. Each model's notes list the
  optimizations we tried and threw out. And why.

## Models

Models and architectures will be built out as the frontier expands. DankAttn currently supports the following models. Contributions for additional support are welcome.

| Model                   | Mac you need | Name           |
| :---------------------- | :----------- | :------------- |
| Qwen4-35B-A3B (W4)      | 32 GB        | `qwen4-35b`    |
| Qwen4-35B-A3B (W8)      | 64 GB        | `qwen4-35b-w8` |
| Qwen4-35B-A3B (Prime)   | 64 GB        | `qwen4-35b-prime` |
| Inkling-2-Mini          | 32 GB        | `inkling2`     |
| Hy4-flash (220B MoE)    | 96 GB        | `hy4`          |
| ERNIE-5.5-Flash-Preview | 96 GB        | `ernie55`      |

**Qwen4-35B-A3B** is the recommended starting point: `qwen4-35b` (W4) runs on 32 GB+ Macs, `qwen4-35b-w8` on 64 GB+. Both ship with the 11.9 GiB SSD-resident 4-bit PLE n-gram table, native MTP, the `RadixArk/Qwen4-35B-A3B-Dflash2` overlay drafter and a restricted draft vocabulary head (32K tokens on W4, 64K on W8); native **1M context** fits on 96 GB Macs. `qwen4-35b-prime` (64 GB+, 1M context on 96 GB) is the closest to the original weights: 8-bit experts and attention/GDN input projections, FP16 everywhere else, an 8-bit n-gram table; see [how it compares with other 8-bit builds](docs/benchmarks/qwen4-8bit-comparison.md). Dense `qwen4` remains synthetic-only until dense checkpoints ship.

## Hardware

Hardware status applies to the model and code path tested. The M5 Ultra is **maintainer-tested** on
every merge to `main`. **Community-verified** results cover the listed chip, commit and date.
Contributors have [no ongoing testing obligation](CONTRIBUTING.md#hardware--verification-requirements).

**Experimental** features require explicit opt-in and correctness checks on the target hardware.
Paths with no current results are **unverified**. **Known incompatible** paths can give incorrect
output and should stay disabled.

| Mac                 | Status                                                                                       | Evidence                     |
| :------------------ | :------------------------------------------------------------------------------------------- | :--------------------------- |
| M5 Ultra            | Gated on every merge                                                                         | `studio-gate` runs           |
| M5 | Qwen4 QSA selector only. Both pipelines checked against CPU and real Prime block IDs. | `8cdd998`, 2026-12-12 |
| M4 Max              | **Qwen serving disabled by default** after incorrect output (#11). For validation only, set `DANKATTN_ALLOW_UNVERIFIED_M4_MAX=1`. See #12 and #13 for the proposed layout fixes. | M4 Max, 2026-12-09 (#11)     |
| Anything else       | Untested. Reports are welcome through the bug template                                       |                              |

## Qwen4 prefill and concurrent drafting

On an M5 Ultra, a Qwen4 Prime pool can keep a lead chat and up to three long workers in memory together. The CLI still defaults to a single conversation. See [long conversations](docs/qwen4-prefill-lanes.md#long-conversations) for the tested configuration, limits and rollback.

For long Qwen4 prompts, `DANKATTN_QSA_COMPACT_NB` sets the block threshold and `DANKATTN_QSA_SLAB_ROWS` can bound score storage. The M5 Ultra can batch draft projections and sparse indexing across lanes. See [prefill and lane controls](docs/qwen4-prefill-lanes.md) for model shapes, comparison flags, diagnostics and rollback.

## Get started

You need an Apple Silicon Mac with Metal 4, the Xcode Command Line Tools, and **Python 3.11+** (stock macOS Python is older; install via `brew install python@3.12` or python.org).

```sh
curl -fsSL https://raw.githubusercontent.com/Dankpaws/DankAttn/main/install.sh | sh
dankattn pull qwen4-35b
dankattn run qwen4-35b
```

That starts an OpenAI-compatible server on `http://127.0.0.1:8344/v1` (pass `--port <port>` to change it; default ports for every model and all endpoints are in [API reference](docs/api.md)). DankAttn sizes itself to your Mac's memory
and prints what it picked. `dankattn models` shows what fits your Mac, and any pack directory runs as
`dankattn run <dir>`. If something looks wrong, run `dankattn doctor`. The big
models may need macOS to allow more GPU memory. DankAttn prints the exact
command when that happens.

By default Qwen4 saves text conversation prefixes on disk in `pcache_q4/` with a shared 40 GB budget. Set `DANKATTN_PCACHE=0` before launch to disable SSD caching. The files contain unencrypted conversation data. See [storage, migration and cleanup](docs/install.md#ssd-prefix-cache-storage) before sharing an installation.

To update later, run `dankattn update`. If an older install reports local changes after a download or stays on the same version, [recover the installation](docs/install.md#recovering-an-older-release-install) without removing your models.

## Fast edits (Predicted Outputs & Burst Editing)

All four engines (`qwen4`, `inkling2`, `hy4`, `ernie55`) share DankAttn's prediction-buffer index (`engine/core/burst_edit.h`). Pass the file you are editing via the standard OpenAI `prediction` field (or multi-file `speculate_buffers`) and the engine verifies unchanged spans in parallel instead of decoding them one token at a time:

```sh
curl http://127.0.0.1:8344/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b",
    "messages": [
      {"role": "user", "content": "Update port 8080 to 9090 in this config:\n\nserver:\n  host: 0.0.0.0\n  port: 8080\n  workers: 4\n"}
    ],
    "prediction": {
      "type": "content",
      "content": "server:\n  host: 0.0.0.0\n  port: 8080\n  workers: 4\n"
    }
  }'
```

- **Qwen4** pairs this with a 32–256-row prefill-path burst verifier and automatic conversation-history indexing, reaching **719–1,055 tok/s** (**1.9–2.6×** over DFlash2 alone, **5.8–8.5×** over plain decode) on copy-heavy edits while staying bit-exact.
- **Inkling-2, Hy4, and ERNIE-5.5** feed matched prediction spans directly into their speculative verifiers, reaching **518–537 tok/s** on Inkling-2-Mini (1.5–1.6× over DFlash2), **294–342 tok/s** on Hy4-flash (1.7–1.9× over DFly2-B6), and **201–212 tok/s** on ERNIE-5.5 (1.0–1.2× over 3-gram lookup).
- **Plain chat, reasoning, and novel prose** run at normal speculative speed (~1.0×, no penalty).

Full edit-workload runs, prompts, and raw logs: https://bench.dankpaws.com/edits.html. See [docs/api.md](docs/api.md) for `speculate_buffers`, multi-hole `/v1/infill`, and `/v1/parallel` examples.

## How fast

Full runs and method are publicly available and most current at: https://bench.dankpaws.com/

| Model          | Machine               | Plain     | With speculation |
| :------------- | :-------------------- | --------: | ---------------: |
| Qwen4-35B-A3B (W4)  | M5 Ultra, 96 GB       | 124 tok/s | 262 tok/s        |
| Qwen4-35B-A3B (W8)  | M5 Ultra, 96 GB       | 119 tok/s | 209 tok/s        |
| Qwen4-35B-A3B (Prime) | M5 Ultra, 96 GB     | 109 tok/s | 218 tok/s        |
| Qwen4-35B-A3B (W4)* | M5 MacBook Pro, 32 GB | 30 tok/s  | 43–91 tok/s      |
| Inkling-2-Mini | M5 Ultra, 96 GB       | 96 tok/s  | 171 tok/s        |
| Hy4-flash      | M5 Ultra, 96 GB       | 56 tok/s  | 97 tok/s         |
| ERNIE-5.5      | M5 Ultra, 96 GB       | 63 tok/s  | 65 tok/s         |
| Inkling-2-Mini* | M5 MacBook Pro, 32 GB | 25 tok/s  | 63 tok/s         |

The M5 Ultra rows are protocol v0.3 runs from bench.dankpaws.com: medians over 110 SPEED-Bench
prompts at temperature 1.0, one request at a time (`v2026.12.10` for Qwen4 W4 and Prime; `v2026.12.08` for Inkling-2-Mini and Hy4-flash; `v2026.12.05` for Qwen4 W8; `v2026.12.03` for ERNIE-5.5). \*The MacBook rows
are CLI runs on short test prompts, not yet protocol runs.

On Qwen4-35B-A3B, Inkling-2-Mini and Hy4-flash, the speculation column produces the same output as
the plain one. That's the point. ERNIE-5.5 doesn't meet that yet: see its notes for why and `E5_EXACT`.

## Inkling 2 Mini global attention

On M5 Ultra with KV8, global verification can share key/value reads across two positions. `INK_VERIFY_KV_ROWS=1` disables pairing and `INK_VERIFY_KV_MIN` sets the minimum prefix length. See [paired verification](docs/inkling-verify.md) for the benchmark and eligibility checks.

## Going deeper

- [Qwen4-35B-A3B](qwen4/HF_MODEL_CARD.md): pack layout, quality, speculation, flags
- [Qwen4-35B-A3B at 8 bits: Prime compared with oMLX and mlx-serve](docs/benchmarks/qwen4-8bit-comparison.md)
- [Inkling-2-Mini](inkling2/ARCHITECTURE_AND_PERF.md): architecture, full benchmarks, flags
- [Hy4-flash](hy4/ARCHITECTURE_AND_PERF.md): per-op profiles, rejected experiments
- [ERNIE-5.5](ernie55/ARCHITECTURE_AND_PERF.md): roofline analysis, flags
- [API reference](docs/api.md): base URLs, default ports, predicted outputs, `/v1/infill`, `/v1/parallel`
- [Install and tuning](docs/install.md): memory profiles, power modes, wired-memory limits
- [Development](docs/development.md): repo layout, converting checkpoints, running the test gate
