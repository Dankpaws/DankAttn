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
| Inkling-2-Mini          | 32 GB        | `inkling2`     |
| Hy4-flash (220B MoE)    | 96 GB        | `hy4`          |
| ERNIE-5.5-Flash-Preview | 96 GB        | `ernie55`      |

**Qwen4-35B-A3B support is live** (`dankattn pull qwen4-35b` for 32 GB+ Macs, or `dankattn pull qwen4-35b-w8` for 64 GB / 96 GB Macs — both ship with the 11.9 GiB SSD-resident 4-bit PLE n-gram table, 64K draft head, native MTP, and the `RadixArk/Qwen4-35B-A3B-Dflash2` overlay drafter; native **1M context** fits on 96 GB Macs). Dense `qwen4` remains synthetic-only until dense checkpoints ship.

## Get started

You need an Apple Silicon Mac with Metal 4 and the Xcode Command Line Tools.

```sh
curl -fsSL https://raw.githubusercontent.com/Dankpaws/DankAttn/main/install.sh | sh
dankattn pull inkling2
dankattn run inkling2
```

That starts an OpenAI-compatible server. DankAttn sizes itself to your Mac's memory
and prints what it picked. If something looks wrong, run `dankattn doctor`. The big
models may need macOS to allow more GPU memory. DankAttn prints the exact
command when that happens.

To update later, run `dankattn update`.

## How fast

 Full runs and method are publically available and most current at: https://bench.dankpaws.com/

| Model          | Machine               | Plain     | With speculation |
| :------------- | :-------------------- | --------: | ---------------: |
| Qwen4-35B-A3B* | M5 Ultra, 96 GB       | 126 tok/s | 240–298 tok/s    |
| Qwen4-35B-A3B* | M5 MacBook Pro, 32 GB | 30 tok/s  | 43–91 tok/s      |
| Inkling-2-Mini | M5 Ultra, 96 GB       | 93 tok/s  | 168 tok/s        |
| Hy4-flash      | M5 Ultra, 96 GB       | 55 tok/s  | 99 tok/s         |
| ERNIE-5.5      | M5 Ultra, 96 GB       | 63 tok/s  | 65 tok/s         |
| Inkling-2-Mini | M5 MacBook Pro, 32 GB | 25 tok/s  | 63 tok/s         |

Medians over 110 SPEED-Bench prompts, one request at a time. The M5 Ultra rows for Inkling-2-Mini,
Hy4-flash and ERNIE-5.5 are protocol v0.3 runs from bench.dankpaws.com; \*Qwen4-35B-A3B and the
MacBook rows are Day-0 smoke/CLI runs pending full protocol runs on bench.dankpaws.com.

On Inkling-2-Mini and Hy4-flash, the speculation column produces the same output as the plain
one. That's the point. ERNIE-5.5 doesn't meet that yet: see its notes for why and `E5_EXACT`.

## Going deeper

- [Inkling-2-Mini](inkling2/ARCHITECTURE_AND_PERF.md): architecture, full benchmarks, flags
- [Hy4-flash](hy4/ARCHITECTURE_AND_PERF.md): per-op profiles, rejected experiments
- [ERNIE-5.5](ernie55/ARCHITECTURE_AND_PERF.md): roofline analysis, flags
- [Install and tuning](docs/install.md): memory profiles, power modes, wired-memory limits
- [Development](docs/development.md): repo layout, converting checkpoints, running the test gate
