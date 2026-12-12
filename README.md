# DankAttn

Run Qwen4 and Hy4-flash locally on Apple Silicon. DankAttn is a Metal 4 inference engine
written in Objective-C++ and Metal, with an OpenAI-compatible server.

[Install](#get-started) · [API](docs/api.md) · [Benchmarks](https://bench.dankpaws.com/) · [Releases](https://github.com/Dankpaws/DankAttn/releases) · [Contribute](CONTRIBUTING.md)

<img src="assets/dankattn-hero.jpg" align="right" width="30%" alt="">

I build DankAttn on one Mac Studio. It's the machine I use to run my models, test changes
and try new ideas. I keep the list of models short so I can spend more time making them
faster and checking that they still give the same answers.

## Models

I actively maintain three packs. Each pack has its own weights and quantization settings.
A correctness regression in one of these packs can hold up a release.

| Pack | Unified memory | Name for `pull` and `run` | When to choose it |
| --- | --- | --- | --- |
| Qwen4-35B-A3B **Prime** | 64 GB+ | `qwen4-35b-prime` | My daily driver. It tracks the full-precision model more closely than W4. |
| Qwen4-35B-A3B **W4** | 32 GB+ | `qwen4-35b` | Smaller download, lower memory use and faster single-stream decode on my Studio. |
| **Hy4-flash** (220B MoE) | 96 GB+ | `hy4` | The large-model option, using the v4 pack. |

Memory recommendations describe the [automatic profiles](docs/install.md). Check
[hardware coverage](#hardware) before you download. **Avoid Qwen4 on M4 Max** due to
[incorrect output](https://github.com/Dankpaws/DankAttn/issues/11).

Already running Inkling-2-Mini, ERNIE-5.5-Flash-Preview or the original Qwen4 W8?
Those packs are now [legacy](docs/support.md#legacy-packs). The code, commands and past
results are still available. I no longer test them routinely or promise fixes.
Prime has its own download and does not replace W8 on your disk.

## Get started

Use an Apple Silicon Mac with Metal 4, Xcode Command Line Tools and Python 3.11 or newer.
The installer selects the latest release by default. This README follows `main`.
See the [changelog](CHANGELOG.md) for changes since the release.

```sh
curl -fsSL https://raw.githubusercontent.com/Dankpaws/DankAttn/main/install.sh | sh
dankattn models
dankattn pull qwen4-35b-prime
dankattn run qwen4-35b-prime
```

On a 32 GB or 48 GB Mac use `qwen4-35b` in both commands. Keep the server running and try
a request from a second terminal. Both Qwen4 packs use the same API model ID.

```sh
curl http://127.0.0.1:8344/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Write a Python function that reverses a string."}]}'
```

Qwen4 saves long text prefixes **unencrypted on disk** by default, with a
shared 40 GB budget. To opt out, set `DANKATTN_PCACHE=0` before launch.
See [storage and cleanup](docs/install.md#ssd-prefix-cache-storage).

Run `dankattn doctor` if setup fails. To update later, run `dankattn update`.
If an older installation reports local changes after a download or stays on the same
version, [recover the installation](docs/install.md#recovering-an-older-release-install)
without removing your models.

## Where I'm spending my time

I start most experiments on Prime. Right now I'm working on how long it takes to see the
first token of a long prompt, how fast a single request decodes, and what happens to both
when several coding agents share the Mac.

- My [Prime measurements](docs/benchmarks/qwen4-engine.md) cover single-stream decode and concurrent requests. I discarded one kernel change because it changed the output.
- [Prefill and lane controls](docs/qwen4-prefill-lanes.md) covers long prompts, simultaneous requests, and [long conversations](docs/qwen4-prefill-lanes.md#long-conversations) (a lead chat and up to three long workers on a 96 GB M5 Ultra).
- [Editing files](docs/api.md#predicted-outputs--burst-speculative-editing) shows how to pass the original file in `prediction` so the engine can verify unchanged spans together. [Edit benchmarks](https://bench.dankpaws.com/edits.html) measure that workload separately.

When a new model comes along, I'll usually try it in place of an existing pack.
I'll expand the list if it serves a distinct need worth the ongoing testing time.
[How support changes](docs/support.md) explains what happens to existing installs and what
I ask of a new model proposal.

## How fast

These are dated measurements on a 96 GB M5 Ultra Mac Studio. Each link opens the run
with its exact build, settings and logs. Protocol v0.3 measures median decode speed over
110 prompts, one request at a time.

| Pack and run | Plain (tok/s) | Speculative (tok/s) |
| --- | ---: | ---: |
| [Prime · Dec 10, 2026](https://bench.dankpaws.com/run/2026-12-10-qwen4-35b-w8mix-cp-m5-ultra.html) | 108.75 | 218.34 |
| [W4 · Dec 10, 2026](https://bench.dankpaws.com/run/2026-12-10-qwen4-35b-w4g64-cal-dh-df2-m5-ultra.html) | 124.39 | 261.62 |
| [Hy4-flash v4 · Dec 3, 2026](https://bench.dankpaws.com/run/2026-12-03-hy4-flash-v4-h128-w6-m5-ultra.html) | 55.31 | 95.91 |

Speculative decoding matched plain decoding on all 110 prompts at both tested
temperatures for each pack (0 and 1.0 for Qwen4, 0 and 0.9 for Hy4). That comparison holds the pack fixed. Changing the
quantization can change the answers. See [Prime's quality comparison](docs/benchmarks/qwen4-8bit-comparison.md)
and [Hy4's measurements](hy4/HF_MODEL_CARD.md).

I publish a new full run when a change merits a new measurement. A release can ship
without replacing these numbers.

## Hardware

| Mac | What's been checked |
| --- | --- |
| M5 Ultra, 96 GB | My development machine. [Studio checks](https://github.com/Dankpaws/DankAttn/actions/workflows/studio-gate.yml) record the build and scope for each run. |
| M5 | Qwen4 sparse attention selector only. Both paths checked against CPU and real Prime block IDs on `8cdd998`, Dec 12, 2026. |
| M4 Max | Qwen4 serving is disabled by default since `v2026.12.13` (older releases, including `v2026.12.10`, lack this guard). For validation only, set `DANKATTN_ALLOW_UNVERIFIED_M4_MAX=1`. [Issue #11](https://github.com/Dankpaws/DankAttn/issues/11) tracks the incorrect output; see #12 and #13 for the proposed layout fixes. |
| Other chips | Unverified. [Reports](https://github.com/Dankpaws/DankAttn/issues/new/choose) are welcome. |

Experimental hardware paths need explicit opt-in and correctness checks on the target chip.
Paths that can silently produce wrong answers stay disabled by default.

The CLI sizes Prime to 128K context on a 64 GB Mac. I haven't tested that memory profile
on a 64 GB machine. Community results cover the chip, path, commit and date tested.
[Follow-up testing is voluntary](CONTRIBUTING.md#hardware--verification-requirements).

## Going deeper

[Qwen4 packs](qwen4/HF_MODEL_CARD.md) · [Hy4 architecture and experiments](hy4/ARCHITECTURE_AND_PERF.md) · [Development and tests](docs/development.md) · [Discussions](https://github.com/Dankpaws/DankAttn/discussions) · [Security](SECURITY.md)
