# Install and tuning

Back to the [README](../README.md).

## Quick Install (Apple Silicon)

Install the `dankattn` CLI, Python front-end environment, and Metal 4 engine binaries (compile time depends on the chip and targets):

```sh
curl -fsSL https://raw.githubusercontent.com/Dankpaws/DankAttn/main/install.sh | sh
```

Then pull a pre-packed model from Hugging Face and start the OpenAI-compatible server:

```sh
# Qwen4-35B-A3B W4 (~32.5 GB download, runs on 32 GB+ Apple Silicon)
dankattn pull qwen4-35b
dankattn run qwen4-35b           # foreground (Ctrl-C to stop)
# or background daemon:
dankattn serve qwen4-35b start
dankattn serve qwen4-35b smoke

# Qwen4-35B-A3B W8 (64 GB+ Apple Silicon)
dankattn pull qwen4-35b-w8
dankattn run qwen4-35b-w8

# Qwen4-35B-A3B Prime (64 GB+, closest to the original weights; ~63 GB download)
dankattn pull qwen4-35b-prime
dankattn run qwen4-35b-prime

# Inkling-2-Mini (~19 GB, runs on 32 GB+ Apple Silicon)
dankattn pull inkling2
dankattn run inkling2            # foreground (Ctrl-C to stop)
# or background daemon:
dankattn serve inkling2 start
dankattn serve inkling2 smoke

# Hy4-flash (220B MoE, 96 GB+ Apple Silicon)
dankattn pull hy4
dankattn run hy4

# ERNIE-5.5-Flash-Preview (512-expert MoE, 256k ctx, 96 GB+ Apple Silicon)
dankattn pull ernie55
dankattn run ernie55
```

`dankattn` inspects your Mac's unified memory and prints the exact profile it selects at startup — it never throttles speed, and any explicit flag or `DANKATTN_*` (Qwen4) / `INK_*` / `HY4_*` / `E5_*` env var overrides it (the Qwen4 engine's older `OPUS_*` names still work):

| Unified RAM | Auto-sized `qwen4-35b` (W4) | Auto-sized `qwen4-35b-w8` and `qwen4-35b-prime` |
| :--- | :--- | :--- |
| **96 GB+** | `cap=1048576` (1M) | `cap=1048576` (1M) |
| **64 GB** | `cap=262144` | `cap=131072` |
| **32 GB** | `cap=65536` | `cap=65536` (warns: 64 GB+ recommended) |

Both Qwen4 profiles run DFlash2 speculation with MTP available (`DANKATTN_DRAFTER=auto|dflash2|mtp|none`) and an int8 K/V cache (`DANKATTN_KV8=1`); `--cap` / `DANKATTN_CAP` overrides the context. One request decodes at a time unless you add lanes: `--lanes 4` serves four more concurrent requests beside the main slot, each with `--side-cap` tokens of context (default 32K).

| Unified RAM | Auto-sized `inkling2` profile | Notes |
| :--- | :--- | :--- |
| **64 GB+** | `cap=131072`, `lanes=8`, `side_cap=16384` | Full 8-lane Studio profile (`:8x-fast`, `:4x-select`, ~33.4 GB) |
| **48 GB** | `cap=131072`, `lanes=4`, `side_cap=16384` | 4-lane Split-KV (`:4x-fast`, `:4x-select`, ~29 GB) |
| **32 GB** | `cap=131072`, `lanes=1` | Full 128k context (~23.8 GB); for 4-lane `:4x-fast` pass `--lanes 4 --cap 32768 --side-cap 8192` |

Useful commands:
- `dankattn doctor` — verify chip, RAM, `iogpu.wired_limit_mb`, toolchain, downloaded packs, and auto-sized profiles.
- `dankattn models` — which models are installed and the profile each gets on this Mac.
- `dankattn run ~/path/to/pack` — run any DankAttn pack directory; the engine comes from its `manifest.json`. `dankattn pull <org>/<repo>` downloads any pack repo into `models/<repo>`, after which `dankattn run <repo>` works.
- `dankattn run inkling2 --power auto --idle-unload 300` — on MacBooks, `--power auto` (default) uses full performance on AC and battery-saving eco DSpark on battery/Low Power Mode; `--idle-unload <sec>` unloads the GPU after inactivity and wakes transparently from the SSD prefix cache on the next request. `--idle-unload` works for every model. All engines enable SSD prefix caching by default. [Review storage and cleanup](#ssd-prefix-cache-storage) or set `DANKATTN_PCACHE=0` to disable it.
- `dankattn update` — pull the latest release and rebuild the installed binaries.

## Requirements

- **Hardware**: Apple Silicon with Metal 4 / `MetalPerformancePrimitives` (`mpp::tensor_ops` cooperative `matmul2d`). Developed and benchmarked on an **M5 Ultra Mac Studio (96 GB)** and **Base M5 MacBook Pro (32 GB)**. Other Apple Silicon chips with Metal 4 support should work.
- **OS & toolchain**: macOS with Metal 4.0 support and Xcode Command Line Tools (`clang++` with C++20 and Objective-C++ ARC).
- **Memory**:
  - For **Qwen4-35B-A3B W4 (`pack-qwen4-35b-w4g64-cal`)**: ~21.7 GB mapped weights plus ~2 GB GPU state at 64K–128K context, so it fits a stock **32 GB MacBook Pro**; at 1M context with 4 × 32K lanes, ~48 GiB wired on a 96 GB Mac Studio. The 11.9 GiB PLE n-gram table stays on SSD (128 MB RAM row cache).
  - For **Qwen4-35B-A3B W8 (`pack-qwen4-35b-e8m8-dh64`)**: ~37.8 GB mapped weights; ~52 GB wired at 131K context (64 GB+ Macs).
  - For **Inkling-2-Mini (`pack-inkling2-mini-w8`)**: ~20.1 GB mapped weights (including the DFlash2 overlay; ~19.9 GB with DSpark) plus ~1.30 GB GPU state at `cap=32k` (~3.3 GB at `cap=128k`), fitting comfortably on a **32 GB MacBook Pro**.
  - For **Hy4 (`pack-v4-h128-w6`)**: ~87.4 GB mapped weights (`86.6 GB` wired with optional `--revision dfly2-b6` + `HY4_DFLY_UNWIRED=1`) plus ~5.0–6.5 GB wired GPU state for 4 concurrent lanes, plus fast local NVMe for the 36.9 GiB `u4_g32` Engram table (~119 GB total on disk; legacy `pack-g64-gptq-v3` with 59.0 GiB FP8 Engram remains available as `hy4-v3`).
  - For **ERNIE-5.5-Flash-Preview (`pack-ernie55-w2-g32-w8attn`)**: `85.51 GiB` mapped weights plus `2.03 GiB` wired GPU state at `cap=262144` (`87.54 GiB` total; requires `iogpu.wired_limit_mb=90112` on 96 GB Apple Silicon).
- **Wired memory limit**: macOS defaults can cap wired GPU memory below what a 90+ GB model needs. The engine checks `iogpu.wired_limit_mb` at startup and prints the exact `sysctl` command if your limit is too low:
  ```sh
  sudo sysctl iogpu.wired_limit_mb=<MB>
  ```
- **Python (front end only)**: Python 3.11+. The installer puts the exact, tested package versions from `requirements.lock` in `.venv` and checks them with `server/selfcheck.py` (it serves real requests through the front end; no model needed). `DANKATTN_DEPS=latest` installs the newest versions `requirements.txt` allows instead, falling back to the tested set if those fail the check.


## Pre-packed weights

`dankattn pull` downloads these for you:

- Qwen4-35B-A3B W4: [`Dankpaws/Qwen4-35B-A3B-DankAttn-w4g64`](https://huggingface.co/Dankpaws/Qwen4-35B-A3B-DankAttn-w4g64)
- Qwen4-35B-A3B W8: [`Dankpaws/Qwen4-35B-A3B-DankAttn-w8`](https://huggingface.co/Dankpaws/Qwen4-35B-A3B-DankAttn-w8)
- Inkling-2-Mini: [`Dankpaws/Inkling-2-Mini-DankAttn-w8`](https://huggingface.co/Dankpaws/Inkling-2-Mini-DankAttn-w8)
- Hy4-flash: [`Dankpaws/Hy4-flash-DankAttn-v4-h128-w6`](https://huggingface.co/Dankpaws/Hy4-flash-DankAttn-v4-h128-w6) (optional `--revision dfly2-b6` drafter branch; legacy [`Dankpaws/Hy4-flash-DankAttn-g64-gptq-v3`](https://huggingface.co/Dankpaws/Hy4-flash-DankAttn-g64-gptq-v3))
- ERNIE-5.5-Flash-Preview: [`Dankpaws/ERNIE-5.5-Flash-Preview-DankAttn-w2-g32`](https://huggingface.co/Dankpaws/ERNIE-5.5-Flash-Preview-DankAttn-w2-g32)

## Updating

```sh
dankattn update
# or inside a git clone:
sh update.sh
```

`dankattn update` (wrapping `update.sh`) advances release-tag installs (detached HEAD from `install.sh`) to the latest `v*` release tag — or fast-forwards your current branch if you installed with `--main` (pass `--main` to switch to development HEAD) — brings `.venv` to the tested versions in `requirements.lock` (a no-op when it already matches and passes its self-check; a rebuilt environment replaces the old one only if it passes, otherwise the old one is kept), and rebuilds whichever engine binaries you already have in `build/` (pass `qwen4`, `inkling2`, `hy4`, `ernie55`, or `all` to choose explicitly). Existing model packs stay compatible across updates unless a GitHub Release notes otherwise — just restart your running server after updating.

### Recovering an older release install

If the old updater reports local changes after a model download or stays on an old tag,
run the [installer](#quick-install-apple-silicon) again from **outside the checkout**.
For a custom location set `DANKATTN_HOME` to the existing install directory.
The installer recognizes downloaded packs, cache directories and the previous virtual
environment even when an older tag did not ignore them. Leave those files in place.
Check `dankattn version` and `dankattn doctor` before restarting.

If Git reports other local changes, inspect them with `git status` in the install directory.
Save your edits first. When switching to a branch, the installer stops if it cannot
fast-forward an existing local branch. A failed tag lookup stops the update.

If setup or compilation fails, the checkout can already show the new version.
Fix the reported problem and rerun the installer before restarting the server.

### If a model download stops early

Run `dankattn doctor` to identify missing or short shards declared by the main manifest.
For a named model, retry `dankattn pull <model>` or use `dankattn run <model> --pull`.
For a custom pack, restore the missing files from its original source. Stop any server
using that pack before replacing mapped files. These checks read file sizes and tensor
ranges. They cannot detect corruption that preserves file sizes or verify every optional asset.

### If the server answers HTTP 500 or fails to start

Run `dankattn doctor`: its `Front end` line runs the self-check and names the failing package versions. `sh tools/setup_venv.sh --force` rebuilds `.venv` from the tested set (the previous environment stays in `.venv.prev`). On 2026-12-04, `opentelemetry-api` 1.46.0 made every FastAPI request return 500 on fresh installs; `requirements.lock` and `requirements.txt` now exclude it, and `dankattn update` repairs installs made that day.

### SSD prefix cache storage

Each engine creates a private directory inside its cache root. Only one process writes a directory
at a time. A second server using the same directory skips SSD caching. Files directly in the root,
including snapshots from earlier versions, stay untouched. They can be removed manually when no
older server uses them. Qwen4 now defaults to `pcache_q4/` in the engine tree. Set `DANKATTN_PCACHE=<dir>` to
choose a different root. On a conversation switch or clean stop, slot 0 can save text
prefixes with at least 4,096 processed tokens. Image conversations are skipped.

All Qwen4 packs and prefill configurations using one root share
its private `dankattn.q4p` directory, one writer and one least-recently-used budget. The
default budget is 40 decimal GB (`DANKATTN_PCACHE_GB`). Before a save, the engine also checks
for 15 GB of free space beyond that write (`DANKATTN_PCACHE_FREE_GB`). Older files in the
root are outside this budget. Use a local root owned by your account without group or public write access.

Qwen4 v3 snapshots match the manifest, mapped weights, n-gram shards, active DFlash2 overlay and
prefill settings. File identity and timestamps are captured on open to avoid reading all the weights
again. Copying or touching a shard can cause a cold start. Stop the server before modifying mapped
files. The engine checks a CRC32C checksum on restore and falls back to prefill after a failed read.

Snapshots contain token IDs and model state that can reveal conversation content. They are
unencrypted. Set `DANKATTN_PCACHE=0` before starting the server to prevent SSD caching. This
leaves existing data in place. To clear Qwen4 snapshots, stop servers using that root and
remove only the `dankattn.q4p` subdirectory. Check separately for legacy files in the root.
