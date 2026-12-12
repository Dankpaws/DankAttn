# Install and tuning

## Quick Install (Apple Silicon)

You need macOS with Metal 4, Xcode Command Line Tools and Python 3.11 or newer. Check the
[hardware table](../README.md#hardware) before downloading a pack. Qwen4 can return incorrect
output on M4 Max ([#11](https://github.com/Dankpaws/DankAttn/issues/11)). Serving is disabled
by default there on `main`. The `v2026.12.10` release lacks that check.

For a fresh install, run this outside an existing checkout. The installer selects the latest
release tag by default, builds locally and links `dankattn` into `~/.local/bin`. Add that directory
to your `PATH` if prompted. See [updating](#updating) for existing installs.

```sh
curl -fsSL https://raw.githubusercontent.com/Dankpaws/DankAttn/main/install.sh | sh
dankattn doctor
```

Choose one [actively maintained pack](../README.md#models). The download sizes below exclude
the [SSD prefix cache](#ssd-prefix-cache-storage). It can store **unencrypted conversation data**.
Set `export DANKATTN_PCACHE=0` before launch to disable it.

| Pack on Hugging Face | Unified memory | Download | CLI name |
| :--- | :--- | :--- | :--- |
| [Qwen4-35B-A3B Prime](https://huggingface.co/Dankpaws/Qwen4-35B-A3B-DankAttn-Prime) | 64 GB+ | ~63 GB | `qwen4-35b-prime` |
| [Qwen4-35B-A3B W4](https://huggingface.co/Dankpaws/Qwen4-35B-A3B-DankAttn-w4g64) | 32 GB+ | ~33 GB | `qwen4-35b` |
| [Hy4-Flash](https://huggingface.co/Dankpaws/Hy4-flash-DankAttn-v4-h128-w6) | 96 GB+ | ~119 GB | `hy4` |

Start with Prime on a 64 GB or larger Mac. On a 32 GB or 48 GB Mac, substitute `qwen4-35b` in both commands.
For Hy4 on 96 GB, see the [smaller starting profile](#requirements).

```sh
dankattn pull qwen4-35b-prime
dankattn run qwen4-35b-prime
```

Leave the server running and check `curl http://127.0.0.1:8344/v1/models` in another terminal.
Use the returned model ID in your [API client](api.md). Press Ctrl-C to stop the foreground server.
For background use, run `dankattn serve qwen4-35b-prime start`, then `dankattn serve qwen4-35b-prime smoke`.
Use `stop` to shut it down.

## Context and concurrency

The CLI sizes context by unified memory and prints the selected profile at launch.
These are configuration defaults. Prime's 64 GB profile still needs verification on a 64 GB Mac.

| Unified memory | Prime | W4 |
| :--- | ---: | ---: |
| 96 GB+ | 1,048,576 | 1,048,576 |
| 64–95 GB | 131,072 | 262,144 |
| 32–63 GB | Use W4 | 65,536 |

Both Qwen4 packs use DFlash2 with MTP available (`DANKATTN_DRAFTER=auto|dflash2|mtp|none`)
and an int8 K/V cache (`DANKATTN_KV8=1`). Use `--cap` or `DANKATTN_CAP` to change the main
context. The CLI starts with one slot. `--lanes 4` adds four concurrent lanes, each with
`--side-cap` tokens of context (default 32K). Older `OPUS_*` settings still work.

- `dankattn models` lists packs, installation status and profiles. `dankattn doctor` checks the toolchain, RAM and wired memory limit.
- `dankattn run qwen4-35b --idle-unload 300` releases GPU memory after five idle minutes and reloads on the next request.
- `dankattn run ~/path/to/pack` selects an engine from the pack manifest. `dankattn pull <org>/<repo>` downloads a pack to `models/<repo>`. Run it with `dankattn run <repo>`.

## Requirements

The engine uses Metal 4 cooperative `matmul2d` from `MetalPerformancePrimitives`, C++20 and
Objective-C++ ARC. The installer sets up the Python front end in `.venv` from `requirements.lock`
and runs `server/selfcheck.py` without a model. `DANKATTN_DEPS=latest` tries the newest versions
allowed by `requirements.txt` and falls back to the lock if the check fails.

- Prime maps about 39.2 GB of weights. Its 21.5 GiB n-gram table stays on SSD.
- W4 maps about 21.7 GB of weights and uses about 2 GB of GPU state at 64K–128K context. Its 11.9 GiB n-gram table stays on SSD.
- Hy4 maps about 87.4 GB of weights and streams a 36.9 GiB Engram table from local SSD. The default 512K main slot and three 32K side lanes can need another 6.5 GB of GPU state. On a 96 GB Mac, start with one smaller slot.

```sh
dankattn pull hy4
dankattn run hy4 --cap 32768 --lanes 0
```

Hy4 listens on `http://127.0.0.1:8341/v1`. Check `dankattn doctor` for the macOS
`iogpu.wired_limit_mb` setting if the model fails to fit.

## Older installations

The original [Qwen4 W8](https://huggingface.co/Dankpaws/Qwen4-35B-A3B-DankAttn-w8)
(`qwen4-35b-w8`) and Prime are separate downloads. To switch, stop W8 and pull Prime by name.
The CLI still recognizes W8, [Inkling](https://huggingface.co/Dankpaws/Inkling-2-Mini-DankAttn-w8)
(`inkling2`), [ERNIE](https://huggingface.co/Dankpaws/ERNIE-5.5-Flash-Preview-DankAttn-w2-g32)
(`ernie55`) and [Hy4 v3](https://huggingface.co/Dankpaws/Hy4-flash-DankAttn-g64-gptq-v3)
(`hy4-v3`). See [legacy packs](support.md#legacy-packs) before changing versions.
Avoid `v2026.12.10` for ERNIE because it can produce incorrect replies.

<details>
<summary>Older memory profiles and flags</summary>

W8 maps about 37.8 GB of weights and uses the same automatic context sizes as Prime on 64 GB+
Macs. ERNIE used 85.51 GiB of mapped weights and 2.03 GiB of GPU state at 262,144 tokens.

| Unified RAM | Auto-sized `inkling2` profile | Notes |
| :--- | :--- | :--- |
| **64 GB+** | `cap=131072`, `lanes=8`, `side_cap=16384` | Full 8-lane Studio profile (`:8x-fast`, `:4x-select`, ~33.4 GB) |
| **48 GB** | `cap=131072`, `lanes=4`, `side_cap=16384` | 4-lane Split-KV (`:4x-fast`, `:4x-select`, ~29 GB) |
| **32 GB** | `cap=131072`, `lanes=1` | Full 128k context (~23.8 GB). For 4-lane `:4x-fast` pass `--lanes 4 --cap 32768 --side-cap 8192` |

Inkling's `--power auto` chooses performance on AC and eco DSpark on battery or in Low Power Mode.
The older `INK_*` and `E5_*` settings apply to their respective engines.

</details>

## Updating

```sh
dankattn update
# or inside a git clone:
sh update.sh
```

`dankattn update` (wrapping `update.sh`) advances release-tag installs (detached HEAD from `install.sh`) to the latest `v*` release tag — or fast-forwards your current branch if you installed with `--main` (pass `--main` to switch to development HEAD) — brings `.venv` to the tested versions in `requirements.lock` (a no-op when it already matches and passes its self-check; a rebuilt environment replaces the old one only if it passes, otherwise the old one is kept), and rebuilds whichever engine binaries you already have in `build/` (pass `qwen4`, `inkling2`, `hy4`, `ernie55`, or `all` to choose explicitly). Check the [release notes](https://github.com/Dankpaws/DankAttn/releases) for pack changes, then restart your server. [Legacy packs](support.md#legacy-packs) can lose compatibility.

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

Qwen4 caching is opt-in on `v2026.12.10`. The changes in [#42](https://github.com/Dankpaws/DankAttn/pull/42)
enable it by default on `main`. Hy4 also caches prefixes by default. The details below describe `main`.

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
