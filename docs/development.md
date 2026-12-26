# Development

See [active packs](../README.md#models) and [how support changes](support.md).
The layout below includes legacy engines so existing users can find their source.

## Architecture Highlights

Qwen4 is the starting point for most experiments. See [measured Prime changes](benchmarks/qwen4-engine.md)
and [prefill and concurrent decode](qwen4-prefill-lanes.md). Hy4 exercises a separate model loader,
Engram table and drafting implementation. The two engines share the Metal runtime and matrix kernels.

- **Register-direct quantized matmuls (`engine/kernels/mm2.metal`)**: W4, W6, and W8 weights unpacked directly into `mpp::tensor_ops::matmul2d` cooperative tensors with two-level split-K (`mm2`), shared-weight prefill (`mmp`), and indirect-dispatch grouped MoE prefill (`mmpg`) with fused SwiGLU epilogues (`EPI=3`).
- **Exact multi-lane batching & joint speculation (`engine/hy4/spec.inc`, `serve.inc`)**: Up to 16 rows per step across concurrent slots. Each lane proposes DFly2 + zero-allocation 3-gram context-lookup drafts (`engine/lookup.h`), `draft_lanes()` batches drafting while prefetching Engram anchors, and `step_lanes()` verifies all lanes in one forward pass. Sampling uses counter-hashed Gumbel-max keyed by `(seed, pos)`, keeping speculation exact at any temperature.
- **Concurrent GPU dispatch & phase-aliased scratch**: `MTLDispatchTypeConcurrent` overlaps independent sub-ops (`attn_in || gate`, `qb || idx_pool`, `kb || idx_score/topk`). Non-overlapping Engram, Attention, and FFN scratch buffers alias inside one `MTLHeapTypePlacement` heap.
- **SSD prefix cache**: Slot 0 saves and restores long-context KV/indexer state asynchronously to local SSD (`HY4_PCACHE`, `F_NOCACHE`) so side lanes do not stall on disk I/O.
- **Interleaved chunked prefill**: Prefill yields between chunks and drops chunk size (`HY4_PF_DEC_CHUNK`, default 256) whenever decode lanes are active to bound inter-token latency.

[NemoChonk concurrent serving](../nemochonk/ARCHITECTURE_AND_PERF.md#concurrent-serving)
shares a pool of 256-token KV pages. Radix checkpoints share immutable pages and copy
writable tails. Successive turns on one lineage replace redundant ancestors while
branches can retain a shared parent. The scheduler alternates decode with shortest
remaining prefill first (SRPF) slices and prioritizes prompts after four missed slices.

## Repository Layout

```
install.sh              One-liner macOS Apple Silicon installer (venv, build, CLI symlink)
update.sh               Pull + refresh venv + rebuild installed binaries
bin/
  dankattn              Unified CLI (pull, run, serve, models, router, update, doctor)
engine/
  mtl.h                 Metal runtime, library cache, wired-memory check
  mm_args.h             Shared MmArgs struct (host/kernel ABI)
  lookup.h              Zero-allocation 3-gram context-lookup table
  core/                 Shared runtime: Metal 4 encoder (mtl4.h), command recorder/profiler (runtime.h), scheduler, samplers
  model.h, model.mm     Qwen4 engine (qwen4_moe, dense qwen4, Qwen3.8-Flash-Next): loader, matmul dispatch, hyper-connections
  step.inc              Qwen4 forward pass, verify/commit, MTP and DFlash2 drafting, speculation loop
  serve.inc             Qwen4 binary protocol, conversation slots, pool lanes, exact constrained speculation
  ngram.h, ngram.mm     SSD-resident PLE n-gram table with a lock-free RAM row cache
  main.mm               Qwen4 CLI driver (score, vtest, ptest, ctest, spec, prof, ctxprof, qsatest, serve)
  kernels/
    mm2.metal           NVFP4/MXFP8/W2/W4/W6/W8 decode, prefill, and grouped MoE matmuls; small-M SIMD matvec (mm_sm)
    mm2_epilogues.metal Per-architecture matmul epilogues (hyper-connections, SwiGLU variants)
    inkling2.metal      Inkling-2-Mini looped core, message gates, split-K GQA, MoE, DSpark MTP
    ernie55.metal       ERNIE-5.5-Flash HCA/DSA attention, Sinkhorn mHC, MoE routing, MultiMax
    hy4.metal           Hy4 attention, indexer, MoE routing, Engram, DFly2, sampling
    attn.metal          Qwen4 attention kernels (QSA sparse attention, kv8)
    ops.metal           Qwen4 GDN, hyper-connection, MoE routing and sampling kernels
    gdn_chunk.metal     Chunked (WY) Gated DeltaNet prefill
    df2.metal           DFlash2 overlay drafter and candidate selector
    sampling.metal      Shared exact masked sampling and logprobs
  inkling2/
    inkling2.h, inkling2.mm  Inkling-2-Mini loader, step/step_lanes, Split-KV, rollback, DSpark, SSD prefix cache
    serve.inc           Binary protocol ('OPUS'/'OPCX' frames), multi-lane scheduler, FPR modes, SSD prefix cache
    main.mm             CLI driver (smoke, vtest, ctest, forktest, ltest, pfbench, bench, vbench2, spec, jspec, serve)
  ernie55/
    ernie55.h, ernie55.mm    ERNIE-5.5-Flash loader, 256k HCA/DSA step, fused mHC/MoE dispatch
    main.mm             CLI driver (score, gen, bench, suite, serve with 3-gram PLD speculation)
  hy4/
    config.h            All HY4_* environment variables and defaults
    hy4.h, hy4.mm       Hy4 model loader, step/step_lanes, draft/draft_lanes, prefix cache
    spec.inc            Single-lane and joint multi-lane speculation
    serve.inc           Binary protocol ('OPUS'/'OPCX' frames) + continuous multi-lane scheduler
    main.mm             CLI driver (bench, spec, vtest, ntest, ctest, jtest, pprof, dprof, serve)
  nemochonk/
    nemochonk.mm        Metal dispatch, KV pool and checkpoint storage
    checkpoint_pages.h  Copy-on-write page sharing and tail copies
    serve.inc           Lane admission, prefill scheduling and batched decode
server/
  nemochonk_server.py   NemoChonk HTTP front end on :8345
  completion.py         Per-choice chat state, streaming and JSON results, usage and cancellation
  engine_frontend.py    Shared subprocess supervisor, binary framing, prefix splicer, HTTP helpers
  inkling2_server.py    OpenAI-compatible FastAPI server for Inkling-2-Mini (tools, reasoning, :Nx-fast / :Nx-select)
  inkling2_serve.sh     Start/stop/status/smoke wrapper for :8342
  ernie55_server.py     OpenAI-compatible FastAPI server for ERNIE-5.5-Flash (tools, reasoning, 3-gram PLD)
  ernie55_serve.sh      Start/stop/status/smoke wrapper for :8343
  hy4_server.py         OpenAI-compatible FastAPI server for Hy4
  dankattn_server.py    OpenAI-compatible FastAPI server for Qwen4 (and Flash-Next-family packs)
  dankattn_serve.sh     Start/stop/status/smoke/logs wrapper for the Qwen engine (settings from DANKATTN_* env)
  qwen4_serve.sh        Qwen4-35B-A3B profile for dankattn_serve.sh on :8344 (1M context, pool lanes)
  router.py             One port in front of several models, switching RAM-exclusive packs on demand
  qwen4_encoding.py     Qwen's reference token-space prompt encoder (vendored, Apache-2.0)
  qwen4_tools.py, qwen4_grammar.py  Qwen4 tool-call parsing and constrained-decoding grammars
convert/
  pack.py               BF16 Qwen4 / Flash-Next checkpoint -> DankAttn pack (trunk)
  pack_mtp.py           Appends the native MTP head
  draft_head.py         Appends a vocabulary-restricted draft head
  pack_dflash2.py       Packs the RadixArk DFlash2 drafter as an overlay
tools/
  check_pack.py         Per-family launch checks for local and downloaded packs
  pack_install.py       Staged publication, destination checks and writer locks
  ngram_pack.py         Packs the PLE n-gram table for SSD
  mini_qwen4.py, golden_hf.py, compare.py  Synthetic fixtures, transformers reference logits, logit comparison
tests/
  gate.sh               Qwen4 exactness gate on a real pack (vtest, score hash, spec, ctest; ptest informational)
  test_*.py             Front-end unit tests (pytest; QWEN4_DIR=<Qwen/Qwen4-35B-A3B checkout> enables the encoder parity ones)
  fake/err_check.sh     Front-end error paths against a fake engine, no GPU needed
  qwen4.sh              Qwen4 readiness suite on synthetic fixtures vs transformers
inkling2/
  ARCHITECTURE_AND_PERF.md  Inkling-2-Mini architecture, benchmarks, and CLI reference
  build_inkling2.sh     Build script for build/dankattn-inkling2
  convert/              Native NVFP4/MXFP8/W8 packer (pack_inkling2.py) & DSpark packer (pack_mtp.py)
  ref/                  Standalone PyTorch golden reference (inkling2_golden.py)
ernie55/
  ARCHITECTURE_AND_PERF.md  ERNIE-5.5-Flash architecture, benchmarks, M5 Ultra roofline, and CLI reference
  HF_MODEL_CARD.md      Hugging Face model card for Dankpaws/ERNIE-5.5-Flash-Preview-DankAttn-w2-g32
  build_ernie55.sh      Build script for build/dankattn-ernie55
  convert/              Hybrid W2-g32/W2-g64 NF2 packer (pack_ernie55.py) & experimental GPTQ scripts (collect_gptq.py, gptq_w2.py)
  ref/                  Standalone PyTorch golden reference (ernie55_golden.py) & quantization sweep
hy4/
  build_hy4.sh          Build script for build/dankattn-hy4
  serve_hy4.sh          Start/stop/status/smoke wrapper for :8341
  test_gate.sh          7-step regression gate
  convert/              Checkpoint conversion, GPTQ calibration, Engram & DFly2 packing
  ref/                  Reference comparison scripts
```

## Build and pack updates

`build.sh` locks each output separately, compiles to a temporary file and checks that
the source revision stayed fixed before replacing the executable. It records the
revision in `<exe>.revision` and the binary digest and build configuration in
`<exe>.build-info`. The CLI checks the revision and digest on launch. Rebuild explicitly
after editing uncommitted sources because Git HEAD stays the same.

Pack writers share `publication_lock()` in `tools/pack_install.py`. It locks the parent
directory so the lock survives a directory exchange. Staged writers recheck the
destination fingerprint under the lock before publication. Direct writers use
`in_place()` from the first pack read through the final write.

## Converting a Checkpoint

### Qwen4-35B-A3B

From the BF16 `Qwen/Qwen4-35B-A3B` checkpoint (the published W4 pack uses routed experts at group size 64 with an
importance file for clip search; `DANKATTN_EXPERT_BITS=8` gives the W8 experts):

```sh
DANKATTN_EXPERT_GS=64 python3 -P convert/pack.py <ckpt> <pack> [importance.pt]   # trunk
DANKATTN_EXPERT_GS=64 python3 -P convert/pack_mtp.py <ckpt> <pack>               # native MTP head
python3 -P tools/ngram_pack.py <ckpt> <pack>                                 # SSD PLE n-gram table
python3 -P convert/pack.py <ckpt> <pack> --finalize                         # install chat assets and validate launch
python3 -P convert/draft_head.py <ckpt> <pack> 32768 <corpus files...>       # restricted draft vocabulary head
python3 -P convert/pack_dflash2.py <Qwen4-35B-A3B-Dflash2> <pack> --with-selector   # DFlash2 overlay
python3 -P tools/check_pack.py <pack> qwen
```

Trunk conversion replaces the entire destination atomically. Rebuild any sidecars and runtime assets after
repacking. To keep a serving pack available throughout the sequence, use a new directory. Finalization prefers
`tokenizer-compat/tokenizer.json` and `tokenizer-compat/chat_template.jinja`, falling back to each corresponding
file at the checkpoint root. Use the same checkpoint as the trunk. Run finalization after installing any required
PLE table and before building the draft vocabulary.

When given a calibration file, the trunk and overlay converters require statistics for every selected quantized
tensor. Use `--allow-missing-stats` to permit unweighted fallback for missing keys. Invalid counts, dimensions,
or moments still fail conversion. Omit the optional trunk calibration argument for an uncalibrated pack.

`convert/overlay.py` builds the standalone output from the selected base and replaces any previous output.
With `--sidecar NAME` it publishes the standalone output first and then exchanges the base directory to install
the sidecar. Each exchange is atomic. If interrupted between exchanges, rerun the same command to complete
the sidecar update. A concurrent pack replacement causes conversion to abort. Retry against the new base after
checking that the checkpoint still matches.

`ngram_pack.py` writes the table as one file per shard (`ngram-000.bin` ...): macOS serializes page faults per file,
and a cold prefill faults rows all over the table, so a single 12.8 GB file makes those faults queue in the kernel.
`python3 tools/ngram_split.py <pack>` splits an existing single-file `ngram.bin` byte for byte (then `ngram.bin` can
go). Table fetch settings: `DANKATTN_NG_THREADS` (cold prefill fetch threads; default 8 per table file),
`DANKATTN_NG_MADV=0` (no `MADV_RANDOM`), `DANKATTN_NG_WILLNEED=0|1|2` (prefetch advice off / adaptive / always;
default adaptive for decode-sized fetches only), `DANKATTN_NG_CACHE_MB` (RAM row cache, default 128).

### NemoChonk

`nemochonk/convert/strip_mx_fp16_scales.py SRC DST` requires an unused destination and recorded SHA-256
hashes for every source shard, `params.json` and `tekken.json`. Rebuild from a trusted checkpoint if those
hashes are missing. The stripper preserves overlay shards and removes only redundant trunk scale slabs.

Vision retention and replacement require matching checkpoint hashes by default. For intentional reuse from a
different checkpoint, pass `--allow-cross-checkpoint-vision` to `pack_nemochonk.py` or `pack_vision.py`.
The projector and text dimensions must still match the engine.

### Hy4-flash

Conversion scripts for `tencent/Hy4-flash` live in `hy4/convert/`:

- `collect_gptq.py` / `gptq.py`: calibration Hessian collection and GPTQ quantization.
- `pack_hy4.py`: packs weights, manifest, and scales into DankAttn's layout.
- `pack_dfly.py`: packs the 5-layer DFly2 drafter.
- `build_engram.py`: builds the FP8 Engram table (`engram.bin`).

## Verification & Tests

In a fresh virtual environment, run
`python -m pip install -r requirements.lock -r tests/requirements-ci.txt`.
Resolving both files together keeps the server's OpenCV version in the tests.
Install CPU PyTorch as in the [CPU workflow](../.github/workflows/ci-cpu.yml)
for the pack conversion tests, then run `sh tests/ci_cpu.sh`. The OpenChamber unit tests use Playwright
without downloading a browser. The browser smoke suite is separate. On the Studio the maintainer runs
[the on-demand workflow](../.github/workflows/studio-gate.yml) on the merge commit.
The build target determines which weights it exercises.

| Target | Checks |
| --- | --- |
| `qwen4` | W4 exactness suite, Prime 16-row verification against single-row logits, and shared quantized matrix multiplication against a CPU reference. |
| `active` (default) | Runs the same Qwen4 build and checks as `qwen4`. Run the separate NemoChonk checks below for changes to that engine. |
| `all` | Builds all engines including NemoChonk. Adds legacy Hy4, Inkling and ERNIE score repeatability checks with their packs and ERNIE 16-row verification in exact mode. |

The live chat and vision smoke test uses W4. The score golden belongs to W4 alone.
For Prime, `DANKATTN_PRIME_PACK` defaults to `pack-w8mix-cp` beside `DANKATTN_PACK`.
For `all`, set `HY4_PACK` to the CLI's `models/pack-v4-h128-w6` if it isn't under `DANKATTN_PACK_ROOT`.
Actions requires the active inputs for the chosen target. Local runs report absent extra packs
as skipped. The runner can stop a local server, so use the individual tests below for development.

A short check covers only the operation it runs. For example, if a change affects Hy4 batching,
compare batched and solo results with `ntest`. Run `sh build.sh all` to check compilation of
the whole distribution, including legacy engines.

### NemoChonk verification

For the Prime pack installed by `dankattn pull nemochonk`, run these checks from the
repository root on Apple Silicon with sufficient memory. Numerical checks use explicit
lane settings even when serving would select them automatically.

```sh
sh build.sh nemochonk
pack=models/nemochonk-pack
.venv/bin/python tools/check_pack.py "$pack" nemochonk
DANKATTN_NC_LANES=2 build/dankattn-nemochonk "$pack" lanecheck
DANKATTN_NC_LANES=1 DANKATTN_NC_RESUME=1 build/dankattn-nemochonk "$pack" resumecheck
DANKATTN_NC_LANES=1 build/dankattn-nemochonk "$pack" prefixcheck
.venv/bin/python tests/nemochonk_lora_routes.py "$pack"
.venv/bin/python tests/nemochonk_lora_routes.py "$pack" --wo
.venv/bin/python tests/nemochonk_lora_routes.py "$pack" --gdp-gates
```

The LoRA test creates temporary adapters and checks the actual worker's token IDs,
logprobs, prefix reuse and restart behavior. Use a fresh temporary directory for
`kvcheck` with `DANKATTN_NC_KV_DIR` and at least two lanes. The CPU scheduler
fixture uses synthetic logits to force cancellation, fallback and shared-prefix races.

For `pfcheck-large`, save a baseline with `DANKATTN_NC_PFCHECK_SAVE=<file>`.
On the candidate build set `DANKATTN_NC_PFCHECK_REF=<file>` and
`DANKATTN_NC_PFCHECK_STRICT=1` to require a reference comparison. Keep the pack
and test settings fixed.

### Qwen4

`tests/gate.sh` runs the standing exactness gate on a real pack (about 2 minutes): `vtest` at 4 and 16 rows,
the 8,192-token score hash against `tests/golden_ids8k_kv8.sha256` (recorded on the published W4 pack with int8 K/V
caches), speculative vs plain decode (greedy and sampled) and `ctest` with and without speculation.

```sh
sh build.sh qwen4
DANKATTN_PACK=models/pack-qwen4-35b-w4g64-cal sh tests/gate.sh
```

On a W4 pack with DFlash2, also run `tests/qwen_pool_exact.py` and
`tests/qwen_constrained.py` with Python, passing `build/dankattn` and the pack
directory. The former compares both lane orders including forced spans. The
latter checks whether delayed and mixed masks preserve the same seeded choices
in exact and speculative decoding, with fusion enabled and disabled.

To test prefix snapshots, use same-shape W4 and Prime packs. Set `TMPDIR`
to a writable directory on the same APFS volume as Prime so the test can
clone a shard. Both packs stay unchanged.

```sh
TMPDIR="$SCRATCH" .venv/bin/python tests/qwen_cache.py "$DANKATTN_PACK" "$DANKATTN_PRIME_PACK"
```

The default attention policy must restore 4,096 tokens. Switching tile
splits must restore zero from a copy of that same snapshot. The test also
checks concurrent restore, changed weights, damaged files and shard replacement.

For packs that contain native MTP weights, check draft K/V and index bytes
after forks, resumed checkpoints, changed successors, and pending lane accepts.
The test crosses the hidden and token matmul thresholds separately, compares
full draft steps against cache-only steps and repeats a partial prefill tile.
The verifier can hide a stale draft cache by rejecting proposals.

```sh
clang++ -std=c++20 -fobjc-arc -O2 -DDANKATTN_MP=4096 \
    engine/model.mm engine/ngram.mm engine/qvision.mm tests/qwen_mtp_boundary.mm \
    -framework Metal -framework Foundation -o build/qwen_mtp_boundary
DANKATTN_KV8=1 build/qwen_mtp_boundary "$DANKATTN_PACK"
DANKATTN_KV8=0 build/qwen_mtp_boundary "$DANKATTN_PACK"
```

`ptest` (prefill vs 16-row steps) is printed but does not count: the fast prefill matmuls sum in a different order
from decode (`PTEST_STRICT=1` counts it). Speculative and plain decode stay identical. Another pack needs its own
golden hash: `DANKATTN_GATE_GOLDEN=<file> sh tests/gate.sh --bless` once, on a build you trust.

Use Prime for first experiments unless the change targets another pack. Measure a change 1:1 against the build it replaces with `bench/ab_step.sh <engine A> <engine B> <pack> <ids>`
(same pack, context and rows, interleaved runs), and, for a change aimed at one mechanism, `AB_SDUMP=1` to check the
term it should move. The hardware constants, the stage-graph dump (`sdump`) and the step model are in
[hardware.md](hardware.md).

The Qwen engine's settings are `DANKATTN_*` environment variables (`DANKATTN_KV8`, `DANKATTN_LANES`, ...). Until
2026-12 they were `OPUS_*`, after the engine's first name; those still work, and the engine prints one line saying
which it read. Two names stay as they were because published packs and older engines depend on them: the pack
manifest format `opus-pack-v0` / `opus-hy4-pack-v0`, and the `'OPUS'`/`'OPCX'` frame tags of the engine's binary
protocol.

### Hy4

Set `PACK` to the Hy4 pack directory and provide token ID files for these checks.

```sh
./build/dankattn-hy4 "$PACK" vtest ids3k.bin             # 16-row verify == 1-row decode (0 diff logits)
./build/dankattn-hy4 "$PACK" ntest ids3k.bin 4           # 4-lane batch == single-lane (0 diff logits/tokens)
./build/dankattn-hy4 "$PACK" ctest ids3k.bin             # SSD prefix cache save/load + truncate round trip
./build/dankattn-hy4 "$PACK" bench ids12k.bin 1,5,8,16   # Prefill + decode/verify latency
./build/dankattn-hy4 "$PACK" pprof ids12k.bin            # Per-op GPU timestamp breakdown
```

`hy4/test_gate.sh` stops the server on port 8341, runs the full regression suite (`vtest`, `ntest 4`, `ctest`, `jtest`, `bench`, `spec`) and restarts `:8341` with a smoke check.

### Metal submission timing

On a Metal 4 run, set `DANKATTN_MTL4_FB=1` for errors and queue delays over
50 ms, or `2` for every feedback group. Both modes wait for feedback and can
change scheduling. Leave feedback disabled for throughput measurements.

For a single successful command with valid timestamps, match the
`mtl4-submit` line to `mtl4-fb` by group number. The queue time in milliseconds
is the sum of preparation, the CPU commit call and the signed interval from
return to GPU start, up to rounding. A negative last interval means the GPU
started before commit returned. Multi-command groups omit the split because
the earliest GPU start may belong to another command.

### Checking token delivery gaps

Capture the pool test twice with the same pack, prompts and sampling settings.
The optional capture stores relative arrival times in milliseconds and prompt
hashes. It adds host work, so use it for diagnostics.

```sh
python3 tests/qwen_pool_long.py --pack "$PACK" --record-arrivals --out a.json
python3 tests/qwen_pool_long.py --pack "$PACK" --record-arrivals --out b.json
python3 tests/check_stream_gaps.py --threshold-ms 100 --require-reuse 5 a.json b.json
```

Results follow input order and use candidate requests only. Each request's
rate divides the token count after the first by first-to-last delivery time,
including pauses. Concurrent rates are not additive. The checker skips the
two asynchronous cancellations in the edge suite. Exit 1 means at least
one gap reached the threshold. Exit 2 means invalid evidence, including
different prompts, replies or reuse between captures. A quiet run (exit 0)
cannot rule out intermittent delays. Host timing cannot attribute a gap to
the GPU.
