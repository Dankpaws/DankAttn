# Development

Back to the [README](../README.md).

## Architecture Highlights

- **Register-direct quantized matmuls (`engine/kernels/mm2.metal`)**: W4, W6, and W8 weights unpacked directly into `mpp::tensor_ops::matmul2d` cooperative tensors with two-level split-K (`mm2`), shared-weight prefill (`mmp`), and indirect-dispatch grouped MoE prefill (`mmpg`) with fused SwiGLU epilogues (`EPI=3`).
- **Exact multi-lane batching & joint speculation (`engine/hy4/spec.inc`, `serve.inc`)**: Up to 16 rows per step across concurrent slots. Each lane proposes DFly2 + zero-allocation 3-gram context-lookup drafts (`engine/lookup.h`), `draft_lanes()` batches drafting while prefetching Engram anchors, and `step_lanes()` verifies all lanes in one forward pass. Sampling uses counter-hashed Gumbel-max keyed by `(seed, pos)`, keeping speculation exact at any temperature.
- **Concurrent GPU dispatch & phase-aliased scratch**: `MTLDispatchTypeConcurrent` overlaps independent sub-ops (`attn_in || gate`, `qb || idx_pool`, `kb || idx_score/topk`). Non-overlapping Engram, Attention, and FFN scratch buffers alias inside one `MTLHeapTypePlacement` heap.
- **SSD prefix cache**: Slot 0 saves and restores long-context KV/indexer state asynchronously to local SSD (`HY4_PCACHE`, `F_NOCACHE`) so side lanes do not stall on disk I/O.
- **Interleaved chunked prefill**: Prefill yields between chunks and drops chunk size (`HY4_PF_DEC_CHUNK`, default 256) whenever decode lanes are active to bound inter-token latency.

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
server/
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

## Converting a Checkpoint

### Qwen4-35B-A3B

From the BF16 `Qwen/Qwen4-35B-A3B` checkpoint (the published W4 pack uses routed experts at group size 64 with an
importance file for clip search; `DANKATTN_EXPERT_BITS=8` gives the W8 experts):

```sh
DANKATTN_EXPERT_GS=64 python3 -P convert/pack.py <ckpt> <pack> [importance.pt]   # trunk
DANKATTN_EXPERT_GS=64 python3 -P convert/pack_mtp.py <ckpt> <pack>               # native MTP head
python3 -P tools/ngram_pack.py <ckpt> <pack>                                 # SSD PLE n-gram table
python3 -P convert/draft_head.py <ckpt> <pack> 32768 <corpus files...>       # restricted draft vocabulary head
python3 -P convert/pack_dflash2.py <Qwen4-35B-A3B-Dflash2> <pack> --with-selector   # DFlash2 overlay
```

`ngram_pack.py` writes the table as one file per shard (`ngram-000.bin` ...): macOS serializes page faults per file,
and a cold prefill faults rows all over the table, so a single 12.8 GB file makes those faults queue in the kernel.
`python3 tools/ngram_split.py <pack>` splits an existing single-file `ngram.bin` byte for byte (then `ngram.bin` can
go). Table fetch settings: `DANKATTN_NG_THREADS` (cold prefill fetch threads; default 8 per table file),
`DANKATTN_NG_MADV=0` (no `MADV_RANDOM`), `DANKATTN_NG_WILLNEED=0|1|2` (prefetch advice off / adaptive / always;
default adaptive for decode-sized fetches only), `DANKATTN_NG_CACHE_MB` (RAM row cache, default 128).

### Hy4-flash

Conversion scripts for `tencent/Hy4-flash` live in `hy4/convert/`:

- `collect_gptq.py` / `gptq.py`: calibration Hessian collection and GPTQ quantization.
- `pack_hy4.py`: packs weights, manifest, and scales into DankAttn's layout.
- `pack_dfly.py`: packs the 5-layer DFly2 drafter.
- `build_engram.py`: builds the FP8 Engram table (`engram.bin`).

## Verification & Tests

Qwen4: `tests/gate.sh` runs the standing exactness gate on a real pack (about 2 minutes): `vtest` at 4 and 16 rows,
the 8,192-token score hash against `tests/golden_ids8k_kv8.sha256` (recorded on the published W4 pack with int8 K/V
caches), speculative vs plain decode (greedy and sampled) and `ctest` with and without speculation.

```sh
sh build.sh qwen4
DANKATTN_PACK=models/pack-qwen4-35b-w4g64-cal sh tests/gate.sh
```

`ptest` (prefill vs 16-row steps) is printed but does not count: the fast prefill matmuls sum in a different order
from decode (`PTEST_STRICT=1` counts it). Speculative and plain decode stay identical. Another pack needs its own
golden hash: `DANKATTN_GATE_GOLDEN=<file> sh tests/gate.sh --bless` once, on a build you trust.

Speed: measure a change 1:1 against the build it replaces with `bench/ab_step.sh <engine A> <engine B> <pack> <ids>`
(same pack, context and rows, interleaved runs), and, for a change aimed at one mechanism, `AB_SDUMP=1` to check the
term it should move. The hardware constants, the stage-graph dump (`sdump`) and the step model are in
[hardware.md](hardware.md).

The Qwen engine's settings are `DANKATTN_*` environment variables (`DANKATTN_KV8`, `DANKATTN_LANES`, ...). Until
2026-12 they were `OPUS_*`, after the engine's first name; those still work, and the engine prints one line saying
which it read. Two names stay as they were because published packs and older engines depend on them: the pack
manifest format `opus-pack-v0` / `opus-hy4-pack-v0`, and the `'OPUS'`/`'OPCX'` frame tags of the engine's binary
protocol.

Hy4 includes built-in bit-exactness and performance tests:

```sh
./build/dankattn-hy4 "$PACK" vtest ids3k.bin             # 16-row verify == 1-row decode (0 diff logits)
./build/dankattn-hy4 "$PACK" ntest ids3k.bin 4           # 4-lane batch == single-lane (0 diff logits/tokens)
./build/dankattn-hy4 "$PACK" ctest ids3k.bin             # SSD prefix cache save/load + truncate round trip
./build/dankattn-hy4 "$PACK" bench ids12k.bin 1,5,8,16   # Prefill + decode/verify latency
./build/dankattn-hy4 "$PACK" pprof ids12k.bin            # Per-op GPU timestamp breakdown
```

`hy4/test_gate.sh` runs the full regression suite (`vtest`, `ntest 4`, `ctest`, `jtest`, `bench`, `spec`) and restarts `:8341` with a smoke check.
