# What the hardware costs: measured constants for a decode step

A Qwen4 decode step on an M5 Ultra moves 4.27 GB of weights (Prime pack, one row) in ~9 ms, while the memory system could
stream them in ~3.6 ms. This page records where the rest goes, measured bottom-up on the hardware, so that a change can be
judged against the machine and not only against the previous build. The Qwen4 probes ran on a Mac Studio M5 Ultra
(64-core GPU, 96 GB, macOS 27.0.1) on 2026-12-10 unless dated separately, with the GPU at its top P-state (1,620 MHz). Re-measure on other chips
with the tools below. See [NemoChonk serving defaults](#nemochonk-serving-defaults)
for configuration at `fb3e2ad`. The original probe report appeared in `d671c80`. The Qwen4 measurements predate `fb3e2ad`.

## Tools

| Tool | What it measures |
|---|---|
| `build/fmtpeak` (`bench/fmtpeak.mm`) | Matrix-unit throughput per weight format (hot and streamed) and the GPU family |
| `build/hwprobe <test>` (`bench/hwprobe.mm`) | Dispatch and barrier costs, memory latency per level, bandwidth vs threads and transfer size, atomics, threadgroup barriers and reduces, split-K joins, two-queue overlap, access patterns, CPU↔GPU memory interference |
| `build/mmlad` (`bench/mmlad.mm`) | The real `mm2` kernel on real shapes, cold and hot, with pieces removed by source substitution, and swept over PF and (sgs, ksplit). `MMLAD_M` rows, `MMLAD_SPAN_GB` spreads the weight copies over a larger virtual span, `MMLAD_SHAPES` filters, `MMLAD_QUICK=1` runs the engine split only, `MMLAD_XW` adds a writer dispatch before each call (1 = its input, 2 = a dummy), `MMLAD_EPI` runs a fused epilogue |
| `build/cpuload <threads> read\|trickle\|spin <s>` | Background CPU memory traffic, to price CPU work that runs during inference |
| `DANKATTN_AUDIT=1 build/dankattn <pack> sdump <ids> [M] [ctx]` | One decode step's stage graph: every dispatch's op, kernel, barrier, grid, threads and declared weight bytes (CSV) |
| `build/mmexp` (`bench/mmexp.mm`) | The routed-expert pair (gate\|up grouped with SwiGLU, down grouped) on cold random experts, against the same path without the epilogue, a dense matmul of the same bytes, and slots written on the GPU just before |
| `python3 tools/decode_report.py build/dankattn <pack> <new-output-dir>` | Wall time, GPU time, per-operation profile and stage model in one JSON report with raw logs. [Example and limitations](benchmarks/qwen4-engine.md) |
| `tools/stage_model.py <sdump.csv>` | The step predicted from the constants below, per mechanism, next to the measured step |
| `bench/ab_step.sh <engine A> <engine B> <pack> <ids>` | 1:1 A/B of two builds: same pack, context and rows, runs interleaved, mean and delta per row count; `AB_SDUMP=1` adds both stage graphs through the model |

Build them with `sh build.sh bench` (the probes) and `sh build.sh qwen4` (`sdump` is part of the engine). Run with nothing
else on the GPU, and warm the GPU first: from idle it takes ~150 ms to reach its top clock, and a probe that doesn't wait
gives bimodal numbers. `hwprobe` warms ≥ 300 ms before every configuration.

## Measuring a change

Run `bench/ab_step.sh` with the old and the new engine (each a `build/dankattn` inside its own tree), at the row counts
the change touches. Report the B − A step time per row count. When the change targets one mechanism, add `AB_SDUMP=1` and
check that the expected model term moved. A kernel change that the lab shows to be faster but the A/B doesn't is normal on
this machine: lab chains miss the in-engine neighbourhood (see "What's not explained yet").

## Constants

| Constant | Value | Probe |
|---|---|---|
| Dependent dispatch (barrier between dispatches) | 1.95–2.1 µs, flat to 256 threadgroups; 1.77 µs as a marginal stage inside the engine | `hwprobe stage`, `size W=0` |
| Independent dispatch (no barrier) | 0.16 µs | `hwprobe stage` (issue) |
| Cold streaming stage | 2.64 µs + bytes / 1.19 TB/s (1–64 MB) | `hwprobe size` |
| Sustained stream | 1.15 TB/s (94% of 1,228 GB/s), needs ~1 MB in flight (~32K threads) | `hwprobe bw` |
| SLC | ≥ 64 MB, ~1.8–2.2 TB/s | `hwprobe size` (hot) |
| Load latency, random lines | L1 30 ns · ~120 ns · DRAM ~0.9 µs · 1.2–1.3 µs over multi-GB spans (address translation) | `hwprobe chase`, `tlb` |
| Device atomic, dependent | 0.55–0.73 µs | `hwprobe atom` |
| Same-address atomic arrivals | ~125 ns each (grid barrier: 0.4 µs at 2 threadgroups, 8.9 µs at 64) | `hwprobe gridbar` |
| One-way handoff between threadgroups | 0.7–1.75 µs | `hwprobe pingpong` |
| Threadgroup barrier / `simd_sum` | 19–69 ns / 23 ns | `hwprobe tgbar` |
| `mm2` split-K join | +1.1 µs + 25–40 ns per split | `hwprobe join` |
| `mm2`-style threadgroup reduce | +0.7 / 1.35 / 2.6 / 5.0 µs at 2 / 4 / 8 / 16 simdgroups | `hwprobe tgred` |
| Two command queues at once | no concurrency: two latency chains take the sum of their times (η = 0.00) | `hwprobe ovl2` |
| CPU read bandwidth | ~86 GB/s per core, ~368 GB/s at 30 cores | `hwprobe cpuint` |
| CPU memory traffic during decode | one full-speed stream +0.7% step time, four +4.4%; compute-only CPU work ~0 | `cpuload` + A/B |

## Weight formats on the matrix unit (`fmtpeak`, 2026-12-11)

The report landed in `5db1f8b`. The probe (`bench/fmtpeak.mm`) uses 16×32×32 `matmul2d` with the right (weight) operand read as a device tensor of each format the
macOS 27.0.1 SDK lists, 4 accumulators, 1,024 threadgroups × 4 simdgroups; two runs agree within 1%. The M5 Ultra
reports GPU family **Apple10** (not Apple11) and Metal4.

| Left × right | Hot (64 tiles per simdgroup), TFLOPS | Streamed once from 256 MB |
|---|---:|---:|
| half × half / bf16 × bf16 | 76 | 1.05 TB/s |
| half × int8 | 83 | 1.07 TB/s |
| int8 × int8 | **126** | 1.08 TB/s |
| half × fp8 (e4m3, e5m2) | 89 | 1.08 TB/s |
| half × int4b / int8 × int4b | 84 / 106 | 0.79 / 0.81 TB/s |
| half × fp4 (e2m1) | 75 | 0.76 TB/s |
| half × int2b / int8 × int2b | 86 / 109 | 0.45 / 0.49 TB/s |

- The fast lane is int8 × int8 (1.65× half). fp8 runs at 8-bit speed and fp4 at half speed: neither is a compute lever.
- The native 4- and 2-bit paths decode slower than DRAM delivers (0.76–0.81 and 0.45–0.49 TB/s against 1.08 for
  8-bit), below the engine's own W4 dequant in `mm2` (cold stream at 1.19 TB/s). A native fp4/int4b weight path would
  be slower per byte than what ships; an fp8 one only matches W8.
- Family Apple10 is base M5's family, where persistent / forward-progress pipelines fail to build (scratchy #118), so
  megakernel-style fusion has no hardware path here either.

## What they rule in and out

- **A dependency costs ~1.8 µs whichever way it's expressed.** The barrier is the cheapest form; in-kernel joins, atomic grid
  barriers and prologue fusion cost as much or more. Removing a dependency saves time; converting one doesn't.
- **Idle bandwidth can't be lent to another stream.** Command buffers from different queues don't run concurrently, so a
  second queue (prefill beside decode, a pipelined next round) can't fill a stream's dependency bubbles.
- **In `mm2` with cold weights, the math is free.** Dequant, the matrix op and the activation loads hide under the weight
  stream. Deeper prefetch (PF), finer K splits and a k-step-major weight layout don't make it faster.
- **The CPU is ~95% idle-waiting** during decode and prefill. CPU work that touches memory slows the GPU in proportion to
  its bandwidth.

## The step, by mechanism (Prime, M=1, ctx 1K, v2026.12.10, `f337e81`)

`tools/stage_model.py` on an `sdump` of the step: 563 barrier stages, 4.27 GB of weights.

| Mechanism | ms |
|---|---:|
| Weight bytes at 1.19 TB/s | 3.59 |
| Other ops (`hc_pre`, `route`, attention, GDN; measured per call, no lab constant yet) | 1.56 |
| Dependencies: 563 × 1.77 µs | 1.00 |
| `mm2` scale loads + epilogue | 0.73 |
| `mm2` threadgroup reduces | 0.65 |
| Sub-streams + first touch | 0.44 |
| Split-K joins | 0.17 |
| **Predicted** | **8.14** |
| Measured | 9.25 |

The same model predicts the W4 pack (1.15 GB fewer bytes) at 6.86 ms against 7.97 measured: the residual is 1.10 ms on
both packs (+1.107 Prime, +1.103 W4).

## Rows (verify width)

Per added row of a decode/verify step, measured with `prof` at M=1 and M=16 (main `d671c80`, Prime, ctx 1K, unprofiled
time): routed experts beyond the extra bytes the model already counts 112 µs, GDN 54, attention 56, `route` 19, `hc_pre` 11,
dense matmuls 8–29 each, lm select 5. In the lab, dense `mm2` calls cost the same at 4 rows as at 1; at 16 rows `gdn.in` adds
3.5%, `out` 12%, and `hc.dn` (16-way split-K) 40%.

With these as a measured term, the model on `sdump`s of main `d671c80` (ctx 1K):

| Case | Predicted ms | Measured ms | Residual |
|---|---:|---:|---:|
| Prime M=1 | 8.14 | 8.96 | +0.81 |
| Prime M=4 (held out) | 10.72 | 11.31 | +0.59 |
| Prime M=8 (held out) | 13.32 | 13.92 | +0.60 |
| Prime M=16 | 17.13 | 17.61 | +0.47 |
| W4 M=1 (held out) | 6.86 | 7.66 | +0.80 |

## What's not explained yet

The residual analysis recorded in `e6932fc` uses main's stage graphs (`tools/stage_model.py`, with the per-call costs of the non-matmul ops refreshed on main,
the fused epilogues and ride-along). The model leaves **0.67 ms at M=1, 0.45 at M=4 and M=8, 0.33 at M=16, and 0.69 on W4**. Comparing
each matmul class's in-engine cost per call (`prof`, minus the 2.45 µs one-pass-per-op profiling adds) with its model cost
puts it in two places:

- **Routed experts, ~0.19 ms:** the engine's gate|up + down pair costs ~38.7 µs per layer. `bench/mmexp` rebuilds the pair
  (grouped, slot indirection, SwiGLU EPI 3, 8 cold experts of 256) at 33.6 µs, close to the model's 32.5. Measured parts: the
  grouped indirection costs +1.7 µs per pair over a dense matmul of the same bytes; the SwiGLU epilogue ~0; slots freshly
  written on the GPU just before (as `route` does) +0.3 µs. That leaves ~4.8 µs per pair that only appears in the engine.
- **Hyper-connection matmuls, ~0.2 ms:** `mm.dn`/`mm.up` +1.35 µs per call left after their epilogues.

Ruled out, each by a direct test:

| Suspect | Test | Result |
|---|---|---|
| Address translation | `MMLAD_SPAN_GB`: the same weights over 1.5 / 8 / 40 GB of virtual span | same cost within 1% (a stream uses every byte of its 16 KB pages) |
| Activations freshly written by another dispatch | `MMLAD_XW=1` vs `2`: a writer dispatch rewrites X, or a dummy buffer, before every `mm2` | −0.04 to +0.04 µs on all five shapes |
| Ride-along prefetch making the carriers slower | `DANKATTN_RIDE=0` vs `1`, `prof` × 3 | it saves 0.19 ms per step (`mm.in` −0.10, `mm.out` −0.04) and costs its carriers nothing measurable |
| The fused epilogues | `MMLAD_EPI=1` (HC down) / `2` (HC up) | +0.53 / +0.98 µs per call, now in the model |
| The experts' grouped path, their epilogue, fresh slots | `bench/mmexp` variants | +1.7 / ~0 / +0.3 µs per pair: together ~2 of the ~6.9 µs gap to the dense model |

Every engine-only effect a lab chain can reproduce has been tried. Two candidates are left: the pack's file-backed (mmapped)
memory, which the lab's fresh buffers don't reproduce, and the per-class split itself, which leans on `prof` attribution
(the step-level residual is the robust number).

## NemoChonk serving defaults

At `fb3e2ad`, leave `DANKATTN_NC_LANES` unset for automatic sizing. The engine
budgets for up to seven additional lanes with 256 MiB of headroom and falls
back to one slot when needed. Both `dankattn run nemochonk` and
`dankattn serve nemochonk` accept `--lanes`, overriding the environment.
An explicit count is clamped to 1–16 and subject to memory limits. One selects
single-slot serving. Check the startup log and `lanes_capacity` in `/v1/metrics`
after engine startup for actual capacity.

### Paged scheduling

| Setting | Automatic lanes | Explicit lanes > 1 | Effect |
| --- | ---: | ---: | --- |
| `DANKATTN_NC_PF_SLICE` | 1024 | 256 | Prefill tokens while peers decode, clamped to 64–PFM |
| `DANKATTN_NC_DECODE_QUANTA` | 3 | 1 | Decode rounds between long slices, 1–16 |
| `DANKATTN_NC_BRANCH_CACHE` | 1 | 0 | Retain branch boundaries when checkpoints are available |
| `DANKATTN_NC_ADMIT_SHARED` | 1 | 1 | Charge a pinned, immutable Radix page once across readers |
| `DANKATTN_NC_LANE_SPEC_MAX_B` | 4 | 2 | Maximum drafting batch, capped by available speculative lanes |
| `DANKATTN_NC_LANE_ADAPTIVE` | 1 | 0 | Adjust proposals using lane readiness and cost |
| `DANKATTN_NC_OVERLAP` | 1 for W8 GDP, else 0 | 0 | Overlap independent work |
| `DANKATTN_NC_W8_PAIR_MASK` | 92 for W8 GDP, else 0 | 0 | 92 pairs W8 columns at 2, 3, 4 and 6 rows |

Without decoding peers, prefill can use a full tile. The compile-time
`DANKATTN_NC_PFM` defaults to 2048 rows and accepts multiples of 16 through
8192. A default slice can absorb up to 256 trailing tokens with automatic
lanes, or 17 with explicit lanes. An explicit slice is a hard cap. The
scheduler shortens a slice when needed so a yield never moves the last
few tokens of a wide tile onto verification kernels. Tiles start at the
end of any mounted prefix, even when decoding peers finish early.

Shared-page admission is on by default in paged mode. Set `admit_shared = false`
under `[models.nemochonk.internal]` in `dankattn.toml` or export
`DANKATTN_NC_ADMIT_SHARED=0` to charge each reader separately. Both modes
use Banker's safety check for admission and growth. Sharing requires matching
adapter and prefill mode, live page generations and compatible KV and draft
state. See the [N2, N5 and N6 checks](../nemochonk/ARCHITECTURE_AND_PERF.md#concurrent-serving).
Use `dankattn config show nemochonk` to inspect the value and its source.
The startup banner and `/v1/config` count explicit internal overrides.

- `DANKATTN_NC_RESUME` defaults to **1 paged, 0 single-slot**. Zero disables
  paged Radix checkpoints. `DANKATTN_NC_CKPT_SLOTS` targets 32 (0 disables,
  otherwise clamped to 4–64 before memory limits). `DANKATTN_NC_BOUNDARY_LOGITS=1`
  saves logits for exact branch hits. The scheduler may stop a shared
  prefill a few tokens before a fork to keep both continuations on the
  same kernels as independent requests. Single-slot resume uses
  `DANKATTN_NC_RESUME_SLOTS=3` (1–4).
- `DANKATTN_NC_POOL_TOKENS` targets 2,097,152 tokens at context caps of 65,536
  or more, otherwise cap × lanes. The shared pool uses 256-token pages, with
  at least one aligned context and at most 4,194,304 tokens, subject to memory.
- `DANKATTN_NC_MASK_WAIT_US=0` lets ready siblings proceed immediately. A positive
  value allows up to 50,000 µs for pending controls before stepping peers.
  Paged constrained lanes use ordinary decoding even with `DANKATTN_NC_CONSTRAINED=1`.
- `DANKATTN_NC_LANE_DEPTH=1` allows 1–4 proposals. `DANKATTN_NC_LANE_GROUP_DEPTH=1`
  caps grouped proposals at the lane depth or lower. `DANKATTN_NC_LANE_RIDERS=1`
  allows non-drafting rows to join sampled verification. Group pause
  (`DANKATTN_NC_LANE_GROUP_PAUSE`) and lookup-only speculation
  (`DANKATTN_NC_LOOKUP_ONLY`) default off.

### Kernel selection

`DANKATTN_NC_INDEX_MPP=0` by default. Enabling it selects matrix index scoring
only for even paged batches where every pair covers consecutive positions in
one lane starting at position 131,072 or later. `DANKATTN_NC_PAIR_INDEX` and
`DANKATTN_NC_FOUR_KEYS` also default off.

The following names omit the common `DANKATTN_NC_` prefix. Dispatch still
depends on the pack and row shape.

| Default | Settings |
| --- | --- |
| Enabled | `GDP_WAVE` (initial `GDP_ROWS=1`, `GDP_SGS=4`), `PREFIX`, `FUSE_W1`, `PF_FUSE_DENSE`, `PF_OVERLAP` (requires overlap), `W8_PF_PIPE`, `MX_LUT_PIPE`, `W8_1ROW_SM`, `MX4_TGLUT`, `COMBINE_STRIPE`, `QUANT_SOLO`, `BATCH_DRAFT_HEAD`, `MOE_DEC_INNOV` |
| Disabled | `GDP_Q4A` (requires W8 GDP), `W8_PF_I8`, `MX_PF_I8`, `DSA_PF_I8`, `CACHE_STATS`, `TIMINGS` |

`MMPG_DEEP` is the default MXFP4 pipeline. Setting `MMPG_INNOV=1` selects the
alternative unless deep mode is explicitly enabled. `W8_PF_PIPE=1` also enables
the optimized W8 prefill path. Disable the pipeline to compare `W8_PF_OPT` alone.

See the [concurrent benchmark](../bench/nc_concurrent.md) for launch settings
and the [scheduler](../engine/nemochonk/serve.inc) and
[allocator](../engine/nemochonk/nemochonk.mm) for selection logic.
