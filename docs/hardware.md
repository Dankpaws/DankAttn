# What the hardware costs: measured constants for a decode step

A Qwen4 decode step on an M5 Ultra moves 4.27 GB of weights (Prime pack, one row) in ~9 ms, while the memory system could
stream them in ~3.6 ms. This page records where the rest goes, measured bottom-up on the hardware, so that a change can be
judged against the machine and not only against the previous build. Everything here was measured on a Mac Studio M5 Ultra
(64-core GPU, 96 GB, macOS 27.0.1) on 2026-12-10, with the GPU at its top P-state (1,620 MHz). Re-measure on other chips
with the tools below.

## Tools

| Tool | What it measures |
|---|---|
| `build/hwprobe <test>` (`bench/hwprobe.mm`) | Dispatch and barrier costs, memory latency per level, bandwidth vs threads and transfer size, atomics, threadgroup barriers and reduces, split-K joins, two-queue overlap, access patterns, CPU↔GPU memory interference |
| `build/mmlad` (`bench/mmlad.mm`) | The real `mm2` kernel on real shapes, cold and hot, with pieces removed by source substitution, and swept over PF and (sgs, ksplit). `MMLAD_M` rows, `MMLAD_SPAN_GB` spreads the weight copies over a larger virtual span, `MMLAD_SHAPES` filters, `MMLAD_QUICK=1` runs the engine split only |
| `build/cpuload <threads> read\|trickle\|spin <s>` | Background CPU memory traffic, to price CPU work that runs during inference |
| `DANKATTN_AUDIT=1 build/dankattn <pack> sdump <ids> [M] [ctx]` | One decode step's stage graph: every dispatch's op, kernel, barrier, grid, threads and declared weight bytes (CSV) |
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

## What they rule in and out

- **A dependency costs ~1.8 µs whichever way it's expressed.** The barrier is the cheapest form; in-kernel joins, atomic grid
  barriers and prologue fusion cost as much or more. Removing a dependency saves time; converting one doesn't.
- **Idle bandwidth can't be lent to another stream.** Command buffers from different queues don't run concurrently, so a
  second queue (prefill beside decode, a pipelined next round) can't fill a stream's dependency bubbles.
- **In `mm2` with cold weights, the math is free.** Dequant, the matrix op and the activation loads hide under the weight
  stream. Deeper prefetch (PF), finer K splits and a k-step-major weight layout don't make it faster.
- **The CPU is ~95% idle-waiting** during decode and prefill. CPU work that touches memory slows the GPU in proportion to
  its bandwidth.

## The step, by mechanism (Prime, M=1, ctx 1K, v2026.12.10)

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

- **A ~0.5–1.1 ms term inside the engine**, nearly the same on both packs and at every row count. It shows as the gap between
  the same `mm2` call in a lab chain and in the engine (~2.6 µs per call on v2026.12.10). Address translation is ruled out:
  the same weights spread over 1.5, 8 or 40 GB of virtual span cost the same (`MMLAD_SPAN_GB`), because a weight stream uses
  every byte of the 16 KB pages it touches. Next suspect: activations and scales freshly written by another dispatch, which the
  lab keeps hot.
- The `SMALL` per-call costs in `tools/stage_model.py` were measured on v2026.12.10. Main has a cheaper `route` and attention
  since #31, so they overstate those ops by ~0.3 ms, and the M=1 residual on main is ~0.3 ms smaller than the true one.
