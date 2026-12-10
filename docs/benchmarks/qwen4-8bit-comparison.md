# Qwen4-35B-A3B at 8 bits: Prime compared with oMLX and mlx-serve

Measured 2026-12-10 on one Mac Studio (M5 Ultra, 64-core GPU, 96 GB, macOS 27.0.1).

We ran the two most-used 8-bit Qwen4 builds for Apple Silicon on the same Mac Studio with our benchmark protocol v0.3: the same 110 prompts, temperature 1.0, 256 output tokens, three runs each. We also measured how far each build's next-token distribution is from the official weights computed in f32, on the same wikitext text.

**Prime** is DankAttn's 8-bit-class Qwen4 pack: routed experts and the GDN and attention input projections in 8 bits, every other dense weight in FP16, and an 8-bit n-gram table ([Hugging Face](https://huggingface.co/Dankpaws/Qwen4-35B-A3B-DankAttn-Prime), [full run](https://bench.dankpaws.com/run/2026-12-10-qwen4-35b-w8mix-cp-m5-ultra.html); its pack directory is `pack-w8mix-cp`).

| | DankAttn + Prime | oMLX 0.8.6rc1 + oQ8e | mlx-serve 26.12.2 + 8-bit |
|---|---:|---:|---:|
| Decode, speculation off | 108.8 tok/s | **178.6** | 143.7 |
| Decode, speculation on | 218.3 | **223.7** | 204.5 |
| Decode at 100K context, speculation off | 99 | **133** | 130 |
| Prefill, 100K prompt | 6,929 tok/s | 9,053 | **9,104** |
| 8 concurrent streams, total | 200\* | **403** | 229 |
| KL from the f32 reference | **0.022** | 0.037 | 0.037 |
| Top-1 agreement with the reference | **94.3%** | 92.4% | 92.0% |
| Expected acceptance, mean / worst 1% | **95.0% / 70.7%** | 93.5% / 63.1% | 93.4% / 64.1% |
| Same text with speculation on and off, T=0 / seeded T=1 | **110/110 / 110/110** | 110/110 / 0/110 | 0/110 / 0/110 |

\*DankAttn's benchmark profile has one decode slot; production runs four lanes, which this table doesn't measure.

## Where we're behind

Without speculation, oMLX decodes 64% faster than DankAttn and mlx-serve 32% faster, and both stay ahead to 100K tokens of context. Both also prefill long prompts faster. Prime keeps most dense weights in FP16 and reads about 25% more bytes per token than an all-8-bit build, but that explains only part of the gap. The rest is time per decode step that we can recover, and it's now our main performance target. oMLX also scales across concurrent requests far better than our benchmark profile does.

## Where Prime is ahead

Prime's output distribution is about 40% closer to the full-precision model by KL divergence, and its worst cases are notably better. Every difference in the quality table is resolved in a paired comparison (95% block bootstrap over 12,288 positions):

| vs Prime | KL | Top-1 | Expected acceptance |
|---|---|---|---|
| oQ8e | +0.0148 [+0.0125, +0.0171] | −1.95 pt | −1.51 pt |
| 8-bit (mlx-serve's pack) | +0.0149 [+0.0129, +0.0168] | −2.30 pt | −1.67 pt |

The two other builds land at the same distance (their difference is +0.0001 [−0.0019, +0.0021]), though one uses calibrated rounding and the other plain rounding. We think most of that distance comes from computing activations in BF16: our own earlier tests put BF16 activations alone, with unquantized weights, at about 0.031 KL. That would make it an engine-precision trade-off rather than a property of their packs. We haven't confirmed it.

## What we guarantee

DankAttn produced identical text with speculation on and off, at temperature 0 and at seeded temperature 1.0 (110/110 each). We report it because it's a design goal for us. It isn't something the other engines claim, and they don't need it to be correct.

## Method and limits

- **Versions, pinned and checked:** oMLX 0.8.6rc1 (notarized DMG, sha256 `409b8dfa…`), mlx-serve 26.12.2 (release tarball, sha256 `1a512669…`), `mlx-community/Qwen4-35B-A3B-oQ8e-mtp` @`a6ecad0`, `ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit` @`dd86340`. Every downloaded file matched its published sha256.
- **Speculation:** each engine's own recommended setup. oMLX ran DFlash2 with `RadixArk/Qwen4-35B-A3B-Dflash2`, byte-identical to the drafter file DankAttn uses. mlx-serve ran its native MTP head with prompt lookup. Speculation off: oMLX with DFlash and MTP disabled, mlx-serve with `--no-mtp --no-pld`.
- **Settings:** engine defaults, except for oMLX's memory guard set to aggressive (so the 100K step is admitted) and top-k off, matching the protocol. We don't know whether mlx-serve applies the model's default top-k 20 on top of the request.
- **Client:** the protocol client, plus `stream_options.include_usage` and a `reasoning` delta field, so the other engines report token counts and timing starts at the first thinking token ([`run_bench_ext.py`](data/2026-12-10-qwen4-8bit/scripts/run_bench_ext.py)). Speed is (completion tokens − 1) ÷ (last token time − first token time), measured on the same machine.
- **Quality:** full-vocabulary logits on 24 × 512 tokens of wikitext-2, compared with Qwen's BF16 release computed in f32. mlx-serve can't export logits, so its pack was scored through oMLX's model code ([`dump_omlx_logits.py`](data/2026-12-10-qwen4-8bit/scripts/dump_omlx_logits.py)): that row is the pack's quality, not mlx-serve's kernels. Paired intervals use [`perpos.py`](data/2026-12-10-qwen4-8bit/scripts/perpos.py).
- **Timing:** Prime's run came from a separate measurement window five hours earlier on the same machine and build, not interleaved. Memory isn't compared: each engine was read at its own default context, not at the same settings.
- **Not measured:** other temperatures, other machines, mlx-serve's own quality path, DankAttn's four-lane production profile.

## Raw data

[`data/2026-12-10-qwen4-8bit/`](data/2026-12-10-qwen4-8bit/): every request (`requests.jsonl.gz`), summaries, run metadata and quality results for both outside engines, and Prime's per-position quality. Prime's own requests and run files are on [bench.dankpaws.com](https://bench.dankpaws.com/run/2026-12-10-qwen4-35b-w8mix-cp-m5-ultra.html).

Thanks to the oMLX and mlx-serve maintainers. Their numbers showed us exactly where to look next.
