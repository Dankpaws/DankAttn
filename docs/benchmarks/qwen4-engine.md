# Qwen4 engine measurements

On 2026-12-11, four simultaneous requests on Prime went from **69.0 to 114.7 tokens/s** with identical output. The initial kernel experiment improved a one-row GPU step by about 1%. A later single-row implementation reached **131.64 tokens/s greedy** and **130.08 tokens/s sampled** with speculation off. These tests exercise different parts of the engine.

All measurements used the same M5 Ultra (64 GPU cores, 96 GB, macOS 27.0.1), Prime `pack-w8mix-cp` and the default build with 4,096 prefill rows. The production server was paused. The [run log](data/2026-12-11-qwen4-engine/runs.txt) includes cold runs, timing spread, buffer sizes and token hashes.

## Prime single-stream decode with speculation off

The [six timed requests](data/2026-12-11-qwen4-engine/prime-decode.txt) used one slot, zero lanes, int8 KV and no prefix cache. The baseline was the engine at `e5dafa5` (unchanged in `01d7c13`). The candidate was `a551a52`. The benchmark runs the baseline first and then the candidate, with a 64-token warm-up per process. Both produced identical token IDs for every request, including the warm-up.

| Sampling | Baseline tok/s | Candidate tok/s | Candidate range | Gain |
|---|---:|---:|---:|---:|
| Greedy | 110.47 | 131.64 | 131.61–131.71 | 19.2% |
| T=1, top-k 20, top-p 0.95, seed 42 | 109.47 | 130.08 | 130.01–130.16 | 18.8% |

Each request starts with a different 1,024-token slice of `tests/data/ids8k.bin` and generates 320 tokens. The client times the 319 intervals between the first and last streamed tokens on the binary protocol. Each result divides 957 intervals by total elapsed time for three requests. This excludes prefill and HTTP overhead. The sampled result is close to the target and can move below 130 with normal run variation. The test covers short contexts on this Studio. The published 110-prompt comparison and long-context results remain separate.

For these shapes, the Metal matmul specializes K, slice and split counts. Only four lanes own values for row zero. Reducing this row uses 32 shared floats per simdgroup instead of 256. Split partials for each fragment sit together in memory. The slice order, split order and paired hyperconnection products stay intact. A prototype that regrouped the products changed the output sequence and was discarded. The residual-only pipeline also skips the expert sort. Set `DANKATTN_MM_ONE=0` to use the generic paths.

Run from the repository root after building Qwen4. Omitting `--baseline` compares the same binary with the optimizations disabled and enabled.

```sh
python3 bench/prime_decode.py "$PACK" --baseline "$BASELINE_ENGINE"
```

The [Prime checks](data/2026-12-11-qwen4-engine/prime-checks.txt) exercise the fast path separately from the 16-row score pass.

* `vtest` compared full logits at 128 positions against both 4-row and 16-row verify blocks. Both were bit-identical. `qsatest` mixed 1-, 4- and 16-row calls after 4,096 tokens and matched the original binary. Greedy and seeded T=1 controls matched plain decode for 120/120 tokens each.
* `score` on 8,192 tokens matched the original binary with int8 KV enabled and disabled. KV8 changes the hash. The earlier `8ed1952ea6264fcc` result corresponds to KV8 off. With KV8 on, both builds returned `a4ad1e2625f7e6fc` and identical SHA-256 digests of the emitted logits.
* In a separate `walltest` over 512 steps after 1,024 tokens, the slot averaged 7.69 ms per token. The one-lane scheduler path measured 129.4 tokens/s.
* The Studio gate passed on the exported source of `a551a52`, including the published W4 golden hash, chat, vision, Hy4, Inkling2 and ERNIE-5.5. The existing informational 8,000-token prefill check still reported different logits and continuations between 16-row and 4,096-row chunks.

## Four full-logit requests

| Warm median | Main | Candidate |
|---|---:|---:|
| Aggregate tokens/s | 69.0 | 114.7 |
| Mean request completion | 1.791 s | 1.085 s |
| Last request completion | 1.855 s | 1.116 s |
| Reported engine state buffers | 11.6 GiB | 11.6 GiB |

`tests/qwen_pool_exact.py --bench` sends four 64-token prompts to the binary server in one write. Two use grammar masks with a forced span, one of those also requests logprobs, and two use penalties. Each produces 32 tokens. Throughput includes prompt processing and protocol overhead. The table uses the median of batches 1–4 in each process, excluding batch 0 for warm-up. All ten batches had the same SHA-256 over the emitted token IDs. These synthetic requests measure engine behavior under concurrency. An HTTP client that computes masks slowly can still delay the pool.

A separate run without `--bench` compares solo, pooled and grouped requests directly, including the returned logprobs. It also checks that a forced span in one lane leaves other rows intact and that enabling logprobs or speculation preserves native samples with `min_p`. The older build ignored `min_p` on native rows and resampled when logprobs were requested. The benchmark avoids those intentional changes in output.

## Single-stream decode and prefill

In a direct A/B/B/A run against main, the single-slot wall time fell from 8.97 to 8.85 ms per token (111.5 to 113.0 tokens/s). Both runs per build agreed to the displayed precision. Each used 256 timed greedy steps after a 1,024-token prompt. This short fixed-context test does not estimate the full 110-prompt benchmark.

The [decode report](data/2026-12-11-qwen4-engine/decode.json) recorded 8.90 ms wall time for one slot, including 8.72 ms on the GPU, at 1,024 tokens of context. In a separate stage dump, the existing M5 Ultra model estimated 8.283 ms of an adjusted 8.773 ms step. The 0.490 ms residual is model error. The per-operation counters add profiling overhead and their sum exceeds the uninstrumented step time.

The pre-mixer kernel now compiles with the model's hidden width and expert count. This removes dynamic bounds from loops that run at every layer. The experiment alternated builds in A/B/B/A order, 48 steps per run at 1,024 context. The means below use the unprofiled part of `prof`.

| GPU step | Before specialization | After |
|---|---:|---:|
| 1 row | 8.722 ms | 8.625 ms |
| 4 rows | 11.270 ms | 11.175 ms |

For prefill the engine now saves the final hidden row in the existing command buffer. It skips the unused vocabulary projection on intermediate large chunks. The median warm wall time for 8,192 tokens went from 1,048.75 to 1,046.85 ms. Each build ran twice in A/B/B/A order, with one cold and three warm repetitions per run. All four next-token chains matched. This small difference measures time through first-token selection in `feed()`. Network latency and tokenization are outside the test.

## Reproduction

Use each binary inside its own source tree so it loads the matching Metal kernels. In the log, `base` is `e303b33`, `work` is `73625c3` and `hc` adds the kernel specialization in `bb14334`. The prefill experiment compares `base` with `work`. The kernel experiment compares `work` with `hc`. The `joint` score run included the unified pool, before the final extraction of the shared row-settings helper. Its Prime 8,192-token logits hash matched main. The four-request comparison uses `base` and `candidate` (`e5dafa5`).

Run these commands from the candidate tree with Python 3 and a new report directory. Set `ENGINE` to the appropriate executable and `PACK` to Prime.

```sh
WALLTEST_LANES=1 "$ENGINE" "$PACK" walltest tests/data/ids8k.bin 256 1024
python3 tools/decode_report.py "$ENGINE" "$PACK" report
python3 tests/qwen_pool_exact.py "$ENGINE" "$PACK" --bench
python3 tests/qwen_pool_exact.py "$ENGINE" "$PACK"
"$ENGINE" "$PACK" pftest tests/data/ids8k.bin 8192 4 0
for rows in 1 4; do
  DANKATTN_PROF_CTX=1024 "$ENGINE" "$PACK" prof tests/data/ids8k.bin "$rows" 48
done
"$ENGINE" "$PACK" score tests/data/ids8k.bin /dev/null
```

## Verification and limits

The [local Studio gate](data/2026-12-11-qwen4-engine/gate.txt) passed on the candidate with Python 3.12, locked dependencies and all four engines built. The gate printed `commit unknown` because the source came from a Git archive. SHA-256 checks after the run matched all 149 tracked engine, server, tools, tests, build-script and dependency-lock files against `e5dafa5`.

The published W4 score digest matched. Greedy and sampled speculation, checkpoint and SSD cache recovery, batched verification, joint speculation, vision determinism and live chat and vision passed. Hy4, Inkling-2 and ERNIE-5.5 each reproduced their own score twice. The separate informational `ptest` reported different logits and continuations when changing the prefill tile size from 16 to 4,096. The fast prefill path sums in a different order. These results do not establish equivalence across prefill tile sizes.

The optional mini-model suite lacked its Transformers reference files. An early run also showed inconsistent dense checkpoint results, including a failure on main. Both dense variants passed on the subsequent development build. Use the real-pack gate above for the verified checkpoint results.

## Short W4 and Prime comparison

From a checkout with both local packs and a built Qwen engine, run either command.

```sh
python3 bench/pack_compare.py "$W4_PACK" "$PRIME_PACK"
python3 bench/pack_compare.py "$W4_PACK" "$PRIME_PACK" --full
```

The quick run measures one greedy and one seeded 128-token reply per pack and speculation setting. Use it for iteration. The full run measures three 320-token replies per cell, repeats Prime plain decode with the single-row specialization disabled, and checks Prime's 4-row and 16-row verification and 8K KV8 logit digest against the [recorded Prime control](data/2026-12-11-qwen4-engine/prime-checks.txt). Each pack stays loaded across greedy, sampled and speculative requests. Independent prompt slices prevent cache hits. Both runs fail on unexpected lengths, reused prefixes or a token digest mismatch across paired modes within a pack.

The Studio workflow accepts `benchmark=quick` or `benchmark=full` for a branch dispatch without a PR number. The benchmark only builds Qwen4. The default remains a full release gate. The Studio runner pauses production for each job, including a short run. Keep jobs serial and wait until a pending job starts before queuing another.

Read `BENCH_JSON` rows in the log or the Actions summary. Decode speed divides all intervals by their combined time, excluding prefill. Time to first token (TTFT) starts at the binary request write. Engine prefill timing is reported separately. The fixture uses 1,024 prompt tokens, greedy or T=1 with seed 42, top-k 20, top-p 0.95, one slot, 8,192 capacity, int8 KV and no SSD prefix cache. Each setting gets a 64-token warm-up. These short measurements do not establish long-context speed, HTTP latency or sustained performance.

The runner needs read access to the pack directories. Set the Actions variable
`PRIME_PACK` to a runner-readable Prime path if it is outside the standard pack
directories. Use `benchmark=w4` to request the full W4 measurements alone.
Missing Prime fails a two-pack run. All modes include a synthetic prediction
test on the same warm process. The prediction is the pack's greedy output with
every 53rd interval changed. Full mode adds a clean copy and changes every
23 tokens. Each must trigger burst verification and reproduce plain token IDs.
These are controlled copy tests. Report actual file rewrites separately.
Full mode also runs the solo vs pooled checks and the four-lane benchmark
above. Look for the `burst` and `pool` records in the `BENCH_JSON` log.
