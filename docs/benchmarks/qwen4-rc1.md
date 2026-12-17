# Qwen4 measurements on December 16, 2026

[Build b827413](https://github.com/Dankpaws/DankAttn/commit/b8274130b49c33f82b6f91c405f83a1e4a831d1d) ran on a 96 GB M5 Ultra Mac Studio with a 64-core GPU and macOS 27.0.1. The comparison build was [050ea72](https://github.com/Dankpaws/DankAttn/commit/050ea72a50cf2b323087315457883308d8e793fe). Both builds ran with KV8, one slot, eight lanes, 1,048,576 tokens of context and disk caching off.

## Single-request decode

![Plain and speculative throughput on M5 Ultra](data/qwen4-rc1-speed.svg)

The historical comparison used the same 110 SPEED-Bench prompts in both launch orders. For each response we divided tokens after the first by elapsed time from the first to last token. Each pass takes the median across prompts at temperature 1. The table shows the median across three timed passes per launch, extended to five when the spread exceeded 3%. The README averages the two launch medians with equal weights. See the [per-pass results and build hashes](data/qwen4-rc1-speed.json).

| Pack | Speculation | 050ea72 first round | b827413 first round | 050ea72 second round | b827413 second round |
|---|---|---:|---:|---:|---:|
| Prime | Off | 119.32 | 138.40 | 138.71 | 138.85 |
| Prime | On | 258.14 | 258.95 | 231.75 | 257.16 |
| W4 | Off | 138.37 | 141.31 | 137.51 | 142.67 |
| W4 | On | 280.13 | 284.95 | 283.54 | 280.48 |

All values are tokens per second. For each pack the first round ran the comparison build first with speculation on and second with speculation off. The second round reversed both orders. W4 with speculation changed direction between rounds. Two launches per setting cannot establish a consistent gain. The 1.86× and 1.99× ratios compare speculative to plain decoding within b827413.

In separate exactness passes, plain and speculative output text matched on 110/110 prompts at temperatures 0 and 1 in each pack and order. This checks speculation within a pack and build. It says nothing about equality between quantizations or whether an answer is correct.

## Retained conversations and memory

In the default lending configuration, two 106,010-token follow-ups delivered 178.56 and 178.96 tok/s on Prime and 191.39 and 196.85 tok/s on W4. Both packs retrieved a planted code from a 1,048,310-token prompt without prefix reuse. This synthetic retrieval test checks capacity and one retrieval task.

In a separate Prime test with lending disabled, explicit lazy KV delivered 177.59 tok/s at 106K and 181.55 tok/s at 166K. At 166K it used 11.76 GiB less median system wired memory than eager allocation. Those rates include pauses and combine both launch orders by total tokens and elapsed time. Resizing a cache can pause inference.

At 200K, the two candidate runs reused 199,963 rows and delivered 184.98 and 184.73 tok/s on Prime and 188.68 and 195.26 tok/s on W4. Throughput differences from 050ea72 changed direction with launch order on both packs.

## Limits observed

- Across three fresh Prime starts, the worst visible gap in the first solo story after eight synchronized counting requests was 14.03 ms. Under concurrent load, some streams still paused for hundreds of milliseconds.
- In a tool retry test, both the prior service build and b827413 requested the correct file twice, then answered 7 instead of 42. All eight attempts failed the final answer check.
- Adaptive v2 passed the original six Python tasks on both packs. Each pack passed five of six additional tasks. Passing the supplied tests did not guarantee passing hidden tests.
