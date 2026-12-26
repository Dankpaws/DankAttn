# Mac Studio KV retention findings

2026-12-25 · DankAttn base `c2915c6` · M5 Ultra, 96 GiB unified memory, macOS 27.3, Metal 4 · Qwen4-35B-A3B Prime (`pack-w8mix-cp`) and W4 (`pack-w4g64-cal-dh`).

## Executive summary

- **Exact restoration at full budget.** Both packs passed 1,024/1,024 identity. All six policies reproduced all four answers and generated IDs per pack, with identical first-token logits, KL 0.0 and maximum absolute logit difference 0.0.
- **Fast selection.** At 128K, warm `graph` took 10.1 µs and `clean_graph` 3.7 µs versus 892.4 µs for `longest` (88× and 241×). The selector preserves legacy modes 0–3 and adds scope tracking and three-hop dependency search.
- **Reusable prefixes.** Parallel NVMe reads cut Prime 32K `graph` median resolve from 3.72 to 1.63 ms. Selected 16K–64K configurations reduced Metal KV by 25–56× and decoded faster. At 64K, Prime improved from 9/17 to 15–16/17 with zero paired losses in the two highlighted arms.
- **A · Query-first selective prefill.** Prime 64K/1,024 `clean_graph` cut median cold TTFT **9.78 s → 0.176 s (55.5×)**, saved **98.0%** of Metal KV and scored **17/17 (100%, +8 wins, 0 losses)**.
- **B · Shared-prefix coding swarm.** Sixteen concurrent lanes over one 64K prefix delivered **793.4 tok/s Prime and 939.9 tok/s W4** in **0.52 GiB** of lane KV versus **26.29 GiB** projected full. Page overlap reached 81.3% and union resolve took 3.13–3.14 ms with a warm pager.

These are opt-in retrieval benchmarks. The strongest result for a known question is A. For multiple questions that need full-prefix recurrent state, use the post-prefill measurements.

## Evidence and measurement boundaries

[Round 1](studio-results/round1/) and [round 2](studio-results/round2/) contain 1,254 paired policy trials. [Experiments A and B](studio-results/expAB/) add 228 query-first trials and eight batch records. All 1,254 restored trials and eight swarm records report `sha256_ok=true`. A selects tokens directly. The identity evidence is [Prime](studio-results/round1/id-1k.jsonl) and [W4](studio-results/round2/w4-id-1k.jsonl).

Times below are medians across questions unless a batch is specified. Each trial pairs a six-token greedy answer with its own full reference. Wins and losses count incorrect→correct and correct→incorrect answers. Reuse has six direct lookups, six aliases, three chains and two repeats after intervening queries. Thus 17 scores cover 15 distinct questions. “Full” means the engine's original prefix and attention configuration. Weight quantization is independent of KV precision. The post-prefill and swarm rows record KV8 off and QSA ratio 4.

### Selector and pager

[README](README.md) and [selector tests](test_select_v2.cpp) supply the microbenchmark and 100% page-for-page test parity for `recent`, `rare`, `query` and `longest`. The JSONL files cover shorter contexts. The 128K benchmark uses 101 timed calls after warmup, a 32-token query, 16-token pages and budget 512, excluding index construction. A suffix automaton supports linear-time longest matching. IDF weighting, namespace/struct/class scope resolution, conflicting-decoy suppression and bounded three-hop BFS support the newer policies.

The bench bridge issues up to eight concurrent reads via `dispatch_apply_f` on macOS and reuses worker threads on Linux. The engine's `KvPager` remains unchanged. The often-quoted **2.8–3.7 → 0.34–1.63 ms** spans different workloads and policies. On hard 16K, round 1 `longest` took 2.805 ms and round 2 `symbol` took 0.345 ms. Broken round 1 `graph` repeatedly selected the wrong pages and had near-zero median resolve. The same-policy 32K comparison above is more informative. Page choice, hits and I/O concurrency all affect resolve.

### Post-prefill retention

Prefill once, snapshot GDN state, pack all attention layers into backed pages, then restore selected rows in chronological order for each question. Logical positions continue at the original prefix length for RoPE. Physical offsets drive compact attention, block completion and capacity checks. Packing covers K/V, scale planes when enabled, raw keys and complete block summaries. Per-query totals exclude full prefill, packing, backing writes and index construction.

Round 2 results use `graph` except the final row. Full time is the median of paired `full_query_ms + full_decode_ms`. Decode throughput uses the five steps after the first token.

| Pack, suite, length / budget | Correct full → kept | Won / lost | KV reduction | Total ms full → kept | Decode tok/s full → kept |
|---|---:|---:|---:|---:|---:|
| Prime hard 16K / 512 | 4 → 6 of 6 | 2 / 0 | 25.18× | 70.27 → 63.87 | 134.45 → 147.47 |
| W4 hard 16K / 512 | 5 → 6 of 6 | 1 / 0 | 25.18× | 67.84 → 59.84 | 135.60 → 150.59 |
| Prime reuse 16K / 512 | 15 → 14 of 17 | 0 / 1 | 25.18× | 69.29 → 65.54 | 135.26 → 145.78 |
| Prime reuse 16K / 2,048 | 15 → 15 of 17 | 1 / 1 | 7.62× | 68.36 → 71.52 | 137.43 → 137.96 |
| Prime reuse 32K / 1,024 | 16 → 17 of 17 | 1 / 0 | 28.14× | 68.74 → 65.73 | 136.39 → 144.79 |
| W4 reuse 32K / 1,024 | 16 → 16 of 17 | 0 / 0 | 28.14× | 66.65 → 63.39 | 138.66 → 148.40 |
| [Prime reuse 64K / 1,024](studio-results/round2/reuse-64k-b1024.jsonl) | 9 → 15 of 17 | 6 / 0 | 55.94× | 71.09 → 66.16 | 130.83 → 143.90 |
| [Prime reuse 64K / 2,048](studio-results/round2/reuse-64k-b2048.jsonl) `clean_graph` | 9 → 16 of 17 | 7 / 0 | 29.94× | 71.00 → 69.56 | 131.09 → 138.31 |

Round 1 exposed the namespace bug. On cross-page `regionXXXX::ledger_quota` definitions with decoys every 32 tokens, `symbol`, `graph` and `clean_graph` went from 0/6 on Prime to 6/6 on both packs after scope tracking. Round 1 probe `graph` covered all 15 required spans at both budgets, yet matched full top-1 only 11/15 and 14/15 respectively. At 64K, Metal KV fell from 1,682.5 MiB to 30.1 or 56.2 MiB. Increasing the budget alone did not guarantee improvement. At 2,048, ordinary `graph` scored 14/17 with one loss.

### Experiment A · Query-first selective prefill

Select pages before model execution, concatenate token spans in source order, reset the model and prefill only that sequence. Both RoPE positions and GDN history now follow the shortened sequence. Omitted tokens contribute no recurrent state. This saves the full prefill for a known question but requires fresh work for another selection.

| Prime suite / budget, `clean_graph` | Full → selective cold TTFT (ms) | Correct full → selective |
|---|---:|---:|
| hard 16K / 512 | 2,462.66 → 87.84 | 4/6 → 6/6 |
| reuse 32K / 1,024 | 5,504.83 → 176.29 | 16/17 → 17/17 |
| [reuse 64K / 1,024](studio-results/expAB/qf-reuse-64k-b1024.jsonl) | 9,776.47 → 176.24 | 9/17 → 17/17 |
| reuse 64K / 2,048 | 9,123.59 → 288.97 | 9/17 → 17/17 |

The 55.5× ratio divides median `full_cold_ttft_ms` by median `qf_cold_ttft_ms`. Full charges the shared measured prefill plus each query. A charges selection, compact prefill and query. Both exclude model startup and tokenization. A separately records 8.622 ms to build the 64K/1,024 index. KV falls from 1,764,212,736 to 34,963,456 bytes. This comparison applies to a cold prefix. A resident full prefix already paid its prefill cost. Policy matters here too. At 32K ordinary `graph` scored 15/17 with two losses.

### Experiment B · 16-lane shared-prefix coding swarm

One full prefill supplies the recurrent snapshot and backing store. Resolve the union of `graph` requests once, gather 1,024 tokens per lane, then batch decode. Each cell shows aggregate tok/s and correct first-six-token answers for one 64-step run. The rate counts 63 decode steps per lane after query prefill.

| Pack | 1 lane | 4 lanes | 8 lanes | 16 lanes | 16-lane resolve |
|---|---:|---:|---:|---:|---:|
| [Prime](studio-results/expAB/swarm-64k-prime.jsonl) | 138.8 · 1/1 | 361.8 · 4/4 | 540.8 · 8/8 | **793.4 · 14/16** | 3.136708 ms |
| [W4](studio-results/expAB/swarm-64k-w4.jsonl) | 139.7 · 1/1 | 421.3 · 4/4 | 655.3 · 7/8 | **939.9 · 13/16** | 3.125667 ms |

Both 16-lane runs requested 1,024 pages with 191 unique (81.34765625% overlap). Prior batches left 160 hits, so only 31 pages required reads (12,062,720 bytes). The SSD timing includes those hits. Full KV projects 16 independent allocations. The displayed 26.29/0.52 GiB suggests 50.6×, while the receipt bytes give **50.46×** (28,227,403,776 / 559,415,296). Lane KV excludes weights, the 380 MiB pager arena, backing file, recurrent state and scratch. Throughput excludes selection, resolve, gather and query prefill.
