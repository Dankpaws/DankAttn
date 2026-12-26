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

### Experiment C · Indexer-free dense + KV8 + DFlash2

Verified on Mac Studio M5 Ultra (`DANKATTN_MTL4=1 DANKATTN_LAZY_KV=0 DANKATTN_DRAFTER=dflash2`, `reuse-64k`, `N=65536, B=1024`, `policy=graph`, `--gen 128 --queries 4`, ignoring EOS during steady-state timing):

- **Exactness (36/36 comparisons)** across Prime BF16, Prime KV8, and W4 KV8. All 128 generated tokens matched for each pair (`retained_dense_greedy == retained_greedy`, `retained_dense_dflash2 == retained_dense_greedy`, `full_dflash2 == full_greedy`). The 60 archived rows include 24 greedy baselines that compared against themselves. New runs mark these rows with `independent_comparison=false` and a dash in the console.
- **KV & Pager Payload Shrink:**
  - Prime BF16 (`full` → `retained` → `retained_dense`): `1,679.22 → 33.34 → 27.50 MiB` (`389,120 → 327,680 B/page`, -15.8%; `gather_ms` `0.53 → 0.29 ms`; greedy decode `130.5 → 143.5 → 144.3 tok/s`, **+10.6%**).
  - Prime KV8 (`full` → `retained` → `retained_dense`): `1,016.64 → 20.45 → 14.61 MiB` (**114.9× smaller than full BF16**; `174,080 B/page`, **-55.3% pager payload**; `write_ms` `350.2 → 66.0 ms`, **5.3× faster SSD write**; greedy decode `141.6 tok/s`, `retained_dense_dflash2` up to **`166.5 tok/s`**).
  - W4 KV8 (`full` → `retained_dense`): `1,016.64 → 14.61 MiB`; greedy decode `130.9 → 145.9 tok/s` (+11.5%); **`retained_dense_dflash2`** hit **`133.1–310.1 tok/s`** across the 4 queries (mean **`219.7 tok/s`** vs `161.5 tok/s` `full_dflash2`, **+36% faster than full DFlash2** and **+68% faster than full greedy**, peak `1.95` accepted drafts/round).

Receipts: [spec-64k-prime-bf16.jsonl](studio-results/expC/spec-64k-prime-bf16.jsonl), [spec-64k-prime-kv8.jsonl](studio-results/expC/spec-64k-prime-kv8.jsonl), [spec-64k-w4-kv8.jsonl](studio-results/expC/spec-64k-w4-kv8.jsonl).

### Experiment D · Persistent Prefix Capsules + RAM-Tiered Pager

On the Mac Studio M5 Ultra, `capsule-build` saved a 64K prefix in **759.55 MiB** total, including **680.00 MiB** of KV8+noIdx payload and **76.47 MiB** of recurrent + DF2 state. The arm64 pager microbenchmark averaged **0.365 µs** per warm RAM resolve (64 × 4 KiB).

In fresh processes, `capsule-query` executed **zero prefix tokens** and matched [reference A](studio-results/capsules/ref-A.jsonl) on all 68 queries across the three runs. Median TTFT includes state restore through the first generated token and excludes index setup and preload.

| Pager configuration | Median TTFT | Median resolve | `exact_vs_ref` |
|---|---:|---:|---|
| [`--ram-mb 0`](studio-results/capsules/query-ram0.jsonl) | 40.97 ms | 8.899 ms | yes |
| [`--ram-mb 64`](studio-results/capsules/query-ram64.jsonl), warm pass 2 | 30.56 ms | 0.001 ms | yes |
| [`--ram-mb 1024 --preload`](studio-results/capsules/query-ram1024.jsonl) | 31.14 ms | 0.002 ms | yes |

[Alternating A↔B](studio-results/capsules/query-multi-AB.jsonl) across two preloaded 64K capsules (128K combined) took about **1.66 ms** of switch overhead (1.11 ms restore + 0.55 ms gather). Median TTFT was **31.13 ms** for A and **31.23 ms** for B. All 34 queries skipped prefill. This run did not check reference parity.

### Scope

The workloads plant facts, operators, misleading identifiers and dependency chains in source text. They test targeted retrieval. They do not establish open-ended whole-repository synthesis, long-generation quality or production concurrency. Only full-budget identity establishes exactness. Post-prefill preserves full-prefix GDN state but still requires full initial KV and linear backing storage. Neither method bounds future generation memory. Keep the benchmark opt-in via `DANKATTN_RETENTION_BENCH`. Serving remains unchanged.

## File inventory and proposed merge order

Paths below are relative to `bench/retention/` except `engine/...` at the repository root. Brace lists enumerate files.

**Macro-off invariant.** Removing the benchmark guards and selecting their original branches must recover the base source bytes. PR 7 passes against `603973a` for `engine/main.mm` (+16 CLI). Earlier checks against `c2915c6` covered `engine/model.h` (+25 state and declarations), `engine/model.mm` (+65 allocation and pipelines), `engine/step.inc` (+101 attention, lane and speculative offsets) and `engine/kernels/attn.metal` (+64 dense preparation). This is a source check, with binary reproducibility untested.

Submit seven sequential PRs to `Dankpaws/DankAttn` `main`, rebasing each after its predecessor lands. Each PR builds on merged dependencies. Split shared files by the functionality below, adding each CLI declaration and dispatch only with its implementation. Keep code and matching tests together, then commit receipts separately within each PR.

| PR | Exact files or hunks | Required Studio gate |
|---|---|---|
| 1 · Desktop controls and indexed selector | `README.md` desktop probe section, `probe.py`, `check.py`, `select.cpp`, `select_v2.h`, `select_v2.cpp`, `test_select_v2.cpp`, `{control,pilot,identity,short,long,heldout,wider}.json` | Run selector and desktop receipt checks below. Require exact legacy parity, geometry, symbol and scope tests. Record 16K–128K warm medians. |
| 2 · Parallel pager bridge | `README.md` reuse section, `pager.cpp`, `reuse.py`, `check_reuse.py`, `reuse-{control,8k}.json`, `native-{control,8k,16k,wide}.json` | Compile bridge and run existing Metal pager test. Require eviction and replay integrity. Exercise the bridge with fresh desktop reuse receipts before merge. |
| 3 · Post-prefill Metal benchmark | `engine/{main.mm,model.h,model.mm,step.inc}` single-lane indexed path and `retain`, `native.mm`, `studio_gen.py`, `check_native.py`, `run_studio.sh`, `README.md` Studio section, round 1 and 2 files below | Build 3. Both packs must pass identity, hashes and hard 6/6. Check probe coverage and paired reuse deltas against the table, including repeats and the 16K losses. |
| 4 · Query-first | `engine/main.mm` (`retain-qf`), `query_first.mm`, `run_studio.sh` link update, four A files below | Build 4. Repeat identity. Run all four A configurations on Prime. Require 17/17 and zero losses at 64K/1,024 for `clean_graph`. Report cold times and separate index cost. |
| 5 · Shared-prefix lanes | `engine/main.mm` (`retain-swarm`), `engine/step.inc` lane hunks, `swarm_bench.mm`, `run_studio.sh` link update, two B files below, `STUDIO_REPORT.md` through B | Build 5. Repeat identity. Both packs must pass page hashes at 1/4/8/16 lanes. Compare batch-on/off first-six IDs, union accounting, KV bytes, accuracy and decode rates. |
| 6 · Dense retained attention and speculation | `engine/{main.mm,model.h,model.mm,step.inc,kernels/attn.metal}` dense and speculative hunks including `retain-spec`, `spec_bench.mm`, `run_studio.sh` link update, `STUDIO_REPORT.md` C update | Build 6. Repeat identity and B regression. With KV8 off/on and a compatible DFlash2 overlay, require speculative IDs equal corresponding greedy IDs, dense/indexed parity within the dense budget, fixed KV capacity and no dense `rawk` or `bk`. Hold for Studio evidence. |
| 7 · Persistent prefix capsules and RAM-tiered pager | `engine/main.mm` (`capsule-build`, `capsule-query`), `capsule.mm`, `ram_tiered_pager.{h,cpp}`, `test_ram_pager.cpp`, `run_studio.sh`, `STUDIO_REPORT.md` D update and capsule receipts | Build 7 and run pager tests. Require zero prefix execution, reference parity at all three RAM budgets and A↔B switching without prefill. |

Receipt inventory under `studio-results/` (all names end in `.jsonl`).

- PR 3 `round1/` — `id-1k`, `hard-16k-b512`, `{probe,reuse}-16k-b{512,2048}`, `reuse-32k-b1024`.
- PR 3 `round2/` — `hard-16k-b512`, `reuse-16k-b{512,2048}`, `reuse-32k-b1024`, `reuse-64k-b{1024,2048}`, `w4-{id-1k,hard-16k-b512,reuse-32k-b1024}`.
- PR 4 `expAB/` — `qf-hard-16k-b512`, `qf-reuse-32k-b1024`, `qf-reuse-64k-b{1024,2048}`.
- PR 5 `expAB/` — `swarm-64k-{prime,w4}`.
- PR 6 `expC/` — `spec-64k-prime-bf16`, `spec-64k-prime-kv8`, `spec-64k-w4-kv8`.
- PR 7 `capsules/` — `ref-A`, `query-{ram0,ram64,ram1024,multi-AB}`.

## Build and gate commands

Run from the repository root in Bash on the Studio. Set `PRIME` and `W4` to pack directories. Use Python with `tokenizers` and `jinja2`. For every engine PR build the ordinary target too and check macro-off bytes against its base. Use build 7 for the complete working tree.

```bash
set -euo pipefail
r=bench/retention
mkdir -p build
# PR 1
xcrun clang++ -std=c++20 -O2 -DRETAIN_TEST_SCORES "$r"/{select.cpp,test_select_v2.cpp,select_v2.cpp} -o build/test_select_v2
build/test_select_v2
python3 "$r/check.py" "$r"/{identity,short,long,heldout,wider}.json
# PR 2
xcrun clang++ -std=c++20 -O2 -c "$r/pager.cpp" -o build/retention-pager.o
xcrun clang++ -std=c++20 -fobjc-arc -O2 bench/kv_pager_test.mm -framework Metal -framework Foundation -o build/kv_pager_test
build/kv_pager_test "$PWD"
# PRs 3–7, set pr to the PR being tested
pr=7
src=("$r"/{native.mm,pager.cpp,select_v2.cpp})
if ((pr >= 4)); then src+=("$r/query_first.mm"); fi
if ((pr >= 5)); then src+=("$r/swarm_bench.mm"); fi
if ((pr >= 6)); then src+=("$r/spec_bench.mm"); fi
if ((pr >= 7)); then src+=("$r/capsule.mm" "$r/ram_tiered_pager.cpp"); fi
bin=build/dankattn-retention
sh build.sh qwen4 build/dankattn-standard
sh build.sh qwen4 "$bin" -DDANKATTN_RETENTION_BENCH "${src[@]}"
python3 "$r/studio_gen.py" --self-test
export DANKATTN_MTL4=1 DANKATTN_KV8=0 DANKATTN_LANE_BATCH=1
```

Generate a fresh directory for each pack, suite and budget. The seeds below reproduce the planted answer sequences with the current generator. The JSONL lacks explicit seeds and corpus hashes. Keep the generated vocabulary beside native trials for `check_native.py`.

```bash
retention_case() {
  pack=$1
  budget=$4
  d=$(mktemp -d "$PWD/build/retention.XXXXXXXX")
  mkdir "$d/pager"
  python3 "$r/studio_gen.py" --pack "$pack" --suite "$2" --length "$3" --seed "$5" --out-dir "$d"
  args=("$d/prefix.bin" "$d/questions.jsonl" --vocab "$d/vocab.bin" --budget "$budget")
}
pol=recent,longest,idf,symbol,graph,clean_graph
retention_native() {
  retention_case "$@"
  "$bin" "$pack" retain "${args[@]}" --policies "$pol" --pager-dir "$d/pager" --new 6 --out "$d/trials.jsonl"
  python3 "$r/check_native.py" --policies "$pol" "$d/trials.jsonl"
}
for p in "$PRIME" "$W4"; do
  retention_native "$p" identity 1024 1024 73
  retention_native "$p" hard 16384 512 521
  retention_native "$p" reuse 32768 1024 349
done
for b in 512 2048; do
  retention_native "$PRIME" probe 16384 "$b" 97
  retention_native "$PRIME" reuse 16384 "$b" 349
done
for b in 1024 2048; do retention_native "$PRIME" reuse 65536 "$b" 349; done

# PR 4
for fixture in 'hard 16384 512 521' 'reuse 32768 1024 349' 'reuse 65536 1024 349' 'reuse 65536 2048 349'; do
  retention_case "$PRIME" $fixture
  "$bin" "$pack" retain-qf "${args[@]}" --policies graph,clean_graph,idf,longest --new 6 --out "$d/qf.jsonl"
done
# PR 5
for p in "$PRIME" "$W4"; do
  for batch in 1 0; do
    retention_case "$p" reuse 65536 1024 349
    DANKATTN_LANE_BATCH=$batch "$bin" "$pack" retain-swarm "${args[@]}" --batches 1,4,8,16 \
      --policy graph --pager-dir "$d/pager" --decode-steps 64 --out "$d/swarm.jsonl"
  done
done
# PR 6, requires a pack with dflash2_manifest.json
export DANKATTN_DRAFTER=dflash2
for kv in 0 1; do
  retention_case "$PRIME" reuse 65536 1024 349
  DANKATTN_KV8=$kv "$bin" "$pack" retain-spec "${args[@]}" --policy graph \
    --pager-dir "$d/pager" --gen 128 --queries 4 --out "$d/spec.jsonl"
done
```

The five PR 1 desktop receipts pass `check.py`. All four historical `native-*.json` desktop receipts pin older versions of `pager.cpp` and `kv_pager.h`. The checker verifies those source digests for the exact archived receipts and requires current source digests for fresh runs. Run `python3 check_reuse.py rerun` on fresh outputs from the [README desktop reuse procedure](README.md#repeated-queries-through-the-native-pager-2026-12-25). The Studio numbers above come from archived rows. The proposed gates require a separate hardware rerun.
