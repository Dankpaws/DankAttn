# Query-conditioned KV retention probe

Desktop experiment, 2026-12-25, DankAttn base `c2915c6`. No engine or server changes.
The C++ selector ranks logical 16-token pages, keeps the first two and a recent
tail, and returns sorted indices. The Python harness gathers already rotated K
and V across every Qwen2 layer. Query and decode positions continue at the
original length. Full prefill runs independently for every arm. No fallback,
online training, external answers or synthetic cache-size estimates.

`recent` uses all spare slots for the tail. `rare` rewards infrequent context
bigrams. `query` counts question bigram hits. `longest` ranks contiguous
question matches (O(context × question) time). The last two require knowing
the question before discarding pages. A different question would require
rebuilding or backing the original KV. This cannot serve as a reusable
constant-memory prefix. Generated tokens also grow the cache.

## Reproduce from the worktree root

Python 3.14, PyTorch 2.13.0+cu130, Transformers 5.15.1, C++17, RTX 5060 Ti.
The model revision is pinned in `probe.py`. Cache it once before offline runs.
Native JIT was disabled because the desktop lacks Python development headers.

```sh
hf download Qwen/Qwen2.5-Coder-1.5B-Instruct --revision 2e1fd397ee46e1388853d2af2c993145b0f1098a
export TORCH_DISABLE_NATIVE_JIT=1 HF_HUB_OFFLINE=1
cd bench/retention
python3 probe.py
CUDA_VISIBLE_DEVICES=0 python3 probe.py --length 1024 --budget 1024 --output identity-new.json
CUDA_VISIBLE_DEVICES=0 python3 probe.py --length 4096 --seed 73 --output short-new.json
CUDA_VISIBLE_DEVICES=1 python3 probe.py --length 8192 --seed 83 --output long-new.json
CUDA_VISIBLE_DEVICES=1 python3 probe.py --length 16384 --seed 97 --output heldout-new.json
CUDA_VISIBLE_DEVICES=1 python3 probe.py --length 16384 --seed 97 --budget 2048 --output wider-new.json
python3 check.py *-new.json
```

Local pilot receipts: `identity`, `short`, `long`, `heldout`, `wider` (JSON).
`control` and `pilot` are earlier development runs with different source
hashes and fewer cases; exclude them from `check.py`. These are exploratory
desktop measurements outside the Studio benchmark database. Short and long
ran concurrently on separate GPUs, as did identity and part of heldout.

Each length uses a shuffled token stream from `bench/*.mm` with planted
snippets and similar names at 10%, 50%, 90% target depths. Cases test value
retrieval, reading `>` versus `>=`, and evaluating both at equality. Inserts
can split existing code. This is a controlled retrieval test, not compilation
or repository-level reasoning. Different seeds change the corpus. Each trial
generates six greedy tokens, scores through the first chat end marker, and
records first-token KL(full || candidate). Timings use synchronized wall
time, one warmup and five decode steps after the first token. Memory is
PyTorch allocated bytes, excluding allocator reserves and non-PyTorch usage.

The longest-match policy preserved all planted spans but still gave a wrong
constant at 90% depth on both 16K budgets. Inspect paired losses even when
totals match. Before a native port, test multi-file references without direct
identifier overlap and repeated questions. Keep logical RoPE positions and
the hybrid model's recurrent state separate from any compacted attention rows.
Leave the existing exact pager and prefix cache unchanged.

## Repeated queries through the native pager (2026-12-25)

`pager.cpp` links the existing `engine/core/kv_pager.h` directly. `reuse.py`
prefills once, packs all layers into token rows, and writes 128-token blocks
to two independent stores for a fair cold start. Each store uses 16-token
pages, no overflow and an unlinked backing file in the worktree. Linux may
cache that file. The original GPU cache is released after reference scoring.
The benchmark checks every restored page against its original SHA-256, then
checks replay of the first two questions after eviction. Hash verification
is outside query timing. A mismatch aborts the run. Full answers are used only
for evaluation. There is no fallback.

`longest` uses the standalone C++ selector. `linked` also searches the first
selection for an identifier assignment and includes its right-hand identifier
in a second selection. Both feed the original question to the model. Each
prefix has six numeric declarations and six aliases interspersed in benchmark
source tokens. The same immutable prefix serves 12 independent questions plus
two repeats per arm. This tests shared-prefix reuse, not conversation growth.
The old `reuse-*.json` development runs had numeric identifiers and shared
pager state; only `native-*.json` is used by `check_reuse.py`.

From this directory with the same environment as above, use a fresh output
directory (the runner refuses to overwrite files):

```sh
mkdir -p rerun
python3 reuse.py
CUDA_VISIBLE_DEVICES=0 python3 reuse.py --length 1024 --budget 1024 --output rerun/native-control.json
CUDA_VISIBLE_DEVICES=1 python3 reuse.py --seed 257 --output rerun/native-8k.json
CUDA_VISIBLE_DEVICES=1 python3 reuse.py --length 16384 --seed 349 --output rerun/native-16k.json
CUDA_VISIBLE_DEVICES=0 python3 reuse.py --length 16384 --budget 2048 --seed 349 --output rerun/native-wide.json
python3 check_reuse.py rerun
```

With no argument the checker reads the original receipts beside the script. Each pair of GPU
runs ran concurrently. The 16K budget comparison used different cards of the
same model; compare latency within an arm against its own full baseline.
Query time includes selection, pager reads, copies and five greedy tokens.
Prefill and initial backing writes are separate. Each arm uses a full linear
backing store, CPU arena, temporary gather buffers, metadata and GPU KV.
GPU numbers describe allocated tensors, not total system memory or CUDA
reserved memory. The control preserved outputs. Both compressed policies lost
two correct alias answers at 16K. Keep this opt-in and outside production.

## Native DankAttn Metal 4 Port & Iteration on Mac Studio (2026-12-25)

Ported to native DankAttn (`Qwen4-35B-A3B`) on Apple M5 Ultra (macOS 27.3, Metal 4, 96 GiB unified memory) strictly behind `-DDANKATTN_RETENTION_BENCH` (macro-off engine sources are byte-for-byte identical to `c2915c6`):

- **Engine hooks (`engine/model.h`, `engine/model.mm`, `engine/step.inc`, `engine/main.mm`, `bench/retention/native.mm`)**: Keeps logical RoPE `pos` and GDN recurrent state (`snapshot()`/`rollback()`) decoupled from physical compacted KV rows (`RetentionState::physical`), reallocates compact Metal KV buffers via `replace_retained_kv()`, packs all attention layers (`Kc`, `Vc`, KV8 scales, `rawk`, complete `bk` blocks) into `KvPager` with SHA-256 verification on every restored page.
- **Fast selector (`bench/retention/select_v2.{h,cpp}`, `test_select_v2.cpp`)**: 100% page-for-page legacy parity on modes 0–3 (suffix automaton `O(n+m)` for `longest`), plus sub-millisecond `idf`, `symbol` (scope-aware `namespace`/`struct`/`class` + conflicting-decoy suppression), `graph` (bounded 3-hop BFS dependency resolution), and `clean_graph` ablation. Warm median on M5 Ultra at 128K tokens: `10.1 µs` (`graph`) and `3.7 µs` (`clean_graph`) vs `892.4 µs` (`longest`).
- **Parallel NVMe I/O (`bench/retention/pager.cpp`)**: Upgraded `KvPager` resolve callback to `dispatch_apply_f` (up to 8 concurrent workers on macOS, reusable thread pool on Linux).
- **Workload generator & checker (`bench/retention/studio_gen.py`, `check_native.py`, `run_studio.sh`)**: Native Qwen4 tokenization, `identity` / `probe` / `reuse` (direct + 2-hop alias + 3-hop chain + post-eviction repeats) / `hard` (32-token decoy stride, cross-page definitions, namespace collisions).

For `retain`, pass `--vocab "$dir/vocab.bin"` with `symbol`, `graph` and `clean_graph`.
These policies use decoded pieces. The runner supplies the generated vocabulary automatically.
The remaining policies can run with token IDs alone.

### Verified Mac Studio Receipts (`studio-results/round1` & `round2`)

All runs passed mandatory SHA-256 page integrity and `identity` (`1K/1K` on both Prime `pack-w8mix-cp` and W4 `pack-w4g64-cal-dh`: `0.0` KL, `0.0` max abs logit diff, `4/4` exact).

- **Iteration 1 → Iteration 2 (`hard-16k`, `N=16384, B=512`, `25.18×` Metal KV reduction `428.5 → 17.0 MiB`)**:
  - Round 1 exposed a namespace-scoping bug where `symbol`/`graph`/`clean_graph` scored `0/6` on `regionXXXX::ledger_quota`.
  - Round 2 (scope tracking + `dispatch_apply_f`): `symbol`/`graph`/`clean_graph` jumped to **`6/6` (`lost 0, won 2`)** on Prime (beating `full` `4/6`) and **`6/6` (`lost 0, won 1`)** on W4 (beating `full` `5/6`), while `resolve_ms` dropped from `2.80 ms → 0.34–1.22 ms` and total latency beat `full` by `6.4–8.0 ms`.
- **`reuse-32k` (`N=32768, B=1024`, `28.14×` Metal KV reduction `846.5 → 30.1 MiB`)**:
  - Prime: `graph` hit **`17/17` (`lost 0, won 1`, `direct 7/7, alias 7/7, chain3 3/3`)** vs `full` `16/17` and `longest` `8/17`; `resolve_ms` dropped `3.72 → 1.63 ms`, `total 65.73 ms` (vs `full` `68.74 ms`), `decode 144.79 tok/s` (+6.2%).
  - W4: `graph` hit **`16/17` (`lost 0, same_top1 17/17`)**, `total 63.39 ms` (vs `full` `66.65 ms`), `decode 148.40 tok/s` (+7.0%).
- **`reuse-64k` (`N=65536`, Prime)**:
  - `B=1024` (**`55.94×` Metal KV reduction `1,682.5 → 30.1 MiB`, -98.21%**): `graph` & `clean_graph` hit **`15/17` (`lost 0, won 6`)** vs `full` `9/17` and `longest` `7/17`, `total 66.16 ms` (vs `full` `71.09 ms`), `decode 143.90 tok/s` (+10.0%).
  - `B=2048` (**`29.94×` Metal KV reduction `1,682.5 → 56.2 MiB`, -96.66%**): `clean_graph` hit **`16/17` (`lost 0, won 7`)**, `resolve 1.70 ms`, `total 69.56 ms` (vs `full` `71.00 ms`).

Keep this feature opt-in (`-DDANKATTN_RETENTION_BENCH`); production serving (`:8345`) remains unchanged.
