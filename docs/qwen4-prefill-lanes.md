# Qwen4 prefill and lane controls

The Qwen4 indexer scores complete blocks of four tokens and keeps 512 blocks on the tested model. The GPU must return the original indices in increasing order, breaking a tie at the cutoff in favor of the lower index. All optimizations below retain this contract. Set environment values before starting the engine.

## Prefill

The regular selector uses 1,296 bytes of threadgroup storage on the M5. The compact pipeline uses 17,680. The host keeps the regular one for short prompts. At 2,304 tokens there are at most 576 complete blocks for 512 winners. At 1,048,576 tokens there are 262,144 blocks. On the latter, in 320 captured Prime rows, the coarse histogram retained a median of 613.5 candidates. Keep the short pipeline separate even if the compact one would fall back.

- `DANKATTN_QSA_COMPACT_NB` counts complete blocks in the **first** query row. Default 8192 for Apple M5 and M5 Ultra with a four-head, 128-dimensional indexer, ratio 4 and budget 2048. Other devices default to 0. Selection also requires a compatible 32-wide, 1,024-thread pipeline and at least 128 prefill rows. Zero disables compaction. Decode and verify retain their own paths.
- Compact selection counts 128 ordered bins. Cutoff ties are exact. Crowded bins can get a second histogram centered on their maximum. More than 1,024 candidates after refinement falls back to full radix selection. The per-group counter limit also falls back. No approximate top-k.
- With `DANKATTN_QSA_SLAB_ROWS` unset, score storage is capped at 512 MiB, subject to the full-width verify/decode minimum. That fits 512 rows at 1,048,576 tokens with ratio 4. Set it to 0 for full storage or to a positive row count to override the automatic budget. A live stride can fit more rows at shorter lengths. With capacity 1,049,600 and a 4,096-row tile, 256 rows reduced the requested buffer from 4,299,177,984 to 268,698,624 bytes. The trade-off on one 1M prompt was 4.65 s more time to first token versus the compact selector with full storage.
- `DANKATTN_PF_MATCH=1` is the default for interleaved prefill. It preserves the natural tile's dense projection path and avoids new tiny GDN or decode tails. This can change replies that differed from solo solely because of interleaving. Zero re-enables the legacy slicing control. A sub-128-row natural tile can finish in a single slice even if the nominal chunk is smaller.

## Concurrent decode

These settings affect simultaneous requests. Automatic grouping uses the M5 Ultra and the above indexer shape. The drafter defaults also require FP16 activations, H=2048, HC=4, a five-layer DFlash2 overlay with selector and block size 8, and the 16-row verify tile.

- `DANKATTN_LANE_QSA=1` groups block scoring and selection when multiple lanes are sparse. Zero runs the per-lane comparison. Each matrix tile uses one lane's block keys.
- `DANKATTN_LANE_DF2_BATCH=1` packs the verifiable prefixes and projection rows when at least two drafters share the fused selector. Zero restores the independent draft path and the original scratch size. Eight additional draft rows on the Prime shape request 828,448 extra bytes per enabled model instance before allocation alignment.
- `DANKATTN_LANE_DF2_MAX` defaults to 4. At 8 streams a 16-row verify can accommodate only one proposal per anchor. Raising the cutoff to 5 helped steady throughput at exactly 5 streams but increased p95 token gaps.
- `DANKATTN_LANE_MTP_COLD=1` verifies an anchor before starting a fresh MTP suffix if the lane has no valid pending MTP inputs. `DANKATTN_LANE_DF2_KEEP=64` keeps a recently active draft ring current through short interruptions. The limit is evaluated before the round, in committed tokens since the last draft. Zero disables each feature.
- `DANKATTN_LANE_TRACE=1` prints the startup plan and per-round timings. The trace includes active lanes, verify rows, DF2 lanes, committed DF2 tokens, and GPU milliseconds for draft, verify and commit. Commit includes the next draft.
- `DANKATTN_LANE_DF2_CHECK=1` recomputes grouped drafts serially on the same rings and compares proposal IDs and the 17-word selector diagnostics. This changes performance. Both diagnostic flags default off.

The zero overrides are for comparison and rollback. Once other chips are qualified, expand startup detection by shape and retire the temporary performance toggles. Remove the legacy slice path after validating more workloads. Keep the explicit memory budget and the opt-in diagnostics independent of any throughput policy.

### Waiting for decoding controls

The shared scheduler tracks each request in one of four internal states.
`None` means there is no pending control wait. `Row` saves the logits and selected
token for a row awaiting a mask or jump-forward packet. `Anchor` waits for the
control before a speculative step. `Spec` waits for masks for the proposed tokens.
Qwen4 yields before verification writes shared replay buffers, so other ready
work can run. The default control deadline is five seconds from the first
pending poll. Repeated polls do not extend it.

A nonblocking inbox poll returns `1` for a packet, `0` while pending and `-1`
on cancellation or a drained, closed inbox. Cancellation takes precedence over
queued masks. The engine validates jump-forward token IDs across the whole span
before emitting any of it. A speculative lane previews the loop guard before
committing rows so a stop can cut the batch short.

## Long conversations

A client asking for 32,768 output tokens cannot use a 32,768-token lane. The prompt, the requested reply and eight reserved tokens all need to fit. A group of such requests used to queue on the main slot, each evicting the previous conversation.

On a 96 GB M5 Ultra the following Prime configuration keeps one long foreground conversation and up to three long workers warm.

```sh
dankattn serve qwen4-35b-prime --cap 1048576 --lanes 8 --side-cap 32768
```

While the slot lends space, each of those four conversations has room for 249,856 tokens. That leaves 217,080 prompt tokens with a 32,768-token reply. The other five lanes stay at 32,768. Short requests prefer the smaller lanes. Explicit fanout groups retain their configured lane limit. Image prompts still go to the main slot.

With eager allocation the slot keeps its original buffers. The engine places the workers' keys, values, scales and indexer state in unused ranges before the slot's scales. Each worker keeps its own recurrent state and history. Checkpoint memory can grow as conversations get longer. The pool checks alignment and byte bounds before enabling reuse. Joint steps with different buffer strides run attention separately for each lane.

A new chat may start on a wide lane while an older chat still holds the slot. If a worker would evict the most recent chat that started decoding alone, the pool can copy that history into the idle slot first. This also works when the workers arrive before the end of a tool call. The scheduler checks whether a waiting continuation can use the new slot. It keeps running other lanes during an SSD save.

Retention requires an up-to-date DFlash2 cache. A lane starting from a shared checkpoint rebuilds its own draft cache as it reads the remaining prompt. It can draft with DFlash2 after it has filled the entire window. A shorter suffix or an interrupted refill cannot expose draft rows from the previous conversation.

When a wide lane can reuse most of its own prompt and has up to 16,384 new tokens, the scheduler gives it a slice every two decode rounds. It can pass an older prefill for one slice at a time. This can lengthen gaps between tokens for other clients. Shared system prompts copied from a different lane do not receive this priority. No client identifiers or agent labels are required.

A request that needs more space waits for earlier lane work to drain. New arrivals cannot keep it waiting. The slot reclaims its full capacity, discarding the borrowed histories. It can lend again once the live prefix fits. This does not change the configured context limit, shorten the reply budget or require SSD caching. Retained replies follow the same history as an uninterrupted chat. Replaying a previously evicted reply through prefill can produce different samples.

This path requires one pooled slot, Metal 4, KV8, the Prime FP16 layout and the five-layer DFlash2 selector on M5 Ultra. The slot capacity must be at least 262,144 and a multiple of 4,096. The base lane size must be at least 32,768 and smaller than the computed share. An explicit state residency set disables it. Check for `pool lending slot tail` at startup. Set `DANKATTN_LANE_BORROW=0` before starting the server to use fixed lanes.

### Lazy main-slot KV allocation

For contexts above 262,144 tokens the main slot starts with 262,144 rows and doubles as needed up to the logical limit. Growth waits for GPU work and copies live rows, so a request crossing a boundary may pause. Ordinary lanes stay fixed. Set `DANKATTN_LAZY_KV=0` to allocate the full cache at startup.

With the default settings above, the pool lends capacity on demand. Each long worker starts at the base lane size and grows before admission to cover its prompt, reply and lookahead. Workers release extra rows when the slot reclaims its full budget. The slot shrinks to 262,144 rows before lending again. These transitions can add latency. Pools whose slot share plus lookahead exceeds 262,144 rows use the eager heap.

Set `DANKATTN_LAZY_KV=0` to force eager heap lending. Setting `DANKATTN_LAZY_KV=1` explicitly prioritizes smaller initial allocation. When the cache starts below the logical limit, lending is disabled and requests larger than the fixed lanes use the main slot. Check the startup log for `lazy KV enabled` or `pool lending slot tail`.

### First image after text

With the borrowed layout active, a first image can reuse matching text from an idle lane. Image processing still runs on the main slot. The server validates the image spans and compares the prompt only up to the first changed image. An exact continuation can copy the lane's live state, including the synchronized draft window. An edit can use an earlier checkpoint if the remaining prefill can replace every draft row.

The server keeps the existing slot when the gain would be less than 1,024 tokens. It retains a private copy of the latest matching checkpoint for later edits. This uses one ordinary checkpoint buffer from the slot's pool. Busy lanes, lanes with image history, whole-row sampling and requests needing the full slot keep their previous behavior. Set `DANKATTN_SHARE_PREFIX=0` to disable sharing across conversations. No client changes are required.

Run `python3 tests/qwen_vision_reuse.py --port "$PORT"` against a fresh, isolated Prime server in the configuration above with disk caching disabled. The test requires Pillow. It checks the cached length, identical image token IDs with changed pixels, a follow-up, an edited prefix, unrelated text and logprob sampling. Use `--control` on a fresh server with sharing disabled to verify the cold path.

## Checks

With the server stopped, compare two stamped Qwen4 builds on the same pack. The test checks mixed capacities, cancellation, full-slot reclamation, an eight-way group and cache reuse. It compares generated token hashes against the baseline running each chat uninterrupted and reports differences from the evicted history separately.

```sh
python3 tests/qwen_pool_long.py --pack "$PACK" --base "$BASE/build/dankattn" --cap 262144 --tokens 128 --edges --stale
python3 tests/qwen_pool_turns.py --pack "$PACK" --base "$BASE/build/dankattn"
```

```sh
sh build.sh bench
DANKATTN_ROOT="$PWD" build/qsa_select_test
sh build.sh qwen4
DANKATTN_ROOT="$PWD" DANKATTN_PACK="$W4_PACK" sh tests/gate.sh
```

The first test requires only a Metal 4 Mac. It checks regular and compact outputs against CPU, including ties, clipped ranges, tails, oversized rows and grouped scoring. The gate uses the W4 golden pack. The standalone `bench/qwen_slices.mm` checks the full last-row logits and 12 subsequent tokens on 27 schedules. Compile it using the same prefill tile size as the server. The Studio used the following commands.

```sh
xcrun clang++ -std=c++20 -fobjc-arc -O2 -Wno-deprecated-declarations -DDANKATTN_MP=4096 \
  bench/qwen_slices.mm engine/model.mm engine/ngram.mm engine/qvision.mm \
  -framework Foundation -framework Metal -o build/qwen_slices
DANKATTN_ROOT="$PWD" DANKATTN_KV8=1 build/qwen_slices "$PACK" "$IDS"
```

Use at least 8,197 raw uint32 prompt IDs. The optional `--legacy` argument exposes the old slicing discrepancies.
