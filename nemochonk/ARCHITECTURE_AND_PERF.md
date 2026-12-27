# Mistral 5 Nano Preview on DankAttn

NemoChonk 95B-A7B uses 72 sublayers grouped into 40 mixer blocks. The trunk has
width 3,072, three residual streams, untied input and output matrices and a
262,144-entry Tekken v15 vocabulary. The architectural context limit is 1,048,576
tokens. The usable server capacity depends on the pack and available memory.

## Execution order

Each mixer reads a sigmoid-weighted sum of the streams. Keep the streams,
gates and weighted sum in FP32 through RMSNorm. Round the normalized
inputs to BF16 for the mixer and shortcut. A write retains a fraction
`1 − 0.1 sigmoid(−retention)` of each stream and adds the update scaled by
`2 sigmoid(write)`. Keep the updated streams in FP32. The routed shortcut
reads the streams before the mixer writes. The shared expert reads them after.

| Component | Shape and state |
| --- | --- |
| 32 Gated DeltaProduct mixers | 24 heads, 128 key and 64 value channels, causal four-tap convolution. Decay the FP32 state once per token, apply three Householder updates, then read it. |
| 8 sparse MQA mixers | 16 query heads of width 256, one KV head, no positional encoding. Four 128-wide index heads retain up to 2,048 causal keys. The trunk KV cache uses FP8 with power-of-two scales per 128 elements. |
| 28 MoE blocks | Select 10 of 512 experts using biased sigmoid scores. Normalize the selected unbiased scores and multiply by 3.16. Route through width 768, normalize before projecting back and add the shared expert. Expert hidden width is 4,096. |
| 4 dense FFNs | Hidden width 12,288. Dense, routed and shared FFNs all use squared ReLU after a 16-scaled tanh clamp. Eight other blocks omit the FFN. |

The native v1 pack keeps routed expert weights in checkpoint MXFP4 with the even
element in the low nibble. MQA, index query, dense, shared and MTP input
projections use MXFP8 with groups of 32. GDP, embeddings, output, latent
projections and the vision tower retain BF16 weights. Router scores and final
logits use FP32.

MXFP4 and MXFP8 projections keep FP32 accumulator outputs. The activation
clamp and square run in FP32 before a single quantization to MXFP8. BF16
projections back to the residual width and down to the routed latent width
also retain FP32 results. The GDP internal projections remain BF16-rounded.
The extra residual storage is 36 MiB at 2,048 rows, independent of context
capacity. These arithmetic changes can change generated tokens. The pack
format, checkpoint weights and reference fixtures are unchanged.

## Standalone Prime packs

At `fb3e2ad`, `dankattn pull nemochonk` selects
[`Dankpaws/NemoChonk-Nano-95B-A7B-Preview-DankAttn-Prime`](https://huggingface.co/Dankpaws/NemoChonk-Nano-95B-A7B-Preview-DankAttn-Prime).
To convert an existing native pack instead, use the following procedure.

Run these commands from the repository root with the server environment installed.
The destination must be new and have space for a complete pack.

```sh
.venv/bin/python server/nemochonk_pack.py /Volumes/StudioSSD/models/nemochonk-pack --prime /Volumes/StudioSSD/models/nemochonk-pack-prime
.venv/bin/python nemochonk/convert/verify_pack.py --pack /Volumes/StudioSSD/models/nemochonk-pack-prime
```

The repacker checks the source hashes, writes new trunk shards of up to 4 GiB
and publishes the directory after checking the binary tables. It preserves the
tokenizer, parameters, license when present, and existing MTP and vision shards.
It drops optional GDP and draft-head experiment overlays. Use `--pack DIR` on
either version to check tensor layouts, shard SHA-256 digests and tokenizer and
parameter hashes without PyTorch or a source checkpoint. The separate two-block
checkpoint comparison still uses `--src`, `--out` and `--ref`.

Prime v2 declares `"requires": ["gdp_w8a16", "lmhead_w8a16", "latent_w8a16"]`
(Prime v1 packs with `["gdp_w8a16"]` or `["gdp_w8a16", "lmhead_w8a16"]` remain
supported and can be upgraded with `--prime`). The 32 GDP blocks (`bNN.gdp.wqkv`,
`bNN.gdp.wo_gate`, `bNN.gdp.wo`), `output.weight` and the 28 trunk MoE latent
pairs (`bNN.moe.down_proj`, `bNN.moe.up_proj`) all use symmetric signed int8
codes with one FP16 scale per 64 inputs. Compared with Prime v1, quantizing
`output.weight` and the MoE latent projections saves another 908 MB (780 MB +
128 MB) on disk and in GPU wired memory (~68.58 GB total, 6.74 GB smaller than
Day-0). Any auxiliary mm2 FP16 copies also disappear. Quantization can change
logits and generated tokens.

When `output.weight` is W8A16 and no separate Q4 draft-head overlay is selected,
MTP automatically shares the W8A16 target head for both full-vocabulary and
indexed shortlist (`DANKATTN_NC_MTP_LMHEAD=16k|32k|64k`) drafting without an
extra overlay shard.

Leave `DANKATTN_NC_GDP_QUANT` unset for automatic selection. Day-0 uses BF16
and Prime uses W8. On Day-0, `0` or `bf16` forces BF16, `1` or `auto` selects
an installed GDP overlay, and `w8` or `mxfp8` requires that overlay format.
Prime accepts `1`, `auto` and `w8`. It rejects `0`, `bf16` and `mxfp8` because
those weights are absent.

The `server/nemochonk_serve.sh` launcher defaults to `DANKATTN_NC_MTP_LMHEAD=32k`. This scores
the first 32,768 vocabulary IDs plus prompt and committed IDs. Prime v2
shares the W8A16 target head. Day-0 uses BF16. Target verification always
uses the full vocabulary. Set the variable to `0` for full-vocabulary
drafting, the standalone engine default.

### Removing redundant scales

For an existing unstripped pack, choose a new destination on disk.

```sh
python3 nemochonk/convert/strip_mx_fp16_scales.py "$SOURCE_PACK" "$STRIPPED_PACK"
python3 nemochonk/convert/verify_pack.py --pack "$STRIPPED_PACK"
```

The converter checks source hashes and tensor descriptors, stages a complete
pack and publishes it atomically. It removes duplicate FP16 scale slabs from
trunk MXFP4/MXFP8 tensors and keeps the UE8M0 bytes used by the kernels
(one per 32 weights). GDP, MTP and vision overlays retain their original
layout. This step is lossless. The separate two-block reference check
still reports hypothetical FP16 loss for stripped tensors. The size comparison above predates stripping.

### Decode and prefill defaults at `fb3e2ad`

The bit-exact optimizations enabled in `0cd167e` include pipelined MXFP8
lookups, small-output single-row W8 dispatch, threadgroup MXFP4 tables,
pipelined single-token MoE and batched W8 draft-head scoring. The routed
MXFP4 dispatch clamps each tile to the remaining rows, including partial
six-row tiles. W8 and MXFP8 handle 13 rows as disjoint 8 + 5 tiles.

Prefill uses the GDP wave kernel, pipelined W8 and grouped MXFP4 kernels
and fused dense operations by default. Set `DANKATTN_NC_PFM` at build time
to a multiple of 16 from 2048 through 8192. The build selects 4096 on
Macs with at least 64 GiB and 2048 otherwise. On the full Prime v2 pack at
1M cap, an 8192 build kept eight automatic lanes at a `86.25 GiB` wired
estimate but reduced the pool from 2,097,152 to 1,430,784 tokens and
checkpoints from 32 to 20; it stays opt-in for that reason.

Fourteen-row verification uses an eight-slot W8/MXFP8 grid (8 + 6 rows),
cutting four weight scans to two. Other awkward widths measured neutral or
slower on the Studio and keep their existing tiles. Single-row sparse index
scoring scans sixteen aligned keys per warp with the four head queries and
weights resident; multi-row verification keeps four keys per warp.

The exactness comparison assumes the same weights and arithmetic.
`DANKATTN_NC_GDP_Q4A` (W8 GDP with representable FP16 metadata) and
`DANKATTN_NC_W8_PF_I8`, `DANKATTN_NC_MX_PF_I8` and
`DANKATTN_NC_DSA_PF_I8` are separate opt-in precision experiments.
`fb3e2ad` leaves `DANKATTN_NC_INDEX_MPP=0` pending Metal qualification.

### Prime v2 speculation sweep

On Mac Studio at `020df54` (128 generated tokens, `CAP=8192`), switching
from 64k to 32k cut draft time from about 100 ms to 85 ms. The 16k shortlist
lost 3–5% on all three prompts. Decode rates below are in tokens/s.

| Prompt | 64k, margin 3 | 32k, margin 3 | 32k, margin 0 |
| --- | ---: | ---: | ---: |
| `nc_coding` | 162.38 | 163.18 | 166.05 |
| `nc_reasoning` | 175.98 | 177.62 | 178.39 |
| `nc_roleplay` | 157.68 | 156.99 | 157.45 |

At margin 3, joint survival through draft four was 0–11%, below the
estimated 25% break-even point. Disabling the gate improved all three
32k runs. The earlier adaptive controller gained about 2.6% on coding
and roleplay but lost 3.7% on reasoning. Adaptive mode remains opt-in.

## Experimental shortcut overlap

Set `DANKATTN_NC_OVERLAP=1` before launch to overlap the routed MoE branch
with both GDP and DSA mixers on Metal 4. Automatic multi-lane W8 GDP serving enables overlap. Other configurations default to serial. During decode
and target verification (1–16 rows), all 28 MoE blocks (20 GDP + 8 DSA) overlap
their routed branch with mixer work; GDP blocks follow the schedule below.
During prefill, the same flag groups independent GDP projections, sparse Q/K/V
projections, router and latent projections, and the routed output and shared W1.
Per-op profiling retains serial barriers. Use ordinary unprofiled runs
to measure throughput.

Both schedules read the three residual streams once per MoE block input.
Prefill packs the mixer and shortcut operands together. The router and
latent projection share the packed shortcut. Once the mixer finishes,
its scratch buffer holds the packed FFN input.

Each line below starts with a dispatch barrier. The next residual read
waits for both expert outputs.

| GDP and shared path | Routed path |
| --- | --- |
| QKV, gate, decay and beta projections | Router scores and latent projection |
| Convolution and gate preparation | Top-10 plan and latent quantization |
| Recurrent step and output gate | Expert W1 |
| Output projection | Expert W2 |
| Residual write and shared input read | Combine and normalize |
| Shared W1 | Routed output projection |
| Shared activation then W2, ordered | |

With the server stopped and the GPU reserved, run
`sh nemochonk/test_overlap.sh PACK LONG_PROMPT.json [BASELINE_BIN]`
after building. Use at least 32 input tokens and leave 128 tokens free.
The script compares full logits at each verification width and checks
greedy output against speculative decoding at depths 1–4. Supply a pack
with MTP. A separate baseline binary must use the same arithmetic.
For comparisons across precision changes, use the FP32 fixture gate.

## Trunk LoRA adapters

Set `DANKATTN_NC_LORA` to a PEFT adapter directory or a safetensors file.
For named slots use `DANKATTN_NC_LORAS=red=/path/a,blue=/path/b@0.5`
(up to 15). The first adapter is the default. Scale zero disables its effect
while keeping the slot. With multiple adapters the default is decode-only,
so the first token uses base prompt logits. Set `DANKATTN_NC_LORA_DECODE_ONLY=0`
for adapted prompts and separate prompt caches. Both modes support the same sites.

Use the packed block number in place of `NN`, for example `b03.mqa.wo`.
One adapter can combine any of these targets present in the selected pack.

| Component | Target names |
| --- | --- |
| Final hidden state and vocabulary | `final.readout`, `output.weight` |
| GDP | `bNN.gdp.{wqkv,wo_gate,wo,w_decay,w_beta}` |
| MQA | `bNN.mqa.{wq,wk,wv,wo}` |
| Sparse index | `bNN.idx.{wq_b,wk,weights_proj}` |
| Dense FFN | `bNN.dense.{in,w1,w2}` |
| Router, routed latent and shared FFN | `bNN.moe.{gate,down_proj,up_proj,shared_in,shared_w1,shared_w2}` |

Sparse index targets require a context cap above 2,048 and can affect
selection only after the sequence exceeds 2,048 tokens. The readout and
FFN input residuals are 3,072 × 3,072. Other shapes match the pack.
For `b03.mqa.wo`, use `lora_A.weight` shaped [rank, 4096] and
`lora_B.weight` shaped [3072, rank]. Both plain and `.default.weight`
suffixes are supported. Each projection must have one unambiguous A/B pair.
Registration rejects nonfinite weights, invalid scales, shape mismatches
and unsupported targets, including embeddings, norms, convolution, grouped
experts, vision and the MTP draft model.

## Optional overlays

The MTP block concatenates normalized next-token embedding first and normalized
target hidden state second. One sparse MQA and MoE block proposes tokens
sequentially with a separate BF16 KV cache. Set `DANKATTN_MTP_DEPTH` to
1 through 4 to fix the draft length. Otherwise the default is three drafts.
Only the final shifted row goes through the draft vocabulary projection.

A request-local variable-length suffix lookup runs before MTP, matching the
longest suffix of 3–32 tokens (seeded by the final trigram) with
frequency-ranked continuations and proposing up to 15 tokens. With MTP enabled,
the earlier continuation needs room for the configured depth before the current
suffix. MTP still advances its shifted KV and index caches on lookup hits and
single-token rounds.

By default, verification of up to five input rows (`M <= 5`) runs a specialized
`Tape=false` GDP ogate kernel that writes intermediate GDP matrices and
convolution rings into four additional prefix banks (120.75 MiB on the full
pack) with zero tape overhead. Wider verification batches (`M = 6..16`, such as
lookup proposals) run the `Tape=true` GDP ogate kernel, which records an
11-row compact GDP update tape (~23.75 MiB in borrowed scratch) covering
`keep = 5..15` for zero-recompute rollback. On a mismatch, the decoder selects
the matching prefix bank (`keep = 1..4`) or replays the compact tape
(`keep = 5..15`). Packs that would exceed the engine's 86.5 GiB wired-memory
ceiling and `DANKATTN_NC_PREFIX=0` fall back to two-bank restore and replay.
Run `prefixcheck` with a prompt and at least 35 rows of capacity to verify
both direct prefix banks (`keep = 1..4`) and compact tape rollback
(`keep = 5..15`) against direct execution.

Set `DANKATTN_NC_ADAPTIVE=1` without an explicit valid `DANKATTN_MTP_DEPTH`
to let each request probe depths 1–3 and single-token decode. The controller
starts at depth 3 and probes depth 2 on the second eligible round.
It skips early depth-1 and single-token probes when the first two drafts
usually survive. It scores expected committed rows per millisecond using
conditional acceptance and elapsed time through recovery, including sampling
and grammar waits inside the round. CLI phase timings remain separate.
A challenger must lead by more than 2% for two observations. If single-token
decode wins, the next eight non-lookup MTP decisions advance caches without drafting.
Lookup uses a fixed depth-3 availability threshold and tracks its own yield
and time by match-length bucket and proposed span. The CLI reports the
actual depth histogram, lookup acceptance, prefix selections and replays.

**Experimental batched MTP.** Automatic serving enables batched speculation.
Set `DANKATTN_NC_LANE_SPEC_MAX_B` below 2 to disable batched drafts.
The default ceiling is four drafting lanes in automatic serving and two
with an explicit lane count. If verification cannot run, ready lanes join
plain decode so that other traffic cannot starve them. The solo path on lane 0
has its own policy. Constrained requests do not draft in batches; they ride
along at width 1 (see below).

`DANKATTN_NC_LANE_DEPTH` caps drafts per lane (1 by default, up to 4).
The verifier fits 16 target rows, including one anchor per lane. With
four equally deep lanes it fits three drafts each. Three lanes can each
try four. The scheduler packs each lane's rows consecutively and reserves
a GDP state bank for every possible prefix. Extra banks for side lanes
count against the wired budget and can reduce available lanes or pages.
Depths above 1 require prefix banks on the primary lane.

`DANKATTN_NC_LANE_ADAPTIVE=1` starts at one proposal per eligible lane
and resets on batch size changes. It requires `DANKATTN_NC_LANE_SPEC_MAX_B`
of at least two. The adaptive worker uses one plain pass for sampled
batches above three, greedy batches above four or batches above the
configured limit. It can replay up to 128 deferred hidden rows to resume
speculation when the batch shrinks. A target-only checkpoint lacks draft KV.

The controller initializes plain-pass cost from Prime v2 Studio timings
and updates it from observed passes by batch size and context. Every 12
rounds, a lane can try a deeper proposal if it accepted all drafts at
least ten times and beat plain decode cost per token by over 10%.
Deeper proposals must beat the previous depth. Drafts at successive depths
share one GPU submission. Only committed labels advance the persistent
draft cursor.

Deeper proposals are only probed by a lane drafting alone. Batches of two
or more draft one token per lane (`DANKATTN_NC_LANE_GROUP_DEPTH`, default 1).

In sampled batches, lanes that cannot draft, such as constrained requests,
lanes without draft state or lanes near a token limit, ride in the
speculative verify pass at width 1 instead of forcing every lane into one
plain pass (`DANKATTN_NC_LANE_RIDERS`, default 1). A rider without draft
state gives up speculation for the rest of the request, as on the plain
path. Greedy batches keep the single plain pass: there a constrained rider
paid for its siblings' wider verify rows.

A constrained lane needs the server's next mask before each step. The
server usually answers within a few hundred microseconds, but the
scheduler does not wait, so the lane often misses every other step while
its siblings run. `DANKATTN_NC_MASK_WAIT_US=3000` (opt-in, default 0) waits
up to that long for the mask when another lane could run. This can improve latency for the constrained lane at the expense of its siblings.

The earlier group fallback is off by default
(`DANKATTN_NC_LANE_GROUP_PAUSE=1` restores it). It measured progress of the
largest remaining budget every 24 rounds and switched all siblings to plain
decode for 96 steps when drafting looked more than 3% slower. Noisy windows
triggered it often enough that it lost to always drafting. Setting
`DANKATTN_NC_LANE_GROUP_PAUSE=1`, `DANKATTN_NC_LANE_GROUP_DEPTH` equal to
`DANKATTN_NC_LANE_DEPTH`, `DANKATTN_NC_LANE_RIDERS=0` and
`DANKATTN_NC_MASK_WAIT_US=0` restores the previous scheduler exactly.

The W8 and MXFP8 paths use six- or eight-row tiles when the entire batch
divides evenly into those tiles. In particular, three lanes with one draft
each need one six-row tile. Thirteen rows use 8 + 5. Other batches use exact five-row tiles when
possible, or four-row tiles with a partial last tile.

For unmasked min-p sampling without top-k, nucleus filtering, penalties or
logprobs, the CPU saves one peak per 64 logits and revisits only blocks
that reach the threshold. Each Gumbel variate depends on seed, position and
token ID. Ascending ID traversal preserves tie-breaking without sorting.
Unsupported requests and nonfinite maxima use the standard sampler.

The paged cache keeps shared ancestors while slots remain. Under pressure
it protects active references and prefers to retain branch points.
Physical page reuse can still invalidate unpinned checkpoints.

Within those classes, eviction weighs rebuild cost and reuse
(GreedyDual-Size-Frequency). A checkpoint's priority is the eviction
inflation at its last save or resume, plus its hit count times its rebuild
cost. The cost is the tokens past its nearest valid ancestor plus 192 for
the fixed prefill overhead (in token units). Each eviction
raises the inflation to the victim's priority. Long prompts outlive many
short requests, often-reused short prompts outlive single-use answers, and
unused entries still age out. The hit count helps protect short shared prompts against one-off answers.
`DANKATTN_NC_CKPT_EVICT=lru` restores the previous order.

To exercise each commit length deterministically, set
`DANKATTN_NC_CHECK_PREFIXES=1` for `lanespeccheck 3 4095 12` with
at least three lanes and depth 4. The check substitutes proposals from
a serial greedy reference and rotates the first mismatching position.
Its throughput is artificial. Omit this flag to test actual drafts.

The fourth-draft gate defaults to off (`DANKATTN_NC_FOURTH_MARGIN=0`).
A finite positive threshold enables a fourth draft when all three initial
top-1 minus top-2 logit gaps meet the threshold. The GPU measures gaps
before masks and sampling and gates dispatch without a mid-draft host wait.
Invalid values disable the gate. A valid explicit `DANKATTN_MTP_DEPTH`
overrides it. Lookup rounds and short tails skip the gate. Adaptive mode
compares gated trials against plain depth 3 separately. Each trial contributes
its elapsed time and a fourth-token yield of zero or one, including zero
when the gate stays closed. The CLI
reports eligible rounds, fourth drafts attempted and fourth drafts accepted.
Compare decode wall time as well as acceptance when tuning the threshold.

`DANKATTN_NC_CONSTRAINED=1` opts masked requests into speculation when the
request enables it. With room to speculate, a singleton mask supplies the
proposal directly, skipping draft projections while preserving target sampling.
For larger masks, a disallowed first draft reduces verification to the
anchor. Each target sample consumes its own mask, including after an accepted
draft. A forced span interrupts verification and is fed once. Masks and
forced spans work with speculation disabled as well. Chat requests with
`response_format` set to `json_object` or `json_schema` use the shared
grammar driver from the first token. They skip the thinking budget and
disable forced spans when returning logprobs.

Pixtral uses 30 layers of width 2,048, bidirectional attention within each image
and 2D rotary positions. Keep residuals in BF16 or FP32 because the last layer
can exceed FP16 range. A channel-major 2×2 merge of 14-pixel patches gives
one projected embedding per 28×28 region. Resize each side to a multiple of 28
up to 1,540. The 448×336 reference image gives 12 rows of 16 image tokens.
Each row ends in token 12 except the last, which ends in token 13. Only token
10 receives a projected embedding.

## Reproduction on Mac Studio

Use the normal server requirements plus `mistral-common==2.0.0rc1` or
`tiktoken` for the direct Tekken loader. Vision also needs `opencv-python-headless`.
The gate interpreter needs PyTorch and safetensors. Point `PYTHON` at that
environment. Stage separate native packs and the FP32/BF16 fixture pairs on disk.

```sh
python3 nemochonk/convert/pack_nemochonk.py --src "$CHECKPOINT" --out "$NEMOCHONK_MINI" --layers 2
python3 nemochonk/convert/pack_nemochonk.py --src "$CHECKPOINT" --out "$NEMOCHONK_PACK" --with-mtp
python3 nemochonk/convert/pack_vision.py --src "$CHECKPOINT" --out "$NEMOCHONK_PACK"
export NEMOCHONK_MINI NEMOCHONK_PACK NEMOCHONK_FIXTURES NEMOCHONK_REF
CAP=1048576 sh nemochonk/test_gate.sh
```

`NEMOCHONK_REF` contains `compare_fixtures.py`. The gate builds the engine,
stops the NemoChonk server, checks exact single-row versus batched logits on
the mini-pack, then dumps raw Paris, raw code, chat primes and long 3K prompts.
Each mean KL against FP32 must be at most the corresponding BF16 mean KL.
Top-1 agreement across all positions must reach 0.95. The long prompt exercises
index selection and retains full logits for its final eight rows.

The gate compares 32-token greedy and speculative outputs, checks MTP
acceptance, runs the long-prompt benchmark and compares adaptive and replay
outputs with AR. It checks consecutive partial commits, seeded sampling,
logprobs, mask interruptions and HTTP schemas. It leaves the test server
running with constrained speculation enabled. With a vision overlay,
it also checks transcription of NEMO 42 from `NEMOCHONK_REF/test_image.png`. Logs and candidates
stay under `build/nemochonk-gate.*`. The token-only fixture command cannot
evaluate vision embeddings. Score vision separately from the final image-end
token onward when image fixture input is available.

## Release checks

Run the checks separately against the same Prime pack with MTP.

```sh
engine=build/dankattn-nemochonk
"$engine" "$NEMOCHONK_PACK" pfcheck-large
DANKATTN_NC_LANES=8 "$engine" "$NEMOCHONK_PACK" lanecheck
DANKATTN_NC_LANES=1 DANKATTN_NC_RESUME=1 "$engine" "$NEMOCHONK_PACK" resumecheck
```

The #124 verification record (`b9a4e4d`, M5 Ultra, stripped Prime v2)
reports seven prefill lengths passing (17, 32, 128, 819, 820, 2048, 4096),
zero maximum absolute difference against isolated decode in six lane cases,
and 14 single-slot resume cases passing (five lengths with speculation off
and on, plus four assistant cases). Set the lane count in the environment.
A bare `pfcheck-large` checks finite final prefill and next-step logits.
Use the reference flags below to test byte equality across builds.

## Benchmarks and provenance

### Prime NC1 overnight (`6e7abb5` / PR `#126`, merged at `c9cf72a`)

Verified on **Apple M5 Ultra (96 GiB, 64-core GPU, macOS 27.3, `iogpu.wired_limit_mb=90112`)**, `nemochonk-pack-prime-v2`, `CAP=1048576`, `LANES=1`, `MTP_LMHEAD=32k`, `FOURTH_MARGIN=0` (2,305 requests, 0 errors, 0 retries, **440/440** identical across `T=0` and `T=1`):

| Metric | `c2915c6` (`v2026.12.18`) | `6e7abb5` (`#126`) | Delta |
| --- | ---: | ---: | ---: |
| `spec-on` decode median (tok/s) | 164.76 | **168.53** | +2.3% |
| `spec-off` decode median (tok/s) | 124.36 | **129.72** | +4.3% |
| 1K / 8K / 32K / 100K prefill (tok/s) | 4,580 / 5,268 / 5,134 / 4,724 | **5,195 / 5,906 / 5,720 / 5,200** | +10.1% to +13.4% |
| 1K / 8K / 32K / 100K decode (tok/s) | 123.02 / 113.86 / 112.06 / 107.34 | **128.13 / 118.39 / 116.25 / 110.98** | +3.4% to +4.2% |
| Peak wired (GB) | 78.95–79.33 | 79.11–79.51 | — |

### Historical native pack

Verified on **Apple M5 Ultra (96 GiB, 64-core GPU, macOS 27.3, `iogpu.wired_limit_mb=90112`)**, `CAP=1048576`, reported test build `eb2d924` (recorded in `v2026.12.17.1`, tag commit `90fb7c5`), native v1 pack (`nemochonk-pack`, 40 blocks + MTP + vision), median of 3 CLI runs:

| Workload | Serial (`OVERLAP=0`) | Overlap (`OVERLAP=1`) | Day-0 (`fa9e3a0`) |
| --- | ---: | ---: | ---: |
| `long_3k` prefill (3,072 tok) | 4,592.2 tok/s | **4,652.2 tok/s** | 2,555.9 tok/s (1.82×) |
| `raw_code` 128-tok AR decode | 87.06 tok/s | **95.43 tok/s** | 53.0 tok/s (1.80×) |
| `long_3k` 64-tok AR decode | 81.79 tok/s | **90.76 tok/s** | — |
| `long_3k` 64-tok spec (gated) | — | **104.81 tok/s** | — |
| `chat_primes` 128-tok spec (gated d4) | 155.92 tok/s | **165.83 tok/s** | 90.5 tok/s (1.83×) |
| `chat_primes` 128-tok spec (fixed d3) | — | **164.10 tok/s** | — |
| `chat_primes` 128-tok spec (adaptive) | — | **157.02 tok/s** | — |

Fixture precision gate (`CAP=1048576`, `OVERLAP=1`, vs. FP32 golden): `raw_paris` KL `2.286e-3` (20/20 top-1), `raw_code` KL `3.992e-3` (26/26), `chat_primes` KL `8.459e-3` (24/24), `long_3k` KL `3.790e-2` (99.54% across all 3,072 positions, 8/8 on final scored rows). `prefixcheck` (`keep=1..4` banks + `keep=5..15` compact GDP tape, serial & `OVERLAP=1`) and `resumecheck` (10/10) passed bit-exact. Prompt resume (`check_resume.py`, `DANKATTN_NC_RESUME=1`): 8,192-token follow-up prefill **111 ms** vs. 1,710 ms cold; 8,467-token follow-up **14 ms** vs. 1,808 ms cold.

### Concurrent serving

Without a lane override, `serve` budgets up to eight lanes from the lower of
86.5 GiB and the GPU wired allowance (Metal's recommended working set if the
override is unset). Model weights, scratch, the requested primary context,
vision allowance and recurrent state come first. A 256 MiB cushion enters
the lane count. A pack that already exceeds the allowance retains the old
single-slot warning. The engine never edits the system limit. CLI numerical
checks and throughput modes retain their explicit lane configuration.

The shared KV pool uses 256-token pages. Per-lane prompt and assistant
Radix checkpoints track parent IDs. The engine deduplicates matching token
sequences with compatible speculation state, pins active references and
keeps possible fork points while space permits. Readers share immutable
pages without copying and copy writable tails on restore.

The scheduler drains queued cancellations even when every lane is busy.
When retiring lanes it rebuilds the draft shortlist from active histories.

The engine allocates Metal buffers once. A request takes physical KV pages
as it advances. Every lane has the same logical context limit. The scheduler
charges each full prompt, including queued prefill slices, plus enough output
space for the next verification or forced span. With shared-page Radix
admission, readers of the same pinned, immutable physical page share one
charge. Writable tails and future cache hits receive no credit. Set
`admit_shared = false` under `[models.nemochonk.internal]` or
`DANKATTN_NC_ADMIT_SHARED=0` to charge every reader separately.

Sharing preserves the checkpoint provenance checks.

- **N2** binds prompt and assistant boundaries to the producing adapter and
  prefill mode. Decode-only adapters can share base prompt rows.
- **N5** checks physical page IDs and allocation generations again after a
  failed or short SSD restore before reusing a RAM checkpoint.
- **N6** binds reuse to actual KV contents and draft mode, including the
  shifted successor for draft rows. Target-only checkpoints omit draft data.

At admission and each growth boundary, Banker's safety check requires a
completion order even if every request uses its full output allowance.
The simulation finishes the request needing the fewest additional pages
first and reclaims a shared page only after its last reader finishes.
A failed check leaves previous grants intact. New requests wait under
memory pressure.
A running request can wait at a page boundary with its state intact. This
assumes clients eventually send required grammar masks or cancel. Images
require lane zero. Cancelling or finishing returns a lane's grant.

The scheduler alternates decode with shortest remaining prefill (SRPF)
slices. After four missed slices an unrelated prefill gets priority over shorter arrivals. Work toward a shared
fork also advances its waiters. Before doing local work, a waiting request can
switch from a warm ancestor to a newer matching checkpoint. While the
shared extension remains in the cache, eviction treats that ancestor as a
branch point so the parent can resume from the same state. This preference
can yield to memory pressure. Exact hits need saved logits. A speculative reader privately copies pages starting with the
first uncommitted draft row, even if the target ends on a full page. A failed
copy releases its temporary pins and falls back to cold prefill. By default
cache state lasts only for the worker lifetime. Use a single trust domain
per worker and cache directory.

The server reports the allocated lane count at `/v1/metrics`. For test
servers only, `DANKATTN_NC_TIMINGS=1` adds per-token timings to single-choice
chat usage. The server retains one timestamp per committed token for the
request and sends the intervals at completion. Resumed and multiple-choice
requests omit these fields. See [benchmark details](../bench/nc_concurrent.md).

### Adapter routing and persistent prefixes

Use the [registered LoRA aliases](#trunk-lora-adapters) in the request's
`model` field. With `DANKATTN_NC_LORAS`, the configured model ID selects
the first adapter and `<model-id>-base` selects the unadapted model.
Duplicate and reserved aliases fail during startup. Decode-only mode shares
base prompt rows but excludes adapted assistant rows from subsequent base
prefill. When the adapter participates in prefill, prefix reuse is scoped
to that adapter.

Set `DANKATTN_NC_KV_DIR` to a private, writable directory to persist paged
checkpoints across restarts. These files include prompt token IDs and model
state. Give each running worker its own directory. Version 2 starts cold and
leaves older files untouched. Pack and prefill settings select a subdirectory.
Full-prefill adapter weights and their slot order also affect that selection.
The disk budget applies separately to each subdirectory. Account for retained
files when switching packs or settings.

Only complete immutable pages are shared. Their identity covers the token
prefix and the saved page contents. A warm continuation can compute different
KV for the same tokens as a single wide prefill. Speculative pages also
include the successor needed by the last draft row. Target-only checkpoints
omit draft data and resume without speculation, even in a draft-capable
worker. Failed reads invalidate the affected
entries so that a subsequent prefill can repair them. Successful reads update
eviction order across restarts.

### Environment variables and opt-in flags

| Variable | Default | Mode | Behavior |
| --- | --- | --- | --- |
| `DANKATTN_NC_KV_DIR` | Unset | Paged, opt-in | Store prompt checkpoints on disk. |
| `DANKATTN_NC_KV_DISK_GIB` | `64` | Disk | Evict least recently used checkpoints above this budget, retaining the newest checkpoint. |
| `DANKATTN_NC_KV_MIN_TOKENS` | `1024` | Disk | Minimum prefix length for ordinary saves. |
| `DANKATTN_NC_KV_CODEC` | LZ4 | Disk | Set to `raw` to skip compression. |
| `DANKATTN_NC_COALESCE` | `0` | Paged, opt-in | Share a cold prompt prefix between simultaneous text requests. |
| `DANKATTN_NC_ADMIT_SHARED` | `1` | Paged | Count each pinned, immutable Radix page once across readers. Single-slot serving ignores this setting. |
| `DANKATTN_NC_ADMIT_PREFIX` | `0` | Paged, opt-in | Prefer a warm prefix within a bounded queue window. Fall back to FIFO if the preferred request cannot reserve pages. |
| `DANKATTN_NC_LANES` | Automatic for serving | `1..16` | Explicit lane count subject to the engine budget. `1` selects the single-slot path. |
| `DANKATTN_NC_POOL_TOKENS` | 2,097,152 at caps ≥65,536, else cap × lanes | Paged | Target pool, rounded to 256 tokens, at least one context, up to 4,194,304 tokens and limited by memory. |
| `DANKATTN_NC_CKPT_SLOTS` | `32` | Paged | Radix checkpoint target. `0` disables checkpoints while retaining paged KV. Positive targets are clamped to 4–64, then reduced to fit available memory. |
| `DANKATTN_NC_GDP_WAVE` | `1` | Default-on | Use the wave kernel for GDP prefill over 16 tokens. By default each SIMD group keeps one value row in registers. |
| `DANKATTN_NC_INDEX_MPP` | `0` | Opt-in | Use matrix scoring for even verification batches when each row pair covers consecutive positions in one lane starting at position 131072 or later. |
| `DANKATTN_NC_BOUNDARY_LOGITS` | `1` | Default-on | With branch cache, finalize shared boundaries with raw logits so exact repeats can mount them. Late fork boundaries are saved without logits and mount as prefixes only. Assistant snapshots still require a suffix. |
| `DANKATTN_NC_LATE_MIN` | `8192` | Paged | Minimum cold prompt suffix length that keeps one natural late checkpoint boundary near the end for sequential forks. Late boundaries never save logits. |
| `DANKATTN_NC_CACHE_STATS` | `0` | Diagnostic | Print cumulative paged mount counters to stderr: exact/partial/miss, rejection reasons (`stale`, `draft`, `no_logits`), `mount_failed`, `replaced`, `invalidated`, `pinned`, `resumes`, `absent`, `matched_tokens` and `reused_tokens`. Longer stale, draft-incomplete and logit-free candidates can accompany partial hits. Slot replacements count all capacity evictions and cannot identify the cause of an individual miss. |
| `DANKATTN_NC_BRANCH_CACHE` | Automatic `1`, explicit lanes `0` | Paged | Save forkable speculative boundaries for shared and late prompts. |
| `DANKATTN_NC_PF_SLICE` | Automatic `1024`, explicit lanes `256` | Paged | Prefill target during contention. Automatic serving can finish up to 256 extra tokens in the same slice within a solo prefill chunk. An explicit slice is a hard limit. |
| `DANKATTN_NC_DECODE_QUANTA` | Automatic `3`, explicit lanes `1` | Paged | Decode iterations between long prefill slices. |
| `DANKATTN_NC_LANE_SPEC_MAX_B` | Automatic `4`, explicit lanes `2` | Paged | Upper bound on lanes drafting together. |
| `DANKATTN_NC_LANE_ADAPTIVE` | Automatic `1`, explicit lanes `0` | Paged | Use readiness and cost to select batched speculation. |
| `DANKATTN_NC_TIMINGS` | `0` | HTTP, opt-in | Detailed timing and proposal counts for the benchmark. |
| `DANKATTN_NC_W8_PAIR_MASK` | Automatic W8 GDP `92`, otherwise `0` | Paged | Pair output columns for batched W8 matrix row counts selected by the bit mask (92 selects 2, 3, 4 and 6). |
| `DANKATTN_NC_OVERLAP` | Automatic paged W8 GDP `1`, otherwise `0` | `0`, `1` | Overlap routed MoE with GDP/DSA decode/verify and independent prefill ops. |
| `DANKATTN_NC_MTP_OVERLAP` | `1` | Default-on (`0` disables) | Overlap MTP routed experts with MTP attention for `M≤MAXM`. |
| `DANKATTN_NC_PREFIX` | `1` | Default-on (`0` disables) | GDP prefix banks (`keep=1..4`) + compact update tape (`keep=5..15`) for partial-commit rollback. |
| `DANKATTN_NC_MTP_LMHEAD` | `32k` shell launcher, `0` engine | Configurable | Draft shortlist or full vocabulary (`0`). |
| `DANKATTN_NC_FOURTH_MARGIN` | `0` | Opt-in (positive) | GPU confidence margin threshold for attempting a 4th MTP draft. |
| `DANKATTN_NC_ADAPTIVE` | `0` | Opt-in (`1`) | Request-local adaptive MTP depth (1–3 + AR cooldown) and lookup profitability tracking. |
| `DANKATTN_NC_CONSTRAINED` | `0` | Opt-in (`1`) | Enable speculative decoding on grammar-constrained (`json_object` / `json_schema`) requests. |
| `DANKATTN_NC_LANE_GROUP_DEPTH` | `1` | With `LANE_ADAPTIVE=1` (`1..LANE_DEPTH`) | Max drafts per lane in batches of two or more. Solo lanes still probe up to `LANE_DEPTH`. |
| `DANKATTN_NC_LANE_GROUP_PAUSE` | `0` | Opt-in (`1`) | Restore the 24-round group fallback to plain decode. |
| `DANKATTN_NC_LANE_RIDERS` | `1` | Default-on (`0` disables) | Non-drafting lanes join sampled speculative passes at width 1. |
| `DANKATTN_NC_MASK_WAIT_US` | `0` | Opt-in (`0..50000`) | Wait this long for a constrained lane's next mask before stepping its siblings. |
| `DANKATTN_NC_CKPT_EVICT` | `cost` | `lru` restores LRU | Radix checkpoint eviction order within protection classes. |
| `DANKATTN_NC_RESUME` | Paged `1`, single-slot `0` | `0`, `1` | Enable text-prompt checkpoints. Explicit `0` disables the paged Radix pool even in automatic serving. |
| `DANKATTN_NC_RESUME_SLOTS` | `3` | Single-slot with `RESUME=1` (`1..4`) | Number of retained prompt checkpoint boundaries along the active lineage. |
| `DANKATTN_MTP_DEPTH` | unset | Optional (`1..4`) | Fix MTP draft depth; overrides both `DANKATTN_NC_ADAPTIVE` and `DANKATTN_NC_FOURTH_MARGIN`. |
| `NEMOCHONK_CAP` / `DANKATTN_CAP` | `1048576` | Server/CLI | Context capacity (affects KV and checkpoint memory budget). |

When enabled at positions ≥131072, MPP index scoring uses four K32 matrix accumulations.
The floating-point reduction order differs from `simd_sum(dot(...))`.
Qualify this path on Apple Silicon before claiming universal bit-exactness.

For byte-exact prefill checks, run `pfcheck-large` with
`DANKATTN_NC_PFCHECK_SAVE=baseline.bin` on the reference build. On the
candidate build, set `DANKATTN_NC_PFCHECK_REF=baseline.bin` and
`DANKATTN_NC_PFCHECK_STRICT=1`. Without strict mode, comparisons allow
absolute differences below 0.05 with unchanged top tokens. Both modes
reject nonfinite logits.

### Single-slot prompt reuse (experimental)

Set `DANKATTN_NC_RESUME=1` on the worker to retain multiple text-prompt
checkpoints in memory along the active conversation lineage (`3` boundaries by
default, configurable from `1` to `4` with `DANKATTN_NC_RESUME_SLOTS`). A
follow-up request with matching speculation mode restores the longest compatible
token prefix and invalidates any skipped descendants because KV/index storage
is shared. When full, the cache preserves the root boundary (when 2+ slots are
configured) and recycles the oldest intermediate boundary. Equal-length
retries can restore saved raw logits. Images, mode changes, cancellation
or errors can invalidate a lineage.

Use only within one trust domain since the cache is shared across requests on
that worker. The default is off. Each checkpoint uses about 30.375 MiB plus
4 bytes per context token (~34.4 MiB at 1M cap per slot, or ~103.1 MiB for the
default 3 slots). If all requested slots do not fit within the engine's
86.5 GiB wired-memory budget (after GDP prefix banks), resume is disabled with
a warning. The worker reports reused tokens through OPUS. Prefill chunk
boundaries can affect floating-point reductions.

A single decoding slot can retain multiple lineages. `DANKATTN_NC_LINEAGES`
requests two by default (1–8), with `DANKATTN_NC_SIDE_CAP=16384` for side
lineages, capped at the main capacity. Extra lineages and assistant snapshots
require sufficient wired headroom.

Run `DANKATTN_NC_RESUME=1 build/dankattn-nemochonk PACK resumecheck` for
uninterrupted versus restored logits and drafts. Run
`python3 nemochonk/check_resume.py build/dankattn-nemochonk PACK` to check
the worker protocol with reuse off and on. Set `DANKATTN_CAP` to at least 8517
for the protocol test.

Check `usage.prompt_tokens_details.cached_tokens` on chat responses. A tool
result can reuse the prompt before the last assistant reply even when the
client reformats that reply. Keep tool schemas, settings and prior history
stable. An unrelated request can still displace a lineage, including
an automatic chat title. See the [optional OpenCode plugin](../integrations/opencode/README.md).

### Documented dead ends

- **macOS 27.3 Metal 4.1 native FP4/FP8 `matmul2d` (M5 Ultra, 2026-12-17):**
  Benchmarked Apple's new multi-plane `tensor_blockwise<UE8M0, 32, 1>`
  `matmul2d` (`MXFP8 × MXFP8 → FP32` and `FP16 × MXFP4 → FP32`) directly
  against DankAttn's swizzled `mm2.metal` `mmp`/`mmpg` kernels on M5 Ultra.
  Native `matmul2d` verified exact FP32 accumulation and `UE8M0` scaling, but
  offered no compute multiplier over BF16 (~80–99 TFLOP/s ceiling) and no
  `FP8 × FP4` (`w4a8`) operand pair. DankAttn's existing `mmp`/`mmpg` already
  outperformed native `matmul2d` on dense MXFP8 FFNs (87.1 vs. 80.3 TFLOP/s)
  and realistic 40-row grouped MXFP4 MoE prefill (86.9 vs. 50.1 TFLOP/s). Kept
  the v1 swizzled pack and `mmp`/`mmpg` kernels.
