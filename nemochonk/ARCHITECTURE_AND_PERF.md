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

## Experimental shortcut overlap

Set `DANKATTN_NC_OVERLAP=1` before launch to overlap the routed branch
with GDP on Metal 4. The default is serial. During decode and target verification (1–16 rows)
the 20 GDP blocks with MoE use the schedule below. During prefill, the
same flag groups independent GDP projections, sparse Q/K/V projections,
router and latent projections, and the routed output and shared W1.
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

## Optional overlays

The MTP block concatenates normalized next-token embedding first and normalized
target hidden state second. One sparse MQA and MoE block proposes tokens
sequentially with a separate BF16 KV cache. Set `DANKATTN_MTP_DEPTH` to
1 through 4 to fix the draft length. Otherwise the default is three drafts
with a confidence check for a fourth.
Only the final shifted row goes through the draft vocabulary projection.

Lookup tries a matching trigram before MTP. With MTP enabled the earlier
continuation needs room for the configured depth before the current trigram.
The match length caps the proposal at up to 15 tokens. MTP still advances
its shifted KV and index caches on lookup hits and single-token rounds.

By default, verification of up to five input rows writes intermediate GDP
matrices and convolution rings into four additional banks (120.75 MiB on
the full pack). On a mismatch the decoder selects the bank after the last
committed input. The target KV and hidden rows are already in order. The
mismatching target sample becomes the next anchor. Longer lookup spans,
packs that would exceed the engine's wired budget, and
`DANKATTN_NC_PREFIX=0` use two-bank restore and replay for partial commits.
Run `prefixcheck` with a prompt and at least 35 rows of capacity to compare
consecutive partial commits with direct execution.

Set `DANKATTN_NC_ADAPTIVE=1` without an explicit valid `DANKATTN_MTP_DEPTH`
to let each request probe depths 1–3 and single-token decode. The controller
starts at depth 2 and scores expected committed rows per millisecond using
conditional acceptance at each reached draft position. It measures proposal,
verification and recovery time separately from sampling. An alternative
needs a 5% lead for three observations to switch. If single-token decode
wins, the next eight non-lookup rounds advance MTP caches without drafting.
Lookup uses a fixed depth-3 availability threshold and tracks its own yield
and time by match-length bucket and proposed span. The CLI reports the
actual depth histogram, lookup acceptance, prefix selections and replays.

By default the decoder tries a fourth MTP draft when all three
initial drafts have a top-1 minus top-2 logit gap of at least 3. The gap is
measured before sampling or masks. It is a heuristic, not a probability.
The MTP projection reduces both candidates on the GPU. The host checks
all three gaps together before scheduling the extra pass. Verification
still uses the target model. Five-row BF16 and MXFP8 projections use a
dedicated tile even when the gate is off.

Set `DANKATTN_NC_FOURTH_MARGIN=0` to disable the gate or choose a finite
positive threshold to tune it. Invalid values disable the gate. A valid
explicit `DANKATTN_MTP_DEPTH` overrides it. Lookup rounds, short tails
and adaptive choices below depth 3 skip the gate. Adaptive scoring charges
the extra time to depth 3 and credits each accepted fourth draft. The CLI
reports eligible rounds, fourth drafts attempted and fourth drafts accepted.
Compare decode wall time as well as acceptance when tuning the threshold.

`DANKATTN_NC_CONSTRAINED=1` opts masked requests into speculation when the
request enables it. A disallowed first draft reduces verification to the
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

## Benchmarks and provenance

TBD — populate via recipe_provenance.py --render-card after Mac Studio pack & bench

Record the pack hashes, source revision, hardware, OS, build flags, CAP, per-prompt
KL and agreement, prefill and decode rates, and accepted versus proposed drafts.

### Prompt reuse (experimental)

Set `DANKATTN_NC_RESUME=1` on the worker to retain the last text prompt in
memory. A strict token extension with matching speculation mode reuses that
boundary. Retries, branches, images and mode changes start cold. Cancellation
or errors discard the boundary. Use only within one trust domain since the
slot is shared across requests. The default is off. Allow about 30.4 MiB for
a full pack plus four bytes per context token. The worker reports reused tokens
through OPUS. Prefill chunk boundaries can affect floating point reductions.

Run `DANKATTN_NC_RESUME=1 build/dankattn-nemochonk PACK resumecheck` for
uninterrupted versus restored logits and drafts. Run
`python3 nemochonk/check_resume.py build/dankattn-nemochonk PACK` to check
the worker protocol with reuse off and on. Set DANKATTN_CAP to at least 8517
for the protocol test.

Check `usage.prompt_tokens_details.cached_tokens` on chat responses. A tool
result can reuse the prompt before the last assistant reply even when the
client reformats that reply. Keep tool schemas, settings and prior history
stable. An unrelated request can replace the slot, including an automatic
chat title. See the [optional OpenCode plugin](../integrations/opencode/README.md).
