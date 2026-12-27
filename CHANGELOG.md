# Changelog

## v2026.12.26

Changes since [`v2026.12.22`](https://github.com/Dankpaws/DankAttn/releases/tag/v2026.12.22) cover NemoChonk Prime, Qwen4 W4 and Prime, unified `dankattn.toml` configuration, and the experimental `DankAttn Lead v1.0` multi-LoRA adapter. Hy4 remains retired.

### Evergreen configuration & CLI UX

- Added optional declarative configuration via `~/.config/dankattn/dankattn.toml` (or `./dankattn.toml`) using Python stdlib `tomllib`, with strict validation, typo suggestions, and unified defaults across `dankattn run` and `dankattn serve`. Existing `.env` files and `DANKATTN_*` / `DANKATTN_NC_*` environment variables remain fully supported.
- Added `dankattn config show`, `dankattn config validate`, and lossless `dankattn config import <file.env> [--normalize-defaults] [--write]` with zero-diff launch-plan verification.
- Added a compact effective-config startup banner, allowlist-redacted `GET /v1/config`, launch-time dependency checks (`msgspec` / `fastapi`), and `dankattn cache status|prune --legacy` for safe cleanup of orphaned NemoChonk SSD v1 files.
- Published the experimental [`DankAttn Lead v1.0`](https://huggingface.co/Dankpaws/NemoChonk-Nano-95B-A7B-Preview-DankAttn-Lead) LoRA adapter (`scale=1.25`, `DECODE_ONLY=1`, MIT license) designed to pair with `DankAttn Agent v1.0` via multi-LoRA over a shared base KV/GDP prefix pool.

### NemoChonk Prime

- Added multi-adapter serving, shared prefill, prefix-aware admission and optional SSD checkpoints. See the [serving settings](nemochonk/ARCHITECTURE_AND_PERF.md#adapter-routing-and-persistent-prefixes) for defaults and opt-ins.
- Preserved request masks when a warm prompt cannot fit. Kept the next draft token specific to each branch at coalesced forks. Long requests now grow the suffix lookup index as they generate.
- Preserved prefill kernel selection when other lanes start or finish decoding. Interleaving a long prompt could previously change its greedy output.
- Routed model aliases consistently across API formats and validated adapter slots at startup. Batched verification and large prefills apply the same supported projection adapters as single-row decoding.
- Isolated prompt state by adapter and prefill mode. Version 2 SSD checkpoints validate metadata and page contents, track reads for eviction and recover after incomplete reads. Older files stay on disk. The first use after upgrading starts cold.
- Bound shared SSD pages to their saved KV contents so a warm continuation cannot overwrite a different prefill of the same tokens. Target-only checkpoints omit unused draft data.

### Qwen4 and shared serving

- Preserved each lane's native sample through delayed masks, forced spans and DFlash2 rounds that transition to a restricted grammar.
- Preserved exact integer seeds and decimal schema limits. Thousand Minds and native verification now use the same precise JSON validation. Corrected split UTF-8 and multi-token numbers in Minds frontiers, JSON vote grouping and fractional portfolio comparisons.
- Included the attention split policy in prefix cache identity. Existing snapshots may miss once. Fixed plain MTP inputs across prefill boundaries. A zero extension size disables extension.
- Kept schema expansion budgets local to a choice while sharing token probes. Distinguished vocabularies with different split-byte mappings. Fixed UTF-8 tool arguments, string coercion and loss of numeric precision.
- Reused property-name rules across token probes and applied them to split UTF-8 keys. Qwen4 now accepts a byte token that finishes a JSON argument and starts the closing delimiter.
- Prevented spurious pattern timeouts during concurrent validation while keeping the 10 ms search limit.
- Reused successful schema checks across repeated tool lists and skipped empty tool validation on Qwen4. Each request builds only the response validators it will use. Cache keys distinguish supplementary characters from explicit surrogate pairs.
- Rejected unpaired surrogates, malformed text parts and invalid forced tool selections before tokenization.
- Cancelled disconnected requests during silent prefill and streaming. Legacy completions reject prompts that leave no generation room before starting a stream.
- Enforced the same [JSON request depth limit](docs/api.md#request-limits) of 256 nested objects and arrays across supported Python versions. The HTTP front end uses `msgspec` for fast decoding and preserves exact decimal values. The installer includes it. For a manual checkout, run `sh tools/setup_venv.sh` before serving.

### Tests and experimental tooling

- Fixed the W4 sweep on Python 3.11 and checked the OpenChamber adapter's recovery after deeply nested input on both older and newer JSON parsers. CPU CI now tests the same OpenCV version that ships with the server.
- Expanded CPU coverage for admission, checkpoint restore, adapters, delayed controls and pager retries. Added Metal regressions for adapter routing and constrained sampling.
- Updated the experimental [retention benchmarks](bench/retention/README.md), including capsule builds, vocabulary requirements and independent speculative comparisons. PF4 verification rejects missing writes and non-finite results.

## v2026.12.22

[Changes since `v2026.12.20`](https://github.com/Dankpaws/DankAttn/compare/v2026.12.20...v2026.12.22) include NemoChonk drafting and kernel improvements, experimental startup-loaded LoRA support and the vision preprocessing dependency.

## v2026.12.20

[Changes since `v2026.12.18` (`c2915c6`)](https://github.com/Dankpaws/DankAttn/compare/v2026.12.18...c9cf72a) cover PRs #116–#124 and #126.

#### Lineup changes
- **NemoChonk Prime (`nemochonk`) promoted to supported:** exits experimental status and replaces Hy4-flash in the active lineup (`Dankpaws/NemoChonk-Nano-95B-A7B-Preview-DankAttn-Prime`).
- **Hy4-flash (`hy4`, `hy4-v3`) retired:** will no longer be supported going forward. Existing CLI names and historical results remain for reference.

#### NemoChonk Prime

- `dankattn pull nemochonk` now selects [Dankpaws/NemoChonk-Nano-95B-A7B-Preview-DankAttn-Prime](https://huggingface.co/Dankpaws/NemoChonk-Nano-95B-A7B-Preview-DankAttn-Prime).
- Lanes draw from a shared KV pool in 256-token pages. Radix checkpoints share pages by copy-on-write, deduplicate successive checkpoints within each conversation lineage and retain useful branch points for sibling requests.
- The server selects up to eight lanes based on memory headroom and reserves space for prompts and verification as requests progress. Explicit lane settings still take precedence. The scheduler interleaves decode with shortest remaining prefill first (SRPF) slices and gives waiting prompts priority after four missed slices.
- Enabled bit-exact decode and prefill optimizations including pipelined MXFP8 lookups, single-row W8 projections, pipelined W8 prefill and fused dense prefill. MPP index scoring remains opt-in (`DANKATTN_NC_INDEX_MPP=0` by default).
- Added a [streaming benchmark](bench/nc_concurrent.md) for concurrent agents, with optional queue, token and speculative verification timings.

#### Tooling and correctness

- `qwen4/ref/calibrate.py` and the text-only f32 reference `qwen4/ref/golden.py` it runs are now public, so the importance statistics (`calib-2048.pt`) that `convert/pack.py` reads can be regenerated for a new checkpoint. The script's docstring gives the exact file list and settings behind the shipped Qwen4 statistics. `golden.py` is also the text oracle `golden_vl.py` already expected beside it. Validated on Qwen4-35B-A3B only.
- [Deep Audit, passes 1 and 2 (#124)](https://github.com/Dankpaws/DankAttn/pull/124) added revision and digest checks, automatic rebuilds, incomplete-setup recovery and a failing `doctor` exit status for unhealthy setups. Pulls validate staged packs before atomic installation. Publication locks coordinate pack and sidecar writers.
- Fixed sampler parity for duplicate allowed IDs in Thousand Minds, masked top-k ties, top-p histogram carries and speculative stop and penalty accounting. Stalled control messages no longer block sibling lanes.
- Kept unmasked CPU logit scans branch-light on finite rows ([#126](https://github.com/Dankpaws/DankAttn/pull/126)), restoring `T=1` decode throughput without weakening `NaN`/`±inf` handling. NC1 overnight on M5 Ultra (`6e7abb5`, 2,305 requests, 440/440 exact): `spec-on` **168.53 tok/s** (+2.3% vs `v2026.12.18`), `spec-off` **129.72 tok/s** (+4.3%), prefill **+10.1% to +13.4%**.
- Fixed cancellation and disconnect cleanup, strict schema enforcement, reasoning logprobs and Responses item boundaries. OpenChamber recovers stdio framing and interrupts cancelled turns.
- Hardened conversion and overlay validation, preserved GDP overlays during MX scale stripping and expanded CPU regression coverage.

**Known issue.** Qwen4 serving remains disabled by default on M4 Max due to [routed-MoE prefill nondeterminism (#11)](https://github.com/Dankpaws/DankAttn/issues/11).

## v2026.12.17.1

### NemoChonk Wave 3 performance, precision, and speculative decoding (#92)

- **Metal 4 kernel & precision improvements:** Upgraded NemoChonk prefill, decode, and 5-row verification kernels (2,048-row prefill chunks with bounded DSA score storage) and kept MXFP4/MXFP8 projection accumulators, selected BF16 projections, and residual streams in FP32 so all four FP32 reference fixtures pass below the BF16 KL ceiling without changing the v1 pack format.
- **GPU-gated 4th MTP draft (default-on):** The GPU checks all three initial MTP logit margins against `DANKATTN_NC_FOURTH_MARGIN` (default `3.0`; set `0` to disable, or set `DANKATTN_MTP_DEPTH=1..4` to fix depth) and gates the 4th draft directly via indirect dispatch without a mid-draft host sync.
- **Variable-length suffix lookup (3–32 tokens):** Request-local suffix lookup matches 3–32 tokens with frequency-ranked continuations and proposes up to 15 tokens before falling back to MTP.
- **Zero-recompute GDP rollback (default-on):** Specialized `Tape=false` GDP ogate (`M <= 5`) uses 4 prefix banks for `keep=1..4`, and `Tape=true` (`M > 5`) records a compact 11-row GDP update tape (~23.75 MiB in borrowed scratch) for `keep=5..15`. Set `DANKATTN_NC_PREFIX=0` to use two-bank restore-and-replay.
- **Opt-in performance & serving flags:** `DANKATTN_NC_OVERLAP=1` (GDP + DSA shortcut MoE overlap), `DANKATTN_NC_ADAPTIVE=1` (request-local adaptive MTP depth + AR cooldown), `DANKATTN_NC_CONSTRAINED=1` (speculative decoding for `json_object`/`json_schema` requests), and `DANKATTN_NC_RESUME=1` with `DANKATTN_NC_RESUME_SLOTS=1..4` (default `3`, multi-boundary in-memory text-prompt checkpoint cache along the active lineage). See [opt-in flags & architecture](nemochonk/ARCHITECTURE_AND_PERF.md#environment-variables-and-opt-in-flags) and the [optional OpenCode title plugin](integrations/opencode/README.md).
- **Documented dead end:** Benchmarked macOS 27.3 Metal 4.1 native multi-plane FP4/FP8 `matmul2d` on M5 Ultra; existing swizzled `mmp`/`mmpg` kernels outperformed native `matmul2d` on dense MXFP8 FFNs and 40-row grouped MXFP4 MoE prefill, so the v1 pack layout is retained.
- **Verified M5 Ultra (96 GB, CAP=1M, `eb2d924`) numbers (median of 3 runs vs. Day-0 `v2026.12.17`):**
  - `long_3k` prefill (3,072 tokens): **4,592.2 tok/s** serial / **4,652.2 tok/s** `OVERLAP=1` (up from 2,555.9 tok/s — **1.82×**)
  - `raw_code` 128-token AR decode: **87.06 tok/s** serial / **95.43 tok/s** `OVERLAP=1` (up from 53.0 tok/s — **1.80×**)
  - `chat_primes` 128-token spec decode (default GPU-gated 4th draft): **155.92 tok/s** serial / **165.83 tok/s** `OVERLAP=1` (up from 90.5 tok/s — **1.83×**; fixed depth-3 `164.10 tok/s`, adaptive `157.02 tok/s`, 0 replays, exact token parity across all modes)
  - `long_3k` 64-token decode: **81.79 tok/s** AR serial / **90.76 tok/s** AR `OVERLAP=1` / **104.81 tok/s** spec `OVERLAP=1`
  - Prompt resume (`DANKATTN_NC_RESUME=1`, `check_resume.py`): 8,192-token follow-up prefill **111 ms** vs. 1,710 ms cold; 8,467-token follow-up **14 ms** vs. 1,808 ms cold
  - Precision & correctness: `raw_paris` / `raw_code` / `chat_primes` / `long_3k` FP32 KL **2.29e-3 / 3.99e-3 / 8.46e-3 / 3.79e-2** (all below BF16 ceiling, 100% top-1 on scored rows, 99.54% across all 3,072 `long_3k` rows); `prefixcheck` (`keep=1..4` banks + `keep=5..15` compact GDP tape, serial & `OVERLAP=1`) **PASS**; `resumecheck` (10/10) **PASS**.

## v2026.12.17

- **Experimental Day-0 support for NemoChonk-Nano-95B-A7B-Preview (`nemochonk`):** Native Metal 4 engine (`build/dankattn-nemochonk`, port `:8345`) for `mistralai/NemoChonk-Nano-95B-A7B-Preview` (95B total / 7B active, 40 blocks: 32 Gated DeltaProduct + 8 DSA sparse-MQA with per-layer FP8 top-2048 indexers, 3-stream wide residuals, 512-expert top-10 latent MoE, depth-3 MTP speculative drafter, and Pixtral ViT vision overlay).
- **Day-0 Hugging Face pack:** In `v2026.12.17`, `dankattn pull nemochonk` downloaded `Dankpaws/NemoChonk-Nano-95B-A7B-Preview-DankAttn` (native MXFP4 routed experts, MXFP8 projections, BF16 recurrent/vision weights; Day-0 layout with potential pack refinements and full protocol v0.4 benchmarks to follow).
- **Lineup note:** NemoChonk is being evaluated as a potential replacement for Hy4-Flash; if promoted, Hy4-Flash will move to legacy mode.
- **Verified M5 Ultra (96 GB) Day-0 numbers:** 3K prefill **2,555.9 tok/s**, plain AR decode **53.0 tok/s**, MTP depth-3 speculative decode **90.5 tok/s** (79.5% acceptance), `vtest`/`pfcheck` **`0.000e+00`**, and `raw_code` / `chat_primes` / `long_3k` KL **3.25e-3 / 5.33e-3 / 2.54e-2** (100% top-1 on scored rows vs FP32 golden).
- **Updater & Python environment:** `update.sh` and `dankattn update` now recognize and rebuild `nemochonk`; `tiktoken` (and `regex`) are added to `requirements.txt` and `requirements.lock` so Tekken v15 works out of the box after updating.

## v2026.12.16

- [Release notes](docs/rc1-release-notes.md) cover Thousand Minds, native tools, long conversations and client migration.
- Native max mode allows up to 8,192 tokens per candidate. The OpenChamber adapter can refresh an empty tool list when native service returns.

- Eligible Qwen4 pools now allocate worker KV as requests arrive. A 1M slot on Prime can still lend capacity to three 249,856-token workers. Set `DANKATTN_LAZY_KV=0` to restore eager allocation. [Measurement details](docs/benchmarks/qwen4-rc1.md)

- Qwen4 root-model startup refuses GPUs that report incompatible BF16 or INT8 cooperative matrix layouts instead of continuing to inference.
- Prime can keep a long chat warm when workers arrive during a reply, including chats that started from a shared prefix. Returning turns get earlier prefill time while other clients decode.
- Qwen4 can [continue a reasoning-only chat turn](docs/api.md#a-qwen4-turn-that-ends-during-reasoning) once within its original token limit. A repeated empty stop reports `empty_response` in JSON and streaming clients.
- [Active support](docs/support.md) now covers Qwen4-35B-A3B Prime, Qwen4-35B-A3B W4 and Hy4-flash v4. The original Qwen4 W8, Inkling-2-Mini and ERNIE-5.5-Flash-Preview are legacy. The CLI keeps their names, labels them in `models` and `doctor`, and warns when you select one. No installed pack is replaced.
- The Studio workflow defaults to the active packs. Shared matrix checks still run without legacy weights. Select `all` for Inkling and ERNIE checks.
- Flat function tools in `/v1/responses` now forward `"strict": true` to the Qwen4 tool grammar, just like nested Chat Completions tools.
- Qwen4 constrained tool calls no longer scan the whole vocabulary for each parameter-name token of a non-strict tool. The grammar mask now takes about 1 ms instead of about 0.4 s and allows the same tokens.
- Qwen4 tool calls return a boolean parameter written as Python `True` or `False` as a JSON boolean instead of the string `"True"` or `"False"`. Only parameters whose schema type is boolean change.
- `tools/w4_sweep.py` measures what W4 costs per dense group of a Qwen4 pack. It writes a copy with one group requantized from W8 to W4 g64, runs the engine's `nll` on it and reports the delta against the unchanged pack. The source pack is not modified.
- `/v1/messages` now passes a tool's `"strict": true` on to the Qwen4 tool grammar, so strict Anthropic tools are constrained like strict OpenAI tools. Qwen4 no longer renders `strict` into the prompt's tool definitions: a strict tool now gets the same prompt tokens as the same tool without it. The prompt also omits an explicit `"strict": false`. Tools that omit the flag keep their original prompt tokens.

## v2026.12.13

- Qwen4 overlaps independent decode work, batches DFlash2 verification and lane updates, and reuses pooled prefixes. The release keeps the original pack precision.

- On M5 Ultra, Qwen4 Prime pools can reuse spare space in the main cache for up to three long worker conversations. Larger prompts can still use the full context after the workers finish. [Limits and rollback](docs/qwen4-prefill-lanes.md#long-conversations)
- `dankattn run hy4-v3 --pull` and `serve hy4-v3 --pull` now download and repair v3 in the v3 directory. `hy4` still selects v4.
- Fix a Python 3.11 syntax error in `convert/pack.py` when formatting the Qwen4 precision description.
- Qwen4 plain-text chat responses now preserve indentation and trailing whitespace in JSON, matching the streamed text.
- `dankattn doctor` now reports missing or truncated model shards. Retry an interrupted download with `dankattn pull <model>`. The CLI checks the main manifest and declared tensor ranges before reporting a pack ready.
- Release updates now keep downloaded models, protect local commits when switching branches and report Python setup failures. If an older updater stops after a model download, [rerun the installer from outside the checkout](docs/install.md#recovering-an-older-release-install).
- Fix missing output rows in the shared split-K Metal kernel. This corrects ERNIE-5.5 replies and also affects non-default Inkling configurations. ERNIE skips older disk snapshots on the first run and rebuilds them as needed.
- Qwen4 enables SSD prefix caching by default for text conversations from 4,096 processed tokens. Set `DANKATTN_PCACHE=0` before launch to opt out. [Storage and cleanup](docs/install.md#ssd-prefix-cache-storage) covers the 40 GB budget and how to delete saved conversation data.
- SSD caches use private, single-writer directories. Qwen4 v3 validates the pack and configuration, checks snapshot integrity and shares a disk budget across packs. Existing snapshots stay on disk and start cold. See [migration and cleanup](docs/install.md#ssd-prefix-cache-storage).
- Inkling 2 Mini shares global KV reads across eligible verification rows on M5 Ultra with KV8 at 65,536 tokens and above. See [paired verification](docs/inkling-verify.md).
- Qwen4 batches eligible DFlash2 drafts and sparse lane indexing on M5 Ultra, and compacts long-prompt selection on M5 and M5 Ultra. Interleaved prompts preserve the natural prefill tile arithmetic, which can correct replies that differed from solo. See [controls and tests](docs/qwen4-prefill-lanes.md).
- Prime can reuse an idle lane's matching text when the [first image](docs/qwen4-prefill-lanes.md#first-image-after-text) moves a chat to the main slot. Changing the pixels of an image with the same dimensions still invalidates its cached rows.
- Qwen4 now applies `min_p` in native sampling and honors `top_k` above 64 through the full sampler. Requesting logprobs alone reports the native sample. These fixes can change seeded replies compared with older versions.
- Qwen4 pool and grouped requests can share a forward pass with grammar masks, logprobs and penalties. Forced grammar spans preserve outstanding rows.
- Qwen4 bounds n-gram history, skips unused prefill projections and specializes the hyper-connection kernel for the loaded model. See the [Studio measurements](docs/benchmarks/qwen4-engine.md).

## v2026.12.10

### Prime: a new Qwen4-35B-A3B pack (`qwen4-35b-prime`, #19, #26, #27, #28)
- **Prime** (`Dankpaws/Qwen4-35B-A3B-DankAttn-Prime`): routed experts W8-g64, GDN and attention input projections W8, every other dense weight FP16, an 8-bit PLE n-gram table. Wikitext-2 vs the f32 reference: KL `0.0171` / top-1 `95.2%` on the served path (W4: `0.0863` / `88.9%`). Protocol v0.3 on the M5 Ultra: spec off `108.75` / on `218.34 tok/s`, exact `110/110` at `T=0` and `T=1.0`. ~39.2 GB mapped weights: 1M context on 96 GB Macs; the CLI sizes 64 GB Macs to 128K (not yet tested on a 64 GB Mac). `dankattn pull qwen4-35b-prime`.
- **Compared with other 8-bit Qwen4 builds** on the same Mac: closest to full precision (KL `0.022` vs `0.037` for oMLX's oQ8e and mlx-serve's 8-bit), within 3% of the fastest with speculation, slower without (`109` vs `179` / `144 tok/s`). [docs/benchmarks/qwen4-8bit-comparison.md](docs/benchmarks/qwen4-8bit-comparison.md) (#29).
- **FP16 precision path (#19):** FP16 dense weights (`WBITS=16`), FP16 activations into `matmul2d`, and the PLE table read as exact BF16 in place from the checkpoint. BF16 packs compile the same code as before.
- **Pack `requires`:** `act_fp16`, `w16`, `ngram_bf16`, `ngram_q8`, `ngram_inline`. An engine that lacks one now refuses the pack at load (`fatal: pack requires '…'`) instead of serving garbage.
- **Per-group dense precision (`DENSE_BITS_MAP`, #27):** e.g. `gdn.in=8,attn.in=8`. Without a map the packer's output is byte-identical to before.
- **8-bit PLE table (`tools/ngram_pack.py --bits=8 [--inline]`, #27):** `21.5 GiB` against `41 GB` for BF16, decoded bit-exactly and checked against an independent Python oracle.
- **Exact `lm_head` pruning for 16-bit heads (#26, `DANKATTN_LM_PRUNE`, default on):** a W8 shadow head and a per-row error bound pick the only tokens that can reach the sampler's top K; those are recomputed exactly. Same tokens bit for bit, `+4.3%` / `+4.9%` spec tok/s (`T=1` / greedy) on fp16d. `=0` off, `=2` checks every bound on the GPU.
- `DANKATTN_ACT_FP16` removed (#28); the manifest's `act_dtype` is the switch.

### Cold PLE table fetch (Qwen4, `engine/ngram.mm`)
The PLE n-gram table is read from the SSD by page faults at hashed offsets, ~16 rows per prompt token. macOS
serializes part of every fault on the file it hits, so concurrent faults on one file stop scaling and then collapse:
the published W4 pack keeps its whole table in one 12.8 GB `ngram.bin`, and a cold 8K-token prefill spent ~7 s of wall
time in the fetch while burning ~60 s of kernel CPU across the cores. Measured on the M5 Ultra (2026-12-09) against the
previous fetch code (`9806e18`), table evicted before each run:
- **Cold prefill, prefill wall time:** W4 8K **7.7 → 2.3 s**, 71K **15.9 → 9.8 s**;
  fp16d (BF16 table read in place from 11 checkpoint shards) 8K **2.7 → 1.7 s**, 71K **13.0–14.8 → 10.9 s**.
- **Other work on a fully loaded machine** (30 busy threads beside a cold W4 8K fetch) keeps 89–90% of its
  throughput instead of 63%, five times less work lost. With idle cores to spare there is no difference.
- **Unchanged:** decode (host time per round 0.29–0.32 ms before and after), warm fetches, bytes read from disk, and
  a cold prompt prefilled in chunks while lanes decode (W4 same; fp16d ~7% faster).
- How: `MADV_RANDOM` on the table mappings; no `MADV_WILLNEED` advice at prefill scale (kept, adaptive, for
  decode-sized fetches, where it starts the reads together); prefill-sized cold fetches run on 8 threads per table
  file (prefill fetches two chunks at once). Bit-exact: same rows, gate score hash unchanged. Switches:
  `DANKATTN_NG_MADV=0`, `DANKATTN_NG_WILLNEED=0|1|2`, `DANKATTN_NG_THREADS=n`.
- **One file per shard (`tools/ngram_pack.py`, new `tools/ngram_split.py`):** the converter now writes
  `ngram-000.bin` … one per shard (`--one-file` keeps the old layout), and `ngram_split.py` splits an existing
  `ngram.bin` byte for byte. Split, the fault collapse is gone entirely and a cold W4 8K prefill drops a further
  2.3 → 1.65 s. **Not in effect for the published W4 pack until it is rebuilt or split**; the converter's output was
  checked byte-identical (128/128 files) to a split of the shipped table.
- New bench tools: `bench/ngfetch.mm` (fetch timing + row hash), `bench/evict.mm` (drop one file from the page
  cache; `-n` reports residency), `bench/cpuvictim.mm`, `bench/lanes_cold.py`.

### Matmul split table for FP16 dense packs (`engine/model.mm`)
`pick_split` matched table rows on the weight group size, and FP16 dense tensors carry `gs=32`, so on
`pack-fp16d-w8g64` every dense matmul took the generic split. Rows for those shapes, swept on that pack: decode step
**−3.6% / −3.9% / −2.7%** at 1/4/8 rows (ctx 256), −2.2% / −1.4% at 1/5 rows (ctx 8K). Changes rounding order on
FP16 packs only (wikitext KL vs f32 0.01994 → 0.01992, paired CI ±0.0009); W4/W8 packs untouched (gate hash unchanged).

### Kernel passes (#10)
Fewer barriers in chunked GDN prefill (`gdn_chunk_wy` 63 → 2), int8 quantization fused into `hc_pre`, BF16 prefill intermediates, a 4-row shared-memory prefill attention kernel, deeper int8 `mmp`/`mmpg` K tiles, zero-atomic `sgs=8` decode matmuls, halved `mm2` threadgroup memory at `M ≤ 8`, per-lane register top-k in `moe_route`. W4 spot checks: prefill `M=4096` `~8.7K → ~10K tok/s`, 8-row verify `~10%` faster. **Output changes on W4** (summation order, BF16 intermediates): wikitext KL decode path `0.0986 → 0.0980`, served path `0.0835 → 0.0869`, neither distinguishable from zero per chunk; score hash `c0d5d1fc → 709d3d3b`. Kill switches: `DANKATTN_HC_Q8=0`, `DANKATTN_HN_BF16=0`, `DANKATTN_YD_BF16=0`, `DANKATTN_ATTN_PF4TG=0`.

### Lane prefill chunk (#25, `DANKATTN_PF_DEC_CHUNK`)
Qwen4 lanes prefill in chunks of 2048 (1024 at 2+ decoders) instead of 256: TTFT for a ~20K-token prompt while 3 streams decode `15.3–18.0 → 4.1–4.7 s`, and those streams lose `2.5–3.3×` fewer tokens. Other engines keep 256.

### Front end, CLI and API (#8)
- Qwen4 tool calls: an empty `<parameter=…>` (LF or CRLF) parses. JSON Schema: top-level numbers complete correctly, `allOf` merges, `const` narrows the type, lone UTF-16 surrogates are rejected. `/metrics` label values escaped; burst-editing counters exported.
- `dankattn` CLI and the router know `qwen4-35b-prime` (aliases `qwen4-prime`, `prime`; router port 18356).

### Tests, CI and docs (#9, #16, #18, #20, #22)
- Score gate only compares or blesses a successful run (#18, thanks @chriskzy). `prof` no longer reads past a short ids file (timings on `bench/code_low.bin` before #26 are void). `spec` prints whole-stream hashes. New: `pftest [chunk C]`.
- `docs/REVIEW.md`, CODEOWNERS, area labels, a hardware table that lists only what was checked, actions pinned to commit SHAs, issue forms, `SECURITY.md`, Dependabot; `studio-gate` gates a PR's merge commit.
- Docs: Python 3.11+ prerequisite, the default base URL, Fast edits, `docs/api.md`.

### Verification (protocol v0.3, Apple M5 Ultra 96 GB)
- Prime and fp16d-v2 at `94e0349` (#27's head; same `engine/`, `convert/`, `tools/` as this tag apart from #28's switch removal): Prime `108.75 / 218.34`, fp16d-v2 `99.08 / 201.82 tok/s`, both `110/110` exact at `T=0` and `T=1.0`.
- W4 (`pack-w4g64-cal-dh`) on this tag (`3ad8cb7`): spec off `124.39` / on **`261.62 tok/s`** (v2026.12.08: `126.28 / 245.44`), `2.84` tokens per verify, exact `110/110` at `T=0` and `T=1.0`, 8 streams `227.4 tok/s`, 100K prefill `8,518 tok/s`.
- Studio gate on every merged PR; `main` after each merge is exactly the gated tree.

## v2026.12.08

### Cross-Engine Feature Parity & Engine Unification Pass 1 (PR #6)
The main goal of Pass 1 is **feature parity across all four Metal 4 engines without maintaining four diverging stacks**: features built once in `engine/core/` and `server/` now ship across `qwen4`, `hy4`, `inkling2`, and `ernie55` with zero runtime overhead.
- **Cross-engine feature parity (Hy4, Inkling-2-Mini, ERNIE-5.5):**
  - **Burst Speculative Editing (`prediction`):** wired to Hy4, Inkling-2-Mini, and ERNIE-5.5 via `engine/core/burst_edit.h` (previously Qwen4-only).
  - **2D Multi-Hole Infill & Parallel Codegen (`/v1/infill`, `/v1/parallel`):** wired to Hy4, Inkling-2-Mini, and ERNIE-5.5, and proxied through `server/router.py`.
  - **Generalized constrained tool-call grammar (`server/tool_grammar.py`):** added for Hy4 and ERNIE-5.5, with unit tests in `tests/test_tool_grammar.py`.
  - **Unified `n > 1` completions, `SamLookup` (`DANKATTN_SAM`), `LoopGuard` (`DANKATTN_LOOP_GUARD`), and `DANKATTN_*` config:** consolidated across engines with automatic fallback to legacy `HY4_*`/`INK_*`/`E5_*` env vars.
- **Unified core engine shell (`engine/core/`):** consolidated duplicated runtime, config, CLI, speculation, and serving-loop plumbing into zero-overhead header-only C++20 templates (`CommonConfig`, `cli::run_score`, `MoECostModel`, `run_exact_spec_round`, `scheduler.h`, `pack.h` overlays); see `assets/dankattn-arch-v2026-12-08.png`.
- **Qwen4 wins built on the unified core:**
  - **Non-blocking concurrent pool & cooperative round-yield:** adaptive chunked prefill (`DANKATTN_PF_DEC_CHUNK`, default 256) on Qwen4 pool lanes + slot-0 round yield cuts concurrent arrival TTFT from `804 ms` to `30 ms` (**26.8× faster**) with bounded ITL; pool lanes now also support constrained decoding, logprobs, and penalties (`EXACT_FLAGS`).
  - **Opt-in async SSD prefix cache (`DANKATTN_PCACHE=<dir>`):** bit-exact KV8 prefix caching for Qwen4 (`pcachetest`: 4K save `15.2 ms` / load `7.9 ms`, 7.6K save `21.2 ms` / load `10.6 ms`) and non-blocking async save/load across Qwen4 and ERNIE-5.5.
  - **Metal `[[function_constant]]` support (`engine/mtl.h`, `mm2.metal`):** cuts Qwen4 `k_mm_sm` `MTLLibrary` compiles from 6 to 2.
- **Bit-exact shader, protocol & hardening fixes:**
  - Shared `engine/kernels/common.metal` and unified `sampling.metal` deduplicating 10+ `.metal` shaders (`+137 / -271`).
  - `engine/core/proto.h`: defensive wire-length bounds before `std::vector::resize()`; `convert/manifest.py` unified manifest normalizer + non-mutating sidecar overlays; `engine/core/pack.h` overlay helper.
  - Hardening: locked `pc_mu` in `AsyncCache::best()` (fixing data race with `save_th`), `mtl4.h` fail-fast baked-table / `MAX_CBS` guards, dropped late `OPMK`/`OPFF`/`OPSM` frames for unknown `rid`s, restored `stop`/`min_p`/`stream_usage_mode` in Qwen4 `parse_chat_params()`, and gated `GpuSampler` to masked/logprob rows (`b5ee649`) to fix an extra GPU sync regression on plain ERNIE-5.5 decode.

### Bugfixes & Updating
- **Fixed `df2_gpu_acc` buffer sizing for `MAXM > 28` (`engine/model.mm`, PR #5):** sized to `max(128, (4 + MAXM) * 4)` (no change for default `MAXM=16`).
- **Fixed user updates on release-tag installs (`update.sh`, `install.sh`, `bin/dankattn`):** `install.sh` clones the latest `v*` release tag in detached HEAD (`--single-branch`), which caused `git pull --ff-only` in both `dankattn update` and re-running `install.sh` to fail or skip updating. Both now detect detached-HEAD tag installs and advance cleanly to the latest `v*` release tag, support `--main` and `--ref <tag|branch>`, and refuse to overwrite dirty working trees.

### Post-Refactor Verification (Protocol v0.3, Apple M5 Ultra 96 GB, `b056739`)
Full protocol v0.3 runs across all four engines to verify zero-overhead unification and bit-exactness after the refactor:
- **Qwen4-35B-A3B W4 (`pack-w4g64-cal-dh`, DFlash2):** spec-off `126.28` / spec-on **`245.44 tok/s`** (was `123.75 / 237.79` on `v2026.12.05`), exact `110/110` at `T=0` and `T=1.0`.
- **Inkling-2-Mini W8 (`pack-inkling2-mini-w8`, DFlash2):** spec-off `95.66` / spec-on **`170.89 tok/s`** (was `93.22 / 167.51` on `v2026.12.01`), exact `110/110` at `T=0` and `T=1.0`.
- **Hy4-flash (`pack-dfly2b6`, DFly2-B6):** spec-off `55.73` / spec-on **`96.63 tok/s`** (vs `55.44 / 99.2` on `d4e4657`), exact `110/110` at `T=0` and `T=0.9`.
- **ERNIE-5.5-Flash-Preview:** the `b056739` verification run caught a plain-decode regression (`44.37 / 50.76 tok/s`) from unconditional `GpuSampler` sync; fixed in `b5ee649` (included in this release). Full post-fix ERNIE benchmarks will be re-run and updated on `bench.dankpaws.com` as compute becomes available.

## v2026.12.06.1

### Burst Speculative Editing & 2D Parallel Fixes
- **Idle-server `/v1/infill` and `/v1/parallel` refusal fixed (`engine/core/scheduler.h`, PR #3):** set `Request::arrived` after `proto::read_packet()` completes instead of before blocking on `stdin`, preventing group requests from being immediately refused as stale after >60 s of server idle (`DANKATTN_GROUP_WAIT_S`).
- **Deterministic per-request `hist_rate` reset (`engine/core/burst_edit.h`, PR #4):** `BurstEdit::reset_request()` now resets `hist_rate` alongside `pred_rate`, eliminating cross-request acceptance-rate leakage that caused run-to-run variance on identical greedy requests.
- **Working-set EMA gate for `speculate_buffers` (`engine/core/burst_edit.h`, `engine/step.inc`, `engine/serve.inc`, PR #4):** distinguishes multi-buffer `speculate_buffers` (`flags & 1024`) from single-file OpenAI `prediction` and feeds `on_burst_result()` into per-bucket acceptance EMA gating, eliminating regressions on high-divergence tasks while keeping `DANKATTN_SLOT_PROTECT_S` intact.
- **Frontend LRU token cache & burst telemetry (`engine/core/proto.h`, `server/engine_frontend.py`, `server/dankattn_server.py`, PR #4):** caches tokenized prediction buffers (`blake2b` 128-entry LRU) and exposes `burst_tokens`, `burst_chunks`, and `burst_rollbacks` in `usage["dankattn"]` via backward-compatible `BURST_STATS` (`0xFFFFFFF8`).
- **Automated CI & Studio Gate (`tests/ci_cpu.sh`, `.github/workflows/{ci-cpu,studio-gate}.yml`, `tests/test_burst_edit.cpp`):** adds CPU test suite, on-demand Mac Studio hardware gate, and regression tests for `hist_rate` reset and working-set EMA backoff.

## v2026.12.06

### Burst Speculative Editing & 2D Parallel Codegen (Qwen4)
- **Burst Speculative Editing (`engine/core/burst_edit.h`, OpenAI `prediction`):** flat zero-allocation n-gram index + forward-cursor re-locking + AIMD burst controller for code rewrites and multi-hunk edits, supporting both explicit per-request `prediction` buffers (including multiple sentinel-separated buffers and JSON-escaped views under `response_format`) and conversation-history continuations. Every proposed token is verified exactly by the target; unit-tested in `tests/test_burst_edit.cpp`.
- **2D Multi-Hole Infill & 4-Lane Parallel Codegen (`server/parallel_2d.py`):**
  - `POST /v1/infill`: in-place multi-hole code surgery (`[[EDIT:id]]` / `[[MASK:id]]` markers), prefills the shared file once on Lane 0, forks KV + GDN state to Lanes 1..K-1, decodes all holes simultaneously in lockstep with group MTP speculation (`DANKATTN_GROUP_SPEC=0` disables), streams over a 2D multi-cursor SSE protocol, and stitches cleanly back into the file with indentation normalization.
  - `POST /v1/parallel`: parallel multi-region / multi-file generation (explicit `regions` or Auto-Skeleton mode: fast 1-lane JSON contract → K parallel forked writers).
  - Companion CLI & visualizer: `tools/dankattn_parallel.py` and `tools/watch_2d.py`. `/v1/models` reports `capabilities.parallel_2d: true`.

### Qwen4 vision
- **Images for Qwen4-35B-A3B, native in the engine.** The checkpoint's Qwen3-VL tower runs on the M5 tensor units (`engine/kernels/qwen_vit.metal`: 27 blocks, head dim 72 zero-padded to 96, bidirectional FlashAttention in bf16 with f32 softmax). `convert/pack_vision.py` packs it as a **standalone W8-g64 sub-pack** (`<pack>/vision`, 471 MB) shipped inside the published packs (or linked with one symlink across local text packs); `DANKATTN_VISION=0` skips it. Without a sub-pack, text packs and image requests behave exactly as before.
- **Positions follow HF `get_rope_index`:** interleaved MRoPE `[11, 11, 10]` (`set_rope`, `lanes_tables`), image token `i` of a span at text position `s` at `(s, s + i / wm, s + i % wm)`, text after it continuing at `s + max(hm, wm)`; the QSA block keys take their first token's 3D position. Text-only conversations keep the 1D path bit for bit.
- **Images on the slot path:** the front end keeps image parts when the pack has a tower (`Qwen4Prompt.encode_with_messages(keep_vision=True)`), preprocesses with transformers' qwen2_vl `smart_resize` (multiple of 32, 65,536 px minimum, `DANKATTN_QWEN_MAX_PIXELS` default 2,097,152, `detail: "low"` capped at 512×512 via `DANKATTN_QWEN_LOW_MAX_PIXELS`, total image tokens capped by `DANKATTN_QWEN_MAX_TOTAL_TOKENS` default 16,384), applies EXIF orientation and white-background compositing for RGBA/palette transparency, expands each `<|image_pad|>` to its token run, and sends bf16 patches. The engine encodes each image once on GPU (duplicating still-frame temporal slices directly in `qvit_to_frag_still`), splices embeddings in at `embed_vis`, and keeps pixels out of checkpoints; multi-slot prefix selection and cache reuse compare image hashes so same-size different images never collide, and GPU OOMs return a request error instead of aborting the server. Lanes and fanout groups take text only; images run on the conversation slot.
- **Full API & protocol parity:** Anthropic `/v1/messages` translates `type: "image"` (`base64` and `url`) in both user messages and `tool_result` blocks; tool-result reordering stays aligned with image extraction; `/tokenize` and `/v1/messages/count_tokens` report expanded image token counts; unsupported video parts return a clear 400 error.
- New: `dankattn <vision dir> vtower <golden.bin>` checks the tower alone (including bit-exact `still_frame` parity) against `qwen4/ref/vision_golden.py`; `tests/test_qwen4_vision.py` covers preprocessing, tool-result reordering, video rejection, and Anthropic image translation; `DANKATTN_VIT_PROF=1` prints per-op tower times; `/v1/models` reports `capabilities.vision`; `dankattn_server.py --allow-local-media DIR` allows local image paths.

### Faster Qwen4 speculation
- **One GPU sync per speculation round:** draft acceptance runs on the GPU, the commit is fused with the next draft, the verify command buffer is flushed earlier, and draft feedback is deferred.
- **DFlash2 drafter:** fused embedding / conv1 + RMSNorm, parallel `df2.kv` / `hsel`, an 8-simdgroup `df2_select`, Metal 4 tables baked once.
- **Conditional second DFlash2 pass** when the first is confident (`DANKATTN_DF2_CHAIN`, default on, threshold `DANKATTN_DF2_CHAIN_TH=0.55`), and drafters that tap the target's final layer.
- Protocol v0.3, W4 pack, M5 Ultra: spec on `237.8 → 246.3 tok/s`, spec off `123.8 → 126.2 tok/s`, exact `110/110` at `T=0` and `T=1` (measured on these engine sources before the renames below, which change neither output nor speed; the run is not on bench.dankpaws.com yet).

### Easier to run
- **`dankattn run <pack dir>`** runs any DankAttn pack; the engine comes from the pack's `manifest.json`. `dankattn pull <org>/<repo>` downloads any pack repo into `models/<repo>`, after which `dankattn run <repo>` works, so a new pack can be served before the CLI knows its name. With one model installed, `dankattn run` needs no name.
- **`dankattn models`** lists the supported models, which are installed, and the profile each gets on this Mac; `doctor` shows the same and now includes Qwen4.
- **`dankattn serve qwen4-35b` fixed:** it served under the model id `qwen38-flash-next`, ignored `--lanes`, and `serve qwen4-35b logs` showed ERNIE's log. It now runs the same profile as `dankattn run`, with its own log.
- **`--lanes N` for Qwen4** serves N concurrent requests beside the main slot (off by default, as before).
- **`--idle-unload` for Qwen4 and ERNIE** (Inkling-2-Mini and Hy4 had it): the engine stops after N idle seconds and restarts on the next request.
- **Multi-model router:** serves Qwen4 W4 and W8, and proxies requests again: since the router landed, every request through it failed (`urlopen` got its timeout as the request body).
- **Model id from the pack:** the Qwen4 front end names the model after the checkpoint the pack came from (`qwen4-35b-a3b`), not `qwen38-flash-next`. `--model-id` still overrides it.
- The installer recommends Qwen4-35B-A3B as the first model, matching the README.

### Renamed: `OPUS_*` is now `DANKATTN_*`
The Qwen engine's settings carried the engine's first name. They are now `DANKATTN_*` (`DANKATTN_KV8`, `DANKATTN_LANES`, `DANKATTN_DF2_GUMBEL`, ...); the old `OPUS_*` names keep working, and the engine prints one line naming the ones it read. Also renamed: the build target `qwen4` (`flash` and `opus` still work), `-DDANKATTN_MP` (`-DOPUS_MP` still works), the engine's log prefix (`dankattn:`), and the converter's settings (`DANKATTN_EXPERT_GS`, ...). Unchanged on purpose: the pack format ids `opus-pack-v0` / `opus-hy4-pack-v0` in published packs, and the `'OPUS'`/`'OPCX'` frame tags between front end and engine.

### Cleanup
- Removed: 7 ERNIE kernels nothing dispatched, the ERNIE CLI's unused CPU sampler and other unused helpers, `tests/exact.sh` (its mini packs no longer exist; `tests/qwen4.sh` runs the same checks), and the bf16-KV golden hash of the retired Flash-Next pack.
- `tests/gate.sh` works out of the box on the published W4 pack (`DANKATTN_PACK=<pack> sh tests/gate.sh`): it defaulted to paths from the first engine, and its `ptest` check could not pass since the fast prefill landed, so the gate always failed. `ptest` is now reported as information (`PTEST_STRICT=1` counts it).
- The `tools/*bench.py` scripts read the API's `usage.dankattn` again (they read `usage.opus`, gone since the rename).
- The Qwen4 serve scripts are one script (`server/dankattn_serve.sh`) plus profiles (`qwen4_serve.sh`, `dankattn_main_serve.sh`); `stop` only stops the server on its own port.
- The converter records the checkpoint it read (from a Hugging Face cache path or the directory name) instead of defaulting to Qwen3.8-Flash-Next.

## v2026.12.05

Everything since [v2026.12.04.1](https://github.com/Dankpaws/DankAttn/releases/tag/v2026.12.04.1), including the untagged Qwen4 front-end, constrained-decoding and long-context work already on `main`.

### Highlights
- **DFlash2 drafts now sample with the verifier's noise (Qwen4):** at `T > 0` the DFlash2 selector drew its Gumbel noise from its own hash instead of the target sampler's, so drafts were sampled independently of the verify. Fixed bit for bit, plus selector score calibration and an overlapped commit: protocol v0.3 spec-on **`203.9 → 237.8 tok/s` (+16.6%)**, `2.37 → 2.75` tokens per verify round, exact `110/110` at `T=0` and `T=1.0`.
- **Faster Qwen4 decode steps:** HC down projection and MoE router input on `mm_sm`, parallel expert sort in `hc_pre`: M=1 `-2.4%`, M=3 (a typical verify) `-5.1%`; spec-off `119.5 → 123.8 tok/s` (+3.6%).
- **Qwen4 message text can no longer become control tokens:** prompts are built in token space with Qwen's reference encoder, so `<think>`, `<tool_call>` or `<|im_end|>` inside user text, tool results or fetched pages stay text.
- **Qwen4 constrained decoding, logprobs and penalties, with exact speculation:** strict tools, enforced `tool_choice`, `response_format` JSON / JSON Schema, `logprobs`, penalties and `logit_bias` (mixed set `75 → 148 tok/s`).
- **1M-context decode:** QSA block select spread over the GPU: 1M context `74 → 94 tok/s`, 512K `90 → 102 tok/s` (speculation off).

### A/B Performance vs `4e527d8` (protocol v0.3, M5 Ultra Mac Studio, 64-core GPU, 96 GB, W4 pack `pack-w4g64-cal-dh`)

| Workload | `4e527d8` | `v2026.12.05` | Delta |
| :--- | ---: | ---: | ---: |
| **Spec decode (110 SPEED-Bench prompts, `T=1.0`)** | 203.9 tok/s | **237.8 tok/s** | **+16.6%** |
| **Tokens per verify round** | 2.37 | **2.75** | **+16.0%** |
| **Plain decode** | 119.5 tok/s | **123.8 tok/s** | **+3.6%** |
| **Decode at 1K / 100K context** | 118.8 / 108.7 tok/s | **122.5 / 112.0 tok/s** | **+3.2% / +3.0%** |
| **Streams 2 / 4 / 8 (aggregate)** | 204.6 / 194.2 / 187.5 tok/s | **225.8 / 220.4 / 211.9 tok/s** | **+10.4% / +13.5% / +13.0%** |
| **Prefill 8K / 100K** | 8,188 / 7,524 tok/s | 8,193 / 7,518 tok/s | unchanged |
| **Exactness, spec on vs off (`T=0` / `T=1.0`)** | 110/110 / 110/110 | **110/110 / 110/110** | exact |

**Correction (2026-12-05):** the `v2026.12.04` title and the README quoted `298 tok/s` with DFlash2. That was a greedy 256-token math + thinking smoke run; on the protocol's 110 mixed prompts at `T=1.0`, `main` after it (`4e527d8`, which adds faster sampling and long-context select) measured `203.9 tok/s` (bench.dankpaws.com). The README's Qwen4 M5 Ultra row now carries the protocol run of this release (`124 / 238 tok/s`) instead of the Day-0 smoke figures (`126 / 240–298 tok/s`).

---

### Qwen4-35B-A3B

#### Speculative decoding (`engine/kernels/df2.metal`, `engine/step.inc`)
- **Coupled DFlash2 selector noise:** `df2_select` now draws `mix64(seed ^ mix64(pos · C ^ tok << 1))`, the exact noise of the decode sampler (`sample_rows` / `sample_merge`), so a draft lands whenever the selector ranks the target's own perturbed winner first. Drafts never change output; acceptance `2.38 → 2.59` tokens per round on the protocol prompts. `OPUS_DF2_GUMBEL=0` restores the old noise.
- **Selector score calibration (`OPUS_DF2_SEL_SCALE`, default `1.5`):** the packed scores were under-dispersed against the target's logits; `1.25–2.0` all beat `1.0`: `2.59 → 2.74` tokens per round.
- **Overlapped commit (`OPUS_COMMIT_OVL`, default on):** the 30 GDN state replays after a verify run without barriers between layers and without a prefetch ride, and the drafter's context commit overlaps them: commit + draft `1.79 → 1.55 ms` per round.
- **Measured (offline, from per-round logs on the 110 protocol prompts):** the exact seeded acceptance is within `2–3%` of token-level rejection sampling; on code, with all 7 drafts verified, `3.59` tokens per round vs the drafter's published `3.91` (4,096-token outputs, block verification).

#### Decode kernels (`engine/model.mm`, `engine/kernels/mm2.metal`, `engine/kernels/ops.metal`)
- **`mm_sm` shape table (big GPUs):** HC down (`288 × 8192`, EPI 1, ksplit 4 × 8 simdgroups) and `moe.in` (`1312 × 2048`) on the SIMD matvec: M=1/2/3/4 step `7.91 / 8.36 / 9.12 / 9.86 → 7.72 / 8.03 / 8.65 / 9.58 ms`; W8 pack `-2.5%` (M=1) / `-4.4%` (M=3). Summation order changes: wikitext-2 24 × 512 vs the f32 reference KL `0.0978 → 0.0986`, top-1 `87.61 → 87.44%` (paired per chunk `+0.0008 ± 0.0011`: noise). `OPUS_SM_TAB=0` restores `mm2`.
- **Parallel routing sort in `hc_pre`:** the 8 routed experts are placed by rank, one thread each, instead of a single-thread insertion sort before the barrier: same order, same bits, `-0.13 ms` per step. `OPUS_HC_SORT1=1` restores the old sort.
- `tests/golden_ids8k_kv8.sha256` updated for the new decode numerics (`OPUS_SM_TAB=0 OPUS_HC_SORT1=1` reproduces the previous `398f1bf5`).

#### Front end, tool calls and constrained decoding
- **Token-space prompts (`server/qwen4_encoding.py`, vendored from `Qwen/Qwen4-35B-A3B`, Apache-2.0):** only protocol scaffolding can produce control tokens; ordinary conversations encode to the same token ids as before. `DANKATTN_QWEN4_ENCODER=0` restores the template path.
- **Tool calls delimited by the `<tool_call>` control tokens only**, arguments decoded against the tool's JSON Schema (a `string` keeps `"2024"` as text); CRLF and a missing `</parameter>` repaired. Broken calls fail closed with typed errors (`incomplete_tool_call` / `malformed_tool_call`); a call cut by `max_tokens` returns the text before it with `finish_reason: "length"`.
- **Reasoning controls:** `reasoning_effort` accepts `max`/`ultra`/`medium`/`minimal`/`none`; `thinking: {"type": "disabled"}`; `chat_template_kwargs.preserve_thinking`; Anthropic `/v1/messages` `thinking` and `output_config.effort`.
- **Constrained decoding:** `tool_choice: "required"` / named, `"strict": true` tools, `response_format` `json_object` / `json_schema`; `logprobs` / `top_logprobs`, `presence_penalty`, `frequency_penalty`, `repetition_penalty` and `logit_bias` reach the engine. DFlash2 drafts are verified row by row under the token masks with the exact sampler (`75 → 148 tok/s` on a mixed set); masked rows sample on the GPU (`DANKATTN_GPU_SAMPLE=0`: CPU, same tokens). `OPUS_EXACT_SPEC=0` turns it off.
- **Jump-forward fix, every engine:** a forced span no longer includes its last token (`DANKATTN_FF_HOLD_LAST=0` restores full spans).

#### Long context
- **Chunked QSA block select (`OPUS_QSA_MT_NB`, `0` = old kernel):** 1M `74 → 94 tok/s`, 512K `90 → 102 tok/s` (speculation off); 512K with speculation at `T=1` `174 → 191 tok/s`. Same blocks.
- **Two-stage sampling (`OPUS_SAMPLE2=0` = old kernel):** per-chunk top-K then merge, same token: `~0.25 ms` saved per sampled step.
- New CLI modes `ctxprof` and `qsatest`.

### Engine fixes
- **Split-K join (`mm2`) summed at most 16 partials:** it now sums every partial in split order, 16 at a time (bit-identical for every shipped split, all `<= 16`).
- **`mm_sm` split-K join reads partials with atomic loads:** plain loads could return stale cache lines across threadgroups (a 16-row verify of a split HC down differed run to run).
- **Chunked GDN prefill (`engine/kernels/gdn_chunk.metal`):** two threadgroup-memory races made long prefills nondeterministic; fixed, bit-identical to the race-free result, prefill `+1.8%`.
- **State copies:** checkpoint and snapshot copies ordered on the Metal 4 queue, checkpoint blobs in the residency set; 4,096-row prefill chunks no longer double-write the DFlash2 context ring.
- **Confidence-scheduled DFlash2 verify width (`OPUS_DF2_SCHED`, default on):** `+12%` greedy, `+17%` at `T=0.7` decode.

### Diagnostics
- `OPUS_DLOG=<file>`: per-round draft candidates, selector scores and chain (`OPUS_DLOG_TGT=1` adds the target's top-20 logits per verify row). `OPUS_DPROF=<n>`: per-op time of the commit + draft pass. `OPUS_HC_DUP=pre,dn,up`: in-chain cost of a hyper-connection stage.

### Verification
- Gate on M5 Ultra (W4 pack, `OPUS_KV8=1`): `vtest` 4 / 16 rows `64/64` bit-identical, `spec` greedy and sampled `120/120` identical, `ctest` plain / spec identical, score hash `c0d5d1fc`. `ptest` (4,096-row prefill vs 16-row steps) differs, as it has since `27552c0`.

### Benchmarks
- [bench.dankpaws.com](https://bench.dankpaws.com/): Qwen4-35B-A3B W4 on `v2026.12.05`: spec off `123.8` / on `237.8` tok/s, exact 110/110 at `T=0` and `T=1.0`, 0 errors in 1,776 requests, power valid. The run measured engine commit `5ba8bf8` (local); its sources are byte-identical to this tag's (`e0972a7`) outside `bench/hc`, `README.md` and `CHANGELOG.md`, and both build to the same binary.
- W8 pack (`pack-qwen4-35b-e8m8-dh64`, internal) on the same build: spec off `114.7 → 119.3` (+4.0%) / on `186.0 → 208.7 tok/s` (+12.2%), `2.33 → 2.61` tokens per verify round, exact 110/110 at both temperatures.

### Unreleased (after v2026.12.05)

### Fix: Qwen4 message text could become control tokens
The Qwen4 front end rendered the chat template to one string and tokenized it, so `<think>`, `</think>`,
`<tool_call>` or `<|im_end|>` written in a user message, a tool result or a fetched web page became the real
control token: text could end the reasoning block, forge a tool call or open a new turn. Qwen4 packs now build
prompts in token space with Qwen's reference encoder (`server/qwen4_encoding.py`, vendored from
`Qwen/Qwen4-35B-A3B`, Apache-2.0): only protocol scaffolding can produce control tokens. Ordinary conversations
encode to exactly the same token ids as before. `DANKATTN_QWEN4_ENCODER=0` restores the template path.

### Qwen4 tool calls and API parity
- **Tool calls are delimited by the `<tool_call>` control tokens only**, so a model quoting the tag in prose stays
  text. Arguments are decoded against the tool's JSON Schema: a `string` parameter keeps its text (`"2024"` no
  longer arrives as the number 2024). CRLF line ends are accepted and a missing or misspelled `</parameter>` is
  repaired.
- **Broken tool calls fail closed:** an unfinished or unreadable call is never returned as raw markup in `content`.
  If the model ended its turn, the request fails with a typed error (`incomplete_tool_call` /
  `malformed_tool_call`; HTTP 500, or an error event when streaming) so agents can retry; if `max_tokens` cut it,
  the reply keeps the text before the call with `finish_reason: "length"`.
- **Reasoning controls:** `reasoning_effort` accepts `max`/`ultra` (→ `xhigh`), `medium` (→ `high`), `minimal`
  (→ `low`) and `none` (→ `off`); `thinking: {"type": "disabled"}` turns thinking off; a contradictory pair
  (`enable_thinking: false` with an effort) is a 400. `chat_template_kwargs.preserve_thinking` is honored.
- **Anthropic `/v1/messages`:** `thinking: {type: "disabled"}` now turns Qwen4 thinking off, `output_config.effort`
  sets the reasoning effort, and assistant `thinking` blocks sent back in the history are kept as reasoning.
- Reasoning ends only at the `</think>` control token.

### Qwen4 constrained decoding, logprobs and penalties
- **Strict tools and enforced `tool_choice`:** with `tool_choice: "required"` or a named function the reply after
  the reasoning is a tool call (a named one: exactly one); a tool with `"strict": true` gets only its declared
  parameters, each once, every required one present, values following the schema (strings as text, string enums
  one of their values, everything else JSON). Calls can only be opened by the real `<tool_call>` control token.
- **`response_format`** `json_object` / `json_schema` now constrains Qwen4 output (it was a prompt hint).
- **`logprobs` / `top_logprobs`, `presence_penalty`, `frequency_penalty`, `repetition_penalty` and `logit_bias`**
  now reach the Qwen4 engine (they were ignored).
- **Speculative decoding for these requests:** DFlash2 drafts are verified row by row under the token masks with
  the exact sampler, so replies are token for token the one-token-per-step result; about 2x faster on a mixed set
  (75 -> 148 tok/s on an M5 Ultra). Masked rows sample on the GPU (`DANKATTN_GPU_SAMPLE=0`: CPU, same tokens).
  `OPUS_EXACT_SPEC=0` turns the speculation off.
- **Jump-forward fix, every engine:** a forced span no longer includes its last token, so the model can merge it
  with what follows. A forced lone `<` between Qwen4 tool parameters made the model write another parameter
  instead of `</function>`, and the call never closed. `DANKATTN_FF_HOLD_LAST=0` restores full spans.

### Qwen4 long-context decode and sampling (same tokens, faster)
- **Indexer block selection spread over the GPU:** at long context the QSA top-512 block select ran on one
  threadgroup per row and became the largest part of a decode step. Decode and verify rows with 64K+ tokens of
  context now select in 4,096-block chunks across the GPU, with the exact same blocks. On an M5 Ultra
  (W4 pack, speculation off): 1M context 74 -> 94 tok/s, 512K 90 -> 102 tok/s; at 512K with speculation and
  T=1, 174 -> 191 tok/s. `OPUS_QSA_MT_NB=0` keeps the old kernel; `OPUS_QSA_MT_NB=<blocks>` moves the threshold.
- **Two-stage sampling:** top-k/top-p/Gumbel sampling over the 248K vocabulary ran on one threadgroup per row
  (~0.3 ms of every sampled step). Each 8,192-token chunk now takes its own top-K in parallel and a merge picks
  the same token as before: ~0.25 ms saved per sampled step for the verify and DFlash2 draft rows (about 3%
  at T>0). `OPUS_SAMPLE2=0` keeps the old kernel.
- New CLI modes: `ctxprof` (decode step time against context, one prefill) and `qsatest` (logits hash of
  decode/verify steps at long context, to compare kernels).
- `tests/golden_ids8k_kv8.sha256` updated to the score hash the current engine produces with `OPUS_KV8=1` on the
  `pack-qwen4-35b-w4g64-cal` trunk (the old hash did not match `60259c2` either).

### Engine fixes (Qwen4)
- Chunked Gated DeltaNet prefill had two threadgroup-memory races that made long prefills nondeterministic
  (`engine/kernels/gdn_chunk.metal`); fixed, bit-identical to the race-free result, prefill +1.8%.
- Checkpoint and snapshot state copies are ordered on the Metal 4 queue; checkpoint blobs join the residency set;
  4,096-row prefill chunks no longer double-write the DFlash2 context ring.
- Confidence-scheduled DFlash2 verify width (`OPUS_DF2_SCHED`, default on): +12% greedy, +17% at T=0.7 decode.

Update, rebuild the engine (`sh build.sh`) and restart the server, or run `dankattn update`.

## v2026.12.04.1

### Fix: fresh installs answered HTTP 500 to every request
`opentelemetry-api` 1.46.0 (released 2026-12-04 17:20 UTC) breaks FastAPI's built-in telemetry: every request,
`/v1/models` included, failed with `TypeError: get_logger() takes 1 positional argument`. Installs made before that
were unaffected. Thanks to the user who reported it with a clean reproduction.

- **Tested dependency set (`requirements.lock`):** install and update now put exact, tested versions of every Python
  package in `.venv` (34 pins, wheels checked for Python 3.11-3.14 on Apple Silicon), so an upstream release can no
  longer break a fresh install. `requirements.txt` keeps compatible ranges (now with ceilings and
  `opentelemetry-api<1.46`); `DANKATTN_DEPS=latest` installs the newest versions it allows.
- **Self-check (`server/selfcheck.py`):** serves real requests through the front end (no model or GPU needed).
  `dankattn doctor` shows the result on a new `Front end` line.
- **Safe environment setup and repair (`tools/setup_venv.sh`, used by `install.sh` and `update.sh`):** a new
  environment replaces the old one only if it passes the self-check; otherwise the old one is kept. `dankattn update`
  now checks the environment on every update and repairs a broken one.
- **Daily dependency canary** (`.github/workflows/deps-canary.yml`) on macOS, Python 3.11-3.14.

**Affected installs:** run `dankattn update` (or `sh update.sh` in your clone) and restart the server.
No engine, kernel or model pack changes in this release.

## v2026.12.04

### Highlights — Qwen4-35B-A3B A/B Performance Leap (100% Bit-Exact)
Major kernel, prefill, and speculative-decoding release for `Qwen/Qwen4-35B-A3B`, preserving strict `M=1..16` bit-identity (`vtest` 64/64 `max |diff| = 0`, greedy & sampled `spec` token-for-token exact).

#### M5 Ultra Mac Studio (64-core GPU, 96 GB) — A/B vs `v2026.12.03.1`
| Workload | `v2026.12.03.1` | `v2026.12.04` | Delta |
| :--- | ---: | ---: | ---: |
| **Plain decode (M=1 GPU)** | 8.82 ms (113.3 tok/s) | **7.43 ms (134.5 tok/s)** | **-15.7% / +18.7%** |
| **Plain decode (wall)** | 106 tok/s | **126.4 tok/s** | **+19.2%** |
| **Spec decode — math + thinking (256 tok greedy)** | 220.1 tok/s (MTP)* | **298.2 tok/s (DFlash2, 4.32 tok/rd)** | **+35.5%** |
| **Spec decode — code (256 tok greedy)** | 204.9 tok/s (MTP)* | **239.5 tok/s (DFlash2, 3.49 tok/rd)** | **+16.9%** |
| **Spec decode — sampled `T=0.7` (128 tok)** | — | **269.2 tok/s (128/128 exact)** | exact |
| **Prefill — wall, 8K** | 4,848 tok/s (protocol v0.3, `e9b5d81`) | **~7,200–7,500 tok/s (8K) / ~7,150 tok/s (16K)** | **~1.5×** |
| **Sparse prefill attn (`M=2048 @ ctx=4096`)** | 45.41 ms (`attn_rows_pf`) | **33.05 ms (`attn_rows_pf2_mma`)** | **-27.2%** |
| **Prefill HC + MoE combine (`M=2048`)** | 27.64 ms (`hc_pre` + `comb`) | **24.11 ms (`hc_pre_pf`, `hct=256`)** | **-12.8%** |
| **Native 1M context serving (`cap=1,048,576`)** | 131K default | **1,048,576 + 4×32K lanes (48.3 GiB wired)** | **8× ctx, ~38 GiB headroom** |

*\*MTP baseline measured on the same `v2026.12.04` tuned kernels (`v2026.12.03.1` live code smoke was `183.9–186.8 tok/s`, making the end-to-end speculative jump **+28% to +60%**).*

**Correction (2026-12-04):** the release notes first gave 8K prefill as ~14.6K tok/s of GPU time with the rest of the wall time blamed on SSD PLE n-gram lookups, and a 3.1–3.2× gain. The GPU figure came from a Metal 4 timing bug (the step's end timestamp is not ordered after its concurrent dispatches); command-buffer feedback gives ~1,080 ms for 8K (~7.6K tok/s), matching the legacy Metal queue. Prefill is GPU-bound, and against the previous release's protocol run (4,848 tok/s at 8K) the gain is ~1.5×.

### Qwen4-35B-A3B
- **DFlash2 overlay drafter (`convert/pack_dflash2.py`, `engine/kernels/df2.metal`, `engine/model.mm`, `engine/step.inc`):** ports `RadixArk/Qwen4-35B-A3B-Dflash2` as a standalone overlay (`153 MB` core W4-g64, `408 MB` with `--with-selector` bf16 codebooks; coexists with native MTP via `OPUS_DRAFTER=auto|dflash2|mtp|none`). Captures `hc_mix` taps at target layers `[19, 23, 27, 31, 35]`, runs grouped 2-tap dynamic conv + causal SWA-2048 GQA (`G=8`) attention + top-16 candidate selector in a single 5-layer pass drafting up to 8 tokens, paired directly with the existing 64K W4 sub draft head. Supports prefix checkpoint resume (`restore_ckpt()` updates `df2_ctx_pos = pos`; `ctest` spec=0/1 identical, 4096/4500 resumed).
- **Dedicated small-M W8 SIMD matvec (`mm_sm`, `engine/kernels/mm2.metal`):** 1-row-per-`tg.z` SIMD matvec for hyper-connections (`mm.up`) and narrow-N decode (`mm.moe.sdown`) with register-direct EPI 0/1/2 and exact per-row reduction order across `M=1..16` (`OPUS_MM_SM=1` default; `OPUS_MM_SM=2` adds `mm.dn`/`mm.moe.in` for pure `M=1`). Cuts `M=1` `8.140 → 7.433 ms` and plain decode wall `116.5 → 126.4 tok/s` (+8.5%).
- **~1.5× prefill pipeline overhaul:**
  - **Chunked WY-representation NAX GDN prefill (`engine/kernels/gdn_chunk.metal`):** fuses sliding-window conv + L2 norm into `gdn_chunk_wy` + `gdn_chunk_recur`, lifting 8K prefill to `7,484 tok/s`.
  - **INT8-activation dense `mmp` & grouped `mmpg` MoE prefill (`engine/kernels/mm2.metal`):** enables `MMP_FAST=1` (`NF=2` even / `NF=1` odd), register-direct EPI 1/2, and `MMP_I8` for both dense and grouped MoE (`-40.5 ms` at `M=2048`, `+12.8%` 8K prefill).
  - **Tiled NAX FlashAttention + 2-row batched sparse prefill (`attn_prefill_mma`, `attn_rows_pf2_mma`, `engine/kernels/attn.metal`):** packs 2 adjacent query rows (`2 × 8 = 16` heads) per `16×32` NAX tile by merging sorted QSA block lists with a 2-bit validity mask (`45.41 → 33.05 ms`, `-27.2%`; 16K prefill `6,912 → 7,123 tok/s`; exact NLL parity `2.3279`).
  - **Fused 1-TG-per-row prefill HC + MoE combine (`hc_pre_pf`, `hct=256`, `engine/kernels/ops.metal`):** eliminates the separate `moe_combine_tiles` dispatch and 4× redundant `yd`/`ysh` reads (`27.64 → 24.11 ms`, `-12.8%`).
- **Base M5 (32 GB MacBook Pro) & general decode micro-opts:** `!big_gpu` `split_tab_small` + disabled ride-along prefetch on small GPUs (`M=1 -11.8%`, `M=4 -7.6%`), `E<=256` `moe_route` fast path (`-18.1%` M=1), fused GDN q/k norm barriers (`-8.0%` M=1 / `-20.7%` M=4), 1 KB `W4_LUT256_BF` byte-pair LUT, branchless 128-bit `uint4` `LOAD_X`, `XMASK` + half-row TG reduce for `M<=8`, lane-0 split-K atomic arrival, fused decode `hc_pre` MoE combine (`-40` dispatches/step), and `mmp` prefill (`ptest 937 tok/s` on Base M5).
- **1M context serving (`server/qwen4_serve.sh`):** production serve script defaulting to `OPUS_CAP=1048576`, `OPUS_KV8=1`, `OPUS_SLOTS=1`, `OPUS_LANES=4`, `OPUS_LANE_CAP=32768`, `OPUS_POOL=1`. Audited all `attn.metal` buffer offsets for 64-bit `size_t` safety at 1M; live M5 Ultra startup uses `21.7 GB` mapped weights + `24.7 GiB` state buffers (`48.3 GiB` total system wired vs `88.0 GiB` limit).
- **Cross-engine safety (`engine/kernels/mm2.metal`):** guarded `frag_q8` (`#if GS >= 32`) and `mm_sm` (`#if WBITS == 8 && GS >= 32`) so `GS=16` NVFP4 engines (`dankattn-inkling2`) compile cleanly. All 4 engines (`dankattn`, `dankattn-hy4`, `dankattn-inkling2`, `dankattn-ernie55`) built via `sh build.sh all` and cross-verified (`vtest`, `ctest`, `ntest`, `spec`, `gen`).

## v2026.12.03.1

### Highlights
- **Day-0 `Qwen/Qwen4-35B-A3B` support (`dankattn pull qwen4-35b`, fits in 32 GB RAM):** pre-packed calibrated W4-g64 weights + 11.9 GiB 4-bit SSD-resident PLE n-gram table + native MTP drafter ([`Dankpaws/Qwen4-35B-A3B-DankAttn-w4g64`](https://huggingface.co/Dankpaws/Qwen4-35B-A3B-DankAttn-w4g64), 31.74 GiB on disk, `21.3 GB` mapped). Runs out of the box on a stock **32 GB Apple M5 MacBook Pro** (`iogpu.wired_limit_mb=0`, zero `sudo sysctl`) and on a **96 GB M5 Ultra Mac Studio**.
- **Metal 4 command encoding + `split_tab` + 128 MB lock-free n-gram row cache on the Qwen4 engine:** cuts M=1 step latency `9.85 → 8.82 ms` (+11.6%), MTP draft latency `0.840 → 0.661 ms` (+27.1%), and live `:8343` 800-token code smoke from `163 → 186.8 tok/s` end-to-end on M5 Ultra, bit-for-bit identical across `vtest`, `ptest`, `spec`, and 4-lane `jtest`.
- **`-1.90 GiB` wired RAM fix in `part` scratch sizing:** stopped sizing `lm_head` split-K partials at `MP=2048` rows, bringing `Qwen4-35B-A3B` under macOS's `24.96 GiB` default wired limit on 32 GB Macs.

### Qwen4-35B-A3B
- **N-gram packer & loader (`tools/ngram_pack.py`, `engine/ngram.h`, `engine/ngram.mm`):** packs the BF16 PLE n-gram shards into DankAttn's 4-bit g32 affine table (`11.9 GiB`) while asserting hash constants against the checkpoint's own buffers; resolves relative `ngram.bin` paths beside `ngram.json`; adds a 128 MB lock-free seqlock RAM row cache (`OPUS_NG_CACHE_MB=128`, ~490k hot rows) so Layer-2 PLE lookups avoid SSD stall tails.
- **Metal 4 & matmul tuning (`engine/model.h`, `engine/model.mm`, `engine/step.inc`):** wired `engine/core/mtl4.h` (`DANKATTN_MTL4=1` default) and `mtl4->bind_baked()` in `Model::mm()` (`-7.7%` host encode); added swept `split_tab` entries for `Qwen4-35B-A3B`'s `H=2048, R=256, I=512` dense and routed `moe.dn` shapes; fixed `part` buffer sizing (`-1.90 GiB` wired RAM).
- **Serving & CLI (`server/dankattn_server.py`, `server/engine_frontend.py`, `bin/dankattn`):** renders `{% generation %}` template blocks, maps `reasoning_effort` natively onto Qwen4's effort levels without double-capping via `EFFORT_BUDGET`, and adds `qwen4-35b` (`qwen4`, `qwen4-35b-a3b`) to `dankattn pull|run|serve` (auto-sizing `cap=65536` on 32 GB Macs and `cap=131072` on 64 GB+ Macs).
- **Measured (Day-0 smoke & CLI, `pack-w4g64-cal`; full protocol v0.3 run for [bench.dankpaws.com](https://bench.dankpaws.com/) to follow):**
  - **Quality vs BF16 reference (5 × 512 docs+code):** mean KL `0.065`, top-1 `90.7%` (worst-case KL `2.3–2.9` vs `8.3` uncalibrated).
  - **M5 Ultra Mac Studio (96 GB):** M=1 `8.82 ms` (`113.3 tok/s` GPU), MTP draft `0.661 ms`, live HTTP 800-tok code `183.9–186.8 tok/s` end-to-end, CLI `spec` `174.6 / 412.0 / 425.0 tok/s` (`ids512` / `ids_e1` / `code_low`, 256/256 exact), 4-lane `jtest` `296.1 tok/s` aggregate (132/132 exact), `ptest` `2,328 tok/s` prefill (bit-identical).
  - **M5 MacBook Pro (32 GB, stock `wired_limit_mb=0`):** ready in `0.4–0.6 s`, `vtest` 16/16 `0.000e+00`, `score` hash `ea150c2d649a20cd` (bit-identical to M5 Ultra), plain decode `29.9–30.0 tok/s` wall, CLI `spec` `42.7` (`ids512`) / `91.3 tok/s` (`code_low`) wall (128/128 exact).

## v2026.12.03

Includes the untagged v2026.12.02 Hy4 work below.

### Highlights
- **ERNIE-5.5 back at its full 262K context, now with side lanes:** embedding offload brings peak GPU allocation to `93.96 GB` under the `94.49 GB` wired limit for a whole protocol run at 262K + 2×16K side lanes (`d4e4657` peaked at `94.72 GB` even at 131K, and at 262K fell to 7.8 tok/s and ran out of memory). With 2–8 concurrent requests, aggregate throughput is up **34–59%** and a second request's time to first token drops `1.96 → 0.20 s`.
- **ERNIE-5.5 serving parity with Hy4 and Inkling 2:** conversation slots, rollback checkpoints, SSD prefix cache, joint verify across lanes, per-position exact sampling, speculation under constrained outputs, logprobs and penalties, a loop guard and a thinking floor.
- **Initial Qwen4 support (dense `qwen4` and `qwen4_moe`), unvalidated on real weights:** no Qwen4 open weights exist yet. The engine and converter handle the architecture as merged in transformers, checked only against synthetic fixtures. Expect changes when checkpoints ship.
- **Hy4 attention precision and overlap:** tile-local softmax max fixes a bf16 underflow in `h4_attn_mma` (`calib2048` PPL `13.935 → 13.482` with the new 2/8 split defaults), plus prefill head-skip, early Engram fetch and `eng_rows ‖ hc_inject` overlap. `pack-dfly2b6` is the default again at 262K + 3×16K.
- **Public, reproducible benchmarks at [bench.dankpaws.com](https://bench.dankpaws.com/):** Hy4-flash (both packs), Inkling-2-Mini and ERNIE-5.5 on M5 Ultra under protocol v0.3, with raw per-request logs.

### ERNIE-5.5
- **Embedding offload (`E5_EMBED_SSD`, default on):** the 1.65 GB bf16 embedding table maps as page-cached memory instead of wired GPU memory; rows are copied per step. Logits byte-identical (`score eval_144` sha1 unchanged). `ernie55/ARCHITECTURE_AND_PERF.md` now budgets by the IOAccelerator allocation total, which the old weights + state table understated by ~1 GB.
- **Conversation slots and side lanes (`engine/ernie55/serve.inc`):** main slot (`E5_CAP`) + `E5_SIDE_LANES` (default 2 × `E5_SIDE_CAP` 16384, +0.17 GB each). Continuations go back to their slot; new conversations go to slot 0 when it's nearly empty, else the empty or least-recently-used side lane, so a short unrelated request no longer evicts the main conversation. Plain decoding lanes run one joint `step_lanes()`.
- **Rollback and prefix cache:** sliding and compressor rings track rollback floors; host-memory checkpoints (`E5_CKPTS`, default 8 per slot) after each prefill and reply; SSD prefix cache for slot 0 (`E5_PCACHE`, ~5.1 KB/token; a 5,696-token conversation restored in 4 ms). Fixed the compressor ring store after `e5_hca_compress` in prefill.
- **Sampling and speculation:** per-(seed, position) Gumbel-max sampling, so speculation never changes which random draw a position uses (T=1.0 spec on = off: 1 → 15 of 110 replies). Constrained (`SPEC_PROBE`/`OPSM`), logprobs and penalty requests now speculate; fixed constrained requests breaking once they speculated.
- **Deterministic top-k order (`E5_UNSORTED_TOPK=1` restores the old one):** the indexer's 2,048 picks were stored in thread-completion order past 2,176 tokens, so attention summed keys in a different order each run. Now sorted, at ~1.2% decode cost.
- **Indexer row batches sized to context (`E5_IDX_SUB_FIXED=1` restores fixed):** +4% prefill at 32K, +7% at 100K in isolation, same output.
- **Fixes:** chat completions return logprobs (never did on ERNIE); the slot policy could evict a live conversation into a side lane; a prompt with a prefix file longer than memory routes back to slot 0.
- **Loop guard (`E5_LOOP_GUARD`, default 1024) and thinking floor (`E5_MIN_THINK`, default 4).** The 2026-11-24 "PAD flood" was the model spelling `<|ERNIE_PAD|>` in ordinary tokens, now cut off by the loop guard.
- **Known limitation, exactness:** speculation on and off still agree on only 17/110 replies at T=0 (23/110 on `d4e4657`) and 15/110 at T=1.0. The verify step's multi-row kernels add in a different order from one-row decode, and long-prompt prefill isn't yet bit-identical run to run. `E5_EXACT=1` makes speculation and lanes token-for-token exact at a 33% decode cost, so it's off by default.
- **Measured (protocol v0.3, M5 Ultra, 262K + 2 lanes vs `d4e4657` at 131K):** decode spec on/off `64.96 / 63.25` vs `66.25 / 64.16` tok/s (−1.4% to −1.9%: sorted top-k and per-position sampling); 2/4/8 streams `86.2 / 95.7 / 103.5` vs `64.5 / 68.2 / 65.3` tok/s; prefill 32K/100K `1,617 / 1,382` vs `1,599 / 1,323` tok/s; 0 errors in 1,556 requests.

### Qwen4 (initial support)
**Unvalidated on real weights.** Qwen4 open weights aren't out, so none of this has run on an actual Qwen4 checkpoint. The real models' shapes, MTP layout and the right quantization plan are unknown until they ship. More support and optimization will follow.
- **Architecture as merged in transformers (huggingface/transformers#51678):** `qwen4_moe` is `qwen4_exp` (Qwen3.8-Flash-Next) under a new name; dense `qwen4` drops PLE and replaces the MoE with a SwiGLU.
- **GDN output gate from `output_gate_type`** (unset means silu; was hard-coded sigmoid). Sigmoid models compile the same shader source as before.
- **Dense SwiGLU feed-forward:** `convert/pack.py` writes `ffn.gu` / `ffn.dn` (W8 g128 by default, `OPUS_FFN_BITS`); the engine runs two matmuls with a new `ffn_act` kernel between them. Unfused, correctness first.
- **Limits lifted:** `hc_pre` no longer capped at hidden size 2560; the PLE n-gram table is only required when a layer uses PLE; indexer heads checked to divide 16 at load. Dense MTP heads are refused for now.
- **Verified so far, on synthetic fixtures only (`tools/mini_qwen4.py`, `tools/golden_hf.py`, `tests/qwen4.sh`):** four random-weight 4-layer models (Flash-Next-shaped control, Qwen4-MoE with the default silu gate, dense silu, dense sigmoid), engine logits vs transformers over 2,600 tokens: KL `2.4e-06 – 3.2e-06`, 0.77–1.04× the control, top-1 98.8–98.9% (control 98.7%). `vtest` 4/16, `ptest`, `ctest` and `spec` (greedy and T=1.0) bit-identical on all four. All four engines build with no warnings.

### Hy4 engine
- **Tile-local softmax max in `h4_attn_mma` (`HY4_ATT_LOCAL_MAX=1`, default on):** fixes `bfloat(exp(s − mn))` underflow that blocked fewer attention splits. Defaults promoted to `HY4_AS_SWA=2`, `HY4_AS_DSA=8`: `calib2048` PPL `13.935 → 13.482`; ~5% cold-prefill cost. Changes logits (wikitext-2 KL vs BF16 reference `0.336 → 0.326`).
- **Overlap and pipelining:** skip head/argmax on intermediate prefill chunks and pipeline them with `commit_async`; start the decode Engram fetch on `step()` entry and skip the flush when rows are ready; `eng_rows ‖ hc_inject`; refit `select_draft_k` to current verify timings. 12K verify −2.9% to −5.0% at 5–16 rows.
- **`pack-dfly2b6` (wired DFly2-B6 drafter) is the `serve_hy4.sh` default again** at `HY4_CAP=262144` + 3×16K side lanes: 91.42 GB wired, under the limit with 0 stalls; 4-lane greedy `jtest` `372.5 tok/s` vs `260.4` on `pack-v4-h128-w6`.
- **`MTL4TimestampGranularityPrecise`** for step timestamps, so single-command-buffer GPU ms is accurate.
- Plus the v2026.12.02 work below: Metal 4 multi-lane and checkpoint paths, `attn ‖ mm.gate` overlap, parallel small Engram misses, and exact speculation under constrained outputs, logprobs and penalties.

### Benchmarks
- [bench.dankpaws.com](https://bench.dankpaws.com/): every number is one dated run of a public engine commit under a written protocol, with raw logs. Hy4-flash on `d4e4657`: spec off `55.4` / on `99.2` tok/s (`pack-dfly2b6`), exact 110/110. ERNIE-5.5 on `2d29e2b`: `63.3` / `65.0` tok/s, 8 streams `103.5` tok/s, quality not yet measured under the protocol.

## v2026.12.02 (untagged, ships in v2026.12.03)

### Hy4 Engine & Serving (100% bit-exact)
- **Metal 4 multi-lane & checkpoint paths (`engine/hy4/hy4.mm`):** wired `step_lanes()`, `draft_lanes()`, `save_ckpt()` (non-blocking via `mtl4.commit_async()`), and `restore_rings()` onto `mtl4.q4` — eliminating the Metal 3 queue fallback whenever 2+ lanes decode concurrently and removing the cross-queue `save_ckpt()` hazard. Verified `0` diff on `vtest`, `ntest 4`, `ctest`, and 4-lane `jtest`.
- **Overlap `mm.gate` / `d_gate` / `dl_gate` with `attn` at `M <= 8` (`engine/hy4/hy4.mm`):** defers `mm.gate` (and drafter `d_gate`/`dl_gate`) to run concurrently with latency-bound `attn` instead of stalling the 8-dispatch attention front-end behind `mm.gate`'s barrier; gated on `M <= 8` so 16-row verify and prefill avoid occupancy contention. Verified on M5 Ultra (`pack-v4-h128-w6`, 12k, warm ABBA vs `v2026.12.01.1`): 1-row decode `18.95 → 18.30 ms` (**+3.6%**), multi-lane `btest` 1/2/4/8 lanes **+5.1% / +5.1% / +2.4% / +1.0%** (`19.23 → 18.30`, `21.64 → 20.60`, `25.42 → 24.82`, `32.61 → 32.30 ms`), 4-lane `jtest` `192.8 → 197.6 tok/s` (**+2.5%**), and `spec` `chat_code_no_think` **+1.6%** / `ids12k` **+1.2%** (`edit_spec` parity).
- **Parallel Engram `IoPool` for small miss batches (`engine/hy4/hy4.mm`):** fixed `engram_read_rows()` so `2..31` cold Engram misses use `IoPool` in parallel instead of falling back to serial QD=1 `pread()` when `ng / 16 <= 1`.
- **Bit-exact speculative decoding under constrained outputs, logprobs, and penalties (`engine/hy4/serve.inc`, `server/hy4_server.py`):** ported the `SPEC_PROBE`/`OPSM` overlapped verify path to Hy4 (single-lane and multi-lane `lg_idx` partition, `DANKATTN_SPEC_CONSTRAINED=0` fallback). Live M5 Ultra parity & speed (160 tok, greedy, `no_think`, exact byte-identical output and logprobs JSON): `json_schema` `40.2 → 50.8 tok/s` (**+26.4%**), `logprobs` `53.6 → 136.7 tok/s` (**2.55×**), `penalties` `55.7 → 143.7 tok/s` (**2.58×**).

## v2026.12.01.1 (fix)

- **Metal 4 command-buffer errors were silent again after the first commit (`engine/core/mtl4.h`):** v2026.12.01 pre-allocated one `MTL4CommitOptions` per feedback path and reused it for every commit, but a reused options object calls its feedback handlers for the first commit only (macOS 27.0.1: 20 commits, 1 call). After the first command buffer, a failed one no longer stopped the engine (the v2026.11.28.1 bug), and `DANKATTN_MTL4_FB=1/2` waited 10 s per step for feedback that never came. Each commit now gets fresh options carrying a pre-built handler, and the default path waits for the feedback of the commits made before the event it waited on, so a failed step stops the engine before its logits are sampled. Hy4 on M5 Ultra: calib2048 and ids3k prefill score bytes identical to v2026.12.01; vtest, ntest 4, ctest, spec and jtest exact; decode step at 12k unchanged (19.15 vs 19.16 ms at 1 row, 44.4 vs 44.5 ms at 16).
- **Prompt token IDs outside the vocabulary (`server/engine_frontend.py`, `engine/core/proto.h`, every engine):** `/v1/completions` passed client token-ID prompts to the engine unchecked, and the embedding kernels index their tables with them unbounded. The front end now answers 400 for IDs outside the tokenizer's vocabulary, and every engine refuses IDs outside its embedding table at admission.
- **`/v1/responses` with `previous_response_id` (`server/responses_compat.py`):** now a 400. The server stores no responses, so a chained turn used to run without its earlier context and no error.
- **ERNIE-5.5 `/v1/completions` (`server/ernie55_server.py`):** every request failed with a 500 since v2026.12.01 (the tokenizer shim took only rendered chat segments and had no `decode`). Plain-string prompts and stop strings now use the full tokenizer; chat keeps the source-aware segment encoder.
- **`hy4/serve_hy4.sh` defaults:** `pack-v4-h128-w6` first, `HY4_CAP` 262144, `HY4_SIDE_CAP` 16384; `hy4_golden.py` honors `engram_fp8_embedding`.

## v2026.12.01

### Highlights
- **True async Metal 4 pipeline:** double-buffered step slots overlap GPU execution with CPU encoding, GPU-only `MTLEvent` flushes, batched blits with barrier elision, and zero-allocation atomic error checks — eliminating commit tail waits and fixing the Metal 4 per-request checkpoint memory leak on Hy4.
- **+26% faster Inkling 2 long-context prefill (default on):** new `ink_attn_pf_mma2` 64-row/TG FlashAttention kernel takes 128k prefill from `1,862 → 2,340 tok/s` on M5 Ultra with identical f32-reference quality (`INK_ATT_PF2=0` fallback).
- **Bit-exact speculative decoding with JSON Schema, logprobs & penalties:** Inkling 2 now runs full speculative verification under structured outputs (`SPEC_PROBE`/`OPSM` overlapped with GPU verify), logprobs, and repetition/frequency/presence penalties.
- **Full OpenAI & Anthropic API parity:** `cached_tokens`, `stream_options.include_usage`, `tool_choice` (`auto`/`none`/`required`/named), incremental streaming tool-call deltas, `/v1/completions`, `/v1/responses`, `n > 1` multi-choice, penalties + `logit_bias`, non-blocking constrained decoding, and automatic in-flight **crash resume** (`DANKATTN_RESUME=1`).
- **Opt-in Hy4 NVMe KV Pager (`HY4_KV_PAGER=1`):** decouples sparse-layer latent KV from wired RAM via an indexer-driven 16-token LRU page arena + unlinked NVMe backing store — bit-exact to 128k context.
- **Opt-in Inkling 2 LoopCD (`INK_LOOPCD=1`):** contrastive decoding between the 3-pass model and a 1-pass coda reference (`arXiv 2610.02185`), with automatic thinking-block skipping.

### Engine Core & Metal 4
- **Metal 4 runtime overlap & stall removal (`engine/core/mtl4.h`, `engine/hy4/hy4.mm`):** double-buffered `(cbuf, allocs, cbs)` into 2 step slots so `commit_async()` overlaps GPU execution with CPU encoding instead of stalling in `begin()`; switched intra-step `flush()` to GPU-only `id<MTLEvent>`; added batched `copy_buffers()` with post-blit barrier elision (cutting Hy4 prefill blit barriers from 4–6 to 2); pre-allocated `MTL4CommitOptions` and moved the default `fb_level == 0` error check to an atomic flag (zero per-commit allocations, zero mutex/CV tail wait on `commit_and_wait()`, and no hang on GPU fault).
- **Hy4 checkpoint buffer leak fix (`engine/hy4/hy4.{h,mm}`):** recycle sliding-ring checkpoint buffers instead of allocating a fresh 17.7 MB IOAccelerator buffer per request under Metal 4.
- **Sampling stability (`engine/kernels/sampling.metal`, `engine/core/sample.h`, `engine/kernels/ernie55.metal`):** switched GPU `gumbel()` and CPU `gumbel_noise()` to 23-bit rounding (eliminating the ~1-in-84 `+inf` draw at 200k vocab, matching `ops.metal`), and added `isnan()` guards to `fkey` and `e5_fkey`.
- **Penalty sampling (`engine/core/proto.h`, `engine/core/scheduler.h`):** replaced $O(N_{\text{gen}}^2)$ per-token `seen_toks` map rebuilds and 800 KB vector allocations with incremental `seen_counts` and a `thread_local` scratch buffer.
- **`engine/core/` consolidation:** migrated `model.mm`, `hy4.mm`, and `ernie55.mm` onto `dankattn::mmap_file()` + shared `ResidencyKeeper` (`iv > 0` guard, `mtl::last_use()`, `check_wired_limit()`, removing Inkling2's duplicate `unwired_rs`); extracted `dankattn::pcache::AsyncCache` into `engine/core/pcache.h` so Inkling2 gets non-blocking async SSD prefix save/restore while side lanes decode; enabled `MTL4CounterHeap` `prof_mark()` profiling in Inkling2 and ERNIE-5.5; fixed `save_prefix`/`load_prefix` active-lane wrappers in Inkling2; removed dead `sched::sample_masked_or_logprobs*` and duplicate `Mtl4Runtime::fb_now()`.

### Hy4 engine
- **`HY4_XMASK` + `HY4_ROUTE2` on by default (`engine/hy4/config.h`, `engine/hy4/hy4.mm`):** `XMASK` zero-fills MoE operand rows past M or not routed; `ROUTE2` routes with a merge-tree top-k + simdgroup tail (same picks, order and weights; 15.6 → 6.9 µs per dispatch in isolation). Bit-identical to the previous kernels (`calib2048` score bytes unchanged); `HY4_XMASK=0 HY4_ROUTE2=0` restores the old path without a rebuild.
- **Indexer-driven on-demand KV pager, opt-in (`HY4_KV_PAGER=1`, `engine/core/kv_pager.h`, `engine/hy4/`):** keeps sparse layers' latent KV in a bounded wired arena (per-layer LRU pools + shared overflow region) backed by an unlinked NVMe file, paging 16-token pages (`HY4_KV_PAGE`, `HY4_KV_HOT_MB`) selected by the indexer's top-k while the host keeps encoding. Bit-exact on `calib2048`, `ids3k`, `vtest`, `ntest 4`, `ptest`, `ctest`, `spec`, `jtest`, and 128k greedy decode; at 128k (512 MB pools): prefill 1,692 → 1,183 tok/s, verify +3.0–3.2 ms.
- **Per-format `PF` / `TGSG` knobs and exact-slot split rows (`engine/hy4/hy4.mm`):** tuning knobs, defaults unchanged.
- **Profiling modes (CLI only, off in serving):** `moegap` (MoE gap probes, overlap bound `gudn.conc`), `opgap` (per-op removal cost and ops per step), barrier audit `DANKATTN_AUDIT`. Microbenchmarks `bench/natp.mm`, `bench/natq.mm`, `bench/route_lat.mm`, `bench/audit_refl.mm`, `bench/kv_pager_test.mm`; rejected fusions kept as `bench/rejected-*.patch`.
- **Opt-in / experimental (off by default):** `HY4_SAM=1` suffix-automaton lookup drafts; `HY4_TOL` near-tie draft acceptance on verify rows (not exact; not for default use or published benchmarks).

### Inkling 2
- **Faster prefill attention on by default (`ink_attn_pf_mma2`, `INK_ATT_PF2=1` default, `INK_ATT_PF2=0` fallback):** 64 rows/TG with per-simdgroup 16-row full-head accumulation — +5% at 8k, +12% at 32k, +26% at 128k prefill (1,862 → 2,340 tok/s on M5 Ultra), matching f32 reference quality (wikitext-2 KL 0.00274 → 0.00266).
- **Bit-exact speculative decoding under constrained outputs, logprobs, and penalties (`engine/inkling2/serve.inc`, `engine/core/{proto,scheduler}.h`, `server/engine_frontend.py`):** overlaps `SPEC_PROBE`/`OPSM` mask batches with GPU verify steps and per-request `VocabMasker` caching (`DANKATTN_SPEC_CONSTRAINED=0` fallback).
- **LoopCD contrastive decoding, opt-in (`INK_LOOPCD=1`, arXiv 2610.02185):** contrasts 3-pass final logits against a 1-pass coda reference (`INK_LOOPCD_STRENGTH`, `INK_LOOPCD_SKIP_THINK=1`, `INK_LOOPCD_OUT`).
- **Score mode (`engine/inkling2/main.mm`):** every position's logits (`INK_SCORE_F32=1` for f32), for KL against the f32 reference.

### API & Serving
- **OpenAI & Anthropic API parity (`server/engine_frontend.py`, `server/*_server.py`, `server/anthropic_compat.py`, `server/responses_compat.py`):** `prompt_tokens_details.cached_tokens`, `stream_options.include_usage`, `tool_choice` (`auto`/`none`/`required`/named), incremental streaming tool-call deltas, `/v1/completions`, `/v1/responses`, `n > 1` multi-choice, and `frequency_penalty`/`presence_penalty`/`repetition_penalty`/`logit_bias`.
- **Non-blocking constrained decoding & I/O:** `get_vocab_masker_async()`, FIFO-serialized worker pool for `ConstrainedDriver` off `_demux`, and offloaded `eng.submit_async()` / `tok.encode()` off the asyncio event loop.
- **Crash resume (`server/engine_frontend.py`):** in-flight requests are held and resumed on the restarted engine after an engine crash; a second crash on the same request returns an error (`DANKATTN_RESUME=0` restores the old 503).
- **Docs:** rewrote `README.md` around the rails and moved install/dev details to `docs/`.

## v2026.11.28.1 (fix)

- **Metal 4 stalls and silent GPU errors with MoE drafters (`engine/core/mtl4.h`, `engine/hy4/hy4.mm`):** with the `dfly2-b6` drafter, `HY4_DFLY_UNWIRED` defaulted on and every pack file went into a queue-attached residency set that is not kept resident. Under the Metal 4 default this made one submit roughly every second wait 0.7–1.0 s before the GPU started it, and some drafts failed with `MTL4CommandQueueErrorTimeout`. The logged `verify ms` (GPU time) did not show the waits. Under Metal 4 the auto default now wires the drafter (about 1.9 GB more wired memory); `HY4_DFLY_UNWIRED=1` still forces it, with a warning. Only an explicitly unwired drafter goes into that set; vision-only files run on the Metal 3 queue. Metal 4 command-buffer errors were silent (Metal 4 reports them only to a commit feedback handler): every commit now carries one, and a failed command buffer stops the engine like the Metal 3 `cb.error` path. `DANKATTN_MTL4_FB=1` logs submits that waited more than 50 ms to start, `=2` every one (timing metadata only). Logits are unchanged: calib2048 score bytes identical before/after on both packs. `DANKATTN_MTL4=0` remains the Metal 3 fallback.

## v2026.11.28

### Engine Core & Refactoring
- **Shared C++ runtime (`engine/core/`):** extracted `env.h`, `pack.h`, `runtime.h`, `proto.h`, `cli.h`, `sample.h`, `pcache.h`, and `scheduler.h`, deduplicating `Lin`, `Raw`, `jload`, `parse_json`, `mmap_file`, `host_now`, `new_sample_buffer`, `Rec`, `PrefixCache`, the `OPUS`/`OPCX`/`OPMK` reader/inbox/cancel/mask-queue loop, adaptive prefill chunking, masked/logprobs sampling, and CLI helpers across Hy4, Inkling2, ERNIE-5.5, and Flash-Next.
- **Unified multi-engine build (`build.sh`):** `sh build.sh [all|hy4|inkling2|ernie55|flash|bench]` builds all four engines and GPU unit tests from one script; per-model `build_*.sh` wrappers delegate to it.
- **Modular Metal shaders (`engine/mtl.h`, `engine/kernels/mm2_epilogues.metal`, `engine/kernels/sampling.metal`):** added recursive local `#include "..."` expansion in `mtl::slurp()`, split model-specific epilogues (`EPI=1..5`, `epi3_regs`) out of `engine/kernels/mm2.metal`, and consolidated GPU top-k/top-p/min-p sampling into `engine/kernels/sampling.metal`.
- **Default Metal 4 command encoding (`engine/core/mtl4.h`, `DANKATTN_MTL4=1` default, `DANKATTN_MTL4=0` rollback):** `MTL4CommandQueue` + 16-deep serialized `MTL4CommandBuffer` ring (`flush()` early-commit with `signalEvent`/`waitForEvent`, encoder-tracked `_dispatched` barrier scoping with `MTL4VisibilityOptionNone` intra-encoder barriers, `add_unwired_buffers()` for unwired drafter/vision files) + pre-baked static `MTL4ArgumentTable` cache (`bind_baked()` across `mm`/`mm1`/`mmp`/`mmpg`) + `MTL4CounterHeap` GPU timestamp profiling (`gpu_ms` + native Metal 4 `dprof`) across ERNIE-5.5 (`auto_barrier=false` with scoped barriers), Hy4 (`step()` + DFly2 `draft()`), and Inkling2 (`step_core()` + `mtp_commit`/`draft`/`mtp_commit_lanes`/`draft_lanes`). Verified on M5 Ultra: Hy4 `0` diff `vtest`, `200/200` greedy match, `95.8` vs `92.4 tok/s` on `ids12k` (+3.7%), `127.1–131.7` vs `126.1 tok/s` on `chat_code_no_think`, zero 13 ms queue spikes; ERNIE-5.5 bit-exact on `p3_code` and `p5_needle4k` with `1,820.4` vs `1,780.9 tok/s` wall 4k prefill (+2.2%).
- **Unified Python chat frontend (`server/engine_frontend.py`):** consolidated `parse_chat_params`, `find_stop_cut`, `finish_reason_of`, `make_sse_chunk`, `make_usage`, and `run_chat_completion` across `hy4_server.py`, `ernie55_server.py`, `inkling2_server.py`, and `dankattn_server.py`.

### Shader Cache, Quantization & Paged KV
- **Disk-cached `MTLBinaryArchive` (`engine/mtl.h`):** caches compiled Metal pipeline states in `~/Library/Caches/DankAttn/metallib` keyed by device, OS, source hash, and defines (`DANKATTN_SHADER_CACHE=0` to disable), cutting warm Hy4 server startup to ~1.5–7s.
- **`W3` and `MXFP4` quantization tiers (`engine/kernels/mm2.metal`, `convert/layout.py`, `bench/quant_test.mm`):** added `WBITS=3` (`gs=64/128`, 12 B/lane) and `WBITS=41` (`MXFP4`, E2M1, `gs=32`) kernels, packing layouts, and GPU unit tests verified bit-exact (`0.000e+00` error across `mm1`/`mm2`/`mmp`, `M1==M16` `0` bit diffs).
- **Lossless Paged KV + Radix Prefix Tree (`engine/core/kv_radix.h`, `bench/kv_radix_test.mm`):** 128-token block-table pool with refcounted zero-copy prefix sharing, LRU leaf eviction, and `paged_kv` prefix cache save/restore; wired into Hy4 behind opt-in `HY4_PAGED_KV=1` (`0.000e+00` diff on `vtest`/`ntest 4`/`calib2048`).
- **Opt-in TurboQuant 4-bit KV compression (`HY4_KV4=1`, `engine/kernels/hy4.metal`, `engine/hy4/`):** hybrid Rademacher + `H_32` Walsh-Hadamard + 16-level Lloyd-Max Gaussian quantization on the 512-dim MLA latent (`kv_nope`) with 8-bit `k_rope` (`368 B/row` vs `640 B` `kv8` and `1152 B` `bf16` — 42.5% smaller than `kv8`, 68% smaller than `bf16`; cuts 131k-cap Hy4 state from `1.83 GB` → `1.39 GB`/slot). `Q` is rotated once before the key loop and `O` is inverse-rotated once after `h4_attn_merge` (zero Hadamard ops in the hot attention loop); verified bit-exact `0 diff` on `vtest` (M3, `DANKATTN_MTL4=1`, `HY4_PAGED_KV=1`), `400/400` exact greedy match on `spec`, and `KL=0.150` / `88.5%` top-1 vs `bf16` at 12k context.
- **Adaptive prefill chunking:** scales prefill chunk size dynamically based on available memory headroom.
- **Hy4 MoE split tuning & bandwidth probe (`engine/hy4/hy4.mm`, `bench/moe_bw.mm`):** added `bench/moe_bw.mm` (`sh build.sh bench`) to benchmark grouped MoE W4 unpack and geometry on M5 Ultra (confirming stock ALU unpack beats 256/16-entry LUTs and hits ~988 GB/s at `M=16`), added missing `moe_dn` `gs=128` (`sgs=1, ksplit=2`) override and bumped `moe_gu` `gs=64` to `sgs=4, ksplit=1`, cutting Hy4 12k decode/verify latency from `19.85 / 28.23 / 33.66 ms` to `19.58 / 27.90 / 33.25 ms` GPU (`1 / 5 / 8` rows, bit-exact `0` diffs on `vtest`).

### API & Serving
- **Anthropic Messages API (`server/anthropic_compat.py`):** native `/v1/messages` (non-streaming + SSE streaming) and `/v1/messages/count_tokens` registered automatically across all DankAttn servers.
- **Zero-dependency structured outputs with Jump-Forward Decoding (`server/json_schema_dfa.py`, `OPMK` + `OPFF`):** `response_format: {"type": "json_schema", ...}` with first-character bucketed `VocabMasker`, engine-side `OPMK` logit masking, and `JsonSchemaDFA.forced_prefix()` + `OPFF` batched jump-forward decoding (skips decode steps on deterministic JSON syntax, keys, `const`, and single-value `enum` spans across Hy4, ERNIE-5.5, and Inkling2).
- **Zero-copy UMA + GPU `OPMK`/logprobs sampling (`engine/core/sample.h`, `engine/core/gpu_sample.h`, `engine/kernels/sampling.metal`, `bench/sample_test.mm`):** eliminated the per-token 800 KB logits copy, extra 1-row prefill step, and 1.6 MB `partial_sort` allocation on `OPMK`/logprobs requests across Hy4, ERNIE-5.5, and Inkling2 (stack top-K + `-24` tail cut on direct UMA `logits_buf.contents`; optional GPU bitmask kernel `dank_sample_masked_lp` behind `DANKATTN_GPU_SAMPLE=1`, verified bit-exact in `sample_test`).
- **Single-port multi-model router (`server/router.py`):** serves multiple DankAttn engines behind one port with on-demand backend switching.
- **Consolidated pack auto-detection (`hy4/serve_hy4.sh`):** auto-detects `models/pack-dfly2b6` vs `models/pack-v4-h128-w6` and sets matching `HY4_CAP` / `HY4_SIDE_CAP`.

## v2026.11.26

### Hy4 DFly2-B6 & Inkling2 DFlash2
- **Hy4 DFly2-B6 drafter:** added `DFly2-B6` LatentMoE + Attention-Conditioned speculative drafter, made `HY4_QOS=1` default, and added bit-exact audit logging.
- **Inkling-2-Mini DFlash2:** added `DFlash2` block-diffusion drafter overlay, split-K SWA-2048 attention, and updated `v2026.11.26` model cards/docs.
- **ERNIE-5.5 docs:** corrected quantization description to hybrid `W2-g32`/`W2-g64` NF2 RTN.

## v2026.11.25

### Hy4 Engine & `pack-v4-h128-w6`
- **New default Hy4 pack (`Dankpaws/Hy4-flash-DankAttn-v4-h128-w6`, 119 GB):** saves ~32 GB of SSD storage over `v3` (`151 GB`) while maintaining held-out quality parity (`81.9%` WikiText-2 top-1 vs BF16 golden). Legacy `pack-g64-gptq-v3` remains available via `dankattn pull hy4-v3` (and an optional `u4-engram` revision on Hugging Face).
- **`u4_g32` 4-bit Engram table (`h4_eng_rows_q4`, `hy4/convert/build_engram.py`):** compresses `engram.bin` from `59.0 GiB` (`96 B/row` FP8) to **`36.9 GiB` (`60 B/row` affine `u4_g32`)**.
- **Block-128 Walsh-Hadamard rotation (`h4_wht128_pf`, `h4_wht128_dec`) & mixed-bit `moe.dn`:** adds `moe_dn_had: 128` support (`W4g128` + `W6g128@[1, 40, 41]`) with vectorized `bfloat4` loads/stores, 4-SG prefill TGs (`3.08 ms`/1024-row chunk), and `ctz(mask)` active-row decode dispatch (0-diff bit-exact).
- **Engram I/O acceleration (`engine/hy4/hy4.mm`):**
  - Lock-free 128 MB userspace direct-mapped row cache (`HY4_ENG_CACHE_MB`, seqlock per 68 B slot, ~1M hot `u4_g32` rows).
  - Sorted deduplicated `pread`s (`HY4_ENG_DEDUP=1`) eliminating redundant reads within a batch/chunk.
  - Dedicated `F_NOCACHE` prefill file descriptor (`HY4_ENG_PF_NOCACHE=1`) preventing long-context prefill Engram reads from evicting model weight pages.
  - Measured on M5 Ultra (`pack-v4-h128-w6`): **+3.2% 64k prefill** (`1,651 → 1,704 tok/s` wall) and **−31% to −64% Engram wait** in speculative decode (`0.58–0.95 ms/round`).
- **Speculation, kernels & serving:** fan-out-aware adaptive draft length (`HY4_DRAFT_ADAPT`), auto `HY4_SPLIT_TAB` per Apple Silicon tier, fused `EPI=5` & `mm1_h4_swiglu` in `engine/kernels/mm2.metal`, and `--idle-unload` support in `server/hy4_server.py` / `bin/dankattn`.

### Security & Hardening (All Engines & Servers)
- **HTTP front-end security (`server/engine_frontend.py` + all servers):** `Host`/`Origin` allowlist (`--allow-host` / `DANKATTN_ALLOW_HOSTS`), 128 MB request body cap (`413 Payload Too Large`), filtered `chat_template_kwargs`, and constant-time bearer auth.
- **Vision SSRF protection (`server/vision_preproc.py`):** public-IP-only remote image fetching with redirect, byte-size, and per-request image count limits.
- **Manifest & runtime safety (`engine/mtl.h`, `hy4`, `inkling2`, `ernie55`, `model.mm`):** manifest filename path-traversal validation (`check_pack_filename`), bounds-checked buffer offsets (`checked_file`), `0700` prefix cache directories, `posix_spawn` for `curl` in `ernie55.mm`, vendored `server/ernie_chat/` (`--trust-remote-code` opt-in), and `torch.load(..., weights_only=True)` across conversion scripts.

## v2026.11.23
- Added one-liner `install.sh` and unified `dankattn` CLI (`pull`, `run`, `serve`, `doctor`, `update`).
- Added ERNIE-5.5-Flash-Preview (`engine/ernie55/`) and Inkling-2-Mini (`engine/inkling2/`) Metal 4 engines.

## v2026.11.22
- Added `update.sh` one-liner updater and README Updating section.
