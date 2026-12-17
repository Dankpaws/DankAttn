# DankAttn v2026.12.16 · Thousand Minds, native tools and a 1M context that grows on demand

[24 merged PRs since v2026.12.13](https://github.com/Dankpaws/DankAttn/compare/v2026.12.13...v2026.12.16)

**v2026.12.16 is built for how you actually work with local models.** Real coding sessions are not neat single-turn chats. You spin up subagents, paste a screenshot mid-conversation, edit an earlier turn, and push past 100K tokens without wanting your machine to bog down. This release keeps your caches warm across every one of those transitions, grows a 1M context only as you use it, and introduces **Thousand Minds** so Qwen4 can explore parallel answers while paying for shared history once.

> [!IMPORTANT]
> **Upgrading a tool client?** Non-strict tool calls (`strict` omitted or `false`) now pass parsed arguments through once on a schema mismatch instead of rejecting them at delivery. Review [Tool calling and thinking turns](#tool-calling-and-thinking-turns) before upgrading. Ordinary chat stays direct by default, and native tools are opt-in.

## Highlights

- **Thousand Minds (`/v1/minds/*`, `/minds-ui`)**: Sample up to 1,024 seeds while evaluating shared token prefixes once. On a constrained 256-seed task, Qwen4 took **222 evals on Prime and 215 on W4**, down from 3,328 independent evals.
- **Seven native operations (`/v1/native/{name}`)**: `solve`, `parallel`, `transform`, `verify`, `repair`, `compare`, and `plan` run on the same Qwen4 server and are exposed as MCP tools through the OpenCode/OpenChamber adapter. Opt in per request with `"native":"auto"` or `"max"`.
- **Caches survive real coding turns**: Adding a first screenshot after a 40K-token text chat reused **39,740 tokens** (prefill fell from **5,464 ms to 87 ms**). Branch edits after DFlash2 wrap reused **8,192 tokens**, and returning turns resume while subagents stream.
- **On-demand 1M KV allocation**: Eligible 1M Prime pools start with 262,144 rows and grow as needed, cutting median system wired memory at 166K from **77.12 to 65.36 GiB** (lending-off comparison) while keeping pooled lending active by default.
- **Tool-calling and grammar fixes**: `strict: true` is enforced end-to-end, warm parameter-name grammar masks dropped from **403 ms to 0.85 ms**, Python `True`/`False` values coerce cleanly for boolean parameters, and empty thinking-only turns get one continuation before failing cleanly.
- **Verified speed and parity**: **258.06 tok/s** (Prime) and **282.72 tok/s** (W4) with DFlash2, **110/110** exact match against plain decode, and 1M-token needle retrieval at 1,048,310 tokens.

## Thousand Minds

Ask Qwen4 to explore 16 answers to a problem. As long as those answers share a token history, **Thousand Minds evaluates that history once**. The seeds sample independently, and the engine forks the state when their answers diverge. You can inspect every choice, vote on a result, or let the new native solver decide when to stop.

Try the local demo at `/minds-ui` or send this request to a running Qwen4 server.

```sh
curl -fsS http://127.0.0.1:8344/v1/minds/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Choose a color.","enum_choices":["red","green","blue"],"seed":42,"n":16,"max_tokens":16}'
```

The response groups identical answers. Use `choices[seed_to_choice[i]]` to recover the choice for each seed. Compare `minds_stats.shared_evals` with `minds_stats.independent_evals` to see how much work the samples shared.

In the [#81 study](https://github.com/Dankpaws/DankAttn/pull/81), a constrained 256-seed task took **222 token evaluations on Prime and 215 on W4**. Evaluating each sequence separately would have taken 3,328. In a separate unconstrained test, all 16 seeds matched their individual runs token for token, including stop reasons, on both packs.

That saving depends on how long the answers stay together. Open-ended code can diverge early. Each branch needs state, and evaluation counts alone cannot predict elapsed time. The HTTP limit is 1,024 seeds. Start small.

Use `/v1/minds/chat/completions` for messages or `/v1/minds/solve` for weighted voting, adaptive stopping and constrained search. [Thousand Minds API and examples](https://github.com/Dankpaws/DankAttn/blob/v2026.12.16/docs/api.md#thousand-minds-for-qwen4)

## Seven native operations on the model you already serve

The [native API](https://github.com/Dankpaws/DankAttn/blob/v2026.12.16/docs/native-api.md) runs on the same Qwen4 server and pack. Each operation is available at `POST /v1/native/{name}`. The [OpenCode and OpenChamber adapter](https://github.com/Dankpaws/DankAttn/blob/v2026.12.16/integrations/openchamber/README.md) exposes all seven as MCP tools. OpenCode keeps control of permissions, history and cancellation. [#83](https://github.com/Dankpaws/DankAttn/pull/83) · [#86](https://github.com/Dankpaws/DankAttn/pull/86)

| Operation | When to use it |
| --- | --- |
| `solve` | Explore alternatives, vote on explicit answers and review disagreements. |
| `parallel` | Send up to six independent jobs with shared context and get the results in input order. |
| `transform` | Supply up to four before-and-after examples and apply the same edit to new text. |
| `verify` | Check candidates against a JSON Schema, run trusted tests where enabled, or request a model review. |
| `repair` | Give the model a failing candidate and the failure report, then check its proposed fix. |
| `compare` | Evaluate competing approaches against your criteria. |
| `plan` | Identify dependencies, parallel work and checks before taking action. |

For example, check two candidates locally without enabling code execution.

```sh
curl -fsS http://127.0.0.1:8344/v1/native/verify \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Check candidates","candidates":["42","false"],"schema":{"type":"integer"}}'
```

The first candidate passes. The second fails because it is a boolean.

**Routing.** Set `"native":"auto"` on eligible chat requests to let Qwen4 choose an operation. Use `"native":"max"` for a larger search budget or `"native":"direct"` for ordinary generation. Chat Completions, Messages and Responses carry the option. Turns with client tools stay under client control. Inspect `X-DankAttn-Native` and `native_meta` to see the route. Native streaming starts after answer selection.

**Adaptive solving.** With Python tests enabled, the solver explores batches of eight seeds and can repair a failed attempt using test feedback. It stops when it has enough passing candidates, hits the deadline or reaches its search limit. Repeated identical passing programs can end the search early. Agreement measures how often candidates match. Hidden tests can still uncover mistakes.

**Scheduling and cancellation.** Eligible jobs can share the worker pool with chat. Constrained and test-backed searches can still occupy the engine exclusively. In ten disconnect tests on the integrated build, all four active samples per test cancelled and the queue drained.

**Longer answers and tool recovery.** Max mode on the native endpoints now defaults to 4,096 tokens per candidate and accepts up to 8,192. For managed OpenCode sessions, put `[dankattn mode=max budget_ms=120000 max_tokens=4096]` on the first line of a new turn. The shared deadline still applies. After an empty tool listing, the updated adapter checks for recovery and asks the client to refresh its tools.

## What stays warm across turns

The following measurements come from focused PR tests. The [integrated results](#measurements) below use the release build.

### Keep chatting while workers arrive [#64](https://github.com/Dankpaws/DankAttn/pull/64)

Your main chat now keeps its prefix even when subagents spin up mid-turn, including when it started decoding alone after borrowing a sibling's prefix. If a worker arrives during a tool call, the returning turn can resume prefill while another reply is still streaming. This prioritizes the returning user and can increase gaps in other streams.

### Add a screenshot after a long text conversation [#65](https://github.com/Dankpaws/DankAttn/pull/65)

The first image runs on the main slot. Prime can now copy matching text from an idle worker and keep a checkpoint for later edits. In a 40,023-token test, the first image reused **39,740 tokens**. Prefill fell from **5,464 ms to 87 ms**. Editing the history still allowed 32,768 tokens of reuse. The engine checks image content so changed pixels cannot silently reuse stale vision state.

### Edit a branch after the draft cache wraps [#79](https://github.com/Dankpaws/DankAttn/pull/79)

A rewind now restores the DFlash2 draft window when available. Otherwise the engine picks an earlier checkpoint with enough text to rebuild it. In a 9,000-token replay, the main slot and worker each reused **8,192 tokens** on both packs. All 26 fixed-schedule comparisons matched uninterrupted references for draft IDs, accepted counts and emitted IDs, including the 10,240 and 10,241-token boundary.

Each model keeps at most one spare 10 MiB draft snapshot. After pending copies finish, the scheduler removes excess buffers from Metal 4 residency. A lane rotation test released 90 MiB on each pack.

## Memory and delivery at long context

The previous release could lend unused main-slot capacity to workers. v2026.12.16 adds on-demand allocation for the main slot and eligible pooled workers. On eligible Prime pools, a 1M context starts with 262,144 rows of KV storage and grows as you need it. Extra worker rows are released before the main slot expands. A 1M Prime slot can still lend up to 249,856 tokens each to three workers while space permits. Those workers and the conversation share the same capacity. [#84](https://github.com/Dankpaws/DankAttn/pull/84) · [#88](https://github.com/Dankpaws/DankAttn/pull/88)

**Leave `DANKATTN_LAZY_KV` and `DANKATTN_KV_INIT_CAP` unset** for automatic pooled growth. Forcing lazy mode changes the lending behavior. Set `DANKATTN_LAZY_KV=0` to restore eager allocation.

In a separate Prime comparison with lending disabled, lazy KV reduced median system wired memory at 166K from **77.12 to 65.36 GiB**. Decode rose from 175.22 to 181.55 tok/s. Growing a live cache can still pause generation.

On the integrated default profile, eight synchronized counting requests were followed by one 768-token story. Across three fresh Prime starts, the longest gap during that story was **14.03 ms**. Overlapping arrivals remain harder. One concurrent case reached **462 ms** between visible chunks.

## Tool calling and thinking turns

- **Strict tools.** Chat Completions, Messages and flat Responses function definitions now carry `strict: true` through to grammar enforcement and delivery checks. The flag stays out of the model prompt. A schema mismatch returns `invalid_tool_arguments`. [#73](https://github.com/Dankpaws/DankAttn/pull/73) · [#82](https://github.com/Dankpaws/DankAttn/pull/82)
- **Non-strict tools.** With `strict` omitted or false, the client receives parsed arguments once, even on a schema mismatch. This lets OpenCode return a useful correction to the model instead of retrying the same rejected call. **Validate before execution.** Malformed calls, duplicate parameters and unknown tools still fail. Set `DANKATTN_STRICT_TOOL_VALIDATION=1` to enforce every schema at delivery. [#85](https://github.com/Dankpaws/DankAttn/pull/85)
- **Faster parameter names.** Two cached token classes replace a scan of the 248K vocabulary. On an M4 Pro CPU, constructing a warm parameter-name mask took 0.85 ms versus 403 ms previously. This timing covers one grammar mask. [#70](https://github.com/Dankpaws/DankAttn/pull/70)
- **Boolean arguments.** Qwen4 converts Python-style `True` and `False` to JSON booleans for parameters declared as boolean. String parameters retain their original meaning. [#71](https://github.com/Dankpaws/DankAttn/pull/71)
- **Thinking without an answer.** Eligible turns get one continuation within the original output budget. If the turn still ends empty, JSON clients receive HTTP 422 with `empty_response`. Streams receive a terminal error. [Eligibility and recovery](https://github.com/Dankpaws/DankAttn/blob/v2026.12.16/docs/api.md#a-qwen4-turn-that-ends-during-reasoning) · [#63](https://github.com/Dankpaws/DankAttn/pull/63)

## Measurements

Qwen4-35B-A3B on a 96 GB M5 Ultra Mac Studio, 64 GPU cores, macOS 27.0.1. The server used KV8, one 1,048,576-token slot, eight pooled lanes and no disk cache.

| Pack | Plain decode | DFlash2 decode | Speedup | Retained 106K chat |
| --- | ---: | ---: | ---: | ---: |
| Prime | 138.63 tok/s | **258.06 tok/s** | 1.86× | 178.76 tok/s |
| W4 | 141.99 tok/s | **282.72 tok/s** | 1.99× | 194.12 tok/s |

The first two columns average two launch medians across the same 110 SPEED-Bench prompts, reversing launch order. Speedup compares the two modes on [measured build b827413](https://github.com/Dankpaws/DankAttn/commit/b8274130b49c33f82b6f91c405f83a1e4a831d1d). The final changes affect native jobs and tool discovery. These runs used direct chat. The last column averages two separate follow-up requests. The December 13 single-slot numbers used a different serving profile. [Per-launch measurements, controls and limitations](https://github.com/Dankpaws/DankAttn/blob/v2026.12.16/docs/benchmarks/qwen4-rc1.md) · [Download the pass results](https://github.com/Dankpaws/DankAttn/blob/v2026.12.16/docs/benchmarks/data/qwen4-rc1-speed.json)

### What passed

- On both packs, plain and speculative text matched on **110/110 prompts** at temperatures 0 and 1 in each launch order. Both retrieved a planted code from **1,048,310 tokens** without prefix reuse.
- Prime and W4 matched eager hashes across the 256K and 512K growth boundaries, recovered 4,063/4,063 disk rows and restored 8,192 and 12,288 rows on both Metal copy paths.
- The [Studio gate](https://github.com/Dankpaws/DankAttn/actions/runs/49957796010) passed Prime, W4 and Hy4-flash v4. Three split-K checks each recorded 0/65 mismatches. [CPU CI](https://github.com/Dankpaws/DankAttn/actions/runs/49903003912) passed. The tool matrix passed 60 cases across the three API formats.

### What still fails

**38 of 46 release workload checks passed.** All eight failures were model-answer errors on the tool-retry eval, not server crashes: across both packs and both builds, the model requested the correct file twice and then answered 7 instead of 42. Valid tool calls did not guarantee a correct final answer.

The adaptive solver passed the original six tasks on both packs. On six additional tasks it passed five on each pack. The ranking solution passed visible tests and failed hidden tests. The previous solver passed that task. These were single trials per task.

## Metal, diagnostics and pack development

- Qwen4 checks BF16 and INT8 cooperative matrix layouts at startup and stops on incompatible hardware. Metal 4 layer dumps now keep their debug buffers resident. [#12](https://github.com/Dankpaws/DankAttn/pull/12) · [#15](https://github.com/Dankpaws/DankAttn/pull/15)
- MTP gather storage now follows the verified row bound. The prefill target keeps its existing allocation. [#78](https://github.com/Dankpaws/DankAttn/pull/78)
- The driver reports pruning statistics before releasing its buffers, fixing a shutdown crash with Metal 4 disabled. [#87](https://github.com/Dankpaws/DankAttn/pull/87)
- Optional Metal 4 diagnostics separate queue preparation, commit and time to GPU start. A negative interval records overlap. The [stream gap checker](https://github.com/Dankpaws/DankAttn/blob/v2026.12.16/tests/check_stream_gaps.py) compares request timing, outputs and cache reuse across pool replays. [#77](https://github.com/Dankpaws/DankAttn/pull/77) · [#80](https://github.com/Dankpaws/DankAttn/pull/80)
- [W4 sweep](https://github.com/Dankpaws/DankAttn/blob/v2026.12.16/tools/w4_sweep.py) requantizes one dense group at a time in a copy and measures the change in negative log likelihood against the original pack. [#72](https://github.com/Dankpaws/DankAttn/pull/72)

## Upgrade checklist

1. Install matching server and engine builds. Check `dankattn version` and `dankattn doctor` before restarting. [Installation guide](https://github.com/Dankpaws/DankAttn/blob/v2026.12.16/docs/install.md)
2. Run `dankattn models`. Active support covers Prime, W4 and Hy4-flash v4. The original Qwen4 W8, Inkling-2-Mini and ERNIE-5.5-Flash-Preview remain selectable as legacy packs. No installed pack is replaced automatically. [Support policy](https://github.com/Dankpaws/DankAttn/blob/v2026.12.16/docs/support.md) · [#59](https://github.com/Dankpaws/DankAttn/pull/59)
3. Check client validation for non-strict tools. Leave Python execution disabled on shared servers. Only enable `DANKATTN_MINDS_ALLOW_CODE=1` for trusted tests in an isolated environment.
4. For a background Prime server, run `dankattn serve qwen4-35b-prime start` followed by `dankattn serve qwen4-35b-prime smoke`. Check `capabilities.native_intelligence` in `GET /v1/models` before connecting the adapter.

## Contributors

Thanks to [ElMaxito](https://github.com/ElMaxito) for the grammar optimization, boolean handling, Messages support and W4 sweep, and to [chriskzy](https://github.com/chriskzy) for the Metal layout and diagnostic fixes. [Dankpaws](https://github.com/Dankpaws) led the engine, server, integration and qualification work, including the restored [engine overview and historical benchmarks](https://github.com/Dankpaws/DankAttn/pull/69).
