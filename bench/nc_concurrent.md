# NemoChonk concurrent serving benchmark

Run this standard-library Python client on the same machine as a dedicated
NemoChonk HTTP server. It submits synthetic sensor records to the streaming
chat route. It never reads a conversation log, invokes a tool, or flushes
the server cache. Save stdout as JSON Lines. There is one object per trial.

## Quick check

Start a dedicated loopback server in another terminal. The client defaults to
port 8345 and sends no bearer header. Use an isolated instance with authentication
off. Detailed timing defaults off, so enable it on both servers for a paired run.

```sh
DANKATTN_NC_TIMINGS=1 dankattn run nemochonk --port 8345
```

At `fb3e2ad`, `run` inherits the engine default `DANKATTN_NC_MTP_LMHEAD=0`.
The background `serve` launcher defaults to `32k`. Both default to
`DANKATTN_NC_FOURTH_MARGIN=0`. Record the launcher and any overrides.

Leave `DANKATTN_NC_LANES` unset and omit `--lanes` for automatic sizing (1–8).
Record the actual `lanes_capacity` after startup. Client `--streams 1` measures
one request on that server. Server `--lanes 1` selects single-slot mode, where
`DANKATTN_NC_RESUME` defaults to 0 instead of paged mode’s 1. Explicit paged
lanes change `DANKATTN_NC_PF_SLICE` from 1024 to 256 and change speculation,
branch caching and W8 dispatch defaults. `DANKATTN_NC_MASK_WAIT_US` and
`DANKATTN_NC_INDEX_MPP` both default to 0. See [all scheduling defaults](../docs/hardware.md#nemochonk-serving-defaults).

Run the client checks from the repository root.

```sh
python3 tests/test_nc_concurrent_bench.py
python3 bench/nc_concurrent.py --port 8345 --contexts 512 --streams 1 3 \
  --tokens 48 --rounds 2 --serial > serial.jsonl
python3 bench/nc_concurrent.py --port 8345 --contexts 512 --streams 1 3 \
  --tokens 48 --rounds 2 --reference serial.jsonl > concurrent.jsonl
```

Use this pair for correctness. A second run on the same server can reuse
cached prompts. For speed, compare concurrent runs on fresh launches of the
baseline and candidate. Keep pack, context cap, server flags, warm-up, trial
order and sampling identical. Record commit, pack revision, hardware, OS,
Python version and commands alongside the JSONL. Repeat with reversed launch
order. Include the independent width-one control. Compare trial wall time,
per-request first output and maximum pauses as well as token throughput.

## Workloads

The default uses approximately 8192 input tokens and widths 1, 2, 3, 4 and 8.
Two untimed `/tokenize` calls estimate tokens per record. The reported
`prompt` count is authoritative. The script skips targets at or above the
advertised context cap with a stderr diagnostic. Leave room for generation
and growing histories. Select sizes and widths that fit the machine. A
complete sweep can be expensive.

```sh
python3 bench/nc_concurrent.py --contexts 8192 32768 98304 262144 \
  --streams 1 2 3 4 8 --tokens 256 --sample > sweep.jsonl
```

Use `--cases` followed by one or more names to select a subset. The default
suite excludes session. Requests use low reasoning effort, seed 1 and
`--temperature 0` (greedy). Supply a positive temperature to sample with the
server's default min-p of 0.005. `--sample` collects system metrics. Keep sampling settings identical in paired runs.
Odd-numbered workers receive half of `--tokens` (default 256) to exercise uneven completion,
except in reserve and session. `--timeout` sets the socket timeout in
seconds (default 900).

| Case | Trial |
| --- | --- |
| independent | Each worker has a distinct dataset. Width one is the single-stream control. |
| shared | Workers have identical long system messages and different user turns. |
| warm-fork | Prime a root with about one quarter of the records, then launch the full width of siblings. Each replays the actual assistant reasoning and answer, then adds the same remaining records and a distinct reviewer instruction. Priming uses a 32-token limit and an eight-token thinking budget. |
| parent | One parent finishes a turn, waits for width minus one independent workers, then resumes with its answer and a new user turn. Compare `0.initial` and `0.resume`. |
| tools | Each worker starts with a scripted call and synthetic result, then continues independently. The next turn includes the actual streamed response. Defaults are `--rounds 4 --tool-records 128`. This measures continuation cost and cache reuse. It does not evaluate tool selection. |
| session | Prime the parent as in warm-fork. Width minus one workers each complete a first turn on the shared extension, then independently perform `--rounds` tool continuations. After all finish, resume the original parent with a scripted summary. |
| arrival | The last worker sends the long prompt once all short-prompt workers have streamed text. Check `active_at_arrival` for how many actually streamed text on both sides of dispatch. Zero means no observed overlap. |
| reserve | Workers request `--reserve` tokens (default 65536) with an eight-token thinking budget. The expected answer is exactly OK after stripping whitespace, with finish reason stop. The server can generate up to the requested limit if the model ignores the instruction. |

For warm-fork, compare `workers_seconds` (first worker dispatch through the last
worker's stream completion) and `seconds` (including priming). Compare each
worker's `cached` count against the `prompt` and `generated` counts of
`0.prime`. Reuse far beyond the primed length indicates reuse of the shared
extension. Width one measures continuation without a competing sibling.

### Synthetic tool results

Both tools and session declare `read_sensors` with a nonnegative integer
`page`. The benchmark validates completed calls, including replies consisting
only of calls. For each continuation it supplies a synthetic result for each
requested page. If the model made no complete call, the client inserts one
scripted call. These histories require fresh references after schema changes.

`tool_calls` counts completed calls from the model. If the server ends with
`length` after streaming part of a call, `truncated_tool_block` is true.
The output digest includes the partial block but the next turn omits it.
The client replaces random server call IDs with stable turn-local IDs before
hashing and replay. On a stream error it reports the trial, request ID and
a recognized error code, omitting server message text.

### Multi-agent session

```sh
python3 bench/nc_concurrent.py --cases session --contexts 8192 --streams 4 \
  --rounds 2 --tool-records 128 --tokens 48 --temperature 0.8 > session.jsonl
```

This runs 11 requests. After `0.prime`, workers 1–3 each send an initial
review request and two continuations. Worker limits alternate between
half and full, starting at half for odd reviewers. Each turn preserves the
worker's streamed reasoning, answer and any valid calls, then appends
synthetic results for the next request. No
worker waits for a sibling between turns. The parent receives a fixed
summary based on the workload sizes, independent of the text generated by
workers. Compare `workers_seconds` with total `seconds` and inspect `0.resume`
for reuse after the parent has been idle. The scripted summary keeps the
parent input comparable across runs even if worker answers diverge.

### Reference replay

Width one omits shared, parent, arrival and session. `--serial` uses one client thread
to replay the same logical workload. `--reference FILE` checks each executed
trial against a matching trial in that JSONL file. It compares request and
output SHA-256 digests, token counts and finish reason for every request ID.
The output digest covers accumulated reasoning, answer and tool calls, independent
of chunk boundaries. A different reply changes subsequent request digests in
a growing history. This checks replay consistency. Use the engine's numerical
tests for bit-exactness. An answer check failure, missing or mismatching
reference, invalid stream, or empty run exits nonzero.

## Reading a trial

* `seconds` covers the whole trial including client work after dataset creation.
  Request `start_s` is relative to trial start, and request `seconds` covers
  dispatch through SSE completion. `aggregate_tokens_s` and `tokens_s` divide
  generated tokens by these respective durations, including prefill and waits.
* `first_chunk_ms` and `last_chunk_ms` time the first and last nonempty reasoning,
  content or tool delta from dispatch. `chunk_gap_ms` summarizes gaps between those
  deltas. SSE can buffer or combine tokens. All distributions use nearest-rank
  P50, P95, P99 and P100 (maximum). Empty or unavailable measurements are null.
* `first_token_ms` measures server submission to receipt of the first raw token.
  `queue_ms` measures engine inbox to admission. `token_gap_ms` uses successive
  raw token deliveries. `decode_tokens_s` divides generated tokens after the
  first by their delivery interval. `aggregate_decode_tokens_s` divides the
  summed counts after each first token by the union of first-to-last token
  intervals on the server monotonic clock. Gaps during another request's
  prefill count if any stream is decoding. Time with no active decoder is
  excluded. These delivery timings include host scheduling.
* `cached` is reported prompt reuse. `computed` is prompt minus cached,
  including both new tokens and replayed history. `acceptance` is accepted
  drafts divided by proposed drafts. `tokens_per_verification` divides tokens
  emitted during verifications by passes that had proposals. The older
  `accepted_per_round` divides by all reported speculation rounds.
* `--sample` enables local sampling with a half-second wait between samples.
  `peak_rss_mib` is peak observed engine-process RSS from `ps`, using the PID
  from `/v1/metrics`. This does not isolate wired Metal memory. `mean_gpu_pct`
  averages system-wide device utilization from a single macOS AGXAccelerator
  registry entry when available. `peak_gpu_system_mib` is the highest observed
  device-wide "In use system memory" value from the same entry. This includes
  other GPU clients. Check sample counts, especially on short runs. Sampling
  adds overhead and may miss peaks. These fields cannot measure shader
  occupancy or memory bandwidth.

Older releases can omit detailed timing and verification fields. Keep those
nulls when comparing versions.


## NC1 result for `6e7abb5` (PR `#126`, merged at `c9cf72a`)

Single-lane NC1 overnight run on Apple M5 Ultra (96 GB, `iogpu.wired_limit_mb=90112`, AC power, `nemochonk-pack-prime-v2`, `LANES=1`, `MTP_LMHEAD=32k`, `FOURTH_MARGIN=0`):

- **Exactness & checks:** 2,305 requests, 0 errors, 0 retries, `power_valid: true`, **220/220** identical at `T=0` and **220/220** identical at `T=1` (`review_required: false`).
- **Decode medians:** `spec-on` **168.53 tok/s** (launches `[168.40, 168.65]`, `1.97` tok/round; vs `164.76` on `c2915c6`, **+2.3%**); `spec-off` **129.72 tok/s** (launches `[129.79, 129.66]`; vs `124.36` on `c2915c6`, **+4.3%**).
- **Prefill ladder:** 1K **5,195.28**, 8K **5,906.33**, 32K **5,719.68**, 100K **5,199.97** tok/s (**+10.1% to +13.4%** vs `c2915c6`).
- **Decode ladder:** 1K **128.13**, 8K **118.39**, 32K **116.25**, 100K **110.98** tok/s (**+3.4% to +4.2%** vs `c2915c6`).
- **Turns:** 10 pairs, 290/302 (96%) reused, turn-2 prefill **24.1 ms**.
- **Streams (`LANES=1`):** 1: 154.01 (TTFT 0.07 s), 2: 165.49 (0.75 s), 4: 168.02 (2.40 s), 8: 168.73 (5.63 s) tok/s per-user decode median.
- **Peak wired:** 79.11–79.51 GB.
