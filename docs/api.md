# API Reference

`dankattn run <model>` starts a local HTTP server bound to `127.0.0.1`. Pass `--port <port>` to override the default port.

## Base URLs and Default Ports

| Model | Default Base URL | CLI command |
| :--- | :--- | :--- |
| `qwen4-35b` / `qwen4-35b-w8` / `qwen4-35b-prime` | `http://127.0.0.1:8344/v1` | `dankattn run qwen4-35b` |
| `inkling2` | `http://127.0.0.1:8342/v1` | `dankattn run inkling2` |
| `hy4` | `http://127.0.0.1:8341/v1` | `dankattn run hy4` |
| `ernie55` | `http://127.0.0.1:8343/v1` | `dankattn run ernie55` |

If you set `--api-key <key>` (or `DANKATTN_API_KEY`), pass `Authorization: Bearer <key>` on every request except `/health`.

## Endpoints

| Method & Path | Availability | Purpose |
| :--- | :--- | :--- |
| `POST /v1/chat/completions` | All models | OpenAI Chat Completions (streaming, tool calls, JSON schema, `prediction`, `speculate_buffers`, vision on Qwen4) |
| `POST /v1/completions` | All models | OpenAI legacy text completions |
| `POST /v1/responses` | All models | OpenAI Responses API compatibility |
| `POST /v1/messages` | All models | Anthropic Messages API compatibility (including vision on Qwen4) |
| `POST /v1/infill` | Qwen4 (`DANKATTN_LANES >= 1`) | Parallel multi-hole in-place code editing over 2D SSE |
| `POST /v1/parallel` | Qwen4 (`DANKATTN_LANES >= 2`) | Parallel multi-region / multi-file generation (explicit `regions` or Auto-Skeleton) |
| `GET /v1/models` | All models | Loaded model metadata and capabilities (`vision`, `parallel_2d`) |
| `POST /tokenize` | All models | Token count / IDs (includes expanded image token count on Qwen4) |
| `GET /health` | All models | Server and engine readiness |
| `GET /metrics` | All models | Prometheus metrics (`GET /v1/metrics` returns JSON) |

---

## Chat choices and usage

Omit the token limit to accept the server default. An explicit limit must be positive. Each of the 1–16 choices has its own grammar, stop matcher and seed. Streaming clients can request a separate final usage event with `stream_options.include_usage=true`. A stream that terminates with an error has no success marker.

The server counts the prompt once, uses the smallest cached prefix across choices and sums generated tokens. Prefill time sums the work across choices. Wall time uses the longest choice. For structured output, check `usage.dankattn.schema.valid`. With multiple choices, `schema.choices` contains individual validation results in index order.

Grouped, constrained, penalized and explicitly strict requests fail on engine loss because a partial replay could change their result. Other requests can resume by prefill. Set `DANKATTN_RESUME=0` to disable recovery.

## Qwen4 sampling

`min_p` accepts values from 0 to 1 and defaults to 0. After temperature scaling and top-k selection, the sampler drops candidates below `min_p` times the most likely token's probability. It then applies `top_p`. With a unique maximum, `min_p=1` leaves only that token. Greedy decoding ignores the probability filters.

The native sampler handles up to 64 candidates. Larger `top_k` values use full logits and may take longer. Requesting `logprobs` alone preserves the native sampler's token choice. Grammar masks, penalties and logit bias can change the distribution. A `start_group` containing a full-logit request uses the pool's per-lane sampler and checkpoint reuse instead of the shared prefill fork.

Read `/v1/models` before sending images or parallel work. Image inputs require an active vision tower. The `infill` capability requires one lane and `parallel_2d` requires two.

An independent request uses a lane only if it can retain the output allowance available on the largest slot. It may queue longer as a result. To start a group, send one text request per lane with `n=1` and a shared `start_group.id` and `start_group.count` (2 to 16, up to the configured lane count). Use each zero-based `start_group.index` exactly once. Explicit groups use the lane context limit. A complete group can wait for earlier work to drain. The timeout applies while members are missing.

The tokens that close a thinking block count against the output limit. Requests combining a thinking budget and full logits use single-step sampling so that forced tokens receive matching logprobs and penalty counts. An explicit positive thinking budget cannot force closing tokens inside a grammar.

## Predicted Outputs & Burst Speculative Editing

All four engines wire DankAttn's shared prediction index (`engine/core/burst_edit.h`) into `/v1/chat/completions`:

- **OpenAI standard (`prediction`)**: single-file fast-apply mode.
  ```json
  "prediction": {"type": "content", "content": "<existing file text>"}
  ```
- **Multi-file working set (`speculate_buffers`)**: pass a list of open buffers/files; the engine indexes all of them without biasing away from conversation history.
  ```json
  "speculate_buffers": ["<file 1>", "<file 2>"]
  ```

On **Qwen4**, matched spans escalate to a 32–256-row prefill-path burst verifier (and conversation history / `<think>` blocks are indexed automatically even without `prediction`). On **Inkling-2, Hy4, and ERNIE-5.5**, matched prediction spans are proposed directly into each engine's speculative verifier up to its per-round draft cap. Plain chat and novel generation run at normal speed with no penalty.

### Experimental Qwen4 edit drafts

Set `DANKATTN_TRANSFORM=1` before launching the server to try repeated
edits in speculative slot generation. It defaults off. The slot learns
short replacements, insertions and deletions from verified tokens in
this reply. Two matching examples can establish a paired change around
a varying argument, such as wrapping `parse(v1)` as `validate(clean(v1))`. Every proposed token still passes through the target.
The table is discarded after generation. Joint pool lanes keep their
existing drafter.

For a single-choice text chat with tools, the Qwen4 encoder can recover
a second, unnumbered copy of consecutive lines in a recent OpenCode
`<content>` result. Only the prediction buffer sees this copy. The
conversation still contains the original line numbers. Explicit
`prediction` and `speculate_buffers` take precedence. Short output
budgets, disproportionately large reads and tools limited to substring
replacement skip the extra copy. This feature does
not write files, execute tools or repair formatting mistakes.

With transforms on, set `DANKATTN_TRANSFORM_MEMORY=1` to draft the next
file from a migration in this conversation. This second switch defaults
off. The server reconstructs one rule from the last eight tool exchanges
within the current user turn. It needs numbered `read` results from
line 1, an acknowledged full `write` to the first path and a read of
another path with the same extension. It accepts the success messages
`File updated.`, `File written successfully.` and `Wrote file successfully.`
and can look past retries and passing `test` calls.

The first file needs three aligned examples of the same change. A rule
can copy varying identifiers and numbers into new positions. At least
two lines must match in the new file. The server replays up to three
completed read/write pairs in order. On each later file, it compares
the rule's proposed changes with the acknowledged write. Only lines the
rule would change count. At least two must match exactly and at least
80% must agree. A single exception among five changes can pass this
test. Weaker evidence pauses reuse. An unrelated pattern with no
matching lines can start independently.

When at least three predictions all fail and the write demonstrates
a competing rule, the server can keep both options. Both must change
the same lines in the next file, differ on at least two of them and
fit together in the ordinary read budget. The shared token prefix
ends before the first disagreement. Separate suffixes let lookup
follow the target's output. A later matching write restores a single
rule.

The score is reconstructed from client-supplied history, which may be
wrong. There is no shared migration cache. Missing history or a new
instruction resets confidence. A paused rule leaves the ordinary read
draft intact. The target still verifies every proposal. With aggregate
statistics on, `EDIT_CONFIDENCE` records the decision and latest hit and
miss counts. A `split` decision indicates competing drafts.
`EDIT_MEMORY lines=N` counts lines in a single transformed draft.

Qwen4 text replies without tool calls preserve leading and trailing
whitespace in both streaming and non-streaming mode, independent of the
experiment. For tool strings the newline before `</parameter>` is a
delimiter. A terminal newline in the value needs a second newline.
Clients that write files can make the final newline a separate boolean
argument. The server never adds one to a string.

See the [edit replay](../bench/edit_replay.md) for verification and
optional aggregate diagnostics.

### Example: `prediction` buffer request

```sh
curl http://127.0.0.1:8344/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b",
    "temperature": 0,
    "messages": [
      {
        "role": "user",
        "content": "Change retries from 3 to 5 and return the full YAML:\n\nservice:\n  name: ingest\n  retries: 3\n  timeout_s: 30\n"
      }
    ],
    "prediction": {
      "type": "content",
      "content": "service:\n  name: ingest\n  retries: 3\n  timeout_s: 30\n"
    }
  }'
```

---

## Multi-Hole Infill (`POST /v1/infill`)

Available on Qwen4 when serving with lanes (`DANKATTN_LANES >= 1`). Place `[[EDIT:id]]` or `[[MASK:id]]` markers in `code`; the server prefills the shared file once on Lane 0, forks the KV + GDN state across lanes, decodes all holes simultaneously, and stitches the result back into `code`.

For both edit endpoints, treat deltas as previews. Apply changes only after `done`. Discard previews on a region error, length limit or disconnect. Repeated markers share a replacement. Explicit hole IDs must be unique and refer to original markers. Omitted markers remain untouched, and generated text is never scanned for new markers.

### Request fields

- `code` (string, required): source file containing `[[EDIT:id]]` or `[[MASK:id]]` markers.
- `holes` (array, optional): per-hole instructions (`[{"id": "validate", "instruction": "..."}]`). If omitted, markers in `code` are extracted automatically.
- `instructions` (string, optional): global instructions applied to all holes.
- `stream` (bool, default `false`): when `true`, streams 2D multi-cursor SSE events.
- `max_tokens` (int, default `512`), `temperature` (float, default `0.0`), `top_p` (default `1.0`), `top_k` (default `0`), `seed` (default `42`), `reasoning_effort` (default `"off"`).

### Example: streaming `/v1/infill`

```sh
curl -N http://127.0.0.1:8344/v1/infill \
  -H "Content-Type: application/json" \
  -d '{
    "code": "def parse_port(raw: str) -> int:\n    [[EDIT:validate]]\n\ndef format_addr(host: str, port: int) -> str:\n    [[EDIT:format]]\n",
    "holes": [
      {"id": "validate", "instruction": "Parse integer and raise ValueError if not in 1..65535."},
      {"id": "format", "instruction": "Return host:port, bracketing IPv6 addresses."}
    ],
    "stream": true,
    "temperature": 0
  }'
```

### Streamed SSE output

```text
event: init
data: {"id": "infill-a1b2c3d4e5f6", "model": "qwen4-35b", "code": "...", "holes": [{"id": "validate", "marker": "[[EDIT:validate]]", "instruction": "...", "index": 0}, {"id": "format", "marker": "[[EDIT:format]]", "instruction": "...", "index": 1}]}

event: region_delta
data: {"id": "validate", "index": 0, "delta": "port = int(raw)\n"}

event: region_delta
data: {"id": "format", "index": 1, "delta": "if \":\" in host:\n"}

event: region_done
data: {"id": "validate", "index": 0, "tokens": 24, "text": "port = int(raw)\nif not 1 <= port <= 65535:\n    raise ValueError(f\"invalid port: {port}\")\nreturn port"}

event: region_done
data: {"id": "format", "index": 1, "tokens": 18, "text": "if \":\" in host:\n    return f\"[{host}]:{port}\"\nreturn f\"{host}:{port}\""}

event: done
data: {"regions": {"validate": "...", "format": "..."}, "stats": {"lanes": 2, "total_tokens": 42, "per_lane_tokens": [24, 18], "wall_s": 0.14, "aggregate_tok_s": 300.0}, "code": "def parse_port(raw: str) -> int:\n    port = int(raw)\n    ..."}
```

When `"stream": false`, the endpoint returns a single JSON object with `id`, `model`, `regions`, `stats`, and the stitched `code`.

---

## Parallel Generation (`POST /v1/parallel`)

Generates multiple independent regions or files concurrently across Qwen4's forked lanes using the same 2D SSE event format (`init`, `region_delta`, `region_done`, `done`).

- **Explicit regions:** pass `prompt` plus `regions: [{"id": "parser.py", "spec": "..."}, ...]`.
- **Auto-Skeleton mode:** omit `regions` and pass `prompt` (plus optional `lanes`, default `min(4, max_lanes)`); Lane 0 plans a shared interface contract and splits the task into `lanes` parallel writers automatically.

```sh
curl http://127.0.0.1:8344/v1/parallel \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Build a tiny key-value store in Python.",
    "regions": [
      {"id": "store.py", "spec": "In-memory dict store with get, set, delete, and TTL."},
      {"id": "test_store.py", "spec": "unittest suite covering get, set, delete, and TTL expiry."}
    ],
    "temperature": 0.2,
    "stream": false
  }'
```
