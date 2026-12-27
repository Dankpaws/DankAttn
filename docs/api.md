# API Reference

`dankattn run <model>` starts a local HTTP server bound to `127.0.0.1`. Pass `--port <port>` to override the default port.

## Base URLs and Default Ports

The CLI name selects a pack when you launch the server. Use the ID from `GET /v1/models` in
your client. Both [active Qwen4 packs](../README.md#models) report the same ID.

| CLI command | Default base URL | API model ID |
| :--- | :--- | :--- |
| `dankattn run qwen4-35b-prime` | `http://127.0.0.1:8344/v1` | `qwen4-35b-a3b` |
| `dankattn run qwen4-35b` | `http://127.0.0.1:8344/v1` | `qwen4-35b-a3b` |
| `dankattn run hy4` | `http://127.0.0.1:8341/v1` | `hy4-flash` |
| `dankattn run nemochonk` | `http://127.0.0.1:8345/v1` | `nemochonk` |

For [legacy packs](support.md#legacy-packs), the original `qwen4-35b-w8` also uses port 8344,
`inkling2` uses 8342 and `ernie55` uses 8343. The table below covers Qwen4 and Hy4.
NemoChonk also registers chat and text completions, Responses, Messages,
model discovery, tokenization, health, load and metrics. Its advertised
`max_group` is 1. Use independent requests for [concurrent serving](../bench/nc_concurrent.md).

## Authentication and disconnects

Authentication defaults off. With a nonempty `DANKATTN_API_KEY` or `--api-key <key>`, send
`Authorization: Bearer <key>` on every path except exactly `/health`, including models,
metrics, tokenization and compatibility routes. A missing or incorrect bearer returns
HTTP 401 (`invalid_api_key`). Host and Origin checks still apply to health probes.

With `server/router.py`, clients authenticate to the router. It removes
`DANKATTN_API_KEY` and `OPUS_API_KEY` from the backend environment and connects over
loopback. Keep those backend ports private. A directly launched server checks its own key.

Disconnecting cancels unfinished completion choices, including submissions that finish
admission late. Stream cleanup also runs if sending the HTTP headers fails before the
first body chunk. The router interrupts abandoned backend I/O and keeps the model
in use until the worker or stream reader finishes cleanup.

## Request limits

The router and model servers accept up to 256 nested JSON containers. Each
object or array on a path counts once, including the outer request object.
Sibling fields and brackets inside strings do not add depth. Deeper requests
return HTTP 400 before generation. The separate body size limit defaults to
128 MiB. Set it with `--max-body-mb` or `DANKATTN_MAX_BODY_MB`. Exceeding
the size limit returns HTTP 413.

Request strings and property names must be encodable as UTF-8. A valid
escaped UTF-16 pair represents one character. An unpaired surrogate returns
HTTP 400. Chat message content may be a string, a list of parts or null.
Each part with `"type": "text"` must have a string `text` field.

## Endpoints

| Method & Path | Availability | Purpose |
| :--- | :--- | :--- |
| `POST /v1/chat/completions` | Qwen4 and Hy4 | OpenAI Chat Completions (streaming, tool calls, JSON schema, `prediction`, `speculate_buffers`, vision on Qwen4) |
| `POST /v1/completions` | Qwen4 and Hy4 | OpenAI legacy text completions |
| `POST /v1/responses` | Qwen4 and Hy4 | OpenAI Responses API compatibility |
| `POST /v1/messages` | Qwen4 and Hy4 | Anthropic Messages API compatibility (including vision on Qwen4) |
| `POST /v1/infill` | Qwen4 and Hy4, one lane per hole | Parallel multi-hole in-place code editing over 2D SSE |
| `POST /v1/parallel` | Qwen4 and Hy4, at least two lanes | Parallel multi-region / multi-file generation (explicit `regions` or Auto-Skeleton) |
| `GET /v1/models` | Qwen4 and Hy4 | Loaded model metadata and capabilities (`vision`, `parallel_2d`) |
| `POST /tokenize` | Qwen4 and Hy4 | Token count / IDs (includes expanded image token count on Qwen4) |
| `GET /health` | Qwen4 and Hy4 | Server and engine readiness |
| `GET /v1/load` | Qwen4 and Hy4 | Lane count, running and waiting requests, decode and prefill counters |
| `GET /metrics` | Qwen4 and Hy4 | Prometheus metrics (`GET /v1/metrics` returns JSON) |

## Prompt reuse in `usage`

The engine automatically reuses prompt prefixes held in a slot, a lane or the SSD prefix cache. When present, the usage fields below report reuse from all three sources. A cache hit alone does not identify an SSD restore.

| Field | Endpoint | Meaning |
| :--- | :--- | :--- |
| `usage.prompt_tokens_details.cached_tokens` | `/v1/chat/completions`, `/v1/completions` | prompt tokens resumed instead of prefilled |
| `usage.cache_read_input_tokens` | `/v1/messages` | the same number; `cache_creation_input_tokens` is always 0 |
| `usage.dankattn.reused_prompt_tokens`, `prefill_ms`, `wall_ms`, `spec_rounds`, `accepted_drafts` | OpenAI endpoints | engine-side detail |

Anthropic `cache_control` markers do not control disk retention. Set `DANKATTN_PCACHE=0` before
starting the server to disable SSD caching. See [storage and cleanup](install.md#ssd-prefix-cache-storage).

---

## Chat choices and usage

Omit the token limit to accept the server default. An explicit limit must be positive. Each of the 1–16 choices has its own grammar, stop matcher and seed. Streaming clients can request a separate final usage event with `stream_options.include_usage=true`. A stream that terminates with an error has no success marker.

The server counts the prompt once, uses the smallest cached prefix across choices and sums generated tokens. Prefill time sums the work across choices. Wall time uses the longest choice. For structured output, check `usage.dankattn.schema.valid`. With multiple choices, `schema.choices` contains individual validation results in index order.

When requesting logprobs, read answer tokens from `logprobs.content` and reasoning
tokens from `logprobs.reasoning_content` when present. Responses clients should track
each output item separately, including successive reasoning, message and function-call items.

### Structured output

Chat Completions checks the original JSON Schema against Draft 2020-12 and resolves
local `$ref` and `$dynamicRef` fragments such as `#/$defs/item`. Invalid schemas and
external or unresolved references return HTTP 400, even in unused alternatives.
The token mask guides generation with a subset of the schema. Final validation
checks the original constraints, including composition and nullable alternatives.

Send numbers as JSON numbers. The HTTP parser uses `WireFloat` to retain the spelling
of fractional and exponent values while supporting float sampling options. Schema
checks use `Decimal` for those values and for decimals parsed from generated JSON.
This preserves distinctions that binary floats can lose in bounds, `enum` and
`multipleOf`. Nonstandard constants such as `NaN` and `Infinity` are rejected.
Integer options that accept decimal notation, including the chat completion
`seed`, use the original digits. For example, `9007199254740993.0` and
`9007199254740993` select the same seed. An actual fraction is rejected.

Set `response_format.json_schema.strict=true` to require a match. After the initial
role announcement, SSE holds each choice until it can send the validated message
with any enclosing Markdown fence removed. A tool-only turn uses tool validation
instead. A mismatch returns HTTP 500 with `invalid_structured_output` or, after
streaming starts, a terminal SSE error without `[DONE]`. Earlier valid choices
may already have arrived. With strict omitted or false, deltas stream as generated.
Inspect the final validation result in usage.

Grouped, constrained, penalized and explicitly strict requests fail on engine loss because a partial replay could change their result. Other requests can resume by prefill. Cancellation removes a pending resume or follows the resubmission on the engine pipe if writing has begun. Set `DANKATTN_RESUME=0` to disable recovery.

## Qwen4 sampling

`min_p` accepts values from 0 to 1 and defaults to 0. After temperature scaling and top-k selection, the sampler drops candidates below `min_p` times the most likely token's probability. It then applies `top_p`. With a unique maximum, `min_p=1` leaves only that token. Greedy decoding ignores the probability filters.

The native sampler handles up to 64 candidates. Larger `top_k` values use full logits and may take longer. Requesting `logprobs` alone preserves the native sampler's token choice. Grammar masks, penalties and logit bias can change the distribution. A `start_group` containing a full-logit request uses the pool's per-lane sampler and checkpoint reuse instead of the shared prefill fork.

Read `/v1/models` before sending images or parallel work. Image inputs require an active vision tower. The `infill` capability requires one lane and `parallel_2d` requires two.

An independent request uses a lane only if it can retain the output allowance available on the largest slot. It may queue longer as a result. To start a group, send one text request per lane with `n=1` and a shared `start_group.id` and `start_group.count` (2 to 16, up to the configured lane count). Use each zero-based `start_group.index` exactly once. Explicit groups use the lane context limit. A complete group can wait for earlier work to drain. The timeout applies while members are missing.

The tokens that close a thinking block count against the output limit. Requests combining a thinking budget and full logits use single-step sampling so that forced tokens receive matching logprobs and penalty counts. An explicit positive thinking budget cannot force closing tokens inside a grammar.

### A Qwen4 turn that ends during reasoning

If Qwen4's token-space chat encoder is active and a thinking turn ends without text or a tool call, the server can continue the answer once. It closes the thinking block with the control token. If the model already closed the block and stopped, the continuation uses an empty thinking block. The original reasoning stays in `reasoning_content`. The client sees one assistant turn.

The continuation shares the original output and context limits. When there is no room for an answer, the finish reason is `length`. The server respects caller stops and never continues a truncated reply. Usage counts the original prompt once, includes a forced closing token if needed and reports `usage.dankattn.answer_continuations=1`. Engine metrics count both submissions.

There is no continuation for explicit groups, multiple choices, strict mode, constrained decoding, logprobs, penalties, logit bias or predicted output. If continuation is unavailable or the model stops empty again, JSON returns HTTP 422 with code `empty_response`. A stream sends the same terminal error without a success marker. Try reducing `reasoning_effort` or setting a smaller `thinking_budget` to leave room for the answer.

### Qwen4 tool validity

Only tool control tokens after the thinking block start or end a call. A closing tool tag in reasoning stays in `reasoning_content`. The terminal control token stays out of both the reasoning and the continuation prompt.

Qwen4 checks function names and rejects duplicate parameters with `malformed_tool_call`. It preserves raw string parameters and decodes typed values as JSON. Both JSON and SSE apply these checks before releasing calls.

Set `"strict": true` inside the Chat Completions function or on the tool itself in Messages and flat Responses requests. Qwen4 uses the flag for constrained decoding and checks generated arguments against that tool’s schema before delivery. A mismatch returns `invalid_tool_arguments`. The flag stays out of the model prompt.

With `strict` omitted or false, the client receives parsed arguments even when they fail the schema. Validate them before executing the tool and return any error to the model for correction. Set `DANKATTN_STRICT_TOOL_VALIDATION=1` on the server to enforce schema checks for all tools at delivery.

Historical tool arguments must be JSON objects or strings encoding objects. Invalid history and invalid schemas return HTTP 400. Use local schema references.

## Predicted Outputs & Burst Speculative Editing

Qwen4 and Hy4 use a shared prediction index (`engine/core/burst_edit.h`). Pass either field to `/v1/chat/completions`.

- Pass the current file in `prediction` for a single-file edit.
  ```json
  {"prediction": {"type": "content", "content": "<existing file text>"}}
  ```
- For a multi-file edit, pass a list of buffers in `speculate_buffers`.
  ```json
  {"speculate_buffers": ["<file 1>", "<file 2>"]}
  ```

On **Qwen4**, matched spans escalate to a 32–256-row prefill-path burst verifier (and conversation history / `<think>` blocks are indexed automatically even without `prediction`). Hy4 sends matched spans to its speculative verifier up to the draft limit for that round.

### Example: `prediction` buffer request

```sh
curl http://127.0.0.1:8344/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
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

Start Qwen4 with `--lanes 2` for the two-hole example below. Hy4 counts its main slot plus the enabled side lanes. Place `[[EDIT:id]]` or `[[MASK:id]]` markers in `code`. The server fills the holes across lanes and stitches the result back into `code`.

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
data: {"id": "infill-a1b2c3d4e5f6", "model": "qwen4-35b-a3b", "code": "...", "holes": [{"id": "validate", "marker": "[[EDIT:validate]]", "instruction": "...", "index": 0}, {"id": "format", "marker": "[[EDIT:format]]", "instruction": "...", "index": 1}]}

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

Qwen4 and Hy4 can generate independent regions or files concurrently using the same 2D SSE event format (`init`, `region_delta`, `region_done`, `done`).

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

## Thousand Minds for Qwen4

Use matching builds of the server and engine. Send a non-streaming text request to
`POST /v1/minds/completions` or use `messages` at `POST /v1/minds/chat/completions`.

```json
{"prompt":"Choose a color.","enum_choices":["red","green","blue"],"seed":42,"n":16,"max_tokens":16}
```

The server uses consecutive seeds starting at `seed`. Supply `seeds` for an explicit
list. The HTTP limit is 1024 seeds. Start small because diverging sequences require
separate state. The engine shares equal prefixes and returns distinct choices.
Look up sample i with `choices[seed_to_choice[i]]`. The ratio between
`minds_stats.independent_evals` (the sum of sampled sequence lengths) and
`shared_evals` counts token evaluations. Measure wall time separately.

For a Minds completion with `response_format`, inspect `schema.valid` on
each distinct choice. Minds keeps the seed mapping even when an output
fails validation. It checks the same local Draft 2020-12 references and
decimal values as Chat Completions. The schema check in `/v1/native/verify`
uses these rules too. JSON voting keeps distinct decimal answers separate.

Portfolio constraints for `constrained_search` accept finite fractional
costs, values and lower bounds. The budget remains a nonnegative integer.
The solver compares and ranks in common integer units before converting
fractional totals for display. Use values and totals within floating-point
range when supplying fractional inputs.

Use `POST /v1/minds/solve` for weighted voting, adaptive stopping or constrained
search. Chat accepts a nested `"minds":{"strategy":"adaptive","n":16}` option
at `/v1/chat/completions`. Voting measures agreement. It cannot establish correctness.
A local demo is available at `/minds-ui`.

The server rejects `verify_code`, `code_vote` and `code_judge` unless the operator
sets `DANKATTN_MINDS_ALLOW_CODE=1`. These strategies execute generated Python in a
restricted subprocess. For all three, `timeout_s` defaults to 2 and must be finite,
greater than 0 and at most 10 seconds. For `code_judge`, `judge_temperature` defaults
to 0.6 and accepts 0 through 100 inclusive. Both options accept integers and
fractional numbers (including `WireFloat` and Python `Decimal`), reject booleans
and strings, and convert accepted values to floats. Only enable
them in an isolated, trusted environment. Treat programs and test results as untrusted.
Keep execution disabled on shared or public servers.

Run `python bench/test_live_server_minds.py --pack "$PACK"` on a free Apple Silicon
host after building Qwen4. Use `--self-test` for the offline fixtures.
