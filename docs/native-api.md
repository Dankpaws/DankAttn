# Native intelligence HTTP API

Run `server/dankattn_server.py` with the existing Qwen pack, matching engine build and Python dependencies. Use the [chat authentication rules](api.md#authentication-and-disconnects) and base URL. When `DANKATTN_API_KEY` is set, native routes require the bearer token too. No second model or worker service is needed. Look for `capabilities.native_intelligence` in the model entry returned by `GET /v1/models`. Other front ends must proxy through this server to use these routes.

## Ordinary chat

`POST /v1/chat/completions` accepts the usual OpenAI request. Omit `native` for the server default (`DANKATTN_NATIVE=direct`). Set `DANKATTN_NATIVE=auto` to enable implicit routing. An explicit request takes precedence.

| Request | Behavior |
| --- | --- |
| `"native": false` or `"native": "direct"` | Use the existing linear chat engine and its original token limit, speculation and streaming. |
| `"native": "auto"` | An English task and arithmetic filter skips routine turns. A constrained model choice on eligible turns selects a capability or ordinary chat. |
| `"native": "max"` | Skip the intent filter and choose a capability for eligible text requests. Allow more exploration and a longer deadline. |
| `"native": {"tool":"solve","mode":"auto","budget_ms":8000}` | Select a capability explicitly. Include its options inside `native`. Put messages, sampling options and max_tokens at the top level. |

The Responses and Anthropic compatibility routes forward the same `native` option and retain their standard response formats. Text chat with one requested answer is eligible. Tool schemas, tool history, media, explicit thinking, custom chat template options, grouped starts, predictions, non-default penalties, stop sequences, log probabilities and structured response formats keep their existing chat behavior. When a harness supplies tools, the harness owns tool calls. This avoids running a second implicit tool on the same turn. Existing `minds` requests also retain their own path.

The `X-DankAttn-Native` header identifies the path, such as `direct`, `auto:direct`, `auto:router` or `max:solve`. Check `native_meta.tool` for the model's selection. A model choice of direct delegates to ordinary chat and records routing time in `X-DankAttn-Router-Ms`. Native streams release the selected answer in OpenAI SSE chunks after selection. The finish chunk carries `native_meta`. Set `stream_options.include_usage` to receive a separate usage chunk. A direct stream retains its standard events.

## Explicit tools

Send a JSON object to `POST /v1/native/{tool}`. Supply a nonempty `prompt` string or text `messages` ending in a user turn. When `jobs` or `candidates` contain all necessary context, the prompt may be omitted.

| Tool | Inputs and result |
| --- | --- |
| `solve` | Explore alternatives. Vote on explicit final answers and review disputed candidates with a constrained model choice. With Python `tests`, use the staged search described below. |
| `parallel` | Supply up to six independent `jobs` strings plus optional shared context. Two requests may be in flight at once. The engine controls execution order and hardware concurrency. Results in `candidates` preserve input order. Without jobs, sample alternatives to the same prompt. |
| `transform` | Give target text and instructions. Up to four `examples` with string `before` and `after` fields let the model infer a common edit and apply it to the targets. |
| `verify` | Give `candidates` and a `schema` or Python `tests` to check each candidate locally. With prose criteria alone, the model provides a review. |
| `repair` | Supply the original task, observed failures and flawed `candidates`. With `tests`, check candidates and generated repairs, then allow one feedback retry. |
| `compare` | Give competing approaches and criteria. The model explains disagreements and recommends an approach. |
| `plan` | The model proposes an execution order, dependencies, opportunities for parallel work and checks. The plan does not execute external actions. |

For example, a body for `/v1/native/solve` is

```json
{
  "prompt": "Write a Python function twice(n) that doubles an integer. Return only Python code.",
  "tests": "assert twice(3) == 6\nassert twice(-4) == -8",
  "seed": 42,
  "mode": "auto",
  "budget_ms": 15000
}
```

The result has `tool`, `answer` (string), `candidates` (strings), `finish_reason`, `usage` and `metadata`. Metadata includes route, mode, elapsed time, budget, stage counts, shared and independent evaluations, verification status and failures. Usage totals completed engine work across stages and sampled trajectories. It can exceed the visible answer length. A finish reason of `length` signals a truncated answer.

### Work limits and evidence

- Each request shares one deadline across native routing, generation and checks. Default and maximum are 30 seconds. Explicit `max` allows 120 seconds. Use a smaller positive integer `budget_ms` to shorten either. Separate HTTP calls have separate budgets. A harness calling more than once in the same turn must pass the remaining budget.
- `max_tokens` bounds each generated candidate. Native max mode allows up to 8,192 tokens per candidate. Explicit native endpoints default to 4,096 in max mode. Chat uses its top-level token limit, so pass `max_tokens` explicitly for long turns. Auto and direct native stages retain the 384-token ceiling and shorten near the deadline. Routing and selection choices remain short. Check `metadata.stages[].max_tokens` for the effective generation limit. Context space and the shared deadline still apply. Ordinary chat retains its own limits. The explicit tool endpoint accepts `mode: "direct"` for a single sample per generation job.
- Provide at most eight `candidates`. Each candidate, job or tests string is limited to 32,000 characters. Use either `schema` or `tests` per call. For `schema`, supply a Draft 2020-12 schema object with local references. Constrained generation uses a grammar subset and checks completed candidates. Explicit `verify` parses supplied candidate strings with Python’s standard `json.loads` and checks them with `Draft202012Validator` without remote lookup. Fractional candidate values can round to binary floats here. For exact decimal checks on generated chat output, use [strict structured output](api.md#structured-output).
- Python checks require explicit operator opt-in with `DANKATTN_MINDS_ALLOW_CODE=1`. Keep execution disabled on shared servers. Supplied Python checks run in fresh isolated interpreters with no inherited environment, a two-second child timeout and the existing Linux seccomp or macOS sandbox restrictions. Isolation failure returns HTTP 503. Only pass trusted tests. Candidate and test code share the interpreter, so an adversarial candidate can spoof a passing result. Tests are never inferred for execution from ordinary chat text.
- With tests, auto and max solve use disjoint batches of eight seeds up to cumulative targets 8, 32, 64, 128 and 256. The first unsuccessful batch can trigger one feedback repair. The search stops after three distinct passing Python sources, on deadline or at the seed limit. Greedy decoding stops early to avoid deterministic repetition. `metadata.evidence.passing_sources` counts distinct passing sources. `agreement` is the selected source's share of passing generated samples. Equivalent programs can have low textual agreement.
- `verified` means the supplied checks passed. Model review, vote confidence and repeated samples alone do not establish correctness. Schema validation checks shape, and tests only cover the assertions supplied.
- Disconnect to cancel outstanding engine work and reap active verifier children. A failed parallel job cancels its siblings. A deadline during optional selection or further verified sampling retains the best available answer and records the failure. A deadline without a usable answer returns HTTP 504. Bad input returns 400 and unavailable engine work returns 503.

CPU contract tests use a synthetic tokenizer and a mocked engine. Run `python -m pytest -q tests/test_native_intelligence.py tests/test_minds_server.py tests/test_minds_solve.py` with the server dependencies, pytest and httpx installed.

### Cooperative jobs and shared edits

With at least two configured lanes, independent parallel jobs and long unconstrained generations without tests use at most half the configured lanes (maximum four active jobs per server). Other requests can join between decode rounds. Short searches, grammars and test-backed searches still use the exclusive tree engine. A foreground request can wait for an active tree to finish. Set `DANKATTN_NATIVE_POOL=0` to disable the cooperative path. The stage record names its scheduler. If the first 16 samples of a test-backed solve all produce the same passing program, search stops with `identical_passing_samples`. This does not count as three independent passes.

For a repeated Python symbol change, send `{"rename":{"old":"points","new":"total"},"candidates":["points = 3","from a import points"]}` to `/v1/native/transform`. The result returns all transformed source strings in order. The service replaces exact identifier tokens across scopes and checks the parsed structure. It skips strings and comments and rejects conflicting identifiers or incomplete syntax. It never writes files. Inspect imports, bindings and dynamic references, then run the project's tests before applying the proposed edit.

### OpenChamber

Give each outstanding stdio `tools/call` a unique JSON-RPC ID. Reusing an active
ID returns `-32600` (`Duplicate active request ID`) with `id: null`. The original
call remains active and cancellable through `notifications/cancelled` with its
`requestId`. A malformed JSON frame returns `-32700` and the adapter continues
reading subsequent frames.

For the OpenChamber adapter, include `"native":"auto"` in the provider request body. In auto mode, the model may select at most two different adapter capabilities sequentially per user message. In max mode it may select four. After a call, that capability is omitted from subsequent optional choices until the next user message. Multiple calls made in one assistant response may arrive together. The adapter enforces a shared wall-clock deadline. Forced calls and ordinary client tools keep their original availability.

After a bulk transform or verification the harness takes over for any remaining file changes and local tests. While the handoff is active, the server enables constrained decoding for the optional workspace edit tool if it declares its parameters.
