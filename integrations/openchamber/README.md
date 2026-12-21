# Native tools in stock OpenChamber

OpenCode calls a local stdio MCP server. Each call makes one HTTP request to
`/v1/native/<name>` and returns a JSON string that OpenChamber renders as an
expandable card. OpenCode owns call IDs, tool permissions, history and Stop.
There are no client source patches.

## Connect

Use Python 3.11+ on Linux or macOS with `aiohttp`. Point the endpoint at a
loopback DankAttn server or local tunnel with native tools enabled.
The adapter accepts `http://127.0.0.1:<port>/v1` only, without credentials,
query or fragment. The example uses a tunnel on port 1234. Qwen4 defaults
to 8344. The adapter sends no bearer token and does not follow redirects. For an
interactive session, merge this fragment into a **disposable** OpenCode profile,
replacing the example paths and port. Use the same server for the
OpenAI-compatible chat provider with tool support enabled.

```json
{
  "mcp": {
    "servers": {
      "dankattn": {
        "type": "local",
        "command": ["/path/to/python", "/path/to/integrations/openchamber/adapter.py",
                    "--endpoint", "http://127.0.0.1:1234/v1"],
        "codemode": false,
        "timeout": {"execution": 300000}
      }
    }
  }
}
```

The seven names are `dankattn_solve`, `dankattn_parallel`, `dankattn_transform`,
`dankattn_verify`, `dankattn_repair`, `dankattn_compare` and `dankattn_plan`.
The model decides when to call them. A visible card requires a real call.
Expand the card to see its arguments, answer, alternatives and metadata.
Expand **Stages** for individual checks. A false verification flag still
requires review. Stop interrupts the session and the adapter drops the HTTP
connection on MCP cancellation. Backend work can continue until it detects
the disconnect. Stock UI shows running state. Adapter progress notifications
carry elapsed time when the client supplies an MCP progress token.

### Request IDs, streaming and Stop at `fb3e2ad`

Give each outstanding MCP call a distinct JSON-RPC ID. Reusing an active
tool call's ID returns `-32600` with `id: null`. The original call remains
registered, so `notifications/cancelled` with its `params.requestId` still
targets it. A non-null `params._meta` must be an object (`-32602`).
Unexpected task failures return `-32603` against the original ID.
The adapter reports JSON decoding and recursion errors as `-32700`.
If the parser accepts a nested array, the adapter rejects it as an invalid
request (`-32600`). In both cases it continues reading the next line.

Native calls return a complete JSON result. Progress notifications are
separate from chat streaming. The chat frontend schedules cancellation
without blocking the event loop and excludes cancelled streams from
replay if the engine exits. Responses and Anthropic event streams also
release their resources on disconnect, including failures sending headers.

For standalone per-call use, ask for more alternatives with `mode=max`, a shorter attempt with
`mode=direct`, or specify `budget_ms` in the request. Check the resulting
card to see what the model supplied. These are tool arguments. There is no
custom slider or retry button. Adapter flags `--mode` and `--budget-ms`
set defaults for missing arguments. The server enforces its own limits.

Verification requires at least one complete solution in `candidates`.
Python checks are hidden and rejected by default. Only on a trusted private
server with `DANKATTN_MINDS_ALLOW_CODE=1`, pass `--allow-code` to the adapter
to supply assertions in `tests`. Keep both options off for shared use. The verifier has
no access to the workspace. Avoid imports from project files or redefining
the code under test. Use the host for multi-file tests.

For a token-aware bulk Python rename, give transform a prompt, complete
source modules as `candidates`, and `"rename":{"old":"old_name","new":"new_name"}`.
The result contains rewritten modules in order. Review every binding across
scopes and run the project tests. The adapter never applies edits. Keep
OpenCode's **edit** permission on **ask** for human approval before writes.

## Run the disposable checks

The driver also needs `openchamber` and `opencode` on PATH, Python Playwright
and its Chromium browser. Tested with OpenChamber 2.10.1 and OpenCode 2.4.5.
Run from this directory. Each output directory must be new.

```sh
python -B -m unittest
python -B smoke.py --out /tmp/dankattn-synthetic
python -B run.py --fixture --out /tmp/dankattn-paired-synthetic
python -B run.py --endpoint http://127.0.0.1:1234/v1 \
  --cases /path/to/cases.json --config /path/to/config.json --out /tmp/dankattn-live
```

`smoke.py` runs all seven cards, concurrent sessions, browser interruption,
a follow-up and a disposable write. Both synthetic commands use scripted chat
and native responses. They test the UI and transport only.

The cases file is an array. For example,

```json
[
  {"id":"one","prompt":"Explain this folder.","workspace_dir":"/path/to/fixture",
   "followups":["Which file would you change first?"]},
  {"id":"two","prompt":"List five alternatives.","cancel_after_ms":2000,"overlap":"pair"},
  {"id":"three","prompt":"What is 19 times 17?","overlap":"pair"}
]
```

The runner posts prompts unchanged through OpenChamber's session API and
observes the matching stock UI in Chromium. The driver waits for a stored first token or tool before cancelling so Stop does not discard a pending prompt. Stop uses the browser when
available and records an API fallback separately. Cancellation targets the
first turn. If a turn fails, the runner also attempts a session interrupt
with a five-second timeout. A failed interrupt is recorded as `interrupt_error`
alongside the original failure. Consecutive cases with the same overlap string run concurrently
against the same inference endpoint, each with its own OpenChamber process
to keep the active project independent. Check timestamps for actual overlap.
Use `--arm direct` or `--arm native` for independent runs against different
builds. By default each case runs in both arms, direct first.

Use trusted, non-sensitive fixture directories. The driver rejects symlinks,
skips `.git`, `.opencode` and `AGENTS.md`, and grants read, glob and grep on
the copy in both arms. Explicit `"allow_edits":true` preapproves edits only
for the disposable exercise. OpenCode includes write and worktree removal
under the edit permission. The copy has no Git repository. External directory
access and shell use remain denied. Avoid running untrusted project configs,
formatters or plugins. Temporary HOME and XDG paths isolate application state
but provide no OS sandbox.

An example config for a paired comparison on the same native-capable server is

```json
{
  "model":"qwen4-35b-a3b",
  "body":{"temperature":0.7,"reasoning_effort":"off","native":false},
  "native_body":{"native":"auto"},
  "mode":"auto","budget_ms":15000,"turn_budget_ms":30000,"timeout_s":300
}
```

The runner sets both `model` and `small_model` to the selected provider
model. Its text-only provider reads `reasoning_content` and sets header
and chunk timeouts to 900,000 ms. Without a config the direct arm omits
the native field. Explicitly disable
native routing as above if the server defaults to automatic routing. The
native arm overrides the field with auto and adds the MCP tools. The driver
does not force tool calls or grade answers. `turn_budget_ms` optionally
starts a shared wall-clock deadline at the first MCP call per prompt. Time
between calls counts and concurrent calls share the deadline. This does
not cap aggregate compute. The driver resets the deadline on follow-up.
Standalone MCP sessions lack this prompt boundary. Use per-call limits
there. `timeout_s` bounds the outer turn independently.

Treat the private output as sensitive. It includes prompts, results, tool
arguments, logs and workspace copies. `sessions.json` indexes each evidence
folder. `messages.json` contains stored messages and parts. Turn timing uses
OpenCode timestamps from user creation to first token and final completion.
`wall_ms` also includes polling. Browser captures can miss very fast calls or
collapsed groups. Check the screenshots alongside stored tool states. Each
overlapping runtime saves its logs in a sibling `-runtime` directory.

## Opt in to per-turn controls on a shared installation

The adapter can also track prompts in a regular OpenCode 2.4.5 session.
Enable this only when the adapter is trusted to open the local OpenCode
database. In the shared OpenCode profile, use the same MCP entry as above
with these additional arguments on its `command` array. Replace the paths
with the active backend's database and a private directory outside every
project, writable only by the account running that backend.

```json
["--opencode-db", "/absolute/path/to/opencode.db",
 "--turn-state", "/absolute/private/path/to/dankattn-turns",
 "--turn-budget-ms", "30000"]
```

Leave `--log` off for shared use. Back up the profile first. Reload OpenCode
during an idle window and verify the MCP connection in a new chat. Remove the
entry and reload to disconnect. Neither the driver nor the smoke test edits
the shared profile.

Start a message with a control line, then put the request on the next line.

```text
[dankattn mode=max budget_ms=20000]
Retry the previous question with more alternatives. Explain which one wins.
```

Either field may be omitted. Keep mode first when supplying both. The shared profile omits mode, budget and token limits from the
model's tool schema. It uses the adapter's default mode (auto) and the
server's candidate limits. The first-line directive controls this prompt.
In this profile JSON schemas are exposed only on transform and verify.
Solve accepts the problem and, with explicit opt-in, Python checks. An empty test
string or empty schema object is treated as an omitted optional field. The budget can reduce
the configured ceiling. This text is visible to the model and does not force
a tool call. To try again, send a fresh follow-up. Expand **Candidates**
and **Stages** to inspect the alternatives and checks. **Turn** shows effective
mode, total budget and this call's allowance. The input section preserves
the model's original request.

The adapter uses the session ID supplied by OpenCode's MCP client. It opens
SQLite read-only and selects the latest user message ID and up to 128 initial
characters of that message. It stores the ID and timing settings in a locked
file per session. The message text and model answer are excluded from this
file. The deadline starts on first use and concurrent tools share it. A new
persisted user message resets the deadline. Queueing, steering or replaying
messages can change that boundary. A retry with the same user message ID
shares the old deadline. Use a fresh message after a reboot. Missing session
metadata or an incompatible database fails the call. This bounds native tool
time only. It does not limit normal chat generation or file operations.

To exercise this path without touching shared sessions, set
`"session_controls":true` and `"turn_budget_ms":30000` in the driver's config.
The smoke test uses this mode with its disposable database.

Set the provider model body to include `"native":"auto"` when tools are enabled. The server removes already used capabilities from the next optional choices for this turn. After a transform or verification, it leaves remaining work to the harness. To permit longer searches on explicit request, configure the shared adapter with `--turn-budget-ms 120000` and omit `--budget-ms`. The default stays at 30 seconds. Only a first-line user directive with `mode=max` unlocks the higher shared ceiling. For longer candidates use `[dankattn mode=max budget_ms=120000 max_tokens=4096]`
on the first line. The optional token limit follows the budget if present and
accepts 1–8192 in max mode. Only the user can set it in a managed turn.
The initial directive is visible to the agent. Controls act on a new message and cannot resize a running job.

For a shared endpoint that may roll back to an older build, add
`--check-capabilities` to the adapter command. Each tools/list request checks
the local models endpoint with a three-second timeout. It returns an empty
catalog when the engine is unavailable or lacks native support. Clients may
cache discovery. After an empty listing the adapter checks again after two
seconds, doubling the interval up to one minute. Once native support returns
it sends `notifications/tools/list_changed` and stops polling. Reconnect the
adapter if your client ignores the notification.
The disposable driver accepts `"check_capabilities":true` for this test.
