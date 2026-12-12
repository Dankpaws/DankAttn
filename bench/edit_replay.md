# Qwen4 edit replay

The opt-in path learns at most 16 rules per generation. It aligns four
tokens on each side, prefers the smallest gap among up to 64 matches and
requires two observations before use. Conflicting outputs retire a rule.
Each side uses up to eight tokens. An insertion or deletion includes the
first common token on the right so that neither cursor can get stuck.

Two examples can also agree on two changes separated by a copied span
of one to three tokens. The varying span must be internal, occupy the
same positions in both examples and appear verbatim in each replacement.
This rule requires both neighbors to match. It advances the source only
after the last token of the pair. Copied arguments count as copies.
After learning, the captured span can shrink or grow within the same
one-to-three-token limit. Its surrounding literals must still match.

For prediction buffers, a confirmed pair identifies the source position
at the end of the last right flank. Before relying on ordinary lookup,
the drafter can replay up to 32 tokens from that position, including the
pending target token. Replay must match the entire intervening output
and end at a source operation boundary. A fresh burst still needs a
complete replacement and enough tokens for the ordinary verifier.
`EDIT_RUN relocked` counts these proposals. The target decides acceptance.

If an earlier file in the conversation already contains the migrated
code, ordinary lookup can be a better match than the latest read. With
a prediction buffer present, a literal history burst still qualifies
after learning when ordinary lookup selects it, at least 16 tokens match
and the preview contains no changes. This path ends at the original
prompt boundary. `literal_runs` counts these retained proposals.

The first transformed probe uses up to 48 rows with a prediction buffer
and 96 with history alone. The next probe can reach 256 rows when a full
acceptance and the target's next token confirm a complete source operation.
A rejected prediction probe restores ordinary burst sizing. A rejected
history probe defers four planning attempts. Two short proposals with
less than half accepted disable transformed short proposals until the
next generation, unless a full success reset the count between them.

The ordinary lookup and burst switches still apply. The slot preserves
the request's prediction across reset and checkpoint restore when the
feature is enabled. The exact sampler hook skips learning. The frontend
bounds automatic read copies to 131072 input characters and 2048 lines,
requiring at least four lines in sequence. It skips automatic copies
below 96 output tokens, above eight read characters per allowed output
token, or when a tool offers `oldString` and `newString`
without any whole-file `content` tool. The learner skips budgets under 64. With no
prediction and at least 8192 prompt tokens, a budget smaller than one
eighth of the prompt defers learning until 128 tokens have been emitted.
These are experimental cutoffs. A prediction is only a draft.

## Verification

Build separate clean exports for the base and this change. Run
`sh build.sh all` on both. Use the published W4 pack to check
`DANKATTN_TRANSFORM=1 DANKATTN_PACK="$W4" sh tests/gate.sh`. The trial
uses no new GPU buffers or kernels. Check the reported state buffer sizes
against the base. Run `sh tests/ci_cpu.sh` for the learner and replay tests.

Use an isolated local server and synthetic inputs. Use the trial frontend
for *all* binaries to hold whitespace handling constant. Apply the trial's
`bench/selector_ids.patch` to the Python frontend of the trial **only
for this replay**. It logs a seed, token count and SHA-256 of generated
IDs including stops. Keep request resumption enabled so the frontend
records IDs. Use fresh processes in the order below. Use Prime, KV8,
one slot, 32768 context, prefix cache disabled, Metal 4, normal lookup
and long bursts. Set `DANKATTN_EDIT_STATS=1` in every process. This
diagnostic prints per-generation counts of draft rows, accepted
replacement tokens, rollbacks and cursor recovery. Counts for anchored
edits include the shared anchor. No rule contents are logged.

| ARM | Build | TRANSFORM | Lanes | Options |
|---|---|---:|---:|---|
| stock | base | 0 | 0 | |
| edit | trial | 1 | 0 | |
| edit2 | trial | 1 | 0 | |
| stock2 | base | 0 | 0 | |
| off | trial | 0 | 0 | |
| plain | base | 0 | 0 | --no-spec |
| poolstock | base | 0 | 4 | pool |
| pooledit | trial | 1 | 4 | pool |
| poolplain | base | 0 | 4 | pool, --no-spec |

Save each server's combined output as `$RESULTS/$ARM.log`. Run the
client from the trial checkout for every arm. Set the pool lane cap to
8192 and add `--pool` to the client for the last three processes.

```sh
python3 bench/edit_replay.py "$URL" > "$RESULTS/$ARM.json"
# After all nine runs
python3 bench/edit_results.py "$RESULTS"
```

Use the server URL without /v1. The replay uses full responses and SSE,
including tool argument fragments. The four concurrent requests are
paired by seed, regardless of completion order. The report requires
exact ID hashes, response digests, counts, finish reasons and matching
task outcomes against serial plain decode. A failure in all builds is
still a task failure. Tool names, paths and full written contents must
match. A targeted edit must replace a unique expected substring and
produce the expected file. Text-only rewrites allow one optional final
newline. Prose has no file check. The client never executes a tool.

Compare summed serial HTTP seconds for the nine edit tasks across both
passes, including prefill. Report the prose control separately. Pool rate
uses wall time for the entire batch. Check lane traffic before inferring
coverage. These synthetic timings do not measure editor integration,
production cache behavior or general model quality.


## Coding sessions

Use the same serial server setup, one fresh server per arm. Run in order
`agentstock`, `agentedit`, `agentprev`, `agentedit2`, `agentstock2`,
`agentplain`. The stock and plain arms use the base engine. The edit arms
use this engine with transforms enabled. The comparison arm `agentprev`
uses the initial transform engine at `0d0bbb6` with the switch on.
Use the same frontend for every arm as above. Save logs as `$ARM.log`.

```sh
python3 bench/edit_sessions.py "$URL" > "$RESULTS/$ARM.json"
python3 bench/session_results.py "$RESULTS"
```

The model operates on temporary Git repositories. It starts with only
the user's request and tool definitions, sees the actual numbered read,
makes edits and receives the test result before its final answer. Requests
alternate JSON and SSE. The first task reintroduces the ordinary-text
whitespace bug in the current Qwen4 parser and runs its TestParse suite.
The other two use small Python migrations with executable behavior tests.
Only one file per repository is writable. The test command is fixed and
runs only on trusted original or exact reference bytes. No arbitrary
model-generated code or shell command runs. For full writes, the tool
requires a separate boolean for the terminal newline. The original replay
retains its string-only schema to expose ambiguous endings.

Session time starts after fixture creation and the initial failing test.
It includes generation, HTTP, real file operations and the model-requested
test. The independent final test and Git diff check run outside the timer.
The reporter requires matching raw token signatures, client responses,
tool sequences, final files and diffs for every arm. This measures a
bounded coding agent, without the UI, network or background tools of a
full editor.

## Multi-file sessions

To compare a revision of the structural matcher against the earlier draft,
use the same frontend and serial settings with these fresh server arms.

| Arm | Engine | Transform |
|---|---|---|
| multistock, multistock2 | base | off |
| multiprev, multiprev2 | earlier matcher at 8c1ad02 | on |
| multiedit, multiedit2 | current matcher | on |
| multiplain | base with --no-spec | off |

Run stock, previous, current, current, previous, stock, plain. Use the
same client on each arm. Save server logs as `$ARM.log`.

```sh
python3 bench/multifile.py "$URL" > "$RESULTS/$ARM.json"
python3 bench/session_results.py "$RESULTS" --multi
```

Each project has two Python adapters, a shared policy module and a fixed
test program. The agent migrates both adapters using full writes. In
the same conversation the user asks for a policy change and one legacy
exception per adapter. Only substring edits are available for this
follow-up. The projects exercise nested calls, function and scale changes,
and both natural and reversed output order. Both stages must start red
and end with passing tests, expected file hashes and a final reply.
All tool requests including repeats count toward latency. The agent has
14 turns per stage and can only access the two adapters and policy module. The trusted-byte execution restriction above applies to both.
The reporter compares every turn and both staged results to plain decode.

## Conversation-scoped migrations

Run the serial protocol above with aggregate edit statistics and the
token signature patch. Use the same frontend for every arm. Save each
server log and client result under the arm name. Use prefixes `multi`
for the original projects and `distinct` for the variant with different
field names in the second adapter. Use these suffixes for both prefixes.

| Suffix | Engine | Transform | Transform memory |
|---|---|---:|---:|
| plain | base with --no-spec | 0 | 0 |
| prev, prev2 | 4accd8c | 1 | 0 |
| edit, edit2 | current | 1 | 1 |

For each project pair run the appropriate client once per fresh server.
Reverse the order of the two speculative arms on the second pass. The
reporter checks both stages against plain decode and requires a draft
of 28 lines on each second-file write only. It reports the affected
calls separately from the total time spent in the agent loop.

```sh
python3 bench/multifile.py "$URL" > "$RESULTS/$ARM.json"             # multi
python3 bench/multifile.py "$URL" --distinct > "$RESULTS/$ARM.json"  # distinct
python3 bench/session_results.py "$RESULTS" --memory
```

Finally run `conflictplain` and `conflictedit` with the corresponding
settings above. The supplied history says the first file used `clean`.
The user asked for `validate` in the second file. Check that both JSON
and SSE have a 16-line proposal in the enabled arm and return the same
correct write as plain decode. No generated code runs in this check.

```sh
python3 bench/memory_conflict.py "$URL" > "$RESULTS/$ARM.json"
python3 bench/session_results.py "$RESULTS" --conflict
```

## Confidence across files

Use the serial setup and the signature patch above. Run a fresh server
for each arm in the order below. The earlier frontend is necessary for
the previous behavior because the confidence decision lives in Python.

| Arm | Build and frontend | Settings |
|---|---|---|
| confidenceplain | Base engine, current frontend | --no-spec, transforms off |
| confidenceprev | 5344538 | Transforms and memory on |
| confidenceedit, confidenceedit2 | Current | Transforms and memory on |
| confidenceprev2 | 5344538 | Transforms and memory on |

```sh
python3 bench/edit_confidence.py "$URL" > "$RESULTS/$ARM.json"
python3 bench/edit_confidence.py --compare "$RESULTS"
```

The six requests supply a controlled tool history and time just the
last write, including HTTP and prefill. They alternate JSON and SSE.
They cover initial reuse, repeated agreement, one exception in 20 lines,
a reversal, a lasting switch and recovery. The reversal and switch
have identical earlier tool results and different user instructions.
The adaptive arm must split the draft in both cases. Each continuation
begins with up to two tokens of overlap so the three-token lookup can
match it after the first disagreement. A separator prevents a burst
from crossing into the other alternative. The recovery case requires
a single rule again after another acknowledged file. No generated code
executes.

The comparison requires the exact requested write including the newline
flag, matching raw token signatures and client digests, and the expected
decisions, counts and per-request proposal coverage. The supplied files
are fixtures. Use the multi-file sessions above to measure complete
agent loops.
