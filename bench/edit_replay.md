# Qwen4 edit replay

The opt-in path learns at most 16 rules per generation. It aligns four
tokens on each side, prefers the smallest gap among up to 64 matches and
requires two observations before use. Conflicting outputs retire a rule.
Each side uses up to eight tokens. An insertion or deletion includes the
first common token on the right so that neither cursor can get stuck.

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
requiring at least four lines in sequence. A prediction is only a draft.

## Verification

Build separate clean exports for the base and this change. Run
`sh build.sh all` on both. Use the published W4 pack to check
`DANKATTN_TRANSFORM=1 DANKATTN_PACK="$W4" sh tests/gate.sh`. The trial
uses no new GPU buffers or kernels. Check the reported state buffer sizes
against the base. Run `sh tests/ci_cpu.sh` for the learner and replay tests.

Use an isolated local server and synthetic inputs. Apply the trial's
`bench/selector_ids.patch` to the Python frontend of both exports **only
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
