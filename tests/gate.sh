#!/bin/sh
# Standing exactness gate on a real Qwen4 pack (about 2 minutes, no mini packs).
#   DANKATTN_PACK=<pack> sh tests/gate.sh            run every check; exit 0 only if all pass (DANKATTN_ENGINE=<binary>,
#                                                    default build/dankattn)
#   DANKATTN_PACK=<pack> sh tests/gate.sh --bless    record the current logit hash as the golden one (after an intended numeric change)
# Extra environment (for example DANKATTN_DF2_GUMBEL=0) is passed through to the engine, so a flag can be gated as is.
# The golden score hash belongs to the published W4 pack (Dankpaws/Qwen4-35B-A3B-DankAttn-w4g64) with int8 K/V
# caches, the serving default; another pack or DANKATTN_KV8=0 needs its own (DANKATTN_GATE_GOLDEN=<file> --bless).
# What each check covers:
#   vtest   verify/commit vs one token at a time, 4- and 16-row blocks (short context)
#   score   logits of 8,192 tokens in 16-row steps, hashed: block selection runs from 2k on; compared to golden
#   ptest   2,048-row prefill vs 16-row steps at 8,000 tokens: logits and continuation. Informational: the fast
#           prefill (default since 2026-12-03) sums in another order than decode; PTEST_STRICT=1 counts it
#   spec    speculative vs plain decode at 8k context, greedy and sampled
#   ctest   resume from a checkpoint vs a fresh run, without and with speculation
cd "$(dirname "$0")/.." || exit 2
B=${DANKATTN_ENGINE:-${OPUS_BIN:-./build/dankattn}}
P=${DANKATTN_PACK:-${OPUS_PACK:?set DANKATTN_PACK=<pack dir>}}
D=tests/data
G=${DANKATTN_GATE_GOLDEN:-${OPUS_GATE_GOLDEN:-tests/golden_ids8k_kv8.sha256}}
export DANKATTN_KV8=${DANKATTN_KV8:-${OPUS_KV8:-1}}
export DANKATTN_WARM=0
fail=0
check() {  # check <name> <pattern that must appear> <command...>
  name=$1; pat=$2; shift 2
  all=$("$@" 2>&1)
  out=$(echo "$all" | grep -E "^(vtest|ptest|ctest|spec ==)" | tail -1)
  if echo "$out" | grep -q "$pat" && ! echo "$out" | grep -Eq "DIFFER|MISMATCH"; then echo "ok    $name: $out"
  else echo "FAIL  $name: ${out:-$(echo "$all" | tail -1 | cut -c1-160)}"; fail=1; fi
}
DANKATTN_CLI_CAP=8192 check "vtest 4 rows" "64/64 bit-identical" $B $P vtest $D/ids300.bin 64 4
DANKATTN_CLI_CAP=8192 check "vtest 16 rows" "64/64 bit-identical" $B $P vtest $D/ids300.bin 64 16
h=$(DANKATTN_CLI_CAP=32768 $B $P score $D/ids8k.bin /dev/stdout 2>/tmp/dankattn_gate_score.err | shasum -a 256 | cut -d' ' -f1)
grep -q "^scored 8192 tokens" /tmp/dankattn_gate_score.err || { echo "FAIL  score run: $(tail -1 /tmp/dankattn_gate_score.err | cut -c1-160)"; fail=1; }
if [ "$1" = "--bless" ]; then echo "$h" > $G; echo "blessed score hash $h"; fi
if [ -f $G ] && [ "$h" = "$(cat $G)" ]; then echo "ok    score hash: $h"; else echo "FAIL  score hash: $h (golden $(cat $G 2>/dev/null || echo none))"; fail=1; fi
# the fast prefill (default since 2026-12-03) sums in another order than decode, so ptest reports its difference
# and does not count; PTEST_STRICT=1 makes it count again
if [ "${PTEST_STRICT:-0}" = 1 ]; then
  DANKATTN_CLI_CAP=32768 check "ptest 8000" "logits bit-identical, continuation identical" $B $P ptest $D/ids8k.bin 8000 8
else
  echo "info  ptest 8000: $(DANKATTN_CLI_CAP=32768 $B $P ptest $D/ids8k.bin 8000 8 2>&1 | grep -E '^ptest' | tail -1)"
fi
DANKATTN_CLI_CAP=32768 check "spec greedy" "(identical)" $B $P spec $D/ids8k.bin 120
DANKATTN_CLI_CAP=32768 check "spec sampled" "(identical)" $B $P spec $D/ids8k.bin 120 1.0
DANKATTN_CLI_CAP=32768 check "ctest plain" "continuation identical" $B $P ctest $D/ids8k.bin 0
DANKATTN_CLI_CAP=32768 check "ctest spec" "continuation identical" $B $P ctest $D/ids8k.bin 1
[ $fail = 0 ] && echo "GATE PASSED" || echo "GATE FAILED"
exit $fail
