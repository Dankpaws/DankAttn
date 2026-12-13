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
#   spec    speculative vs plain decode at 8k context, greedy and sampled; 256 tokens from 300 (lookup bursts)
#   ctest   resume from a checkpoint vs a fresh run, without and with speculation
#   pcache  SSD prefix cache: save, another conversation, load; the next turn resumes from the whole file and
#           matches the run that never left the slot, without and with speculation (DFlash2 ring restored)
#   ntest   4-lane joint decode & 4-row verify vs solo reference (bit-identical)
#   jtest   4-lane joint speculation vs solo reference (exact token match)
#   vtower  (when DANKATTN_VISION_GOLDEN is set and <pack>/vision exists) 3-run determinism + still_frame kernel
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
  all=$("$@" 2>&1); rc=$?
  out=$(echo "$all" | grep -E "^(vtest|ptest|ctest|pcachetest|spec ==|ntest verify|jtest spec=|vtower:)" | tail -1)
  if [ "$rc" -eq 0 ] && echo "$out" | grep -q "$pat" && ! echo "$out" | grep -Eq "DIFFER|MISMATCH"; then echo "ok    $name: $out"
  else echo "FAIL  $name (rc=$rc): ${out:-$(echo "$all" | tail -1 | cut -c1-160)}"; fail=1; fi
}
DANKATTN_CLI_CAP=8192 check "vtest 4 rows" "64/64 bit-identical" $B $P vtest $D/ids300.bin 64 4
DANKATTN_CLI_CAP=8192 check "vtest 16 rows" "64/64 bit-identical" $B $P vtest $D/ids300.bin 64 16
score_tmp=$(mktemp -d "${TMPDIR:-/tmp}/dankattn-gate-score.XXXXXX") || exit 2
trap 'rm -rf "$score_tmp"' EXIT
# Stream the logits without storing the multi-GB output. POSIX sh has no
# pipefail, so explicitly record the producer's exit status.
digest=$(
  {
    score_rc=0
    DANKATTN_CLI_CAP=32768 "$B" "$P" score "$D/ids8k.bin" - 2>"$score_tmp/stderr" || score_rc=$?
    printf '%s\n' "$score_rc" > "$score_tmp/status"
  } | shasum -a 256
)
digest_rc=$?
h=${digest%% *}
if [ "$digest_rc" -ne 0 ] || [ "$(cat "$score_tmp/status" 2>/dev/null)" != 0 ] ||
   [ "$h" = e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 ] ||
   [ "${#h}" -ne 64 ] || ! grep -q '^scored 8192 tokens,' "$score_tmp/stderr"; then
  echo "FAIL  score run: $(tail -1 "$score_tmp/stderr" | cut -c1-160)"
  fail=1
else
  if [ "$1" = "--bless" ]; then
    if printf '%s\n' "$h" > "$G"; then echo "blessed score hash $h"
    else echo "FAIL  cannot write score golden: $G"; fail=1; fi
  fi
  if [ -f "$G" ] && [ "$h" = "$(cat "$G")" ]; then echo "ok    score hash: $h"
  else echo "FAIL  score hash: $h (golden $(cat "$G" 2>/dev/null || echo none))"; fail=1; fi
fi
# the fast prefill (default since 2026-12-03) sums in another order than decode, so ptest reports its difference
# and does not count; PTEST_STRICT=1 makes it count again
if [ "${PTEST_STRICT:-0}" = 1 ]; then
  DANKATTN_CLI_CAP=32768 check "ptest 8000" "logits bit-identical, continuation identical" $B $P ptest $D/ids8k.bin 8000 8
else
  echo "info  ptest 8000: $(DANKATTN_CLI_CAP=32768 $B $P ptest $D/ids8k.bin 8000 8 2>&1 | grep -E '^ptest' | tail -1)"
fi
DANKATTN_CLI_CAP=32768 check "spec greedy" "(identical)" $B $P spec $D/ids8k.bin 120
DANKATTN_CLI_CAP=32768 check "spec sampled" "(identical)" $B $P spec $D/ids8k.bin 120 1.0
# 256 tokens from a short prompt: lookup bursts fire (and roll back) here; before 2026-12-10 a burst verified its rows
# through the prefill kernels and this differed from plain at token 219 on the W4 pack
DANKATTN_CLI_CAP=32768 check "spec greedy 256 (bursts)" "(identical)" $B $P spec $D/ids300.bin 256
DANKATTN_CLI_CAP=32768 check "spec sampled 256 (bursts)" "(identical)" $B $P spec $D/ids300.bin 256 1.0
DANKATTN_CLI_CAP=32768 check "ctest plain" "continuation identical" $B $P ctest $D/ids8k.bin 0
DANKATTN_CLI_CAP=32768 check "ctest spec" "continuation identical" $B $P ctest $D/ids8k.bin 1
DANKATTN_CLI_CAP=32768 check "pcache plain" "BIT-IDENTICAL" $B $P pcachetest $D/ids8k.bin 3072 48 0
DANKATTN_CLI_CAP=32768 check "pcache spec" "BIT-IDENTICAL" $B $P pcachetest $D/ids8k.bin 3072 48 1
if [ "${GATE_SKIP_BATCH:-0}" != 1 ]; then
  DANKATTN_CLI_CAP=8192 check "ntest 4 lanes x 4" "bit-identical" $B $P ntest $D/ids300.bin $D/ids300.bin 4 32 4
  DANKATTN_CLI_CAP=8192 check "jtest 4 lanes spec" "match" $B $P jtest $D/ids300.bin 48 4 1
  DANKATTN_CLI_CAP=8192 check "jtest greedy vs plain" "match" $B $P jtest $D/ids300.bin 48 4 0
  DANKATTN_CLI_CAP=8192 check "jtest sampled vs plain" "match" $B $P jtest $D/ids300.bin 48 4 0 1.0
fi
if [ -n "${DANKATTN_VISION_GOLDEN:-}" ] && [ -f "$DANKATTN_VISION_GOLDEN" ] && [ -d "$P/vision" ]; then
  check "vtower determinism" "deterministic over 3 runs" $B "$P/vision" vtower "$DANKATTN_VISION_GOLDEN" 3
fi
[ $fail = 0 ] && echo "GATE PASSED" || echo "GATE FAILED"
exit $fail
