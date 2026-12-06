#!/bin/sh
# accrun.sh [extra env assignments...] : spec on three workloads with acceptance statistics
#   DANKATTN_PACK=<pack> CODE_IDS=<ids.bin> PROSE_IDS=<ids.bin> sh tools/accrun.sh [VAR=value ...]
# CODE_IDS / PROSE_IDS are chat prompts tokenized for the pack (tools/mkids.py); tests/data/ids8k.bin is always run.
cd "$(dirname "$0")/.." || exit 2
: "${DANKATTN_PACK:?set DANKATTN_PACK=<pack dir>}"
one() {  # one <ids file> <tokens> <label>
  env DANKATTN_CLI_CAP=32768 DANKATTN_WARM=0 DANKATTN_CONFLOG=1 DANKATTN_TRACE=1 $EXTRA ./build/dankattn "$DANKATTN_PACK" spec "$1" "$2" > /tmp/acc_$3.out 2> /tmp/acc_$3.err
  echo "=== $3 ($2 tokens) $EXTRA"
  grep -E "^spec ==|^wall" /tmp/acc_$3.out | cut -c1-120
  [ -n "$QUIET" ] || python3 tools/accstat.py /tmp/acc_$3.err
}
EXTRA="$*"
[ -n "${CODE_IDS:-}" ] && one "$CODE_IDS" 500 code
[ -n "${PROSE_IDS:-}" ] && one "$PROSE_IDS" 500 prose
one tests/data/ids8k.bin 300 doc8k
