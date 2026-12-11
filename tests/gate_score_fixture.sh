#!/bin/sh
# The engine fixture exercises only the shell gate, without a model or GPU.
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/dankattn-gate-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/engine" <<'STUB'
#!/bin/sh
case "$2" in
  score)
    test "$4" = "-" || exit 54
    if [ "${STUB_FAIL:-0}" != 3 ]; then printf 'fixture logits'; fi
    if [ "${STUB_FAIL:-0}" = 2 ]; then exit 53; fi
    echo 'scored 8192 tokens, GPU 0.0 ms, logits hash 1234' >&2
    if [ "${STUB_FAIL:-0}" = 1 ]; then exit 53; fi ;;
  vtest) echo 'vtest 64/64 bit-identical' ;;
  ptest) echo 'ptest logits bit-identical, continuation identical' ;;
  spec) echo 'spec == (identical)' ;;
  ctest) echo 'ctest continuation identical' ;;
  pcachetest) echo 'pcachetest turn 2 reused 3119 of 3119 saved — BIT-IDENTICAL' ;;
esac
STUB
chmod +x "$tmp/engine"
export DANKATTN_PACK="$tmp" DANKATTN_ENGINE="$tmp/engine" DANKATTN_GATE_GOLDEN="$tmp/golden" GATE_SKIP_BATCH=1
expected=$(printf 'fixture logits' | shasum -a 256 | cut -d' ' -f1)
printf '%s\n' "$expected" > "$DANKATTN_GATE_GOLDEN"
sh tests/gate.sh > "$tmp/pass"
grep -q '^GATE PASSED$' "$tmp/pass"
if STUB_FAIL=1 sh tests/gate.sh > "$tmp/fail"; then
  echo 'A scorer which exited 53 passed the gate' >&2; exit 1
fi
grep -q '^FAIL  score run' "$tmp/fail"
for failure in 1 2 3; do
  printf '%s\n' sentinel > "$DANKATTN_GATE_GOLDEN"
  if STUB_FAIL=$failure sh tests/gate.sh --bless > "$tmp/fail"; then
    echo 'A scorer which exited 53 passed --bless' >&2; exit 1
  fi
  test "$(cat "$DANKATTN_GATE_GOLDEN")" = sentinel
done
sh tests/gate.sh --bless > "$tmp/bless"
test "$(cat "$DANKATTN_GATE_GOLDEN")" = "$expected"
echo 'score gate fixture passed'
