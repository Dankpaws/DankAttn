#!/bin/sh
# err_check.sh <server.py> [pack_dir]: run the front end on :8399 against the fake engine and assert every error path.
set -u
S=$1
PACK=${2:-${DANKATTN_PACK:?pass a pack dir (only its tokenizer and chat template are read)}}
PY=${PYTHON:-python3}
TMP="${TMPDIR:-/tmp}/hcb/fake.$$"
mkdir -p "$TMP/bin"
cp "$(dirname "$0")/fake_engine.py" "$TMP/bin/dankattn" && chmod +x "$TMP/bin/dankattn"

fe=""
cleanup() {
  [ -n "$fe" ] && kill "$fe" 2>/dev/null && wait "$fe" 2>/dev/null || true
  rm -rf "$TMP"
}
trap cleanup EXIT INT TERM

fail=0
start_fe() {
  log="$1"; shift
  "$@" "$PY" "$S" --pack "$PACK" \
    --engine "$TMP/bin/dankattn" --port 8399 --cap 4096 > "$log" 2>&1 < /dev/null &
  fe=$!
  ready=0
  for i in $(seq 1 60); do
    if curl -sf -m 1 localhost:8399/v1/models >/dev/null 2>&1; then ready=1; break; fi
    sleep 0.5
  done
  if [ "$ready" -ne 1 ]; then
    echo "FAIL  fake server did not become ready ($log)"
    tail -n 20 "$log"
    exit 1
  fi
}

stop_fe() {
  [ -n "$fe" ] && kill "$fe" 2>/dev/null && wait "$fe" 2>/dev/null || true
  fe=""
}

req() {  # req <label> <expected_http_code> <body_regex> <json>
  label="$1"; want_code="$2"; want_pat="$3"; payload="$4"
  code=$(curl -s -m 20 -o "$TMP/body" -w '%{http_code}' localhost:8399/v1/chat/completions -H 'content-type: application/json' -d "$payload")
  body=$(tr '\n' ' ' < "$TMP/body")
  if [ "$code" = "$want_code" ] && printf '%s' "$body" | grep -Eq "$want_pat"; then
    printf 'ok    %-34s %s %s\n' "$label" "$code" "$(printf '%s' "$body" | cut -c1-120)"
  else
    printf 'FAIL  %-34s got %s (want %s, pat=%s) body=%s\n' "$label" "$code" "$want_code" "$want_pat" "$(printf '%s' "$body" | cut -c1-160)"
    fail=1
  fi
}

start_fe "$TMP/server.log" env DANKATTN_CRASH_MAX="${DANKATTN_CRASH_MAX:-10}"
big=$("$PY" -c 'import json;print(json.dumps({"messages":[{"role":"user","content":" ".join("w%d"%i for i in range(3000))}],"max_tokens":20}))')
M='"messages":[{"role":"user","content":"hi"}]'

req "invalid prediction"             400 'prediction'                    "{$M,\"prediction\":{\"type\":\"bad\"}}"
req "invalid group index"            400 'start_group'                   "{$M,\"logprobs\":true,\"start_group\":{\"id\":\"q\",\"count\":2,\"index\":2}}"
req "group full sampler"             409 'group'                         "{$M,\"logprobs\":true,\"top_k\":128,\"min_p\":0.1,\"start_group\":{\"id\":\"q\",\"count\":2,\"index\":0}}"
req "invalid response format"        400 'response_format'               "{$M,\"response_format\":{\"type\":\"json_schema\"}}"
req "plain ok"                       200 '"choices"'                     "{$M,\"max_tokens\":20}"
req "stream ok"                      200 'data: \[DONE\]'                "{$M,\"max_tokens\":20,\"stream\":true}"
req "oversize (non-stream)"          400 'context_length_exceeded|exceeds' "$big"
req "oversize (stream)"              400 'context_length_exceeded|exceeds' "$(echo "$big" | sed 's/}$/,"stream":true}/')"
req "group refused (stream)"         409 'group'                         "{$M,\"max_tokens\":20,\"stream\":true,\"start_group\":{\"id\":\"g\",\"count\":2,\"index\":0}}"
req "group refused (non-stream)"     409 'group'                         "{$M,\"max_tokens\":20,\"start_group\":{\"id\":\"g2\",\"count\":2,\"index\":0}}"
req "mid-stream failure (stream)"    200 'error|engine exited'           "{$M,\"max_tokens\":7,\"stream\":true}"
req "mid-stream failure (non-stream)" 503 'engine_unavailable|engine exited' "{$M,\"max_tokens\":7}"
req "capacity cut -> finish length"  200 '"finish_reason":[[:space:]]*"length"' "{$M,\"max_tokens\":3}"
req "bad max_tokens -> 400"          400 'error|max_tokens'              "{$M,\"max_tokens\":-5}"
req "bad top_p -> 400"               400 'error|top_p'                   "{$M,\"top_p\":1.5}"
req "negative seed ok"               200 '"choices"'                     "{$M,\"max_tokens\":20,\"seed\":-1}"
req "no messages -> 400"             400 'error|messages'                "{\"max_tokens\":20}"
# engine crashes mid-request: held, resumed on the restarted engine
req "crash -> resumed (non-stream)"  200 '"choices"'                     "{$M,\"max_tokens\":9}"
req "crash -> resumed (stream)"      200 'data: \[DONE\]'                "{$M,\"max_tokens\":9,\"stream\":true}"
req "crashes twice -> error"         503 'engine_unavailable|error'      "{$M,\"max_tokens\":11}"
req "arrives during restart -> waits" 200 '"choices"'                    "{$M,\"max_tokens\":20}"

# client leaves while held, then verify server recovers cleanly
curl -s -m 1 -o /dev/null localhost:8399/v1/chat/completions -H 'content-type: application/json' -d "{$M,\"max_tokens\":9}" || true
for i in $(seq 1 20); do curl -sf -m 1 localhost:8399/v1/models >/dev/null 2>&1 && break; sleep 0.5; done
sleep 1
health=$(curl -s localhost:8399/health)
if printf '%s' "$health" | grep -q '"state":"up"'; then
  printf 'ok    %-34s %s\n' "health after restarts" "$health"
else
  printf 'FAIL  %-34s %s\n' "health after restarts" "$health"
  fail=1
fi
req "plain ok after restarts"        200 '"choices"'                     "{$M,\"max_tokens\":20}"
stop_fe

if grep -q "Traceback" "$TMP/server.log"; then
  echo "FAIL  unexpected Python Traceback in server.log:"
  grep -A 5 "Traceback" "$TMP/server.log" | head -n 15
  fail=1
fi

# resume off: the old behaviour (crash -> 503)
start_fe "$TMP/server0.log" env DANKATTN_RESUME=0
req "DANKATTN_RESUME=0: crash -> 503" 503 'error|restarted|exited|unavailable' "{$M,\"max_tokens\":9}"
stop_fe

[ "$fail" -eq 0 ] && echo "ERR_CHECK PASSED" || echo "ERR_CHECK FAILED"
exit "$fail"
