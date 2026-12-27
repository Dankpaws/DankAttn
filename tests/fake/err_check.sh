#!/bin/sh
# err_check.sh <server.py> [pack_dir]: run an isolated front end against the fake engine.
set -u
S=$1
PACK=${2:-${DANKATTN_PACK:?pass a pack dir (only its tokenizer and chat template are read)}}
PY=${PYTHON:-python3}
HERE=$(dirname "$0")
mkdir -p "${TMPDIR:-/tmp}" || exit 1
TMP=$(mktemp -d "${TMPDIR:-/tmp}/dankattn-fake.XXXXXX") || exit 1

fe=""
cleanup() {
  [ -n "$fe" ] && kill "$fe" 2>/dev/null && wait "$fe" 2>/dev/null || true
  rm -rf "$TMP"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
mkdir "$TMP/bin" && cp "$HERE/fake_engine.py" "$TMP/bin/dankattn" && chmod +x "$TMP/bin/dankattn" || exit 1

fixture_curl() {
  curl -q --noproxy 127.0.0.1 -s "$@"
}

fail=0
start_fe() {
  log="$1"; shift
  "$@" "$PY" "$HERE/loopback.py" "$log.port" "$S" --pack "$PACK" \
    --engine "$TMP/bin/dankattn" --cap 4096 > "$log" 2>&1 < /dev/null &
  fe=$!
  ready=0
  for i in $(seq 1 60); do
    kill -0 "$fe" 2>/dev/null || break
    if [ -s "$log.port" ]; then
      base="http://127.0.0.1:$(cat "$log.port")"
      if fixture_curl -f -m 1 "$base/v1/models" >/dev/null; then ready=1; break; fi
    fi
    sleep 0.5
  done
  if [ "$ready" -ne 1 ]; then
    echo "FAIL  fake server did not become ready ($log)"
    tail -n 20 "$log"
    exit 1
  fi
  echo "fake server ready on $base"
}

stop_fe() {
  [ -n "$fe" ] && kill "$fe" 2>/dev/null && wait "$fe" 2>/dev/null || true
  fe=""
}

req() {  # req <label> <expected_http_code> <body_regex> <json>
  label="$1"; want_code="$2"; want_pat="$3"; payload="$4"
  : > "$TMP/body"
  code=$(fixture_curl -m 20 -o "$TMP/body" -w '%{http_code}' "$base/v1/chat/completions" -H 'content-type: application/json' -d "$payload") || code=000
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

# The client leaves while held. Only the replacement worker can pass
# the health check, even if the old worker is still up on the first poll.
healthy_pid() {
  fixture_curl -f -m 1 "$base/health" | "$PY" -c '
import json, sys
body = sys.stdin.read()
if body:
    h = json.loads(body)
    if h["state"] == "up":
        print(h["pid"])
'
}
previous=$(healthy_pid)
rc=0
fixture_curl -m 1 -o /dev/null "$base/v1/chat/completions" -H 'content-type: application/json' -d "{$M,\"max_tokens\":9}" || rc=$?
if [ "$rc" != 28 ]; then
  echo "FAIL  expected client timeout during restart, curl returned $rc"
  fail=1
fi
for i in $(seq 1 20); do
  worker=$(healthy_pid)
  if [ -n "$worker" ] && [ "$worker" != "$previous" ]; then break; fi
  sleep 0.5
done
health="worker $previous -> $worker"
if [ -n "$previous" ] && [ -n "$worker" ] && [ "$worker" != "$previous" ]; then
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
