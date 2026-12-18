#!/bin/sh
set -eu
T=$(cd "$(dirname "$0")/.." && pwd)
PACK=${NEMOCHONK_PACK:-$T/models/nemochonk-pack}
PORT=${NEMOCHONK_PORT:-8345}
CAP=${NEMOCHONK_CAP:-1048576}
LOG=$T/nemochonk-server.log
PY=${PYTHON:-$T/.venv/bin/python}
[ -x "$PY" ] || PY=${PYTHON:-python3}
# Accept both "start --pack DIR" and "--pack DIR [start]".
[ "$#" -gt 0 ] || { echo "expected an action or --pack DIR" >&2; exit 64; }
action=
while [ "$#" -gt 0 ]; do
  case "$1" in
    --pack) [ "$#" -ge 2 ] || { echo "--pack requires a directory" >&2; exit 64; }
            PACK=$2; shift 2 ;;
    *) [ -z "$action" ] || { echo "unexpected argument: $1" >&2; exit 64; }
       action=$1; shift ;;
  esac
done
case "$PORT" in ''|*[!0-9]*) exit 64 ;; esac
url=http://127.0.0.1:$PORT
health() { curl -fs -m 2 "$url/health" >/dev/null; }
pids() { pgrep -f "nemochonk_server[.]py --pack .* --port $PORT( |$)" || :; }
stop() {
  children=""
  for pid in $(pids); do
    children="$children $(pgrep -P "$pid" -f 'dankattn-nemochonk .* serve' || :)"
    kill "$pid" || :
  done
  for i in $(seq 1 30); do
    alive=$(pids)
    for child in $children; do
      if kill -0 "$child" 2>/dev/null; then
        alive="$alive $child"
        if [ "$i" = 4 ]; then kill "$child" 2>/dev/null || :; fi
      fi
    done
    [ -n "$alive" ] || return 0
    sleep 1
  done
  echo "NemoChonk still running on :$PORT" >&2
  return 1
}
start() {
  if health; then
    [ -n "$(pids)" ] || { echo "port $PORT in use" >&2; return 1; }
    echo "already up"; return
  fi
  [ -x "$T/build/dankattn-nemochonk" ] || { echo "run sh build.sh nemochonk" >&2; return 1; }
  [ -f "$PACK/manifest.json" ] || { echo "missing pack at $PACK" >&2; return 1; }
  PACK=$(cd "$PACK" && pwd)
  cd "$T"
  # Prime v2 defaults. Preserve explicit draft-head and gate overrides.
  export DANKATTN_NC_MTP_LMHEAD="${DANKATTN_NC_MTP_LMHEAD-32k}"
  export DANKATTN_NC_FOURTH_MARGIN="${DANKATTN_NC_FOURTH_MARGIN-0}"
  nohup "$PY" server/nemochonk_server.py --pack "$PACK" --port "$PORT" --cap "$CAP" >>"$LOG" 2>&1 </dev/null &
  pid=$!
  for i in $(seq 1 300); do
    kill -0 "$pid" 2>/dev/null || break
    if health; then echo "NEMOCHONK_READY :$PORT"; return; fi
    sleep 1
  done
  echo "start failed; see $LOG" >&2
  return 1
}
case "${action:-start}" in
  start) start ;;
  stop) stop ;;
  restart) stop; start ;;
  status) health && [ -n "$(pids)" ] && echo "UP :$PORT $(pids)" || { echo DOWN; exit 1; } ;;
  logs) exec tail -n 80 -f "$LOG" ;;
  smoke)
    set --
    if [ -n "${DANKATTN_API_KEY:-}" ]; then set -- -H "Authorization: Bearer $DANKATTN_API_KEY"; fi
    curl -fsS -m 30 "$url/v1/models" "$@" | "$PY" -c '
import json, sys
m = json.load(sys.stdin)["data"][0]
if m["id"] != "nemochonk" or m["max_model_len"] != int(sys.argv[1]):
    sys.exit("unexpected model or CAP")
print(m)' "$CAP"
    curl -fsS -m 180 "$url/v1/chat/completions" "$@" -H 'Content-Type: application/json' \
      -d '{"messages":[{"role":"user","content":"What is 19 times 17? Answer with digits only."}],"reasoning_effort":"low","max_tokens":256,"temperature":0}' |
      "$PY" -c '
import json, re, sys
d = json.load(sys.stdin)
answer = d["choices"][0]["message"]["content"] or ""
print(answer, d["usage"])
if not re.search(r"\b323\b", answer):
    sys.exit("smoke failed")' ;;
  *) echo "usage: $0 [--pack DIR] start|stop|restart|status|logs|smoke" >&2; exit 64 ;;
esac
