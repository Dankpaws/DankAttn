#!/bin/sh
# The Qwen engine (build/dankattn) behind the OpenAI front end, in the background.
#   server/dankattn_serve.sh start|stop|status|smoke|logs
# Settings, from the environment: DANKATTN_PACK (<tree>/pack), DANKATTN_PORT (8340), DANKATTN_CAP (131072 tokens),
# DANKATTN_MODEL_ID (default: from the pack), DANKATTN_LOG (<tree>/server.log), PYTHON (default <tree>/.venv).
# Engine settings (DANKATTN_LANES, DANKATTN_POOL, DANKATTN_KV8, ...) pass through to the engine.
# Profiles that set them: server/qwen4_serve.sh (Qwen4, :8344) and server/dankattn_main_serve.sh (:8340).
# The older OPUS_* names still work.
T=$(cd "$(dirname "$0")/.." && pwd)
PACK=${DANKATTN_PACK:-${OPUS_PACK:-$T/pack}}
PORT=${DANKATTN_PORT:-${OPUS_PORT:-8340}}
CAP=${DANKATTN_CAP:-${OPUS_CAP:-131072}}
MODEL_ID=${DANKATTN_MODEL_ID:-}
LOG=${DANKATTN_LOG:-$T/server.log}
READY_TAG=${DANKATTN_READY_TAG:-DANKATTN_READY}
if [ -n "${PYTHON:-}" ]; then PY="$PYTHON"
elif [ -x "$T/.venv/bin/python" ]; then PY="$T/.venv/bin/python"
else PY=python3; fi
front() { pgrep -f "dankattn_server.py --pack .* --port $PORT( |$)"; }
case "$1" in
  start)
    if curl -sf -m 2 "localhost:$PORT/v1/models" >/dev/null; then echo "already up"; exit 0; fi
    [ -x "$T/build/dankattn" ] || { echo "no engine at $T/build/dankattn (run: sh build.sh qwen4)"; exit 1; }
    [ -f "$PACK/manifest.json" ] || { echo "no pack at $PACK (set DANKATTN_PACK)"; exit 1; }
    set -- --pack "$PACK" --engine "$T/build/dankattn" --port "$PORT" --cap "$CAP"
    [ -n "$MODEL_ID" ] && set -- "$@" --model-id "$MODEL_ID"
    # the subshell's own output goes to the log (exec), so an ssh caller is not held open by the server
    (cd "$T" && exec nohup "$PY" server/dankattn_server.py "$@") >> "$LOG" 2>&1 < /dev/null &
    # /v1/models answers 200 only once the engine reports ready (503 while it loads)
    for i in $(seq 1 "${DANKATTN_START_WAIT:-600}"); do
      curl -sf -m 2 "localhost:$PORT/v1/models" >/dev/null && { echo "$READY_TAG ${i}s"; exit 0; }
      sleep 1
    done
    echo "start failed; see $LOG"; exit 1 ;;
  stop)
    fe=$(front)
    [ -n "$fe" ] || { echo "not running on :$PORT"; exit 0; }
    eng=$(for p in $fe; do pgrep -P "$p"; done)  # the engine is the front end's child
    kill $fe; sleep 2
    [ -n "$eng" ] && kill $eng 2>/dev/null
    for i in $(seq 1 20); do
      [ -z "$(front)" ] && { [ -z "$eng" ] || ! kill -0 $eng 2>/dev/null; } && { echo stopped; exit 0; }
      sleep 1
    done
    echo "still running: $(front) $eng"; exit 1 ;;
  status)
    # the front end restarts a dead engine; /health says whether the engine itself is serving
    h=$(curl -s -m 2 "localhost:$PORT/health") || { echo DOWN; exit 1; }
    echo "$h" | grep -q '"state":"up"' && echo "UP :$PORT $h" || { echo "NOT SERVING :$PORT $h"; exit 1; } ;;
  smoke)
    if [ -n "${DANKATTN_API_KEY:-}" ]; then set -- -H "Authorization: Bearer $DANKATTN_API_KEY"; else set --; fi
    curl -s -m 120 "localhost:$PORT/v1/chat/completions" -H 'content-type: application/json' "$@" \
      -d '{"messages":[{"role":"user","content":"What is 19*17? Reply with the number only."}],"max_tokens":200,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' \
      | "$PY" -c 'import sys,json;d=json.load(sys.stdin);print(d["choices"][0]["message"]["content"], d["usage"]["dankattn"])' ;;
  logs)
    exec tail -n 80 -f "$LOG" ;;
  *) echo "usage: $0 start|stop|status|smoke|logs"; exit 64 ;;
esac
