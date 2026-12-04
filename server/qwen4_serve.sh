#!/bin/sh
# Qwen4-35B-A3B (DankAttn + DFlash2) behind the OpenAI front end on loopback :8344.
#   server/qwen4_serve.sh start|stop|status|smoke
# Defaults: pool mode, 1 conversation slot of 1,048,576 tokens (1M), 4 lanes of 32,768 for
# subagents/fanouts, int8 K/V cache (OPUS_KV8=1), checkpoints: 4 newest + 1 per 16,384 tokens.
# Any OPUS_* / QWEN4_* value in the environment overrides its default. Log: <tree>/qwen4-server.log
T=$(cd "$(dirname "$0")/.." && pwd)
PACK=${QWEN4_PACK:-/Users/dank-mac/qwen4-35b/pack-w4g64-cal-dh}
PORT=${QWEN4_PORT:-8344}
MODEL_ID=${QWEN4_MODEL_ID:-qwen4-35b-a3b}
export OPUS_CAP=${OPUS_CAP:-1048576}
export OPUS_SLOTS=${OPUS_SLOTS:-1}
export OPUS_LANES=${OPUS_LANES:-4}
export OPUS_LANE_CAP=${OPUS_LANE_CAP:-32768}
export OPUS_POOL=${OPUS_POOL:-1}
export OPUS_KV8=${OPUS_KV8:-1}
export OPUS_CKPT_KEEP=${OPUS_CKPT_KEEP:-4}
export OPUS_CKPT_FAR=${OPUS_CKPT_FAR:-16384}
PY=${PYTHON:-$T/.venv/bin/python}
[ -x "$PY" ] || PY=python3
LOG=$T/qwen4-server.log
pids() { pgrep -f "dankattn_server.py .*--port $PORT"; pgrep -f "build/dankattn $PACK serve"; }
case "$1" in
  start)
    if curl -sf -m 2 localhost:$PORT/v1/models >/dev/null; then echo "already up"; exit 0; fi
    [ -x "$T/build/dankattn" ] || { echo "no engine at $T/build/dankattn (run build.sh)"; exit 1; }
    [ -e "$T/src" ] || ln -s . "$T/src"
    (cd "$T" && exec nohup "$PY" server/dankattn_server.py \
      --pack "$PACK" --engine "$T/build/dankattn" --port "$PORT" --cap "$OPUS_CAP" \
      --model-id "$MODEL_ID") >> "$LOG" 2>&1 < /dev/null &
    for i in $(seq 1 300); do
      curl -sf -m 2 localhost:$PORT/v1/models >/dev/null && { echo "QWEN4_READY ${i}s"; exit 0; }
      sleep 1
    done
    echo "start failed; see $LOG"; exit 1 ;;
  stop)
    pkill -f "dankattn_server.py .*--port $PORT"; sleep 2; pkill -f "build/dankattn $PACK serve"
    for i in $(seq 1 20); do [ -z "$(pids)" ] && { echo stopped; exit 0; }; sleep 1; done
    echo "still running: $(pids)"; exit 1 ;;
  status)
    h=$(curl -s -m 2 localhost:$PORT/health) || { echo DOWN; exit 1; }
    echo "$h" | grep -q '"state":"up"' && echo "UP :$PORT $h" || { echo "NOT SERVING :$PORT $h"; exit 1; } ;;
  smoke)
    curl -s -m 120 localhost:$PORT/v1/chat/completions -H 'content-type: application/json' \
      -d '{"messages":[{"role":"user","content":"What is 19*17? Reply with the number only."}],"max_tokens":200,"temperature":0,"reasoning_effort":"off"}' \
      | "$PY" -c 'import sys,json;d=json.load(sys.stdin);print(d["choices"][0]["message"]["content"], d["usage"]["dankattn"])' ;;
  *) echo "usage: $0 start|stop|status|smoke"; exit 64 ;;
esac
