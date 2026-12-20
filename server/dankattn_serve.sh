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
  --launch)
    # Shared by the family wrappers. Keep a process handle until the exact
    # listener we started reports that its engine is serving.
    shift
    exec "$PY" - "$T" "$@" <<'LAUNCH'
from collections import deque
import http.client
import json
from pathlib import Path
import subprocess
import sys
import time

root, tag, timeout, log, server, *args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
pack = args.index("--pack") + 1
args[pack] = str(Path(args[pack]).resolve())
server = str(Path(root) / "server" / server)
command = [sys.executable, server, *args]
timeout = int(timeout)


def listeners():
    return subprocess.run(["lsof", "-nP", "-t", "-iTCP:" + str(port), "-sTCP:LISTEN"],
                          capture_output=True, text=True).stdout.split()


def ready(seconds):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=seconds)
    try:
        conn.request("GET", "/health")
        response = conn.getresponse()
        return response.status == 200 and json.loads(response.read()).get("state") in ("up", "sleeping")
    except (OSError, ValueError, http.client.HTTPException, AttributeError):
        return False
    finally:
        conn.close()


owners = listeners()
if owners:
    cmd = subprocess.run(["ps", "-ww", "-p", owners[0], "-o", "command="],
                         capture_output=True, text=True).stdout.strip()
    if len(owners) == 1 and cmd.endswith(" ".join(command[1:])) and ready(2):
        print("already up")
        sys.exit(0)
    sys.exit(f"Port {port} already in use by a different or unavailable instance")

start = time.monotonic()
with open(log, "ab") as output:
    child = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL, stdout=output,
                             stderr=subprocess.STDOUT, start_new_session=True)
while child.poll() is None:
    remaining = timeout - (time.monotonic() - start)
    if remaining <= 0:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
        break
    if ready(min(2, remaining)) and listeners() == [str(child.pid)] and child.poll() is None:
        print(f"{tag} {time.monotonic() - start:.1f}s")
        sys.exit(0)
    try:
        child.wait(timeout=min(1, remaining))
    except subprocess.TimeoutExpired:
        pass
rc = child.wait()
print(f"start failed (exit {rc}); see {log}", file=sys.stderr)
with open(log, errors="replace") as stream:
    print("".join(deque(stream, 20)), file=sys.stderr)
sys.exit(rc if rc > 0 else 1)
LAUNCH
    ;;
  start)
    [ -x "$T/build/dankattn" ] || { echo "no engine at $T/build/dankattn (run: sh build.sh qwen4)"; exit 1; }
    [ -f "$PACK/manifest.json" ] || { echo "no pack at $PACK (set DANKATTN_PACK)"; exit 1; }
    set -- --pack "$PACK" --engine "$T/build/dankattn" --port "$PORT" --cap "$CAP"
    [ -n "$MODEL_ID" ] && set -- "$@" --model-id "$MODEL_ID"
    exec sh "$0" --launch "$READY_TAG" "${DANKATTN_START_WAIT:-600}" "$LOG" dankattn_server.py "$@" ;;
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
