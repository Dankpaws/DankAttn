#!/bin/sh
# Qwen4-35B-A3B (DankAttn + DFlash2) behind the OpenAI front end on loopback :8344.
#   server/qwen4_serve.sh start|stop|status|smoke|logs
# Defaults: pool mode, 1 conversation slot of 1,048,576 tokens (1M), 4 lanes of 32,768 for
# subagents/fanouts, int8 K/V cache (DANKATTN_KV8=1), checkpoints: 4 newest + 1 per 16,384 tokens.
# QWEN4_PACK / QWEN4_PORT / QWEN4_MODEL_ID, or any DANKATTN_* (or older OPUS_*) value in the environment,
# override a default. Log: <tree>/qwen4-server.log. The work is done by server/dankattn_serve.sh.
T=$(cd "$(dirname "$0")/.." && pwd)
d() { eval "DANKATTN_$1=\"\${DANKATTN_$1:-\${OPUS_$1:-\$2}}\"; export DANKATTN_$1"; }  # d NAME default
export DANKATTN_PACK=${QWEN4_PACK:-${DANKATTN_PACK:-${OPUS_PACK:-$T/pack}}}
export DANKATTN_PORT=${QWEN4_PORT:-8344}
export DANKATTN_MODEL_ID=${QWEN4_MODEL_ID:-qwen4-35b-a3b}
export DANKATTN_LOG=${DANKATTN_LOG:-$T/qwen4-server.log}
export DANKATTN_READY_TAG=QWEN4_READY DANKATTN_START_WAIT=${DANKATTN_START_WAIT:-300}
d CAP 1048576
d SLOTS 1
d LANES 4
d LANE_CAP 32768
d POOL 1
d KV8 1
d CKPT_KEEP 4
d CKPT_FAR 16384
exec sh "$T/server/dankattn_serve.sh" "$@"
