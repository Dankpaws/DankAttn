#!/bin/sh
# Production profile for Qwen3.8-Flash-Next packs: this tree's engine behind the OpenAI front end on :8340.
#   server/dankattn_main_serve.sh start|stop|status|smoke|logs
# Defaults: pool mode, 1 conversation slot of 200000 tokens, 6 lanes of 32768 for subagents/fanouts, K/V caches int8
# (DANKATTN_KV8), slot checkpoints: 4 newest + one per 16384 tokens, model id qwen38-flash-next.
# Any DANKATTN_* (or older OPUS_*) value in the environment overrides its default. Log: <tree>/server.log.
# The work is done by server/dankattn_serve.sh.
T=$(cd "$(dirname "$0")/.." && pwd)
d() { eval "DANKATTN_$1=\"\${DANKATTN_$1:-\${OPUS_$1:-\$2}}\"; export DANKATTN_$1"; }  # d NAME default
d PACK "$T/pack"
export DANKATTN_PORT=${DANKATTN_PORT:-8340}
export DANKATTN_MODEL_ID=${DANKATTN_MODEL_ID:-qwen38-flash-next}
export DANKATTN_READY_TAG=DANKATTN_MAIN_READY
d CAP 200000
d SLOTS 1
d SLOT_CAP 98304
d LANES 6
d LANE_CAP 32768
d POOL 1
d KV8 1
# Tolerant acceptance (2026-11-15): a draft within this many logits of the target's top token is
# accepted. Greedy paths only (slot and lanes); a stop token is never tolerated. 10 prompts x 200
# tokens: tok/round 3.44 -> 3.65, wall 126.9 -> 133.0 tok/s, teacher-forced NLL 0.8614 -> 0.8613.
d TOL 0.5
d CKPT_KEEP 4
d CKPT_FAR 16384
exec sh "$T/server/dankattn_serve.sh" "$@"
