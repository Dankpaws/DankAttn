#!/bin/sh
# On-demand Apple Silicon gate runner for a dedicated Mac (works both from GitHub Actions
# self-hosted runner and manually over SSH).
#
# What it does, deterministically:
#   1. If a production qwen4 server is running in PROD_DIR, pauses it cleanly and
#      guarantees restart on exit (pass, fail, or signal) via a trap.
#   2. Builds the engine(s) cleanly (BUILD_TARGET=all by default).
#   3. Runs the zero-GPU suite (tests/ci_cpu.sh) using PROD_DIR's venv if present.
#   4. Runs the GPU exactness gate (tests/gate.sh: vtest, score hash, spec, ctest, ntest, jtest, vtower).
#   5. Emits a concise receipt (and appends it to $GITHUB_STEP_SUMMARY if set).
#
# Environment defaults (override as needed):
#   DANKATTN_PACK           default: $HOME/qwen4-35b/pack-w4g64-cal-dh
#   DANKATTN_VISION_GOLDEN  default: $HOME/qwen4-35b/vision-golden-448x640.bin (if present)
#   QWEN4_DIR               default: /Volumes/StudioSSD/models/Qwen4-35B-A3B (if present)
#   PROD_DIR                default: $HOME/dankattn
#   BUILD_TARGET            default: all  (or qwen4)
#   RESTORE_PROD            default: 1    (set 0 to skip pausing/restoring prod server)
set -eu
cd "$(dirname "$0")/.."
REPO_ROOT="$(pwd)"

export DANKATTN_PACK="${DANKATTN_PACK:-$HOME/qwen4-35b/pack-w4g64-cal-dh}"
if [ -z "${DANKATTN_VISION_GOLDEN:-}" ] && [ -f "$HOME/qwen4-35b/vision-golden-448x640.bin" ]; then
  export DANKATTN_VISION_GOLDEN="$HOME/qwen4-35b/vision-golden-448x640.bin"
fi
if [ -z "${QWEN4_DIR:-}" ] && [ -f "/Volumes/StudioSSD/models/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json" ]; then
  export QWEN4_DIR="/Volumes/StudioSSD/models/Qwen4-35B-A3B"
fi
PROD_DIR="${PROD_DIR:-$HOME/dankattn}"
BUILD_TARGET="${BUILD_TARGET:-all}"
RESTORE_PROD="${RESTORE_PROD:-1}"
LIVE_SMOKE="${LIVE_SMOKE:-1}"
SMOKE_PORT="${SMOKE_PORT:-8398}"

if [ ! -d "$DANKATTN_PACK" ]; then
  echo "FATAL: DANKATTN_PACK not found: $DANKATTN_PACK" >&2
  exit 2
fi

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x "$REPO_ROOT/.venv/bin/python" ]; then PY="$REPO_ROOT/.venv/bin/python"
  elif [ -x "$PROD_DIR/.venv/bin/python" ]; then PY="$PROD_DIR/.venv/bin/python"
  else PY="python3"
  fi
fi
export PYTHON="$PY"

T0=$(date +%s)
COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")
BRANCH=$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo "detached")
CHIP=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)
RAM_GB=$(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))
MACOS=$(sw_vers -productVersion 2>/dev/null || uname -r)

# Optional branch-only benchmark. The Studio runner also handles production via job hooks.
BENCHMARK=${1:-off}
case "$BENCHMARK" in
  off) ;;
  quick|full)
    BUILD_TARGET=qwen4
    # The runner can have a separate home from the production service.
    physical=$(cd -P "$DANKATTN_PACK" && pwd -P)
    if [ -z "${PRIME_PACK:-}" ]; then
      for base in "$(dirname "$DANKATTN_PACK")" "$(dirname "$physical")" "$HOME/qwen4-35b" \
          "${DANKATTN_PACK_ROOT:-/Volumes/StudioSSD/models/dankattn-packs}" \
          "${QWEN4_DIR:-/Volumes/StudioSSD/models/Qwen4-35B-A3B}" /Users/dank-mac/qwen4-35b "$HOME"; do
        if [ -r "$base/pack-w8mix-cp/manifest.json" ]; then
          PRIME_PACK="$base/pack-w8mix-cp"
          break
        fi
      done
    fi
    if [ -z "${PRIME_PACK:-}" ] || [ ! -r "$PRIME_PACK/manifest.json" ]; then
      echo "::warning::Prime unavailable. Set PRIME_PACK to a readable pack-w8mix-cp directory."
      "$PY" - <<'PYTHON'
from pathlib import Path
try:
    Path("/Users/dank-mac/qwen4-35b/pack-w8mix-cp/manifest.json").stat()
except OSError as e:
    print("Production pack check:", e.strerror)
PYTHON
      PRIME_PACK=""
    fi
    # Build only the measured engine. No model is loaded here.
    echo "Building Qwen4 for the $BENCHMARK run"
    sh build.sh qwen4
    ;;
  *) echo "Expected off, quick or full" >&2; exit 2 ;;
esac

WAS_RUNNING=0
restore_prod() {
  rc=$?
  if [ "$WAS_RUNNING" -eq 1 ] && [ "$RESTORE_PROD" -eq 1 ]; then
    echo "== Restoring production server ($PROD_DIR/server/qwen4_serve.sh start) =="
    env -u RUNNER_TRACKING_ID QWEN4_PACK="$DANKATTN_PACK" sh "$PROD_DIR/server/qwen4_serve.sh" start || echo "WARN: failed to restart prod server" >&2
  fi
  exit "$rc"
}
trap restore_prod EXIT INT TERM

if [ "$RESTORE_PROD" -eq 1 ] && [ -x "$PROD_DIR/server/qwen4_serve.sh" ]; then
  if pgrep -f "dankattn_server.py.*--port 8344" >/dev/null 2>&1 || pgrep -f "build/dankattn .* serve" >/dev/null 2>&1; then
    WAS_RUNNING=1
    echo "== Pausing production server on :8344 for gate run (will auto-restore) =="
    sh "$PROD_DIR/server/qwen4_serve.sh" stop || true
    sleep 3
  fi
fi

echo "================================================================"
if [ "$BENCHMARK" = off ]; then echo "DankAttn Studio Gate"
else echo "DankAttn W4 and Prime benchmark ($BENCHMARK), no release gate"; fi
echo "  Commit : $COMMIT ($BRANCH)"
echo "  Host   : $CHIP (${RAM_GB} GB) / macOS $MACOS"
echo "  Pack   : $DANKATTN_PACK"
echo "  Target : $BUILD_TARGET"
echo "================================================================"

if [ "$BENCHMARK" != off ]; then
  set --
  if [ "$BENCHMARK" = full ]; then set -- --full; fi
  if [ -n "$PRIME_PACK" ]; then
    set -- "$PRIME_PACK" "$@"
  fi
  "$PY" bench/pack_compare.py "$DANKATTN_PACK" "$@"
  echo "Benchmark completed in $(( $(date +%s) - T0 ))s including build"
  exit 0
fi

echo "== [1/4] Build ($BUILD_TARGET) =="
sh build.sh "$BUILD_TARGET"

echo "== [2/4] CPU / Frontend / Unit Suite =="
sh tests/ci_cpu.sh

echo "== [3/4] GPU Exactness Gate =="
GATE_LOG="${TMPDIR:-/tmp}/dankattn_studio_gate.$$.log"
set +e
sh tests/gate.sh 2>&1 | tee "$GATE_LOG"
# POSIX sh fallback when PIPESTATUS is unavailable
if grep -q "^GATE PASSED$" "$GATE_LOG"; then GATE_RC=0; else GATE_RC=1; fi
set -e

SMOKE_RC=0
if [ "$GATE_RC" -eq 0 ] && [ "$LIVE_SMOKE" -eq 1 ] && [ -f tests/smoke_live.py ]; then
  echo "== [4/4] Live Loopback Chat + Vision Smoke (port $SMOKE_PORT) =="
  SMOKE_LOG="${TMPDIR:-/tmp}/dankattn_studio_smoke.$$.log"
  DANKATTN_KV8=1 DANKATTN_SLOTS=1 DANKATTN_LANES=0 DANKATTN_POOL=0 \
    "$PY" server/dankattn_server.py --pack "$DANKATTN_PACK" --engine "$REPO_ROOT/build/dankattn" \
    --port "$SMOKE_PORT" --cap 16384 --model-id qwen4-gate-smoke > "$SMOKE_LOG" 2>&1 < /dev/null &
  SMOKE_PID=$!
  READY=0
  for i in $(seq 1 60); do
    if curl -sf -m 1 "http://127.0.0.1:$SMOKE_PORT/health" >/dev/null 2>&1; then READY=1; break; fi
    sleep 1
  done
  if [ "$READY" -eq 1 ]; then
    SMOKE_OUT="${TMPDIR:-/tmp}/dankattn_studio_smoke_out.$$.log"
    set +e
    "$PY" tests/smoke_live.py --base-url "http://127.0.0.1:$SMOKE_PORT" 2>&1 | tee "$SMOKE_OUT" | tee -a "$GATE_LOG" >/dev/null
    cat "$SMOKE_OUT"
    if grep -q "^LIVE SMOKE PASSED$" "$SMOKE_OUT"; then SMOKE_RC=0; else SMOKE_RC=1; fi
    set -e
    rm -f "$SMOKE_OUT"
  else
    echo "FAIL  smoke server did not become ready" | tee -a "$GATE_LOG"
    tail -n 20 "$SMOKE_LOG"
    SMOKE_RC=1
  fi
  kill "$SMOKE_PID" 2>/dev/null || true
  wait "$SMOKE_PID" 2>/dev/null || true
  rm -f "$SMOKE_LOG"
else
  echo "== [4/5] Live Loopback Smoke skipped =="
fi

MULTI_RC=0
MULTI_ENGINE_GATE="${MULTI_ENGINE_GATE:-1}"
if [ "$GATE_RC" -eq 0 ] && [ "$SMOKE_RC" -eq 0 ] && [ "$MULTI_ENGINE_GATE" -eq 1 ]; then
  echo "== [5/5] Multi-Engine GPU Exactness Smoke (Hy4 / Inkling2 / ERNIE-5.5) =="
  PACK_ROOT="${DANKATTN_PACK_ROOT:-/Volumes/StudioSSD/models/dankattn-packs}"
  HY4_PACK="${HY4_PACK:-$PACK_ROOT/pack-dfly2b6}"
  INK_PACK="${INK_PACK:-$PACK_ROOT/pack-inkling2-mini-w8}"
  E5_PACK="${E5_PACK:-$PACK_ROOT/pack-ernie55-w2-g32-w8attn}"
  SYN_IDS="${TMPDIR:-/tmp}/dankattn_syn64.$$.bin"
  "$PY" -c "import struct,sys; open(sys.argv[1],'wb').write(struct.pack('<64I', *range(100,164)))" "$SYN_IDS"

  check_engine_det() {
    name="$1"; bin="$2"; pack="$3"
    if [ ! -x "$bin" ] || [ ! -d "$pack" ]; then
      echo "skip  $name (pack or binary not present)" | tee -a "$GATE_LOG"
      return 0
    fi
    h1=$("$bin" "$pack" score "$SYN_IDS" /dev/null 2>&1 | sed -n 's/.*hash \([0-9a-fA-F]*\).*/\1/p' | tail -n 1)
    h2=$("$bin" "$pack" score "$SYN_IDS" /dev/null 2>&1 | sed -n 's/.*hash \([0-9a-fA-F]*\).*/\1/p' | tail -n 1)
    if [ -n "$h1" ] && [ "$h1" = "$h2" ]; then
      echo "ok    $name score deterministic: $h1" | tee -a "$GATE_LOG"
    else
      echo "FAIL  $name score deterministic check failed (h1='$h1' h2='$h2')" | tee -a "$GATE_LOG"
      MULTI_RC=1
    fi
  }
  check_engine_det "hy4"      "$REPO_ROOT/build/dankattn-hy4"      "$HY4_PACK"
  check_engine_det "inkling2" "$REPO_ROOT/build/dankattn-inkling2" "$INK_PACK"
  check_engine_det "ernie55"  "$REPO_ROOT/build/dankattn-ernie55"  "$E5_PACK"
  rm -f "$SYN_IDS"
fi

FINAL_RC=0
[ "$GATE_RC" -ne 0 ] || [ "$SMOKE_RC" -ne 0 ] || [ "$MULTI_RC" -ne 0 ] && FINAL_RC=1

ELAPSED=$(( $(date +%s) - T0 ))
SCORE_LINE=$(grep "^ok    score hash:" "$GATE_LOG" || grep "^FAIL  score hash:" "$GATE_LOG" || echo "n/a")
STATUS="PASSED"
[ "$FINAL_RC" -ne 0 ] && STATUS="FAILED"

echo "================================================================"
echo "STUDIO GATE $STATUS in ${ELAPSED}s — commit $COMMIT"
echo "  $SCORE_LINE"
echo "================================================================"

if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
  {
    echo "## DankAttn Studio Gate — **$STATUS**"
    echo ""
    echo "- **Commit:** \`$COMMIT\` (\`$BRANCH\`)"
    echo "- **Hardware:** $CHIP (${RAM_GB} GB), macOS $MACOS"
    echo "- **Duration:** ${ELAPSED}s"
    echo "- **Build target:** \`$BUILD_TARGET\`"
    echo ""
    echo '```'
    cat "$GATE_LOG"
    echo '```'
  } >> "$GITHUB_STEP_SUMMARY"
fi

rm -f "$GATE_LOG"
exit "$FINAL_RC"
