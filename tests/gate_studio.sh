#!/bin/sh
# On-demand Apple Silicon gate runner for a dedicated Mac (works both from GitHub Actions
# self-hosted runner and manually over SSH).
#
# What it does, deterministically:
#   1. If a production qwen4 server is running in PROD_DIR, pauses it cleanly and
#      guarantees restart on exit (pass, fail, or signal) via a trap.
#   2. Builds the engine(s) cleanly (BUILD_TARGET=active by default).
#   3. Runs the zero-GPU suite (tests/ci_cpu.sh) using PROD_DIR's venv if present.
#   4. Runs the GPU exactness gate (tests/gate.sh: vtest, score hash, spec, ctest, ntest, jtest, vtower).
#   5. Emits a concise receipt (and appends it to $GITHUB_STEP_SUMMARY if set).
#
# Environment defaults (override as needed):
#   DANKATTN_PACK           default: $HOME/qwen4-35b/pack-w4g64-cal-dh
#   DANKATTN_VISION_GOLDEN  default: $HOME/qwen4-35b/vision-golden-448x640.bin (if present)
#   QWEN4_DIR               default: /Volumes/StudioSSD/models/Qwen4-35B-A3B (if present)
#   PROD_DIR                default: $HOME/dankattn
#   BUILD_TARGET            active (Qwen4 + Hy4), qwen4, or all (also Inkling and ERNIE)
#   DANKATTN_PRIME_PACK     default: pack-w8mix-cp beside DANKATTN_PACK
#   HY4_PACK                default: pack-v4-h128-w6 under DANKATTN_PACK_ROOT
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
BUILD_TARGET="${BUILD_TARGET:-active}"
case "$BUILD_TARGET" in
  active|qwen4|all) ;;
  *) echo "Unknown Studio build target: $BUILD_TARGET" >&2; exit 2 ;;
esac
RESTORE_PROD="${RESTORE_PROD:-1}"
LIVE_SMOKE="${LIVE_SMOKE:-1}"
SMOKE_PORT="${SMOKE_PORT:-8398}"

if [ ! -d "$DANKATTN_PACK" ]; then
  echo "FATAL: DANKATTN_PACK not found: $DANKATTN_PACK" >&2
  exit 2
fi

PACK_ROOT="${DANKATTN_PACK_ROOT:-/Volumes/StudioSSD/models/dankattn-packs}"
HY4_PACK="${HY4_PACK:-$PACK_ROOT/pack-v4-h128-w6}"
PRIME_PACK="${DANKATTN_PRIME_PACK:-$(dirname "$DANKATTN_PACK")/pack-w8mix-cp}"
# Require the selected packs on Actions. Local runs can use the packs on hand.
if [ "${GITHUB_ACTIONS:-}" = true ]; then
  MULTI_ENGINE_GATE=1
  if [ ! -d "$PRIME_PACK" ]; then echo "Missing Prime pack: $PRIME_PACK" >&2; exit 2; fi
  if [ "$BUILD_TARGET" = all ] && [ ! -d "$HY4_PACK" ]; then echo "Missing Hy4 pack: $HY4_PACK" >&2; exit 2; fi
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
echo "DankAttn Studio Gate"
echo "  Commit : $COMMIT ($BRANCH)"
echo "  Host   : $CHIP (${RAM_GB} GB) / macOS $MACOS"
echo "  Pack   : $DANKATTN_PACK"
echo "  Target : $BUILD_TARGET"
echo "================================================================"

echo "== [1/5] Build ($BUILD_TARGET) =="
if [ "$BUILD_TARGET" = active ]; then
  sh build.sh qwen4
  sh build.sh hy4
else
  sh build.sh "$BUILD_TARGET"
fi

echo "== [2/5] CPU / Frontend / Unit Suite =="
sh tests/ci_cpu.sh

echo "== [3/5] GPU Exactness Gate =="
GATE_LOG="${TMPDIR:-/tmp}/dankattn_studio_gate.$$.log"
set +e
sh tests/gate.sh 2>&1 | tee "$GATE_LOG"
# POSIX sh fallback when PIPESTATUS is unavailable
if grep -q "^GATE PASSED$" "$GATE_LOG"; then GATE_RC=0; else GATE_RC=1; fi
set -e

SMOKE_RC=0
if [ "$GATE_RC" -eq 0 ] && [ "$LIVE_SMOKE" -eq 1 ] && [ -f tests/smoke_live.py ]; then
  echo "== [4/5] Live Loopback Chat + Vision Smoke (port $SMOKE_PORT) =="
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
if [ "$GATE_RC" -eq 0 ] && [ "$SMOKE_RC" -eq 0 ]; then
  echo "== [5/5] Shared kernels and pack checks ($BUILD_TARGET) =="
  if [ -d "$PRIME_PACK" ]; then
    if out=$(DANKATTN_CLI_CAP=8192 DANKATTN_KV8=1 "$REPO_ROOT/build/dankattn" "$PRIME_PACK" vtest tests/data/ids300.bin 64 16 2>&1) &&
       printf '%s\n' "$out" | grep -Eq '^vtest: .* 64/64 bit-identical'; then
      echo "ok    Prime 16-row vs single-row verification" | tee -a "$GATE_LOG"
    else
      printf 'FAIL  Prime 16-row verification\n%s\n' "$out" | tee -a "$GATE_LOG"
      MULTI_RC=1
    fi
  else
    echo "skip  Prime (pack not present)" | tee -a "$GATE_LOG"
  fi
  # Repeatability alone misses a kernel that consistently skips output rows.
  if "${CXX:-clang++}" -std=c++20 -fobjc-arc -O2 bench/quant_test.mm -framework Metal -framework Foundation -o build/quant_test &&
     qout=$("$REPO_ROOT/build/quant_test" 2>&1); then
    printf '%s\n' "$qout" | tee -a "$GATE_LOG"
    echo "ok    quantized matmul vs CPU" | tee -a "$GATE_LOG"
  else
    printf 'FAIL  quantized matmul vs CPU\n%s\n' "${qout:-compile failed}" | tee -a "$GATE_LOG"
    MULTI_RC=1
  fi
fi

if [ "$GATE_RC" -eq 0 ] && [ "$SMOKE_RC" -eq 0 ] && [ "$BUILD_TARGET" != qwen4 ] && [ "${MULTI_ENGINE_GATE:-1}" -eq 1 ]; then
  INK_PACK="${INK_PACK:-$PACK_ROOT/pack-inkling2-mini-w8}"
  E5_PACK="${E5_PACK:-$PACK_ROOT/pack-ernie55-w2-g32-w8attn}"
  SYN_IDS="${TMPDIR:-/tmp}/dankattn_syn64.$$.bin"
  "$PY" -c "import struct,sys; open(sys.argv[1],'wb').write(struct.pack('<64I', *range(100,164)))" "$SYN_IDS"

  score_hash() {
    result=$("$bin" "$pack" score "$SYN_IDS" /dev/null 2>&1) || return 1
    printf '%s\n' "$result" | sed -n 's/.*hash \([0-9a-fA-F]*\).*/\1/p' | tail -n 1
  }
  check_engine_det() {
    name="$1"; bin="$2"; pack="$3"
    if [ ! -x "$bin" ]; then
      echo "FAIL  $name (binary not present)" | tee -a "$GATE_LOG"
      MULTI_RC=1
      return 0
    fi
    if [ ! -d "$pack" ]; then
      echo "skip  $name (pack not present)" | tee -a "$GATE_LOG"
      return 0
    fi
    h1=$(score_hash) || h1=""
    h2=$(score_hash) || h2=""
    if [ -n "$h1" ] && [ "$h1" = "$h2" ]; then
      echo "ok    $name score deterministic: $h1" | tee -a "$GATE_LOG"
    else
      echo "FAIL  $name score deterministic check failed (h1='$h1' h2='$h2')" | tee -a "$GATE_LOG"
      MULTI_RC=1
    fi
  }
  if [ "$BUILD_TARGET" = all ]; then
    check_engine_det "hy4"      "$REPO_ROOT/build/dankattn-hy4"      "$HY4_PACK"
    check_engine_det "inkling2" "$REPO_ROOT/build/dankattn-inkling2" "$INK_PACK"
    check_engine_det "ernie55"  "$REPO_ROOT/build/dankattn-ernie55"  "$E5_PACK"
    # vtest is diagnostic and can exit 0 on differing logits. Require its affirmative result.
    if [ -x "$REPO_ROOT/build/dankattn-ernie55" ] && [ -d "$E5_PACK" ]; then
      if out=$(E5_CAP=8192 E5_EXACT=1 "$REPO_ROOT/build/dankattn-ernie55" "$E5_PACK" vtest "$SYN_IDS" 16 2>&1) &&
         printf '%s\n' "$out" | grep -Eq '^vtest K=16 at pos 48: 0 differing logits .* 0 argmax flips of 16 rows$'; then
        echo "ok    ernie55 exact 16-row vs single-row verification" | tee -a "$GATE_LOG"
      else
        printf 'FAIL  ernie55 exact 16-row verification\n%s\n' "$out" | tee -a "$GATE_LOG"
        MULTI_RC=1
      fi
    fi
  fi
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
