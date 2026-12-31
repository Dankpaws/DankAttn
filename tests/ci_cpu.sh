#!/bin/sh
# Deterministic zero-GPU test suite for DankAttn (runs on Linux CI and macOS).
# Checks shell syntax, Python syntax, FastAPI selfcheck, all Python unit tests, and C++ unit tests.
# Install requirements.lock and tests/requirements-ci.txt first.
# Usage:
#   PYTHON=.venv/bin/python sh tests/ci_cpu.sh
# Optional:
#   QWEN4_DIR=<dir with tokenizer-compat/tokenizer.json>  runs the full tokenizer/grammar/tools suite
#   INKLING_REPLAY_PACK=<Inkling pack>                   checks SSE with real tokenizer and fake replies
#   QWEN4_SKIP_REF=1                                      skips HF transformers reference comparison
set -eu
cd "$(dirname "$0")/.."

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x .venv/bin/python ]; then PY=".venv/bin/python"
  else PY="python3"
  fi
fi

CXX="${CXX:-}"
if [ -z "$CXX" ]; then
  if command -v clang++ >/dev/null 2>&1; then CXX="clang++"
  elif command -v g++ >/dev/null 2>&1; then CXX="g++"
  else CXX="c++"
  fi
fi

fail=0
run_step() {
  label="$1"; shift
  printf "== %-36s " "$label"
  out=$("$@" 2>&1) && rc=0 || rc=$?
  if [ "$rc" -eq 0 ]; then
    summary=$(printf '%s\n' "$out" | grep -E '^(selfcheck:|OK|Ran [0-9]+|ALL .* PASSED|ERR_CHECK PASSED)' | tail -1 || true)
    printf "PASS%s\n" "${summary:+  ($summary)}"
  else
    printf "FAIL (exit %d)\n" "$rc"
    printf '%s\n' "$out" | tail -n 30
    fail=1
  fi
}

# 1. Shell script syntax checks
check_sh() {
  for s in build.sh install.sh update.sh sync.sh bin/dankattn \
           server/dankattn_serve.sh server/dankattn_main_serve.sh server/qwen4_serve.sh \
           server/inkling2_serve.sh server/ernie55_serve.sh hy4/serve_hy4.sh \
           tests/gate.sh tests/gate_score_fixture.sh tests/ci_cpu.sh tests/gate_studio.sh tests/qwen4.sh \
           tests/fake/err_check.sh tools/setup_venv.sh tools/lock_deps.sh tools/deploy_studio.sh; do
    sh -n "$s" || return 1
  done
}
run_step "shell syntax (sh -n)" check_sh
run_step "score gate fixture" sh tests/gate_score_fixture.sh
run_step "Studio gate fixture" sh tests/gate_studio_fixture.sh
run_step "release and branch upgrades" "$PY" tests/test_upgrade_edges.py

# 2. Python syntax compile check
check_py_compile() {
  "$PY" -m py_compile server/*.py server/ernie_chat/*.py convert/*.py tests/*.py tests/fake/*.py tools/w4_sweep.py
}
run_step "python syntax (py_compile)" check_py_compile

# 3. Live FastAPI/uvicorn dependency selfcheck (loopback, no GPU)
run_step "server/selfcheck.py" "$PY" server/selfcheck.py

# 4. Python unit tests (chat, grammar, tools, vision, parallel_2d, API parity)
export QWEN4_SKIP_REF="${QWEN4_SKIP_REF:-1}"
run_step "serve packet fixture" "$PY" tests/served_exact.py --fixture
if [ -n "${INKLING_REPLAY_PACK:-}" ]; then
  run_step "Inkling SSE replay" "$PY" tests/inkling_replay.py "$INKLING_REPLAY_PACK"
else
  echo "SKIP Inkling SSE replay (INKLING_REPLAY_PACK unset)"
fi
for t in tests/test_nc_concurrent_bench.py tests/test_stream_gaps.py tests/test_contracts.py tests/test_lifecycle.py tests/test_pack_check.py tests/test_pack_conversion.py tests/test_qwen4_chat.py \
         tests/test_nemochonk_edge.py tests/test_qwen4_grammar.py \
         tests/test_qwen4_tools.py \
         tests/test_tool_validity_harness.py \
         tests/test_qwen4_vision.py \
         tests/test_parallel_2d.py tests/test_parallel_writer.py \
         tests/test_api_parity.py \
         tests/test_tool_grammar.py \
         tests/test_grammar_cache.py \
         tests/test_streaming_tools_and_schema_qa.py \
         tests/test_metrics.py \
         tests/test_config_overhaul.py \
         tests/test_hy41_chat.py tests/test_hy41_json.py tests/test_hy41_masks.py \
         tests/test_router.py tests/test_http_security.py \
         tests/test_w4_sweep.py; do
  run_step "$t" "$PY" "$t"
done

run_step "OpenChamber" "$PY" -m unittest discover -s integrations/openchamber

# 5. C++ unit tests (no Metal required)
check_cpp() {
  tmpbin=$(mktemp "${TMPDIR:-/tmp}/dankattn_test.XXXXXX") || return 1
  trap 'rm -f "$tmpbin"' EXIT
  rc=0
  # On macOS also test the actual speculative OPFF consumer with CPU stubs.
  extra_env=""
  if [ "$1" = tests/test_token_ids.cpp ] && [ "$(uname -s)" = Darwin ]; then
    set -- -x objective-c++ -fobjc-arc -framework Metal -framework Foundation "$1"
  elif [ "$1" = tests/test_kv_pager.cpp ] || [ "$1" = tests/test_nc_checkpoint_store.cpp ] || [ "$1" = tests/test_cache_crypto.cpp ] || [ "$1" = tests/hy4_ssd_pcache.cpp ] || [ "$1" = tests/hy4_pager_io.cpp ] || [ "$1" = tests/hy4_resident.cpp ] || [ "$1" = tests/hy4_pager_ahead.cpp ]; then
    tname="$1"
    if [ "$(uname -s)" = Darwin ]; then
      if [ ! -f build/libcache_crypto.a ]; then
        sh build.sh nemochonk >/dev/null 2>&1 || return 1
      fi
      if [ "$tname" = tests/test_kv_pager.cpp ] || [ "$tname" = tests/hy4_ssd_pcache.cpp ] || [ "$tname" = tests/hy4_pager_io.cpp ] || [ "$tname" = tests/hy4_resident.cpp ] || [ "$tname" = tests/hy4_pager_ahead.cpp ]; then
        set -- "$tname" build/libcache_crypto.a -framework Security -framework Foundation
      else
        set -- "$tname" build/libcache_crypto.a -framework Security -framework Foundation -lcompression
      fi
    else
      set -- "$tname" engine/core/cache_crypto_openssl.cpp -lcrypto -pthread
    fi
    if [ "$tname" = tests/test_nc_checkpoint_store.cpp ]; then
      extra_env="DANKATTN_CACHE_ENCRYPT=0"
    elif [ "$tname" = tests/hy4_ssd_pcache.cpp ]; then
      extra_env="DANKATTN_CACHE_KEY_HEX=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    fi
  elif [ "$1" = tests/test_nonblocking_ctrl.cpp ]; then
    set -- "$1" -pthread
  fi
  "$CXX" -std=c++20 -O2 -Iengine "$@" -o "$tmpbin" && env ${extra_env:+"$extra_env"} "$tmpbin" || rc=$?
  rm -f "$tmpbin"
  trap - EXIT
  return "$rc"
}
run_step "NemoChonk decoder" env CXX="$CXX" "$PY" tests/nemochonk_decoder.py
run_step "NemoChonk scheduler" env CXX="$CXX" "$PY" tests/nemochonk_scheduler_cpu.py
run_step "NemoChonk scale stripping" "$PY" -m pytest -q tests/test_strip_mx_fp16_scales.py
run_step "NemoChonk packs" "$PY" -m pytest -q tests/test_nemochonk_pack_gdp.py tests/test_nemochonk_pack_lmhead.py
run_step "Native contracts" "$PY" -m unittest discover -s tests -p "test_native_*.py"
run_step "Minds contracts" "$PY" -m unittest discover -s tests -p "test_minds_*.py"

for t in tests/test_nonblocking_ctrl.cpp tests/test_kv_pager.cpp tests/test_nc_checkpoint_store.cpp tests/test_cache_crypto.cpp tests/nemochonk_lora.cpp \
         tests/hy4_resident.cpp tests/hy4_ssd_pcache.cpp tests/hy4_pager_io.cpp tests/hy4_pager_ahead.cpp tests/hy4_engram_cache.cpp tests/hy4_vision_dfly.cpp tests/hy4_prefill.cpp \
         tests/test_nc_release_fixes.cpp tests/test_nc_coding_suffix.cpp tests/test_nc_admission.cpp tests/test_nc_coalesce.cpp \
         tests/test_token_ids.cpp tests/test_minds_proto.cpp tests/test_thousand_minds_sampler.cpp tests/pcache_dir.cpp \
         tests/test_df2_width.cpp tests/test_burst_edit.cpp tests/test_qwen_execution.cpp tests/test_qwen_plan.cpp \
         tests/test_qsa_plan.cpp tests/test_qwen_prefill.cpp tests/test_qwen_rewind.cpp tests/test_pf4_ublk.cpp; do
  run_step "$t" check_cpp "$t"
done

# 6. Fake-engine HTTP/SSE error & crash-recovery suite (runs when a pack dir is provided)
if [ -n "${DANKATTN_PACK:-}" ]; then
  run_step "tests/fake/err_check.sh" env PYTHON="$PY" sh tests/fake/err_check.sh server/dankattn_server.py "$DANKATTN_PACK"
else
  echo "SKIP fake-engine error suite (DANKATTN_PACK unset)"
fi

if [ "$fail" -eq 0 ]; then
  echo "CPU CI PASSED"
else
  echo "CPU CI FAILED"
fi
exit "$fail"
