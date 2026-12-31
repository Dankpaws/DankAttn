#!/bin/sh
# Offline Hy4.1 CI, including the protocol shared with other frontends.
# Set PYTHON, CXX and optionally HY41_TEST_PACK=/path/to/rc1.
set -eu
cd "$(dirname "$0")/.."
python_bin=${PYTHON:-python3}
cxx=${CXX:-c++}
PYTHONPATH="tests${PYTHONPATH:+:$PYTHONPATH}" "$python_bin" -B -m unittest \
    tests/test_hy41_chat.py tests/test_hy41_json.py tests/test_hy41_masks.py \
    tests/test_native_masks.py tests/test_streaming_tools_and_schema_qa.py \
    tests/test_tool_grammar.py tests/test_minds_server.py tests/test_stream_gaps.py
work=$(mktemp -d "${TMPDIR:-/tmp}/hy41-cpu.XXXXXX")
cleanup_hy41() {
  if [ -f "$work/test" ]; then unlink "$work/test"; fi
  rmdir "$work"
}
trap cleanup_hy41 EXIT
for name in test_minds_proto test_nonblocking_ctrl test_burst_edit \
            test_thousand_minds_sampler test_token_ids hy4_resident \
            hy4_ssd_pcache hy4_pager_io hy4_pager_ahead hy4_engram_cache hy4_vision_dfly hy4_prefill; do
  echo "Testing $name"
  set -- "tests/$name.cpp"
  if [ "$name" = hy4_ssd_pcache ] || [ "$name" = hy4_pager_io ] || [ "$name" = hy4_resident ] || [ "$name" = hy4_pager_ahead ]; then
    if [ "$(uname -s)" = Darwin ]; then
      if [ ! -f build/libcache_crypto.a ]; then sh build.sh hy4 >/dev/null 2>&1; fi
      set -- "$@" build/libcache_crypto.a -framework Security -framework Foundation
    else
      set -- "$@" engine/core/cache_crypto_openssl.cpp -lcrypto
    fi
  fi
  if [ "$name" = test_token_ids ] && [ "$(uname -s)" = Darwin ]; then
    set -- -x objective-c++ -fobjc-arc -framework Metal -framework Foundation "$@"
  fi
  "$cxx" -std=c++20 -O2 -pthread -Iengine "$@" -o "$work/test"
  if [ "$name" = hy4_ssd_pcache ]; then
    DANKATTN_CACHE_ENCRYPT=1 DANKATTN_CACHE_KEY_HEX=0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef "$work/test"
    DANKATTN_CACHE_ENCRYPT=0 "$work/test"
  else
    "$work/test"
  fi
done
echo "Hy4.1 CPU checks passed"
