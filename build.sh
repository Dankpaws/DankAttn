#!/bin/sh
# Unified build script for DankAttn Metal 4 engines on Apple Silicon.
# Usage:
#   sh build.sh [all|qwen4|hy4|inkling2|ernie55|nemochonk|bench] [output_path] [extra clang flags...]
#   sh build.sh build/dankattn [extra clang flags...]   (Qwen engine to an explicit path)
# qwen4 builds build/dankattn, the engine for Qwen4 (MoE and dense) and Qwen3.8-Flash-Next packs; `flash` and
# `opus` are older names for the same target.
set -e
cd "$(dirname "$0")"

CXX="${CXX:-clang++}"
CXXFLAGS="-std=c++20 -fobjc-arc -O2 -Wno-deprecated-declarations"
FRAMEWORKS="-framework Metal -framework Foundation"

# Prefill rows per step (DANKATTN_MP, compile time). 4096 on Macs with >= 64 GB: on the 64-core M5 Ultra it
# prefills 9-13% faster than 2048 (Qwen4-35B-A3B, 8K-32K, measured 2026-12-04) for +2.6 GiB of buffers.
# Smaller Macs keep 2048. An explicit -DDANKATTN_MP=... (or the older -DOPUS_MP=...) in the extra flags wins;
# DANKATTN_MP=n in the environment also sets it.
mp_flag() {
  case " $* " in *" -DDANKATTN_MP="*|*" -DOPUS_MP="*) return ;; esac
  if [ -n "${DANKATTN_MP:-}" ]; then echo "-DDANKATTN_MP=$DANKATTN_MP"; return; fi
  mem=$(sysctl -n hw.memsize 2>/dev/null || echo 0)
  [ "$mem" -ge 68719476736 ] 2>/dev/null && echo "-DDANKATTN_MP=4096"
}

# Keep NemoChonk independent of DANKATTN_MP. Explicit compiler flags win.
nc_pfm_flag() {
  case " $* " in *" -DDANKATTN_NC_PFM="*) return ;; esac
  if [ -n "${DANKATTN_NC_PFM:-}" ]; then echo "-DDANKATTN_NC_PFM=$DANKATTN_NC_PFM"; return; fi
  mem=$(sysctl -n hw.memsize 2>/dev/null || echo 0)
  [ "$mem" -ge 68719476736 ] 2>/dev/null && echo "-DDANKATTN_NC_PFM=4096"
}

build_one() {
  out="$1"
  shift
  mkdir -p "$(dirname "$out")"
  $CXX $CXXFLAGS $(mp_flag "$@") "$@" -o "$out.new"
  mv "$out.new" "$out"
  echo "built $out"
}

target="${1:-all}"
[ $# -gt 0 ] && shift

# Legacy compatibility: `sh build.sh build/dankattn [flags...]`
case "$target" in
  */*)
    build_one "$target" "$@" engine/model.mm engine/ngram.mm engine/qvision.mm engine/main.mm $FRAMEWORKS
    exit 0
    ;;
esac

out=""
if [ $# -gt 0 ]; then
  case "$1" in
    -*) ;;
    *) out="$1"; shift ;;
  esac
fi

case "$target" in
  all)
    build_one "build/dankattn-hy4"      "$@" engine/hy4/hy4.mm engine/hy4/main.mm $FRAMEWORKS
    build_one "build/dankattn-inkling2" "$@" engine/inkling2/inkling2.mm engine/inkling2/main.mm $FRAMEWORKS -framework IOKit
    build_one "build/dankattn-ernie55"  "$@" engine/ernie55/ernie55.mm engine/ernie55/main.mm $FRAMEWORKS
    build_one "build/dankattn-nemochonk" $(nc_pfm_flag "$@") "$@" engine/nemochonk/nemochonk.mm engine/nemochonk/vision.mm engine/nemochonk/main.mm $FRAMEWORKS
    build_one "build/dankattn"          "$@" engine/model.mm engine/ngram.mm engine/qvision.mm engine/main.mm $FRAMEWORKS
    ;;
  hy4)
    build_one "${out:-build/dankattn-hy4}" "$@" engine/hy4/hy4.mm engine/hy4/main.mm $FRAMEWORKS
    ;;
  inkling2)
    build_one "${out:-build/dankattn-inkling2}" "$@" engine/inkling2/inkling2.mm engine/inkling2/main.mm $FRAMEWORKS -framework IOKit
    ;;
  ernie55)
    build_one "${out:-build/dankattn-ernie55}" "$@" engine/ernie55/ernie55.mm engine/ernie55/main.mm $FRAMEWORKS
    ;;
  nemochonk)
    build_one "${out:-build/dankattn-nemochonk}" $(nc_pfm_flag "$@") "$@" engine/nemochonk/nemochonk.mm engine/nemochonk/vision.mm engine/nemochonk/main.mm $FRAMEWORKS
    ;;
  qwen4|flash|opus)
    build_one "${out:-build/dankattn}" "$@" engine/model.mm engine/ngram.mm engine/qvision.mm engine/main.mm $FRAMEWORKS
    ;;
  bench)
    build_one "build/quant_test"    "$@" bench/quant_test.mm $FRAMEWORKS
    build_one "build/kv_radix_test" "$@" bench/kv_radix_test.mm $FRAMEWORKS
    build_one "build/kv_pager_test" "$@" bench/kv_pager_test.mm $FRAMEWORKS
    build_one "build/mtl4_floor"    "$@" bench/mtl4_floor.mm $FRAMEWORKS
    build_one "build/sample_test"   "$@" bench/sample_test.mm $FRAMEWORKS
    build_one "build/qsa_select_test" "$@" bench/qsa_select_test.mm $FRAMEWORKS
    build_one "build/moe_bw"        "$@" bench/moe_bw.mm $FRAMEWORKS
    build_one "build/ngfetch"       "$@" bench/ngfetch.mm engine/ngram.mm -Iengine $FRAMEWORKS
    build_one "build/evict"         "$@" bench/evict.mm $FRAMEWORKS
    build_one "build/cpuvictim"     "$@" bench/cpuvictim.mm $FRAMEWORKS
    build_one "build/hwprobe"       "$@" bench/hwprobe.mm $FRAMEWORKS
    build_one "build/mmlad"         "$@" bench/mmlad.mm $FRAMEWORKS
    build_one "build/mmexp"         "$@" bench/mmexp.mm $FRAMEWORKS
    build_one "build/fmtpeak"       "$@" bench/fmtpeak.mm $FRAMEWORKS
    mkdir -p build && $CXX -std=c++20 -O2 bench/cpuload.cpp -o build/cpuload.new && mv build/cpuload.new build/cpuload && echo "built build/cpuload"
    ;;
  *)
    echo "usage: sh build.sh [all|qwen4|hy4|inkling2|ernie55|nemochonk|bench] [out] [extra clang flags...]" >&2
    exit 2
    ;;
esac
