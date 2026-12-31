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
FRAMEWORKS="-framework Metal -framework Foundation -framework Security"
CRYPTO_LIB="build/libcache_crypto.a"

build_crypto() {
  if [ ! -f engine/core/cache_crypto.swift ]; then
    CRYPTO_LIB=""
    return 0
  fi
  if ! command -v swiftc >/dev/null 2>&1; then
    echo "error: swiftc is required to build Apple CryptoKit cache encryption (install Xcode Command Line Tools)" >&2
    exit 1
  fi
  mkdir -p build
  python3 - "$CRYPTO_LIB" engine/core/cache_crypto.swift <<'CRYPTO_BUILD'
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

out = Path(sys.argv[1])
src = Path(sys.argv[2])
stamp = Path(str(out) + ".sha256")
src_hash = hashlib.sha256(src.read_bytes()).hexdigest()

with open(str(out) + ".lock", "a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    if out.exists() and stamp.exists() and stamp.read_text().strip() == src_hash:
        sys.exit(0)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".crypto-") as tmp:
        obj = Path(tmp) / "cache_crypto.o"
        lib = Path(tmp) / out.name
        rc = subprocess.call(["swiftc", "-O", "-target", "arm64-apple-macos14.0", "-parse-as-library", "-emit-object", str(src), "-o", str(obj)])
        if rc:
            sys.exit(rc)
        rc = subprocess.call(["ar", "rcs", str(lib), str(obj)])
        if rc:
            sys.exit(rc)
        os.replace(lib, out)
        stamp.write_text(src_hash + "\n")
        print("built", out)
CRYPTO_BUILD
}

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

# Automatic launches retain manual flags. Automatic updates additionally
# compare the compiler configuration. An explicit target always forces a build.
mode=force
case "$1" in
  --ensure|--auto) mode=$1; shift ;;
esac

build_one() {
  out="$1"
  shift
  mkdir -p "$(dirname "$out")"
  python3 - "$mode" "$out" $CXX $CXXFLAGS $(mp_flag "$@") "$@" <<'BUILD'
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

mode, name, *command = sys.argv[1:]
out = Path(name)
stamp = Path(name + ".revision")
meta = Path(name + ".build-info")
pending = Path(name + ".rebuild")
config = hashlib.sha256(os.fsencode(repr(command))).hexdigest()


def revision():
    marker = Path(".source-revision")
    if marker.exists():
        return marker.read_text().strip()
    if Path(".git").exists():
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    return ""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


with open(name + ".lock", "a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    rev = revision()
    if mode != "force" and os.access(out, os.X_OK) and not pending.exists():
        if not rev and mode != "--auto":
            sys.exit(0)
        if stamp.exists() and stamp.read_text().strip() == rev and meta.exists():
            info = meta.read_text().splitlines()
            if len(info) == 2 and info[0] == digest(out) and (mode != "--auto" or info[1] == config):
                sys.exit(0)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".build-") as tmp:
        binary = Path(tmp) / out.name
        rc = subprocess.call(command + ["-o", str(binary)])
        if rc:
            sys.exit(rc)
        if not os.access(binary, os.X_OK):
            sys.exit("Build did not produce " + name)
        if revision() != rev:
            sys.exit("Checkout changed during build. Retry.")
        stamp.unlink(missing_ok=True)
        meta.write_text(digest(binary) + "\n" + config + "\n")
        os.replace(binary, out)
        stamp.write_text(rev + "\n")
        pending.unlink(missing_ok=True)
        print("built", out)
BUILD
}

target="${1:-all}"
[ $# -gt 0 ] && shift

# Legacy compatibility: `sh build.sh build/dankattn [flags...]`
case "$target" in
  */*)
    build_crypto
    build_one "$target" "$@" engine/model.mm engine/ngram.mm engine/qvision.mm engine/main.mm $CRYPTO_LIB $FRAMEWORKS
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
    build_crypto
    build_one "build/dankattn-hy4"      "$@" engine/hy4/hy4.mm engine/hy4/main.mm $CRYPTO_LIB $FRAMEWORKS
    build_one "build/dankattn-inkling2" "$@" engine/inkling2/inkling2.mm engine/inkling2/main.mm $CRYPTO_LIB $FRAMEWORKS -framework IOKit
    build_one "build/dankattn-ernie55"  "$@" engine/ernie55/ernie55.mm engine/ernie55/main.mm $CRYPTO_LIB $FRAMEWORKS
    build_one "build/dankattn-nemochonk" $(nc_pfm_flag "$@") "$@" engine/nemochonk/nemochonk.mm engine/nemochonk/vision.mm engine/nemochonk/main.mm $CRYPTO_LIB $FRAMEWORKS -lcompression
    build_one "build/dankattn"          "$@" engine/model.mm engine/ngram.mm engine/qvision.mm engine/main.mm $CRYPTO_LIB $FRAMEWORKS
    ;;
  hy4)
    build_crypto
    build_one "${out:-build/dankattn-hy4}" "$@" engine/hy4/hy4.mm engine/hy4/main.mm $CRYPTO_LIB $FRAMEWORKS
    ;;
  inkling2)
    build_crypto
    build_one "${out:-build/dankattn-inkling2}" "$@" engine/inkling2/inkling2.mm engine/inkling2/main.mm $CRYPTO_LIB $FRAMEWORKS -framework IOKit
    ;;
  ernie55)
    build_crypto
    build_one "${out:-build/dankattn-ernie55}" "$@" engine/ernie55/ernie55.mm engine/ernie55/main.mm $CRYPTO_LIB $FRAMEWORKS
    ;;
  nemochonk)
    build_crypto
    build_one "${out:-build/dankattn-nemochonk}" $(nc_pfm_flag "$@") "$@" engine/nemochonk/nemochonk.mm engine/nemochonk/vision.mm engine/nemochonk/main.mm $CRYPTO_LIB $FRAMEWORKS -lcompression
    ;;
  qwen4|flash|opus)
    build_crypto
    build_one "${out:-build/dankattn}" "$@" engine/model.mm engine/ngram.mm engine/qvision.mm engine/main.mm $CRYPTO_LIB $FRAMEWORKS
    ;;
  bench)
    build_crypto
    build_one "build/quant_test"    "$@" bench/quant_test.mm $FRAMEWORKS
    build_one "build/kv_radix_test" "$@" bench/kv_radix_test.mm $FRAMEWORKS
    build_one "build/kv_pager_test" "$@" bench/kv_pager_test.mm $CRYPTO_LIB $FRAMEWORKS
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
    CXXFLAGS="-std=c++20 -O2" build_one build/cpuload bench/cpuload.cpp
    ;;
  *)
    echo "usage: sh build.sh [all|qwen4|hy4|inkling2|ernie55|nemochonk|bench] [out] [extra clang flags...]" >&2
    exit 2
    ;;
esac
