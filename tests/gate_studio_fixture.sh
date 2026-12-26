#!/bin/sh
# Exercise the real Studio runner with all engines already present, including stale ones.
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d "${TMPDIR:-/tmp}/dankattn-studio-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/tests/data" "$tmp/build"
cp tests/gate_studio.sh "$tmp/tests/"
cd -P "$tmp"
tmp=$PWD
mkdir w4 pack-w8mix-cp pack-v4-h128-w6 pack-inkling2-mini-w8 pack-ernie55-w2-g32-w8attn
: > tests/data/ids300.bin
: > tests/ci_cpu.sh
echo 'echo "build-$1" >> calls' > build.sh
echo 'test "$DANKATTN_PACK" = "$PWD/w4" && echo w4 >> calls && echo "GATE PASSED"' > tests/gate.sh
cat > engine <<'STUB'
#!/bin/sh
case "${0##*/}" in
  quant_test)
    echo quant >> calls
    test "$FAIL" != quant ;;
  dankattn)
    echo prime >> calls
    test "$1" = "$PWD/pack-w8mix-cp" && test "$2 $4 $5" = "vtest 64 16" || exit 1
    n=64
    if [ "$FAIL" = prime ]; then n=63; fi
    echo "vtest: 64 positions, 9 verify blocks: $n/64 bit-identical, max |diff| 0 (pos 0)" ;;
  *)
    echo "${0##*/}-$2" >> calls
    if [ "$2" = score ]; then echo 'scored 64 tokens, GPU 0.0 ms, logits hash aabbcc'; test "$FAIL" != score; exit $?; fi
    n=0
    if [ "$FAIL" = ernie ]; then n=1; fi
    echo "vtest K=16 at pos 48: $n differing logits (max 0) 0 argmax flips of 16 rows" ;;
esac
STUB
chmod +x engine
for bin in dankattn dankattn-hy4 dankattn-inkling2 dankattn-ernie55 quant_test; do
  ln -s ../engine "build/$bin"
done

# Start from a clean environment even when ci_cpu.sh runs inside a real Studio gate.
check() {
  expected=$1; shift
  : > calls
  if env -i PATH="$PATH" HOME="$PWD" TMPDIR="$PWD" QWEN4_DIR="$PWD" CXX=true PYTHON=true \
      RESTORE_PROD=0 LIVE_SMOKE=0 GITHUB_ACTIONS=true DANKATTN_PACK="$PWD/w4" \
      DANKATTN_PACK_ROOT="$PWD" "$@" sh tests/gate_studio.sh >log 2>&1; then
    actual=$(LC_ALL=C sort calls | paste -sd ' ' -)
  else
    actual=failed
  fi
  if [ "$actual" != "$expected" ]; then
    cat log
    echo "Studio fixture $*: expected [$expected], got [$actual]" >&2
    exit 1
  fi
}
hy4='dankattn-hy4-score dankattn-hy4-score'
legacy='dankattn-ernie55-score dankattn-ernie55-score dankattn-ernie55-vtest'
check "build-qwen4 prime quant w4"
check "build-qwen4 prime quant w4" BUILD_TARGET=qwen4
check "build-all $legacy $hy4 dankattn-inkling2-score dankattn-inkling2-score prime quant w4" BUILD_TARGET=all
check failed FAIL=score BUILD_TARGET=all
check failed FAIL=quant
check failed FAIL=prime
check failed FAIL=ernie BUILD_TARGET=all
check failed DANKATTN_PRIME_PACK="$PWD/missing"
check failed BUILD_TARGET=all HY4_PACK="$PWD/missing"
echo 'Studio gate fixture passed'
