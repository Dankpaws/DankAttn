#!/bin/bash
# 1:1 A/B of two Qwen4 engine builds on this Mac: same pack, same context, same rows, interleaved A B A B ...
#
#   sh bench/ab_step.sh <engine A> <engine B> <pack> <ids.bin> [rounds=3]
#   env: AB_M="1 4" (rows per step), AB_CTX=1024 (context), AB_STEPS=30 (timed steps per run), AB_OUT=<dir>,
#        AB_SDUMP=1 also dumps one step of each build (needs builds with `sdump`) and runs tools/stage_model.py on both
#
# Each engine is a build/dankattn binary inside its own tree (kernels compile from the tree the binary sits in).
# The step time is `prof`'s unprofiled GPU step (the decode step without the host round trip). Prints per-run lines,
# then mean A, mean B, B - A and the spread, per row count. Nothing else may use the GPU meanwhile: with a server
# holding the pack, run it inside a pause (e.g. /usr/local/libexec/dankattn-gate-ctl pause ... resume on the Studio).
set -u
A=${1:?engine A}; B=${2:?engine B}; PACK=${3:?pack}; IDS=${4:?ids.bin}; ROUNDS=${5:-3}
MS=${AB_M:-"1 4"}; CTX=${AB_CTX:-1024}; STEPS=${AB_STEPS:-30}
OUT=${AB_OUT:-$(mktemp -d "${TMPDIR:-/tmp}/ab_step.XXXXXX")}
mkdir -p "$OUT"
stamp() { strings -a "$1" | awk '/^dankattn-commit /{print $2; exit}'; }
echo "A: $A ($(stamp "$A"))"
echo "B: $B ($(stamp "$B"))"
echo "pack $PACK, ctx $CTX, rows [$MS], $ROUNDS rounds x $STEPS steps, out $OUT"
for r in $(seq 1 "$ROUNDS"); do
  for side in A B; do
    bin=$A; [ $side = B ] && bin=$B
    for m in $MS; do
      f="$OUT/prof-$side-M$m-r$r.txt"
      DANKATTN_PROF_CTX=$CTX "$bin" "$PACK" prof "$IDS" "$m" "$STEPS" > "$f" 2>&1
      ms=$(awk '/step .* ms \(unprofiled\)/{for(i=1;i<=NF;i++) if($i=="step"){print $(i+1); exit}}' "$f")
      echo "  r$r $side M=$m step ${ms:-FAILED} ms"
      echo "$side $m $ms" >> "$OUT/steps.txt"
    done
  done
done
echo
awk '{s[$1" "$2]+=$3; q[$1" "$2]+=$3*$3; n[$1" "$2]++; if(!($2 in seen)){seen[$2]=1; ord[++k]=$2}}
     END {printf "%-5s %10s %10s %10s %8s\n", "rows", "A ms", "B ms", "B-A ms", "B-A %";
          for (i=1;i<=k;i++) { m=ord[i]; a=s["A "m]/n["A "m]; b=s["B "m]/n["B "m];
            printf "%-5s %10.3f %10.3f %+10.3f %+7.2f%%\n", m, a, b, b-a, 100*(b-a)/a } }' "$OUT/steps.txt"
if [ "${AB_SDUMP:-0}" = 1 ]; then
  here=$(cd "$(dirname "$0")/.." && pwd)
  for side in A B; do
    bin=$A; [ $side = B ] && bin=$B
    for m in $MS; do
      DANKATTN_AUDIT=1 "$bin" "$PACK" sdump "$IDS" "$m" "$CTX" > "$OUT/sdump-$side-M$m.csv" 2> "$OUT/sdump-$side-M$m.err" \
        || { echo "sdump failed for $side (build without sdump?), see $OUT/sdump-$side-M$m.err"; continue; }
      echo; echo "== $side, M=$m"; python3 "$here/tools/stage_model.py" "$OUT/sdump-$side-M$m.csv"
    done
  done
fi
