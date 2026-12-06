#!/bin/sh
# Qwen4 readiness suite on the mini fixtures (tools/mini_qwen4.py -> convert/pack.py), on the Mac
# after build.sh. Two parts:
#  1. engine logits (score mode, 16-row decode steps) against transformers' own logits
#     (tools/golden_hf.py at the Qwen4 merge commit), judged against the exp-sigmoid control:
#     that fixture is Flash-Next-shaped, which the engine already runs, so its error is the bf16
#     envelope; every other fixture must land inside 3x of its KL and within 0.5 points of its top-1
#     agreement (random-weight fixtures have flat logits, so bf16 noise flips ~1.2% of argmaxes even on
#     the control: measured 2026-12-03, control top-1 0.9869, KL 3.1e-06).
#  2. the engine's internal exactness checks on each fixture: vtest, ptest, ctest, spec (each line must say identical).
# Fixtures: exp-sigmoid (control), moe-unset (qwen4_moe, gate unset -> silu), dense-unset
# (qwen4 dense, silu), dense-sigmoid (dense with the Flash-Next gate: isolates the SwiGLU path).
#   B=build/dankattn D=dir/with/mini-*-pack,golden,ids2600.bin sh tests/qwen4.sh
D=${D:-$HOME/qwen4-fixtures}
T=${TMPDIR:-/tmp}/qwen4-suite.$$
mkdir -p "$T"
here=$(cd "$(dirname "$0")" && pwd)
B=${B:-$here/../build/dankattn}
fail=0
for v in exp-sigmoid moe-unset dense-unset dense-sigmoid; do
  p=$D/mini-$v-pack
  echo "== $v"
  "$B" "$p" score "$D/ids2600.bin" "$T/$v.f16" 2>&1 | tail -1
  python3 -P "$here/../tools/compare.py" "$D/golden/$v.hf.f16" "$T/$v.f16" | tee "$T/$v.cmp" | head -1
done
python3 -P - "$T" <<'EOF' || fail=1
import re, sys
T = sys.argv[1]
def m(v):
    s = open(f"{T}/{v}.cmp").readline()
    return float(re.search(r"KL mean (\S+)", s).group(1)), float(re.search(r"top1 agree (\S+)", s).group(1))
ctl_kl, ctl_t1 = m("exp-sigmoid")
print(f"control exp-sigmoid: KL mean {ctl_kl:.2e} top1 {ctl_t1:.4f}")
bad = 0
for v in ["moe-unset", "dense-unset", "dense-sigmoid"]:
    kl, t1 = m(v)
    ok = kl <= 3 * max(ctl_kl, 1e-9) and t1 >= ctl_t1 - 0.005
    bad += not ok
    print(f"{v:14s} KL mean {kl:.2e} ({kl / max(ctl_kl, 1e-12):.1f}x control) top1 {t1:.4f}  {'PASS' if ok else 'FAIL'}")
sys.exit(1 if bad or ctl_t1 < 0.98 else 0)
EOF
for v in exp-sigmoid moe-unset dense-unset dense-sigmoid; do
  p=$D/mini-$v-pack
  echo "== $v exactness"
  "$B" "$p" vtest "$here/data/ids300.bin" 64 4 2>&1 | tail -1
  "$B" "$p" vtest "$here/data/ids300.bin" 64 16 2>&1 | tail -1
  "$B" "$p" ptest "$D/ids2600.bin" 2600 8 2>&1 | tail -1
  case $v in dense-*) sp=0 ;; *) sp=1 ;; esac  # ctest with speculation needs the MTP head
  "$B" "$p" ctest "$here/data/ids8k.bin" $sp 2>&1 | tail -1
  case $v in exp-*|moe-*)  # MTP head: MoE-shaped fixtures only
    "$B" "$p" spec "$here/data/ids300.bin" 64 2>&1 | grep '^spec =='
    "$B" "$p" spec "$here/data/ids300.bin" 64 1.0 2>&1 | grep '^spec ==' ;;
  esac
done
rm -rf "$T"
[ $fail = 0 ] && echo "logits vs transformers: PASS" || { echo "logits vs transformers: FAIL"; exit 1; }
