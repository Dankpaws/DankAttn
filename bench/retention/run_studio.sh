#!/usr/bin/env bash
# From ~/dankattn-kv-retention-exp:
#   bash bench/retention/run_studio.sh /path/to/qwen4-pack [length [budget [seed]]]
# Optional overrides: PYTHON, POLICIES, IDENTITY_LENGTH, NEW_TOKENS.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 4 || ! -f "$1/tokenizer.json" ]]; then
    echo "usage: $0 PACK [length [budget [seed]]]" >&2
    exit 2
fi
pack=$(cd "$1" && pwd -P)
cd "$(dirname "$0")/../.."
bench=bench/retention
python=${PYTHON:-python3}
length=${2:-16384}
budget=${3:-512}
seed=${4:-41}
identity=${IDENTITY_LENGTH:-1024}
policies=${POLICIES:-recent,rare,query,longest,idf,symbol,graph,clean_graph}
for value in "$length" "$budget" "$identity"; do
    [[ $value =~ ^[1-9][0-9]*$ ]] || { echo "invalid size: $value" >&2; exit 2; }
done
if (( length < 1024 || length % 128 || identity < 1024 || identity % 128 ||
      budget < 64 || budget % 16 || budget > length )); then
    echo "lengths must be multiples of 128 >=1024, budget a multiple of 16 in [64,length]" >&2
    exit 2
fi
[[ $(uname -s) == Darwin ]] || { echo "requires macOS and Metal" >&2; exit 2; }
mkdir -p build
run=$(mktemp -d "$PWD/build/retention.XXXXXXXX")
echo "Run directory: $run"
"$python" "$bench/studio_gen.py" --self-test

xcrun clang++ -std=c++20 -O2 -DRETAIN_TEST_SCORES \
    "$bench/select.cpp" "$bench/test_select_v2.cpp" "$bench/select_v2.cpp" -o "$run/test_select_v2"
"$run/test_select_v2"
xcrun clang++ -std=c++20 -O2 "$bench/ram_tiered_pager.cpp" "$bench/test_ram_pager.cpp" -o "$run/test_ram_pager"
"$run/test_ram_pager"
xcrun clang++ -std=c++20 -fobjc-arc -O2 bench/kv_pager_test.mm \
    -framework Metal -framework Foundation -o "$run/kv_pager_test"
"$run/kv_pager_test" "$PWD"

sh build.sh qwen4 build/dankattn-retention -DDANKATTN_RETENTION_BENCH \
    "$bench/native.mm" "$bench/pager.cpp" "$bench/select_v2.cpp" "$bench/query_first.mm" \
    "$bench/swarm_bench.mm" "$bench/spec_bench.mm" "$bench/capsule.mm" "$bench/ram_tiered_pager.cpp"
run_suite() {
    local suite=$1 n=$2 b=$3 dir="$run/$1"
    mkdir -p "$dir/pager"
    "$python" "$bench/studio_gen.py" --pack "$pack" --suite "$suite" \
        --length "$n" --seed "$seed" --out-dir "$dir"
    build/dankattn-retention "$pack" retain "$dir/prefix.bin" "$dir/questions.jsonl" \
        --vocab "$dir/vocab.bin" --budget "$b" --policies "$policies" \
        --pager-dir "$dir/pager" --new "${NEW_TOKENS:-6}" --out "$dir/trials.jsonl"
    "$python" "$bench/check_native.py" --policies "$policies" "$dir/trials.jsonl"
}

run_suite identity "$identity" "$identity"
for suite in probe reuse hard; do
    run_suite "$suite" "$length" "$budget"
done
