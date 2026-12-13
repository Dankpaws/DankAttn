# Inkling 2 Mini paired global verification

> Inkling is a [legacy pack](support.md#legacy-packs). These measurements describe the tested build.

Global verification can share each key/value load across two positions. Each position retains its original causal limit, attention split boundaries and reduction order. This changes neither the local attention algorithm nor the speculative acceptance rule.

- `INK_VERIFY_KV_ROWS=2` selects the paired path on a linear, unwrapped global cache when there are at least three query positions. It defaults to 2 on the M5 Ultra with KV8 and 1 elsewhere. Set 1 for the original behavior. A shared prefix fork, a short row group, or a mismatched cache type takes the original path.
- `INK_VERIFY_KV_MIN` is the minimum prefix length in tokens before a pair is eligible. It defaults to 65536. A value of 0 permits an isolated comparison at shorter lengths. Use overrides to establish a crossover on a new chip, then move the measured policy into startup detection.

## Verification

On a 96 GB M5 Ultra using the W8 mini pack with KV8, a width-eight forward at 300,000 tokens took 83.26 ms with individual reads and 73.49 ms with pairs. A second run used 90 rounds of DSpark and lookup proposals on the same prefix. Alternating the first path each round reduced summed verification time from 6.424 to 5.705 seconds. Every proposed-position token agreed. These measurements exclude initial prompt processing.

Build on Apple Silicon with Metal 4. The partials test requires no model. The other tests need the DSpark pack and at least 300,256 valid uint32 IDs for the examples below.

```sh
sh build.sh inkling2
for target in ink_verify_test ink_verify_steps ink_verify_walk; do
  extra=""
  if [ "$target" != ink_verify_test ]; then extra=engine/inkling2/inkling2.mm; fi
  xcrun clang++ -std=c++20 -O2 -fobjc-arc -Wno-deprecated-declarations \
    "bench/$target.mm" $extra -framework Foundation -framework Metal -framework IOKit -o "build/$target"
done
export DANKATTN_ROOT="$PWD"
build/ink_verify_test
INK_VERIFY_KV_ROWS=2 INK_VERIFY_KV_MIN=0 build/ink_verify_steps "$PACK" "$IDS" 300000 1
INK_VERIFY_KV_ROWS=2 build/ink_verify_walk "$PACK" "$IDS" 300000 384
```

The step test checks full logit buffers before timing each width. The walk alternates order, rolls back the first pass and commits only one accepted prefix. Compute a complete decode comparison with the normal CLI or server before extrapolating to user-visible throughput.
