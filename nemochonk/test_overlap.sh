#!/bin/sh
# Run in an exclusive GPU window with the model server stopped.
# Usage: sh nemochonk/test_overlap.sh PACK PROMPT.json [BASELINE_BIN]
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
pack=${1:?full NemoChonk pack required}
prompt=${2:?prompt JSON required}
bin=$root/build/dankattn-nemochonk
base=${3:-$bin}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3 - "$pack" "$prompt" "$work" <<'PY'
import json, pathlib, sys
pack, prompt, work = map(pathlib.Path, sys.argv[1:])
manifest = json.loads((pack / "manifest.json").read_text())
if not manifest["overlays"]["mtp"]:
    sys.exit("speculative checks require the MTP overlay")
if manifest["n_layers_packed"] != 40:
    sys.exit("overlap requires the full trunk for testing")
ids = json.loads(prompt.read_text())
if isinstance(ids, dict):
    ids = ids["tokens"]
if len(ids) < 32:
    sys.exit("use a prompt with at least 32 tokens")
for m in range(1, 17):
    (work / f"{m}.json").write_text(json.dumps(ids[:16+m]))
PY
# Every tail follows a populated cache. Compare the entire vocabulary for
# every row, including the common prefix, then test restore against M=1.
for m in $(seq 1 16); do
  echo "Verification width $m"
  ids=$work/$m.json
  DANKATTN_NC_OVERLAP=0 "$base" "$pack" dump-fixtures "$ids" "$work/base"
  export DANKATTN_NC_OVERLAP=1
  "$bin" "$pack" dump-fixtures "$ids" "$work/trial"
  cmp "$work/base" "$work/trial"
  "$bin" "$pack" vtest "$ids"
  "$bin" "$pack" pfcheck "$ids"
done
DANKATTN_NC_OVERLAP=0 "$base" "$pack" gen "$prompt" 128 >"$work/gen"
for depth in 1 2 3 4; do
  DANKATTN_MTP_DEPTH=$depth "$bin" "$pack" spec "$prompt" 128 >"$work/spec"
  cmp "$work/gen" "$work/spec"
done
