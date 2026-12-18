#!/bin/sh
# Mac Studio. Set NEMOCHONK_PACK, NEMOCHONK_MINI, NEMOCHONK_FIXTURES and NEMOCHONK_REF.
set -eu
T=$(cd "$(dirname "$0")/.." && pwd)
cd "$T"
PACK=${NEMOCHONK_PACK:-$T/models/nemochonk-pack}
MINI=${NEMOCHONK_MINI:-$T/models/nemochonk-mini}
FIX=${NEMOCHONK_FIXTURES:-$T/models/nemochonk-fixtures}
REF=${NEMOCHONK_REF:-$T/../nemochonk-ref}
PY=${PYTHON:-$T/.venv/bin/python}
[ -x "$PY" ] || PY=${PYTHON:-python3}
BIN=$T/build/dankattn-nemochonk
SERVE=$T/server/nemochonk_serve.sh
export NEMOCHONK_PACK="$PACK" NEMOCHONK_CAP=${CAP:-${NEMOCHONK_CAP:-1048576}}
export NEMOCHONK_PORT=${NEMOCHONK_PORT:-8345}
[ "$NEMOCHONK_PORT" != 8344 ] || exit 64
sh build.sh nemochonk
work=$(mktemp -d "$T/build/nemochonk-gate.XXXXXXXX")
echo "Gate outputs in $work"
prompts="raw_paris raw_code chat_primes long_3k"
"$PY" - "$MINI" "$PACK" "$FIX" "$work" $prompts <<'PY'
import json, sys
from pathlib import Path
from safetensors import safe_open
mini, pack, fix, work = map(Path, sys.argv[1:5])
for path, count in [(mini, 2), (pack, 40)]:
    m = json.loads((path / "manifest.json").read_text())
    if m["engine"] != "nemochonk" or m["n_layers_packed"] != count:
        sys.exit(f"{path} must contain {count} blocks")
if not m["overlays"]["mtp"]:
    sys.exit("full gate requires the MTP overlay")
for name in sys.argv[5:]:
    with safe_open(fix / f"{name}.fp32.safetensors", framework="pt") as f:
        (work / f"{name}.json").write_text(json.dumps(f.get_tensor("tokens").tolist()))
PY
sh "$SERVE" stop
for mode in vtest pfcheck; do
  "$BIN" "$MINI" "$mode" "$work/chat_primes.json" >"$work/$mode.log" 2>&1 || { cat "$work/$mode.log"; exit 1; }
  cat "$work/$mode.log"
  grep -Eq "^$mode .*max_abs 0[.]000e[+]00 PASS" "$work/$mode.log"
done
for name in $prompts; do
  echo "=== $name ==="
  gold=$FIX/$name.fp32.safetensors
  base=$FIX/$name.bf16.safetensors
  out=$work/$name.safetensors
  "$BIN" "$PACK" dump-fixtures "$work/$name.json" "$out"
  "$PY" "$REF/compare_fixtures.py" "$gold" "$out"
  # The comparator prints rounded metrics and accepts partial rows. Check all rows at full precision.
  "$PY" - "$gold" "$base" "$out" <<'PY'
import sys
import torch
from safetensors import safe_open

def read(path):
    with safe_open(path, framework="pt") as f:
        return tuple(f.get_tensor(k) for k in ("tokens", "logits_rows", "logits", "top20_ids"))

tokens, rows, logits, top = read(sys.argv[1])
gold = logits.double().log_softmax(-1)

def score(path):
    ids, kept, x, pred = read(path)
    if not torch.equal(tokens, ids) or not torch.equal(rows, kept) or x.shape != logits.shape or pred.shape != top.shape:
        sys.exit("fixture coverage mismatch")
    kl = (gold.exp() * (gold - x.double().log_softmax(-1))).sum(-1).mean().item()
    agree = (top[:, 0] == pred[:, 0]).double().mean().item()
    return kl, agree

bar, _ = score(sys.argv[2])
kl, agreement = score(sys.argv[3])
print(f"KL {kl} bf16 bar {bar} top-1 {agreement}")
if not (kl <= bar and agreement >= .95):
    sys.exit("fixture drift exceeds acceptance bar")
PY
done
"$BIN" "$PACK" gen "$work/chat_primes.json" 32 >"$work/gen"
cat "$work/gen"
"$BIN" "$PACK" bench "$work/long_3k.json" 128
DANKATTN_MTP_DEPTH=3 "$BIN" "$PACK" spec "$work/chat_primes.json" 32 >"$work/spec" 2>"$work/spec.log"
cat "$work/spec.log"
cmp "$work/gen" "$work/spec"
"$PY" - "$work/spec.log" <<'PY'
import re, sys
m = re.search(r"spec mtp rounds (\d+) accepted (\d+)/(\d+).*depth 3 lookup rounds (\d+) proposed (\d+)", open(sys.argv[1]).read())
if not m:
    sys.exit("no MTP acceptance report")
rounds, accepted, proposed, hits, copied = map(int, m.groups())
if not (0 < accepted <= proposed and 2 * (rounds - hits) < proposed - copied <= 3 * (rounds - hits)):
    sys.exit("expected depth-3 MTP drafts with nonzero acceptance")
PY
"$BIN" "$PACK" gen "$work/raw_code.json" 128 >"$work/code.gen"
for depth in 1 2 3 4; do
  DANKATTN_MTP_DEPTH=$depth "$BIN" "$PACK" spec "$work/raw_code.json" 128 >"$work/code.spec.$depth"
  cmp "$work/code.gen" "$work/code.spec.$depth"
done
(
  unset DANKATTN_MTP_DEPTH
  DANKATTN_NC_ADAPTIVE=0 DANKATTN_NC_FOURTH_MARGIN=3 "$BIN" "$PACK" spec "$work/chat_primes.json" 32 >"$work/gated" 2>"$work/gated.log"
  cat "$work/gated.log"
  grep -Eq "^fourth margin 3 eligible [1-9][0-9]* drafted [1-9]" "$work/gated.log"
  cmp "$work/gen" "$work/gated"
  DANKATTN_NC_ADAPTIVE=1 DANKATTN_NC_PREFIX=1 "$BIN" "$PACK" spec "$work/raw_code.json" 128 >"$work/adaptive" 2>"$work/adaptive.log"
  cat "$work/adaptive.log"
  grep -Eq "^policy adaptive .*prefix selections [1-9]" "$work/adaptive.log"
  cmp "$work/code.gen" "$work/adaptive"
  DANKATTN_NC_PREFIX=0 "$BIN" "$PACK" spec "$work/raw_code.json" 128 >"$work/replay"
  cmp "$work/code.gen" "$work/replay"
)
DANKATTN_NC_PREFIX=1 "$BIN" "$PACK" prefixcheck "$work/chat_primes.json"
DANKATTN_NC_FOURTH_MARGIN=3 DANKATTN_NC_PREFIX=1 "$PY" nemochonk/check_spec.py "$BIN" "$PACK" "$work/chat_primes.json" "$work/gen"
DANKATTN_NC_CONSTRAINED=1 sh "$SERVE" start
sh "$SERVE" smoke
"$PY" - "$NEMOCHONK_PORT" <<'PY'
import json, os, sys
from urllib.request import Request, urlopen

schema = dict(type="object", required=["answer"], additionalProperties=False,
              properties={"answer": dict(type="string", enum=["north", "south"])})
for logprobs in (False, True):
    body = dict(messages=[dict(role="user", content="Choose north or south.")],
                response_format=dict(type="json_schema", json_schema=dict(name="direction", schema=schema)),
                temperature=0, max_tokens=48, logprobs=logprobs)
    req = Request(f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    if os.getenv("DANKATTN_API_KEY"):
        req.add_header("Authorization", "Bearer " + os.environ["DANKATTN_API_KEY"])
    with urlopen(req, timeout=120) as response:
        choice = json.load(response)["choices"][0]
    if json.loads(choice["message"]["content"]) not in ({"answer": "north"}, {"answer": "south"}):
        sys.exit("schema smoke failed")
    if logprobs and not choice.get("logprobs", {}).get("content"):
        sys.exit("missing constrained logprobs")
print("schema smoke PASS")
PY
if "$PY" -c 'import json, sys; sys.exit(not json.load(open(sys.argv[1]))["overlays"].get("vision"))' "$PACK/manifest.json"; then
  "$PY" - "$REF/test_image.png" "$NEMOCHONK_PORT" <<'PY'
import base64, json, os, re, sys
from pathlib import Path
from urllib.request import Request, urlopen

url = "data:image/png;base64," + base64.b64encode(Path(sys.argv[1]).read_bytes()).decode()
parts = [{"type": "image_url", "image_url": {"url": url}},
         {"type": "text", "text": "Transcribe the text in this image."}]
body = dict(messages=[dict(role="user", content=parts)], temperature=0, max_tokens=512, reasoning_effort="low")
req = Request(f"http://127.0.0.1:{sys.argv[2]}/v1/chat/completions", json.dumps(body).encode(),
              {"Content-Type": "application/json"})
if os.getenv("DANKATTN_API_KEY"):
    req.add_header("Authorization", "Bearer " + os.environ["DANKATTN_API_KEY"])
with urlopen(req, timeout=300) as response:
    answer = json.load(response)["choices"][0]["message"]["content"] or ""
print(answer)
if not re.search(r"NEMO\s*42", answer, re.I):
    sys.exit("vision smoke failed")
PY
fi
