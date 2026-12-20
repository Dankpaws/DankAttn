"""Append a vocabulary-restricted draft head to a pack: the lm_head rows of the K most
frequent tokens of a corpus (plus every special token), W4 g128, and their ids. Drafts are
always verified by the full head, so this can change acceptance, never output.
  python3 convert/draft_head.py <bf16> <pack> <K> <files...>
"""
import collections, json, os, sys
from contextlib import closing
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from convert.pack import Writer
from tools.check_pack import check
from tools.pack_install import conversion, replace_overlay

src, out, K = sys.argv[1], sys.argv[2], int(sys.argv[3])
files = sys.argv[4:]
tok = Tokenizer.from_file(os.path.join(out, "tokenizer.json")) if os.path.exists(os.path.join(out, "tokenizer.json")) \
    else Tokenizer.from_file(os.path.join(src, "tokenizer.json"))
c = collections.Counter()
succeeded = 0
for f in files:
    try:
        c.update(tok.encode(Path(f).read_text()).ids)
        succeeded += 1
    except Exception as exc:
        print(f"warning: skipping corpus file {f}: {exc}", file=sys.stderr)
if files and not succeeded:
    sys.exit("no corpus files were processed successfully")
special = [i for t, i in tok.get_vocab().items() if t.startswith("<") and t.endswith(">") and len(t) < 40]
ids = list(dict.fromkeys(special + [t for t, _ in c.most_common()]))[:K]
if len(ids) < K:
    seen = set(ids)
    for i in range(K):
        if i not in seen:
            ids.append(i)
            if len(ids) == K:
                break
ids.sort()
idx = json.loads((Path(src) / "model.safetensors.index.json").read_text())["weight_map"]
with safe_open(os.path.join(src, idx["lm_head.weight"]), framework="pt") as h:
    w = h.get_tensor("lm_head.weight")[torch.tensor(ids)].float()


class App(Writer):
    def _open(self):
        if self.cur:
            self.cur.close()
        name = f"pack-dh-{len(self.files):02d}.bin"
        self.files.append(name)
        self.cur = open(os.path.join(self.out, name), "xb")
        self.size = 0


with conversion(out, check) as stage:
    man = json.loads((Path(out) / "manifest.json").read_text())
    with closing(App(stage)) as W:
        r = W.linear("MTP.lm_head_sub", w, 4, 128)
        W.raw("MTP.lm_head_sub_ids", np.array(ids, dtype=np.uint32), dtype="u32")
    replace_overlay(man, "pack-dh-", W, {"MTP.lm_head_sub": r})
    (stage / "manifest.json").write_text(json.dumps(man, indent=1, allow_nan=False))
print("draft head:", K, "tokens,", W.files, f"rel {r:.2e}")
