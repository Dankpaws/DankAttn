"""Exercise DankAttn's actual KvPager with one immutable CUDA prompt and many queries."""
import argparse
import ctypes as c
from datetime import datetime, timezone
import hashlib
import json
import random
import re
import subprocess
import tempfile
import time

import torch
import transformers as hf
from probe import HERE, MODEL, REV, build


def bridge():
    with tempfile.TemporaryDirectory() as tmp:
        so = tmp + "/pager.so"
        subprocess.run(["c++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-shared", "-fPIC", str(HERE/"pager.cpp"), "-o", so], check=True)
        lib = c.CDLL(so)
    ptr, u = c.c_void_p, c.c_uint32
    lib.open_store.argtypes = [ptr, u, u, u, c.c_char_p]
    lib.open_store.restype = ptr
    lib.append_block.argtypes = [ptr, ptr, c.c_size_t]
    lib.append_block.restype = c.c_bool
    lib.resolve.argtypes = [ptr, ptr, u, ptr, ptr]
    lib.resolve.restype = c.c_bool
    lib.close_store.argtypes = [ptr]
    lib.close_store.restype = None
    return lib


def digest(t):
    return hashlib.sha256(t.view(torch.uint8).numpy()).hexdigest()


class Pages:
    def __init__(self, lib, budget, length, shape):
        self.lib = lib
        self.arena = torch.empty((budget//16, 16, *shape), dtype=torch.bfloat16)
        self.size = self.arena[0].nbytes
        self.hashes = []
        self.handle = lib.open_store(self.arena.data_ptr(), budget//16, length//128,
                                     self.size//16, bytes(HERE))
        if not self.handle:
            raise OSError("pager initialization failed")

    def close(self):
        self.lib.close_store(self.handle)
        self.handle = None

    def append(self, block):
        assert block.shape == (128, *self.arena.shape[2:]) and block.is_contiguous()
        assert block.device.type == "cpu" and block.dtype == self.arena.dtype
        if not self.lib.append_block(self.handle, block.data_ptr(), block.nbytes):
            raise OSError("backing write failed")
        self.hashes.extend(digest(t) for t in block.split(16))

    def read(self, pages):
        n = len(pages)
        arr = c.c_uint32 * n
        slots, stats = arr(), (c.c_uint64 * 3)()
        if not self.lib.resolve(self.handle, arr(*pages), n, slots, stats):
            raise ValueError("invalid page list or pager I/O failure")
        data = self.arena.index_select(0, torch.tensor(list(slots)))
        hits, evictions, read = stats
        assert read == (n-hits)*self.size
        return data, dict(hits=hits, evictions=evictions, read_bytes=read)


def self_test(lib):
    store = Pages(lib, 32, 256, (4,))
    try:
        data = torch.arange(1024).view(256, 4).to(torch.bfloat16)
        store.append(data[:128])
        for bad in ([], [8], [1, 1], [2, 1], [0, 1, 2]):
            try:
                store.read(bad)
            except ValueError:
                continue
            raise AssertionError(bad)
        store.append(data[128:])
        for pages in ([0, 7], [8, 15], [0, 7], [0, 7]):
            block, stats = store.read(pages)
            assert torch.equal(block, data.view(16, 16, 4)[pages])
        assert stats["hits"] == 2 and not stats["read_bytes"]
    finally:
        store.close()
    print("native pager round-trip, eviction, warm hit and rejection tests passed")


def workload(tok, n, seed):
    rng = random.Random(seed)
    files = sorted(HERE.parent.glob("*.mm"))
    rng.shuffle(files)
    ids = tok.encode("<|im_start|>user\nRead the following code.\n")
    for f in files:
        ids.extend(tok.encode(f.read_text()))
        if len(ids) > n:
            break
    ids = ids[:n]
    values = rng.sample(range(100, 1000), 6)
    names = rng.sample("copper birch lilac mist opal jade cobalt citrus orchid amber spruce ivy".split(), 12)
    queries = []
    for i, value in enumerate(values):
        name, alias = f"config_limit_{names[i]}", f"region_cap_{names[i+6]}"
        a, b = (i+1)*n//13, (7+(i+3)%6)*n//13
        for offset, text in [(a, f"constexpr int {name} = {value};"),
                             (b, f"constexpr int {alias} = {name};")]:
            chunk = tok.encode("\n\n" + text + "\n\n")
            ids[offset:offset+len(chunk)] = chunk
        for symbol, kind in [(name, "direct"), (alias, "alias")]:
            q = f"\nWhat is the numeric value of {symbol}? Answer only with digits."
            queries.append((kind, tok.encode(q+"<|im_end|>\n<|im_start|>assistant\n"), str(value)))
    assert len(ids) == n
    return ids, queries + queries[:2]


def plan(select, tok, ids, question, budget, mode):
    ix = select(ids, question, budget, "longest")
    if mode == "linked":
        # Expand one C++ identifier assignment. Only the selector sees this
        # extra term. Never read the value or modify the question sent to the LM.
        text = tok.decode(question)
        # Do not synthesize assignments across disconnected spans.
        starts = [0] + [j for j in range(1, len(ix)) if ix[j] != ix[j-1]+1]
        spans = [tok.decode(ids[ix[a]:ix[b-1]+1]) for a,b in zip(starts, starts[1:]+[len(ix)])]
        refs = [rhs for span in spans
                for lhs, rhs in re.findall(r"\b(\w+)\s*=\s*([A-Za-z_]\w*)\s*;", span)
                if re.search(r"\b"+re.escape(lhs)+r"\b", text)]
        if refs:
            ix = select(ids, question + tok.encode(" " + refs[0] + " ="), budget, "longest")
    assert len(ix) == budget and ix == sorted(set(ix))
    assert all(v % 16 == i % 16 for i, v in enumerate(ix))
    return [i//16 for i in ix[::16]]


def now():
    torch.cuda.synchronize()
    return time.perf_counter() * 1000


def answer(model, tok, pairs, q, n):
    cache = hf.DynamicCache(pairs)
    x = torch.tensor([q], device="cuda")
    pos = torch.arange(n, n+len(q)+4, device="cuda")[None]
    tokens = []
    for step in range(5):
        p = pos[:, :len(q)] if not step else pos[:, len(q)+step-1:len(q)+step]
        logits = model(x, past_key_values=cache, position_ids=p, use_cache=True,
                       logits_to_keep=1).logits[:, -1]
        if not step:
            first = logits.float().log_softmax(-1)
        x = logits.argmax(-1, keepdim=True)
        tokens.append(x)
    text = tok.decode(torch.cat(tokens, 1)[0].tolist()).split("<|im_end|>")[0].strip()
    return text, first.cpu()


def write_prefix(store, pairs, n):
    for i in range(0, n, 128):
        block = torch.stack([t[0, :, i:i+128].transpose(0, 1)
                             for pair in pairs for t in pair], dim=1)
        store.append(block.cpu().contiguous())


def restore(data):
    # [pages,16,2*layers,heads,dim] -> per-layer [1,heads,tokens,dim].
    tensors = data.flatten(0, 1).permute(1, 2, 0, 3).contiguous().cuda()
    return [(tensors[i:i+1], tensors[i+1:i+2]) for i in range(0, len(tensors), 2)]


@torch.inference_mode()
def run(lib, args):
    select = build()
    opts = dict(revision=REV, local_files_only=True, trust_remote_code=False)
    tok = hf.AutoTokenizer.from_pretrained(MODEL, **opts)
    model = hf.AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", **opts).eval().cuda()
    n = args.length
    ids, queries = workload(tok, n, args.seed)
    torch.cuda.reset_peak_memory_stats()
    t = now()
    cache = model(torch.tensor([ids], device="cuda"), use_cache=True, logits_to_keep=1).past_key_values
    prefill = now()-t
    peak = torch.cuda.max_memory_allocated()
    pairs = [(layer.keys, layer.values) for layer in cache.layers]
    _, heads, length, dim = pairs[0][0].shape
    assert length == n
    full = torch.cuda.memory_allocated()
    stores = {}
    rows = []
    try:
        put = {}
        for mode in ("longest", "linked"):
            stores[mode] = Pages(lib, args.budget, n, (len(pairs)*2, heads, dim))
            t = now()
            write_prefix(stores[mode], pairs, n)
            put[mode] = now()-t
        assert stores["longest"].hashes == stores["linked"].hashes
        refs = []
        for _, q, _ in queries:
            t = now()
            text, logits = answer(model, tok, pairs, q, n)
            refs.append((text, logits, now()-t))
        del pairs, cache
        now()
        idle = torch.cuda.memory_allocated()
        assert full-idle >= n*stores["longest"].size//16
        for mode, store in stores.items():
            for j, (kind, q, expected) in enumerate(queries):
                ref, baseline, full_ms = refs[j]
                torch.cuda.reset_peak_memory_stats()
                t = now()
                pages = plan(select, tok, ids, q, args.budget, mode)
                data, stats = store.read(pages)
                pairs = restore(data)
                ready = now()
                live = torch.cuda.memory_allocated()
                text, logits = answer(model, tok, pairs, q, n)
                end = now()
                del pairs
                assert all(digest(block) == store.hashes[p] for block, p in zip(data, pages))
                del data
                kl = (baseline.exp() * (baseline-logits)).sum().item()
                assert -1e-5 <= kl < float("inf")
                if n == args.budget:
                    assert text == ref and abs(kl) < 1e-5
                rows.append(dict(query=j, kind=kind, mode=mode, expected=expected, full=ref,
                                 output=text, kl=kl, full_ms=full_ms, restore_ms=ready-t,
                                 total_ms=end-t, live_bytes=live, peak=torch.cuda.max_memory_allocated(),
                                 pages=pages, **stats))
        for r in (r for r in rows if r["query"] >= 12):
            orig = next(x for x in rows if x["query"] == r["query"]-12 and x["mode"] == r["mode"])
            assert all(orig[k] == r[k] for k in ("pages", "full", "output", "kl"))
        record = dict(utc=datetime.now(timezone.utc).isoformat(), model=MODEL, revision=REV,
                      commit=subprocess.check_output(["git","rev-parse","HEAD"], cwd=HERE, text=True).strip(),
                      sources={p: hashlib.sha256((HERE/p).read_bytes()).hexdigest() for p in
                               ["reuse.py","pager.cpp","probe.py","select.cpp","../../engine/core/kv_pager.h"]},
                      gpu=torch.cuda.get_device_name(), torch=torch.__version__, transformers=hf.__version__,
                      prompt_sha256=hashlib.sha256(str(ids).encode()).hexdigest(),
                      length=n, budget=args.budget, seed=args.seed, prefill_ms=prefill,
                      prefill_peak=peak, write_ms=put, full_bytes=full, idle_bytes=idle,
                      backing_bytes=n*store.size//16, arena_bytes=store.arena.nbytes, rows=rows)
        with open(args.output, "x") as out:
            json.dump(record, out, indent=2)
            out.write("\n")
        for mode in ("longest", "linked"):
            group = [r for r in rows if r["mode"] == mode and r["query"] < 12]
            print(mode, "correct", sum(r["output"] == r["expected"] for r in group),
                  "full", sum(r["full"] == r["expected"] for r in group),
                  "evictions", sum(r["evictions"] for r in group))
    finally:
        for store in stores.values():
            store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=8192)
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--seed", type=int, default=113)
    parser.add_argument("--output")
    args = parser.parse_args()
    if not (1024 <= args.length <= 32000 and args.length % 128 == 0 and
            64 <= args.budget <= args.length and args.budget % 16 == 0):
        parser.error("length: 1024..32000, multiple of 128; budget: 64..length, multiple of 16")
    torch.set_num_threads(2)
    lib = bridge()
    self_test(lib)
    if args.output:
        run(lib, args)
