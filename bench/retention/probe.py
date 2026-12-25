"""Offline CUDA probe. Run from the DankAttn root with Python and a C++17 compiler."""
import argparse
import ctypes as ct
import datetime
import hashlib
import json
from pathlib import Path
import random
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
REV = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
MODES = ["recent", "rare", "query", "longest"]


def build():
    with tempfile.TemporaryDirectory() as tmp:
        lib = tmp + "/selector.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
                        "-shared", "-fPIC", str(HERE / "select.cpp"), "-o", lib], check=True)
        fn = ct.CDLL(lib).select_kv
    ptr = ct.POINTER(ct.c_int32)
    fn.argtypes = [ptr, ct.c_int, ptr, ct.c_int, ct.c_int, ct.c_int, ptr]

    def select(ids, q, budget, mode):
        n = len(ids)
        out = (ct.c_int32 * n)()
        count = fn((ct.c_int32 * n)(*ids), n, (ct.c_int32 * len(q))(*q),
                   len(q), budget, MODES.index(mode), out)
        if count < 0:
            raise ValueError("invalid selection")
        return out[:count]
    return select


def test(select):
    for mode in MODES:
        for n in [1, 15, 16, 17, 63, 64, 65, 129, 512, 1023, 8193]:
            for b in [64, 128, 512, 1024]:
                ids = list(range(n))
                ix = select(ids, [129, 130], b, mode)
                assert ix == sorted(set(ix)) and ix[0] == 0 and ix[-1] == n-1
                assert len(ix) == min(b, n) - ((-n) % 16 if n > b else 0)
                assert ix == select(ids, [129, 130], b, mode)
                if n <= b:
                    assert ix == ids
    assert 130 in select(list(range(512)), [129, 130], 128, "query")
    assert 130 not in select(list(range(512)), [129, 130], 128, "recent")
    print("selector tests passed")


def cases(tok, length, seed):
    rng = random.Random(seed)
    files = sorted(HERE.parent.glob("*.mm"))
    rng.shuffle(files)
    body = []
    for f in files:
        body.extend(tok.encode(f.read_text(), add_special_tokens=False))
        if len(body) >= length:
            break
    assert len(body) >= length
    prefix = tok.encode("<|im_start|>user\nRead the following code.\n")
    for depth in [0.1, 0.5, 0.9]:
        name = "ledger_quota_" + str(rng.randrange(10000, 99999))
        value = str(rng.randrange(100, 999))
        mixed = body.copy()
        for off in range(64, length - 64, 128):
            decoy = name[:-3] + f"{(int(name[-3:]) + off//128 + 1) % 1000:03d}"
            text = f"\nconstexpr int {decoy} = {rng.randrange(100, 999)};\n"
            mixed[off:off] = tok.encode(text)
        for op, expected in [(">", "false"), (">=", "true"), ("id", value),
                             ("read_gt", ">"), ("read_ge", ">=")]:
            if op == "id":
                code = f"constexpr int {name} = {value};"
                question = f"What is the value of {name}? Answer only with the number."
            elif op.startswith("read"):
                code = f"bool {name}(int x) {{ return x {expected} 50; }}"
                question = f"Which comparison operator appears in {name}? Answer only > or >=."
            else:
                code = f"bool {name}(int x) {{ return x {op} 50; }}"
                question = f"What does {name}(50) return? Answer only true or false."
            insert = tok.encode("\n\n" + code + "\n\n")
            i = int(length * depth)
            ids = (prefix + mixed[:i] + insert + mixed[i:])[:length]
            q = tok.encode("\n\n" + question + "<|im_end|>\n<|im_start|>assistant\n")
            start = len(prefix) + i
            assert start + len(insert) <= length
            yield ids, q, dict(depth=depth, op=op, expected=expected, start=start,
                               stop=start + len(insert))


def run(args, select):
    import torch
    import transformers as hf
    from transformers import AutoModelForCausalLM, AutoTokenizer
    opts = dict(revision=REV, local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(MODEL, **opts)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, attn_implementation="sdpa", **opts).eval().cuda()

    def stamp():
        torch.cuda.synchronize()
        return time.perf_counter() * 1000

    @torch.inference_mode()
    def measure(ids, q, mode, case):
        # Each trial owns its entire cache. No reference cache lives across trials.
        x = torch.tensor([ids], device="cuda")
        question = torch.tensor([q], device="cuda")
        torch.cuda.reset_peak_memory_stats()
        t0 = stamp()
        cache = model(x, use_cache=True, logits_to_keep=1).past_key_values
        t1 = stamp()
        ix = list(range(len(ids))) if mode == "full" else select(ids, q, args.budget, mode)
        if mode != "full":
            idx = torch.tensor(ix, device="cuda")
            for layer in cache.layers:
                layer.keys = layer.keys.index_select(-2, idx)
                layer.values = layer.values.index_select(-2, idx)
            del idx
        assert cache.get_seq_length() == len(ix)
        t2 = stamp()
        size = sum(t.untyped_storage().nbytes() for layer in cache.layers
                   for t in (layer.keys, layer.values))
        resident = torch.cuda.memory_allocated()
        # Keys already carry RoPE. The next logical position is the original length.
        pos = torch.arange(len(ids), len(ids)+len(q)+5, device="cuda")[None]
        start = stamp()
        logits = model(question, past_key_values=cache, position_ids=pos[:, :len(q)],
                       use_cache=True, logits_to_keep=1).logits[:, -1]
        first = logits.float().log_softmax(-1)
        tokens = [logits.argmax(-1, keepdim=True)]
        mid = stamp()
        for i in range(len(q), len(q)+5):
            out = model(tokens[-1], past_key_values=cache, position_ids=pos[:, i:i+1],
                        use_cache=True, logits_to_keep=1)
            tokens.append(out.logits[:, -1].argmax(-1, keepdim=True))
        end = stamp()
        answer = tok.decode(torch.cat(tokens, 1)[0].tolist()).split("<|im_end|>")[0].strip()
        return first.cpu(), dict(mode=mode, kept=len(ix), cache_bytes=size,
            allocated=resident, peak=torch.cuda.max_memory_allocated(), prefill_ms=t1-t0,
            compact_ms=t2-t1, query_first_ms=mid-start, decode_tps=5000/(end-mid),
            retained=set(range(case["start"], case["stop"])).issubset(ix),
            answer=answer, correct=answer.lower() == case["expected"])

    rows = []
    for i, (ids, q, case) in enumerate(cases(tok, args.length, args.seed)):
        if i == 0:
            measure(ids, q, "query", case)
        modes = ["full", *MODES]
        random.Random(args.seed+i).shuffle(modes)
        trial = {m: measure(ids, q, m, case) for m in modes}
        ref = trial["full"][0]
        for m, (p, metrics) in trial.items():
            assert p.isfinite().all()
            kl = (ref.exp() * (ref-p)).sum().item()
            if args.budget >= len(ids):
                assert abs(kl) < 1e-5 and metrics["answer"] == trial["full"][1]["answer"]
            rows.append(dict(**case, **metrics, kl=kl,
                             input_sha256=hashlib.sha256(str((ids, q)).encode()).hexdigest()))
    result = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip(),
        sources={f: hashlib.sha256((HERE/f).read_bytes()).hexdigest()
                 for f in ["probe.py", "select.cpp"]},
        model=MODEL, revision=REV, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
        transformers=hf.__version__, dtype="bf16", seed=args.seed, length=args.length,
        budget=args.budget, fallback=False, rows=rows)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for m in ["full", *MODES]:
        r = [x for x in rows if x["mode"] == m]
        print(m, sum(x["correct"] for x in r), "/", len(r), "retained",
              sum(x["retained"] for x in r), "KV bytes", r[0]["cache_bytes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.length < 512 or args.length > 32000 or args.budget < 64 or args.budget % 16:
        parser.error("use length 512..32000 and budget >=64 divisible by 16")
    selector = build()
    test(selector)
    if args.output:
        run(args, selector)
