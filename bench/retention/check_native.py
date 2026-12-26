"""Check paired native JSONL receipts. Token-only trials use the adjacent vocab.bin."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median
import struct
import sys

TIMINGS = ("select_ms", "resolve_ms", "copy_ms", "query_ms", "decode_tok_s", "total_ms")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integer(value, key, minimum=0):
    require(type(value) is int and value >= minimum, f"invalid {key}: {value!r}")
    return value


def metric(value, key, minimum=0):
    require(type(value) in (int, float) and math.isfinite(value) and value >= minimum,
            f"invalid {key}: {value!r}")
    return value


def read_vocab(path):
    with path.open("rb") as f:
        def word():
            return struct.unpack("<I", f.read(4))[0]
        pieces = []
        for _ in range(word()):
            size = word()
            data = f.read(size)
            require(len(data) == size, "truncated vocabulary")
            pieces.append(data.decode())
        require(not f.read(1), "trailing vocabulary bytes")
        return pieces


def read_receipt(path):
    summary, trials = {}, []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            require(isinstance(row, dict), "expected JSON object")
            if row.get("type") == "summary":
                require(not summary, "duplicate summary")
                summary = row
            else:
                require(row.get("type", "trial") == "trial", "unknown record type")
                trials.append(row)
    require(trials, "empty receipt")
    return summary, trials


def normalize(row, ids, correct, decode, full=False):
    require(isinstance(ids, list) and ids, "missing generated tokens")
    for token in ids:
        integer(token, "token")
    require(row.get("top1", ids[0]) == ids[0], "top1 disagrees with generated IDs")
    if correct is None:
        answer = row.get("answer")
        if answer is None:
            answer = decode(ids)
        correct = answer.split("<|im_end|>")[0].split("<|endoftext|>")[0].strip().lower() == row["expected"]
    require(type(correct) is bool, "invalid correctness flag")
    r = dict(row, ids=ids, correct=correct)
    if "copy_ms" not in r and "gather_ms" in r:
        r["copy_ms"] = r["gather_ms"]
    if "decode_tok_s" not in r and "decode_ms" in r:
        ms = metric(r["decode_ms"], "decode_ms")
        r["decode_tok_s"] = 1000*(len(ids)-1)/ms if ms else 0
    for key in TIMINGS:
        if key in r:
            metric(r[key], key)
    if not full:
        r["kl"] = metric(r.get("kl_from_full", r.get("kl")), "kl_from_full", -1e-5)
    return r


def check_pager(rows, n, b):
    slots = (b+15)//16
    resident = 0
    previous = set()
    page_bytes = None
    for r in rows:
        require(r.get("sha256_ok") is True, f"id {r['id']}: SHA-256 failed or missing")
        pages = r.get("pages")
        k = integer(r.get("pages_selected", len(pages) if pages is not None else slots),
                    "pages_selected", 1)
        require(k <= slots and (n != b or k == slots), "invalid selected page count")
        hits, evictions, read = (integer(r[key], key) for key in ("hits", "evictions", "pread_bytes"))
        require(hits <= min(k, resident), "impossible hits")
        misses = k - hits
        require(evictions == max(0, resident + misses - slots), "impossible evictions")
        resident += misses - evictions
        if "page_bytes" in r:
            size = integer(r["page_bytes"], "page_bytes", 1)
            require(page_bytes in (None, size), "page size changed")
            page_bytes = size
        if not page_bytes and misses:
            page_bytes = read // misses
        require(page_bytes and read == misses * page_bytes, "pread_bytes disagrees with misses")
        if pages is not None:
            require(len(pages) == k and pages == sorted(set(pages)) and
                    all(type(p) is int and 0 <= p < (n+15)//16 for p in pages), "invalid pages")
            if previous is not None:
                require(hits == len(previous.intersection(pages)), "page overlap disagrees with hits")
            required = r.get("required_pages")
            if required is not None:
                covered = len(set(required).intersection(pages))
                require(r.get("required_covered", covered) == covered, "wrong required_covered")
                retained = covered == len(required)
                require(r.get("retained_required", retained) == retained, "wrong retained_required")
                r["retained_required"] = retained
        previous = set(pages) if pages is not None and k == slots else None
        if "retained_required" in r:
            require(type(r["retained_required"]) is bool, "invalid retained_required")


def check(path, policies=None):
    summary, trials = read_receipt(path)
    vocab = None

    def decode(ids):
        nonlocal vocab
        if vocab is None:
            vocab = read_vocab(path.with_name("vocab.bin"))
        return "".join(vocab[i] for i in ids)

    groups = defaultdict(dict)
    refs = groups["full"]
    restored = next((t for t in trials if t.get("policy") != "full"), None)
    require(restored is not None, "missing restored trials")
    config = {**summary, **restored}
    n = integer(config.get("prefix_len", config.get("length")), "prefix_len", 1)
    b = integer(config["budget"], "budget", 1)
    require(b <= n, "budget exceeds prefix length")
    for trial in trials:
        row = {**summary, **trial}
        policy, i = row["policy"], integer(row["id"], "id")
        length = integer(row.get("prefix_len", row.get("length", n)), "prefix_len", 1)
        budget = integer(row.get("budget", b), "budget", 1)
        require(length == n and (budget == b or (policy == "full" and budget == n)),
                "inconsistent length or budget")
        require(row.get("suite") != "identity" or b == n, "identity requires full budget")
        require(isinstance(policy, str) and policy and i not in groups[policy],
                f"duplicate or invalid policy/id {policy}/{i}")
        if policy in {"symbol", "graph", "clean_graph"} and "vocab_size" in row:
            integer(row["vocab_size"], "vocab_size", 1)
        require(isinstance(row["kind"], str) and isinstance(row["expected"], str), "invalid metadata")
        ids = row.get("gen_ids", row.get("generated_ids"))
        groups[policy][i] = normalize(row, ids, row.get("correct"), decode, policy == "full")
        # Native paired rows carry the same full result alongside each restoration.
        if policy != "full" and "full_ids" in row:
            ref = dict(id=i, kind=row["kind"], expected=row["expected"], top1=row["full_top1"],
                       query_ms=row["full_query_ms"], decode_ms=row["full_decode_ms"])
            ref["total_ms"] = ref["query_ms"] + ref["decode_ms"]
            ref = normalize(ref, row["full_ids"], row.get("full_correct"), decode, True)
            require(refs.setdefault(i, ref) == ref, f"inconsistent full reference {i}")

    require(refs and len(groups) > 1, "need full and restored trials")
    if policies:
        require(set(groups) == {"full", *policies.split(",")}, "missing or unexpected policy")
    questions = path.with_name("questions.jsonl")
    if questions.is_file():
        expected = [json.loads(line) for line in questions.read_text().splitlines() if line.strip()]
        require(len(expected) == len(refs), "wrong question count")
        for q in expected:
            require(all(refs[q["id"]][key] == q[key] for key in ("kind", "expected")),
                    "question metadata mismatch")
    for policy, group in groups.items():
        if policy == "full":
            continue
        require(group.keys() == refs.keys(), f"{policy}: unpaired questions")
        check_pager(group.values(), n, b)
        for i, r in group.items():
            ref = refs[i]
            require(all(r[k] == ref[k] for k in ("kind", "expected")), f"{policy}/{i}: metadata mismatch")
            if b == n:
                require(r["kl"] == 0 and metric(r["max_abs_logit_diff"], "max_abs_logit_diff") == 0
                        and r["ids"] == ref["ids"] and r["correct"] == ref["correct"]
                        and r.get("logits_identical", True) is True,
                        f"{policy}/{i}: full-budget identity failure")
            for key in ("kv_compact_bytes", "kv_full_bytes"):
                integer(r[key], key, 1)
    report(path, n, b, groups)


def report(path, n, b, groups):
    refs = groups["full"]
    print(f"{path}  N={n} B={b}  median times in ms, decode in tok/s")
    print("policy       correct lost won same_top1 retained   KL med/p95     select resolve copy query decode total")
    for policy, group in groups.items():
        rows = list(group.values())
        count = len(rows)
        lost = sum(refs[i]["correct"] and not r["correct"] for i, r in group.items())
        won = sum(r["correct"] and not refs[i]["correct"] for i, r in group.items())
        same = sum(r["ids"][0] == refs[i]["ids"][0] for i, r in group.items())
        kept = [r.get("retained_required", True if policy == "full" else None) for r in rows]
        retained = "-" if None in kept else str(sum(kept))
        kl = sorted(r.get("kl", 0) for r in rows)
        times = " ".join(f"{median(r[k] for r in rows):6.2f}" if all(k in r for r in rows)
                         else "     -" for k in TIMINGS)
        print(f"{policy:12} {sum(r['correct'] for r in rows):3}/{count:<3} {lost:4} {won:3} {same:9} "
              f"{retained:>8} {median(kl):8.3g}/{kl[math.ceil(.95*count)-1]:<8.3g} {times}")
        kinds = defaultdict(list)
        for r in rows:
            kinds[r["kind"]].append(r["correct"])
        print(" " * 13 + "  ".join(f"{k}={sum(v)}/{len(v)}" for k, v in kinds.items()))
        if policy != "full":
            full = median(r["kv_full_bytes"] for r in rows)
            compact = median(r["kv_compact_bytes"] for r in rows)
            print(f"             Metal KV {compact/2**20:.2f}/{full/2**20:.2f} MiB "
                  f"({compact/full:.2%} retained, {1-compact/full:.2%} reduction, {full/compact:.2f}x)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--policies", help="comma-separated expected restored policies")
    args = parser.parse_args()
    failed = False
    for path in args.paths:
        try:
            check(path, args.policies)
        except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, struct.error) as error:
            print(f"{path}: FAIL: {error}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
