"""Generate one immutable chat prefix and its native retention queries."""
import argparse
import json
from pathlib import Path
import random
import re
import struct

ROOT = Path(__file__).resolve().parents[2]
COUNTS = {"identity": 4, "probe": 15, "reuse": 17, "hard": 6}


def chat(pack):
    path = pack / "chat_template.jinja" if pack else None
    if not path or not path.is_file():
        return lambda msg: f"<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n"
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                       extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False, **kw: json.dumps(
        x, indent=indent, ensure_ascii=ensure_ascii)
    src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", path.read_text(encoding="utf-8"))
    template = env.from_string(src)
    return lambda msg: template.render(messages=[dict(role="user", content=msg)], tools=None,
                                       add_generation_prompt=True, enable_thinking=False)


def source_lines(rng, encode):
    files = sorted(p for folder in ("engine", "bench") for p in (ROOT / folder).rglob("*")
                   if p.suffix in {".mm", ".cpp", ".h", ".hpp", ".inc", ".py"}
                   and p.parent != Path(__file__).resolve().parent)
    if not files:
        raise ValueError("no repository sources")
    while True:
        rng.shuffle(files)
        for path in files:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.rstrip()
                if (line and "<|" not in line and "/*" not in line and not line.endswith("\\")
                        and line.count('"') % 2 == 0 and line.count("'") % 2 == 0):
                    yield encode(line + "\n")


def generate(tok, render, suite, n, seed):
    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    rng = random.Random(seed)
    marker = "RETENTION_CODE_HERE"
    head, tail = render(marker).split(marker)
    start = encode(head + "Read the following code.\n")
    end = encode("// End of code")
    limit = n - len(end)
    plants, questions = {}, []
    names = set()

    def plant(pos, name, line):
        if name in names:
            raise ValueError(f"duplicate symbol {name}")
        names.add(name)
        ids = encode(line + "\n")
        if pos in plants or pos < len(start) or pos + len(ids) > limit:
            raise ValueError("prefix too short for declarations")
        plants[pos] = ids
        # Exclude a standalone line terminator from the required statement.
        last = pos + len(ids) - 1
        if tok.decode(ids[-1:], skip_special_tokens=False).isspace():
            last -= 1
        return set(range(pos // 16, last // 16 + 1))

    def ask(kind, depth, expected, pages, question):
        questions.append((kind, depth, str(expected), sorted(pages), question))

    def numeric(kind, depth, symbol, val, pages):
        ask(kind, depth, val, pages,
            f"What is the numeric value of {symbol}? Answer only with digits.")

    if suite == "probe":
        salt = rng.randrange(10000, 80000)
        decoys = range(64, limit - 28, 128)
        for i, pos in enumerate(decoys):
            name = f"ledger_quota_d{(10, 50, 90)[i % 3]}_{salt + 1 + i}"
            plant(pos, name, f"constexpr int {name} = {rng.randrange(100, 1000)};")
        for depth, val in zip((0.1, 0.5, 0.9), rng.sample(range(100, 1000), 3)):
            name = f"ledger_quota_d{round(depth*100)}_{salt}"
            # Keep all three definitions in the free space between consecutive decoys.
            pos = min((p + 28 for p in decoys if p + 116 <= limit),
                      key=lambda p: abs(p + 36 - n * depth))
            pages = plant(pos, name, f"constexpr int {name} = {val};")
            numeric("id", depth, name, val, pages)
            labels = rng.sample(["first", "second"], 2)
            for op, kind, label in zip((">", ">="), ("read_gt", "read_ge"), labels):
                pos += len(plants[pos])
                fn = f"{name}_{label}"
                pages = plant(pos, fn, f"bool {fn}(int x) {{ return x {op} 50; }}")
                ask(kind, depth, op, pages,
                    f"Which comparison operator appears in {fn}? Answer only > or >=.")
                ask(op, depth, "true" if op == ">=" else "false", pages,
                    f"What does {fn}(50) return? Answer only true or false.")
    elif suite == "hard":
        # Ten tokens before the boundary puts it inside ledger_quota on Qwen.
        slots = range(22, limit - 24, 32)
        targets = {len(slots)*i//7 for i in range(1, 7)}
        for i, pos in enumerate(slots):
            ns = f"region{i:04d}"
            symbol = ns + "::ledger_quota"
            val = rng.randrange(100, 1000)
            pages = plant(pos, symbol, f"namespace {ns} {{ constexpr int ledger_quota = {val}; }}")
            if i in targets:
                if len(pages) < 2:
                    raise ValueError("hard definition did not cross a page")
                numeric("direct", pos/n, symbol, val, pages)
    else:
        words = "copper birch lilac mist opal jade cobalt citrus orchid amber spruce ivy".split()
        rng.shuffle(words)
        values = rng.sample(range(100, 1000), 9)
        for i in range(4 if suite == "identity" else 6):
            name = "config_limit_" + words[i]
            pos = (i+1)*n//(5 if suite == "identity" else 22)
            pages = plant(pos, name, f"constexpr int {name} = {values[i]};")
            numeric("direct", pos/n, name, values[i], pages)
            if suite == "reuse":
                alias = "region_cap_" + words[i+6]
                pos = (10+(i+3)%6)*n//22
                pages |= plant(pos, alias, f"constexpr int {alias} = {name};")
                numeric("alias", pos/n, alias, values[i], pages)
        if suite == "reuse":
            for i, val in enumerate(values[6:]):
                rhs, pages = val, set()
                for level, slot in zip("cba", (7+i, 16+i, 19+i)):
                    pos = slot*n//22
                    symbol = f"chain_{level}_{words[i]}"
                    pages |= plant(pos, symbol, f"constexpr int {symbol} = {rhs};")
                    rhs = symbol
                numeric("chain3", pos/n, symbol, val, pages)
            questions.extend(questions[:2])

    # Pack complete source lines into each gap. A short comment fills any remainder.
    lines = source_lines(rng, encode)
    prefix = start.copy()
    comment_len = len(encode("// x\n")) - 1
    for pos, ids in sorted(plants.items()) + [(limit, end)]:
        gap = pos - len(prefix)
        skips = 0
        while gap >= 3 and skips < 24:
            line = next(lines)
            if len(line) == gap or len(line) <= gap - 2:
                prefix.extend(line)
                gap -= len(line)
                skips = 0
            else:
                skips += 1
        if gap:
            pad = encode("//" + " x" * (gap - comment_len) + "\n")
            if gap == 2 and len(pad) != gap:
                pad = encode("x\n")
            if len(pad) != gap:
                raise ValueError(f"cannot fill {gap}-token gap at {pos}")
            prefix.extend(pad)
        prefix.extend(ids)

    text = tok.decode(prefix, skip_special_tokens=False)
    if len(prefix) != n or encode(text) != prefix:
        raise ValueError("prefix does not round-trip through tokenizer")
    rows = []
    for kind, depth, expected, pages, question in questions:
        suffix = "\n\n" + question + tail
        q = encode(suffix)
        # Re-tokenize the join, including the entire final line.
        if encode("// End of code" + suffix) != end + q:
            raise ValueError("query changes the shared prefix")
        rows.append(dict(id=len(rows), kind=kind, depth=depth, expected=expected,
                         q_ids=q, required_pages=pages))
    return prefix, rows


def write(out, tok, prefix, rows):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "vocab.bin").open("wb") as f:
        size = max(tok.get_vocab().values()) + 1
        f.write(struct.pack("<I", size))
        for i in range(size):
            piece = tok.decode([i], skip_special_tokens=False).encode("utf-8")
            f.write(struct.pack("<I", len(piece)))
            f.write(piece)
    (out / "prefix.bin").write_bytes(struct.pack(f"<{len(prefix)}I", *prefix))
    with (out / "questions.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row), file=f)


class MockTokenizer:
    def __init__(self):
        self.vocab = {}
        self.pieces = []

    def encode(self, text, add_special_tokens=False):
        from types import SimpleNamespace
        ids = []
        for piece in re.findall(r" ?[A-Za-z_]+| ?\d+|//|>=|.", text, re.S):
            if piece not in self.vocab:
                self.vocab[piece] = len(self.pieces)
                self.pieces.append(piece)
            ids.append(self.vocab[piece])
        return SimpleNamespace(ids=ids)

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.pieces[i] for i in ids)


def self_test():
    tok = MockTokenizer()
    for suite, count in COUNTS.items():
        n = 131072 if suite == "probe" else 1024
        ids, rows = generate(tok, chat(None), suite, n, 41)
        text = tok.decode(ids)
        assert text.startswith("<|im_start|>user\n") and len(ids) == n and len(rows) == count
        for i, r in enumerate(rows):
            assert set(r) == {"id", "kind", "depth", "expected", "q_ids", "required_pages"}
            assert r["id"] == i and isinstance(r["depth"], float) and 0 < r["depth"] < 1
            assert isinstance(r["expected"], str) and isinstance(r["kind"], str)
            pages = r["required_pages"]
            assert pages == sorted(set(pages)) and 0 <= pages[0] <= pages[-1] < n//16
            q = tok.decode(r["q_ids"])
            assert q.startswith("\n\n") and q.endswith("<|im_end|>\n<|im_start|>assistant\n")
            assert tok.encode(text + q).ids == ids + r["q_ids"]
        if suite == "probe":
            names = re.findall(r"constexpr int (ledger_quota_\w+) =", text)
            assert len(names) == len(set(names)) == n//128 + 3
            assert len({(r["depth"], r["kind"]) for r in rows}) == 15
        if suite == "hard":
            assert all(len(r["required_pages"]) >= 2 for r in rows)
        if suite == "reuse":
            assert rows[-2:] == [dict(rows[i], id=i+15) for i in range(2)]
        print(suite, n, count, "questions passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--suite", choices=COUNTS)
    parser.add_argument("--length", type=int)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not (args.pack and args.suite and args.out_dir and args.length and args.length >= 1024):
        parser.error("provide --pack, --suite, --length (>=1024), --out-dir")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(args.pack / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    prefix, rows = generate(tok, chat(args.pack), args.suite, args.length, args.seed)
    write(args.out_dir, tok, prefix, rows)
    print(args.suite, len(prefix), "tokens,", len(rows), "questions in", args.out_dir)


if __name__ == "__main__":
    main()
