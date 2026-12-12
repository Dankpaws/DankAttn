"""Replay identical acknowledged writes with and without adaptive confidence.

The last read is always a new file. Only its write is generated and timed.
No tool is executed and no generated code is imported.
"""
import json
from pathlib import Path
import re
import sys
import time

from edit_sessions import READ, WRITE, completion, digest
from session_results import memory_hits, signatures

# name, prior migrations, requested migration, expected (state, hits, misses)
CASES = [
    ("first", ("clean",), "clean", ("seed", 0, 0)),
    ("steady", ("clean", "clean"), "clean", ("confirmed", 20, 0)),
    ("exception", ("clean", "partial"), "clean", ("confirmed", 19, 1)),
    ("reversal", ("clean", "validate"), "clean", ("split", 0, 20)),
    ("switch", ("clean", "validate"), "validate", ("split", 0, 20)),
    ("recovery", ("clean", "validate", "validate"), "validate", ("confirmed", 20, 0)),
]


def code(name, fn):
    def row(i):
        op = ("parse" if i == 7 else "clean") if fn == "partial" else fn
        return f"    {name}_{i} = {op}(row[{i}])\n"
    return ("from lib import parse, clean, validate\n\n\ndef decode(row):\n"
            + "".join(row(i) for i in range(20)) + f"    return {name}_0\n")


def transcript(prior, target):
    messages = [dict(role="user", content="")]

    def tool(name, args, result):
        spec = dict(id=f"call_{len(messages)}", type="function",
                    function=dict(name=name, arguments=json.dumps(args)))
        messages.append(dict(role="assistant", content="", tool_calls=[spec]))
        messages.append(dict(role="tool", tool_call_id=spec["id"], content=result))

    instructions = []
    for name, fn in zip(("alpha", "beta", "gamma"), prior):
        change = "clean except keep parse on row[7]" if fn == "partial" else fn
        instructions.append(f"{name}.py use {change}")
    instructions.append(f"delta.py use {target}")
    messages[0]["content"] = (
        "Read then write each file separately in order. Replace parse(row[N]) for all N "
        "with the specified function on row[N]. " + ". ".join(instructions) + ". "
        "Keep the imports, variable names, formatting and final newline. Use one tool call per turn.")
    for name, fn in [*zip(("alpha", "beta", "gamma"), prior), ("delta", target)]:
        path = name + ".py"
        lines = "".join(f"{i}: {s}" for i, s in enumerate(code(name, "parse").splitlines(True), 1))
        tool("read", dict(filePath=path), "<content>\n" + lines + "</content>")
        if name != "delta":
            tool("write", dict(filePath=path, content=code(name, fn).rstrip("\n"), finalNewline=True),
                 "File updated.")
    return messages


def run(url):
    turns = []
    for seed, (name, prior, target, _) in enumerate(CASES, 600):
        messages = transcript(prior, target)
        start = time.monotonic()
        text, reasoning, calls, finish, usage = completion(url, messages, [READ, WRITE], seed, seed % 2 == 1)
        seconds = time.monotonic() - start
        signature = digest(json.dumps([text, reasoning, calls, finish], sort_keys=True).encode())
        args = json.loads(calls[0]["arguments"]) if len(calls) == 1 else {}
        passed = (finish == "tool_calls" and len(calls) == 1 and calls[0]["name"] == "write"
                  and args.get("filePath") == "delta.py" and args.get("finalNewline") is True
                  and args.get("content") == code("delta", target).rstrip("\n"))
        turns.append(dict(name=name, seed=seed, tokens=usage["completion_tokens"], seconds=seconds,
                          sha256=signature, finish=finish, passed=passed))
    return turns


def compare(root):
    results = {}
    for arm in ("plain", "prev", "edit", "edit2", "prev2"):
        key = "confidence" + arm
        turns = json.loads((root / (key + ".json")).read_text())
        times = {t["name"]: t["seconds"] for t in turns}
        log = signatures(root, key, turns)
        if ([(t["name"], t["seed"]) for t in turns] != [(c[0], i) for i, c in enumerate(CASES, 600)]
                or not all(t["passed"] for t in turns)):
            raise ValueError(f"{key} incorrect write or missing case")
        if arm == "plain":
            plain = turns
        elif turns != plain:
            raise ValueError(f"{key} differs from plain decode")
        expected = {}
        if arm.startswith("edit"):
            decisions = re.findall(r"^EDIT_CONFIDENCE state=(\w+) hits=(\d+) misses=(\d+)$", log, re.M)
            if [(s, int(h), int(m)) for s, h, m in decisions] != [c[3] for c in CASES]:
                raise ValueError(f"{key} incorrect feedback")
            expected = {i: 20 for i, c in enumerate(CASES, 600) if c[3][0] in ("seed", "confirmed")}
        elif arm.startswith("prev"):
            expected = {i: 20 for i, c in enumerate(CASES, 600) if c[0] != "exception"}
        if memory_hits(log) != expected:
            raise ValueError(f"{key} incorrect proposal coverage")
        results[key] = dict(seconds=sum(times.values()), cases=times, tokens=sum(t["tokens"] for t in turns))
    return results


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[2])) if sys.argv[1] == "--compare" else run(sys.argv[1]), indent=2))
