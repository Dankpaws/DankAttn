"""Force a stale proposal in a synthetic history. Never execute model output."""
import json
import sys
import time

from edit_sessions import READ, WRITE, completion, digest


def source(fn):
    return "from lib import parse, clean, validate\n\n\ndef decode(row):\n" + "".join(
        f"    field_{i} = {fn}(row[{i}])\n" for i in range(16)) + "    return field_0\n"


def run(url, stream):
    history = [dict(role="user", content=(
        "Edit first.py and second.py one file at a time. Read then write each file. "
        "In first.py only, replace every parse(row[N]) with clean(row[N]). "
        "In second.py only, replace every parse(row[N]) with validate(row[N]). "
        "Keep imports, formatting and final newline unchanged. Use one tool call per turn."))]

    def tool(name, args, result):
        spec = dict(id=f"call_{len(history)}", type="function",
                    function=dict(name=name, arguments=json.dumps(args)))
        history.append(dict(role="assistant", content="", tool_calls=[spec]))
        history.append(dict(role="tool", tool_call_id=spec["id"], content=result))

    numbered = "".join(f"{i}: {s}" for i, s in enumerate(source("parse").splitlines(True), 1))
    read = "<content>\n" + numbered + "</content>"
    tool("read", dict(filePath="first.py"), read)
    tool("write", dict(filePath="first.py", content=source("clean").rstrip("\n"), finalNewline=True),
         "File updated.")
    tool("read", dict(filePath="second.py"), read)
    seed = 500 + int(stream)
    start = time.monotonic()
    text, reasoning, calls, finish, usage = completion(url, history, [READ, WRITE], seed, stream)
    seconds = time.monotonic() - start
    args = json.loads(calls[0]["arguments"]) if len(calls) == 1 else {}
    passed = (finish == "tool_calls" and len(calls) == 1 and calls[0]["name"] == "write"
              and args.get("filePath") == "second.py" and args.get("finalNewline") is True
              and args.get("content") == source("validate").rstrip("\n"))
    signature = json.dumps([text, reasoning, calls, finish], sort_keys=True).encode()
    return dict(seed=seed, seconds=seconds, tokens=usage["completion_tokens"],
                sha256=digest(signature), finish=finish, passed=passed)


if __name__ == "__main__":
    print(json.dumps([run(sys.argv[1], stream) for stream in (False, True)], indent=2))
