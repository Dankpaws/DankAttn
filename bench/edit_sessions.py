"""Run Qwen4 as a tool-using coding agent on disposable Git checkouts.

The only writable target is one fixed file per task. Run a fixed test
command only against the original or the byte-exact trusted reference.
"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

from edit_replay import response, stream_events

ROOT = Path(__file__).resolve().parents[1]


def tool(name, desc, **args):
    schema = dict(type="object", properties={k: dict(type=v) for k, v in args.items()},
                  required=list(args), additionalProperties=False)
    return dict(type="function", function=dict(name=name, description=desc, parameters=schema))


READ = tool("read", "Read a file with numbered lines.", filePath="string")
WRITE = tool("write", "Replace the file. Omit line numbers and the last newline in content. "
             "Set finalNewline to true for a POSIX text file.",
             filePath="string", content="string", finalNewline="boolean")
EDIT = tool("edit", "Replace one unique literal substring. Keep surrounding whitespace.",
            filePath="string", oldString="string", newString="string")
TEST = tool("test", "Run repository tests for this change.")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root)


class Repo:
    def __init__(self, root, task):
        self.root = root
        self.tested = False
        self.writes = 0
        if task == "parser":
            self.path = "server/qwen4_tools.py"
            for folder in ("server", "tests"):
                (root / folder).mkdir()
            for src in (ROOT / "server").glob("*.py"):
                shutil.copyfile(src, root / "server" / src.name)
            for name in ("test_qwen4_tools.py", "test_qwen4_chat.py"):
                shutil.copyfile(ROOT / "tests" / name, root / "tests" / name)
            self.target = (root / self.path).read_text()
            self.original = self.target.replace("return as_text(text), []", "return as_text(text).strip(), []")
            self.command = ["tests/test_qwen4_tools.py", "TestParse"]
            self.instruction = ("Non-streaming Qwen4 replies lose leading indentation and trailing whitespace. "
                                "In parse_content remove the unnecessary stripping of ordinary as_text(text) "
                                "only. Leave tool-call handling and all other lines alone. Use edit.")
        else:
            self.path = "normalize.py"
            variables = ", ".join(f"v{i}" for i in range(20))
            results = ", ".join(f"result_{i}" for i in range(20))
            if task == "wrap":
                old, new = "parse(v{})", "validate(clean(v{}))"
                self.instruction = "Replace every parse(vN) with validate(clean(vN))."
                prelude = "parse = str\nclean = str.strip\nvalidate = str.upper\n"
                inputs = [f" a{i} " for i in range(20)]
                expected = [f"A{i}" for i in range(20)]
            elif task == "options":
                old = "lookup(v{}, use_cache=True, timeout=30)"
                new = "resolve(v{}, use_cache=False, timeout=60)"
                self.instruction = ("Change every lookup call to resolve. Set use_cache to False and timeout "
                                    "to 60 on each call. Leave the alias definition unchanged.")
                prelude = ("def resolve(value, use_cache, timeout):\n"
                           "    return value, use_cache, timeout\n\n\nlookup = resolve\n")
                inputs = list(range(20))
                expected = [(i, False, 60) for i in inputs]
            else:
                raise ValueError(task)
            self.instruction += " Use write for the whole file. Preserve all other bytes including the final newline."

            def module(call):
                rows = "".join(f"    result_{i} = {call.format(i)}\n" for i in range(20))
                return f"{prelude}\n\ndef normalize(values):\n    {variables} = values\n{rows}    return [{results}]\n"

            self.original, self.target = module(old), module(new)
            self.command = ["test_normalize.py"]
            (root / self.command[0]).write_text(
                "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__).parent))\n"
                "from normalize import normalize\n"
                f"assert normalize({inputs!r}) == {expected!r}\n")
        self.file = root / self.path
        self.file.write_bytes(self.original.encode())
        git(root, "init", "-q")
        git(root, "add", ".")
        if self.target == self.original or self.check():
            raise ValueError("fixture must fail before the edit")

    def check(self):
        if self.file.read_bytes() not in (self.original.encode(), self.target.encode()):
            return False
        return subprocess.run([sys.executable, "-I", "-B", *self.command], cwd=self.root,
                              capture_output=True, timeout=25).returncode == 0

    def invoke(self, name, args):
        if name == "test" and args == {}:
            if self.file.read_bytes() != self.target.encode():
                return "File differs from the required edit. Check whitespace and unrelated changes."
            self.tested = self.check()
            return "Tests passed." if self.tested else "Tests failed."
        if name not in ("read", "edit" if self.path.startswith("server/") else "write"):
            return "Unknown tool."
        if not isinstance(args, dict) or args.get("filePath") != self.path:
            return "Invalid tool or file path."
        return file_tool(self, self.file, name, args)


def file_tool(repo, path, name, args):
    """The caller selects an allowlisted path before dispatch."""
    source = path.read_bytes().decode()
    if name == "read" and set(args) == {"filePath"}:
        lines = "".join(f"{i}: {line}" for i, line in enumerate(source.splitlines(True), 1))
        return "<content>\n" + lines + "</content>"
    if (name == "edit" and set(args) == {"filePath", "oldString", "newString"}
            and all(isinstance(v, str) for v in args.values())):
        before = args["oldString"]
        if not before or source.count(before) != 1:
            return "No unique match. Read and retry."
        result = source.replace(before, args["newString"])
    elif (name == "write" and set(args) == {"filePath", "content", "finalNewline"}
          and isinstance(args["content"], str) and type(args["finalNewline"]) is bool):
        result = args["content"] + ("\n" if args["finalNewline"] else "")
    else:
        return "Invalid arguments."
    path.write_bytes(result.encode())
    repo.tested = False
    repo.writes += 1
    return "File updated."


def completion(url, messages, tools, seed, stream):
    body = dict(model="qwen4-35b-a3b", messages=messages, tools=tools, seed=seed, temperature=0,
                max_tokens=1600, chat_template_kwargs={"enable_thinking": False}, stream=stream)
    if stream:
        body["stream_options"] = dict(include_usage=True)
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=90) as reply:
        return response(stream_events(reply) if stream else [json.load(reply)])


def session(root, task, seed, url):
    repo = Repo(root, task)
    tools = [READ, EDIT if task == "parser" else WRITE, TEST]
    prompt = (f"Read {repo.path} first. {repo.instruction} Then use test, fix failures if necessary "
              "and summarize the result in one sentence. Issue one tool call per turn.")
    turns, actions, seconds, done = play(repo, [], prompt, tools, seed, url)
    diff = git(root, "diff", "--no-color", "--", repo.path)
    passed = (repo.tested and repo.writes and actions[0] == "read" and actions[-1] == "test"
              and done and bool(diff) and repo.file.read_bytes() == repo.target.encode() and repo.check())
    return dict(task=task, turns=turns, seconds=seconds, writes=repo.writes, tests=repo.tested,
                passed=bool(passed), diff=diff.decode(), file_sha256=digest(repo.file.read_bytes()))


def play(repo, messages, prompt, tools, seed, url, *, limit=8):
    messages.append(dict(role="user", content=prompt))
    turns, actions = [], []
    start = time.monotonic()
    base = len(messages) - 1
    for i in range(limit):
        t0 = time.monotonic()
        text, reason, calls, finish, usage = completion(url, messages, tools, seed+i, i % 2 == 1)
        payload = json.dumps([text, reason, calls, finish], sort_keys=True).encode()
        turns.append(dict(seed=seed+i, seconds=time.monotonic()-t0, tokens=usage["completion_tokens"],
                          finish=finish, sha256=digest(payload), calls=[f["name"] for f in calls]))
        if not calls or finish != "tool_calls":
            messages.append(dict(role="assistant", content=text))
            break
        specs = [dict(id=f"call_{base+i}_{j}", type="function", function=fn) for j, fn in enumerate(calls)]
        messages.append(dict(role="assistant", content=text, tool_calls=specs))
        for spec in specs:
            fn = spec["function"]
            name = fn["name"]
            actions.append(name)
            result = repo.invoke(name, json.loads(fn["arguments"]))
            messages.append(dict(role="tool", tool_call_id=spec["id"], content=result))
    done = finish == "stop" and not calls and bool(text.strip())
    return turns, actions, time.monotonic() - start, done


if __name__ == "__main__":
    rows = []
    for i, task in enumerate(("parser", "wrap", "options")):
        with tempfile.TemporaryDirectory() as tmp:
            rows.append(session(Path(tmp), task, 300 + 10*i, sys.argv[1]))
    print(json.dumps(rows, indent=2))
