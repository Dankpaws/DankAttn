"""Two multi-turn coding sessions in disposable, three-file Python projects."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from edit_sessions import READ, WRITE, EDIT, TEST, digest, file_tool, git, play


class Project:
    """The agent can edit three named files. Tests only run on trusted bytes."""

    def __init__(self, root, task, *, distinct=False):
        self.root = root
        self.tested = False
        self.writes = 0
        self.events = []
        count = 28
        if task == "contacts":
            names = ("people", "companies")
            legacy, target = "parse(row[{}])", "validate(clean(row[{}]))"
            imports = "parse, clean, validate"
            policy = ("parse = str\nclean = str.strip\n\n\ndef validate(value):\n"
                      "    return PREFIX + value.casefold()\n")
            values = [f"  User{i}  " for i in range(count)]
            labels = [v.strip().casefold() for v in values]
        elif task == "ledger":
            names = ("sales", "refunds")
            legacy, target = "parse(row[{}], scale=1)", "convert(row[{}], scale=100)"
            imports = "parse, convert"
            policy = ("def convert(value, scale):\n    return PREFIX + str(value * scale)\n\n\n"
                      "parse = convert\n")
            values = [i + 1 for i in range(count)]
            labels = [str(v * 100) for v in values]
        else:
            raise ValueError(task)

        def module(call, exception=None):
            rows = "".join(f"    field_{i} = {(legacy if i == exception else call).format(i)}\n"
                           for i in range(count))
            fields = ", ".join(f"field_{i}" for i in range(count))
            return f"from policy import {imports}\n\n\ndef decode(row):\n{rows}    return [{fields}]\n"

        a, b = names
        self.files = [a + ".py", b + ".py", "policy.py"]
        self.original = [module(legacy), module(legacy), 'PREFIX = ""\n' + policy]
        self.targets = [[module(target), module(target), self.original[2]],
                        [module(target, 7), module(target, 17), 'PREFIX = "id:"\n' + policy]]
        # The second adapter decodes the upstream feed in reverse order.
        # Keep the same field numbers and change the output mapping only.
        fields = [f"field_{i}" for i in range(count)]
        for revision in (self.original, *self.targets):
            revision[1] = revision[1].replace(", ".join(fields), ", ".join(reversed(fields)))
            if distinct:
                revision[1] = revision[1].replace("field_", "item_")
        second = "item_17" if distinct else "field_17"
        self.prompts = [
            f"Migrate {a}.py and {b}.py. Work on each file separately, read it then write it before opening "
            f"the next. Replace every {legacy.format('N')} with {target.format('N')} for all indexes N. "
            "Preserve everything else including imports, return order and the final newline. Leave policy.py alone.",
            f"Now read policy.py and set PREFIX to \"id:\". Keep two legacy exceptions. In {a}.py only "
            f"restore the expression for field_7 to {legacy.format(7)}. In {b}.py only restore the expression "
            f"for {second} to {legacy.format(17)}. Use one targeted edit per file. Keep the rest unchanged.",
        ]
        for path, source in zip(self.files, self.original, strict=True):
            (root / path).write_bytes(source.encode())
        tests = ["import sys", "from pathlib import Path", "sys.path.insert(0, str(Path(__file__).parent))",
                 f"import {a}, {b}", f"values = {values!r}", 'followup = sys.argv[1] == "1"']
        for name, index in zip(names, (7, 17)):
            final = ["id:" + v for v in labels]
            final[index] = values[index] if task == "contacts" else "id:" + str(values[index])
            order = 1 if name == a else -1
            tests.append(f"assert {name}.decode(values) == ({final[::order]!r} if followup else {labels[::order]!r})")
        (root / "test_project.py").write_text("\n".join(tests) + "\n")
        git(root, "init", "-q")
        git(root, "add", ".")
        self.stage = 0
        if self.check():
            raise ValueError("expected failing tests before migration")

    def contents(self):
        return [(self.root / path).read_bytes() for path in self.files]

    def check(self):
        if self.contents() not in [[s.encode() for s in revision] for revision in (self.original, *self.targets)]:
            return False
        result = subprocess.run([sys.executable, "-I", "-B", "test_project.py", str(self.stage)],
                                cwd=self.root, capture_output=True, timeout=15)
        return result.returncode == 0

    def invoke(self, name, args):
        if name == "test" and args == {}:
            self.events.append(["test", ""])
            mismatch = [path for path, actual, expected in
                        zip(self.files, self.contents(), self.targets[self.stage], strict=True)
                        if expected.encode() != actual]
            if mismatch:
                return "Check the requested changes and whitespace in " + ", ".join(mismatch)
            self.tested = self.check()
            return "Tests passed." if self.tested else "Tests failed."
        path = args.get("filePath") if isinstance(args, dict) else None
        if path not in self.files or name not in ("read", "edit" if self.stage else "write"):
            return "Unknown file or tool."
        self.events.append([name, path])
        return file_tool(self, self.root / path, name, args)


def run(root, task, seed, url, *, distinct=False):
    repo = Project(root, task, distinct=distinct)
    messages, stages = [], []
    for stage, prompt in enumerate(repo.prompts):
        repo.stage = stage
        repo.tested = False
        repo.events.clear()
        if stage and repo.check():
            raise ValueError("follow-up must require additional changes")
        prompt += " Use one tool per turn. Run test after all edits, fix failures and summarize in one sentence."
        tools = [READ, EDIT if stage else WRITE, TEST]
        turns, actions, seconds, done = play(repo, messages, prompt, tools, seed+stage*20, url, limit=14)
        diff = git(root, "diff", "--no-color")
        changed = git(root, "diff", "--name-only").decode().splitlines()
        expected = repo.files if stage else repo.files[:2]
        passed = (done and repo.tested and actions[-1:] == ["test"] and sorted(changed) == sorted(expected)
                  and repo.contents() == [x.encode() for x in repo.targets[stage]] and repo.check())
        stages.append(dict(seconds=seconds, turns=turns, events=list(repo.events), passed=passed,
                           files=changed, hashes=list(map(digest, repo.contents())), diff=diff.decode()))
        if not passed:
            break
    return dict(task=task, stages=stages)


if __name__ == "__main__":
    results = []
    for i, task in enumerate(("contacts", "ledger")):
        with tempfile.TemporaryDirectory() as tmp:
            results.append(run(Path(tmp), task, 400 + i*50, sys.argv[1], distinct="--distinct" in sys.argv[2:]))
    print(json.dumps(results, indent=2))
