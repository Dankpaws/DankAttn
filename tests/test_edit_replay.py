import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from edit_replay import cases, response, stream_events, suite, valid
from edit_results import report
from edit_sessions import Repo, digest, git
import edit_confidence
import session_results
from multifile import Project


class Replay(unittest.TestCase):
    def test_repositories(self):
        for task in ("parser", "wrap", "options"):
            with self.subTest(task=task), tempfile.TemporaryDirectory() as tmp:
                repo = Repo(Path(tmp), task)
                args = dict(filePath=repo.path)
                self.assertIn("1: ", repo.invoke("read", args))
                if task == "parser":
                    change = dict(oldString="as_text(text).strip()", newString="as_text(text)")
                    repo.invoke("edit", dict(change, filePath="../outside"))
                    repo.invoke("edit", dict(args, oldString="", newString="x"))
                    self.assertEqual(repo.file.read_text(), repo.original)
                    self.assertEqual(repo.invoke("edit", dict(args, **change)), "File updated.")
                else:
                    write = dict(args, content=repo.target.removesuffix("\n"))
                    repo.invoke("write", dict(write, finalNewline="false"))
                    self.assertEqual(repo.file.read_text(), repo.original)
                    repo.invoke("write", dict(write, finalNewline=False))
                    self.assertFalse(repo.check())
                    self.assertEqual(repo.invoke("write", dict(write, finalNewline=True)), "File updated.")
                self.assertEqual(repo.invoke("test", {}), "Tests passed.")
                self.assertTrue(git(repo.root, "diff", "--", repo.path))
                self.assertEqual(repo.file.read_bytes(), repo.target.encode())

    def test_content(self):
        for case in cases():
            if case.expected is None:
                continue
            if not case.tool:
                self.assertTrue(valid(case, case.expected, [], "stop"))
                self.assertFalse(valid(case, case.expected.lstrip() + "extra", [], "stop"))
                self.assertFalse(valid(case, case.expected, [], "length"))
                continue
            args = dict(filePath=case.path)
            if case.before:
                args.update(oldString=case.before, newString=case.before.replace("3600", "60"))
            else:
                args.update(content=case.expected)
            call = dict(name=case.tool, arguments=json.dumps(args))
            self.assertTrue(valid(case, "", [call], "tool_calls"))
            self.assertFalse(valid(case, "", [call, call], "tool_calls"))
            for key in args:
                bad = dict(args)
                bad[key] += "!"
                changed = dict(call, arguments=json.dumps(bad))
                self.assertFalse(valid(case, "", [changed], "tool_calls"))

    def test_multifile(self):
        for distinct in (False, True):
            self.check_multifile(distinct)

    def check_multifile(self, distinct):
        for task in ("contacts", "ledger"):
            with self.subTest(task=task), tempfile.TemporaryDirectory() as tmp:
                repo = Project(Path(tmp), task, distinct=distinct)
                for stage, target in enumerate(repo.targets):
                    repo.stage = stage
                    self.assertFalse(repo.check())
                    for path, text in zip(repo.files, target, strict=True):
                        if not stage and path == "policy.py":
                            continue
                        args = dict(filePath=path)
                        if stage:
                            args.update(oldString=(repo.root / path).read_text(), newString=text)
                        else:
                            args.update(content=text.removesuffix("\n"), finalNewline=True)
                        name = "edit" if stage else "write"
                        self.assertEqual(repo.invoke(name, dict(args, filePath="../outside")), "Unknown file or tool.")
                        self.assertEqual(repo.invoke(name, args), "File updated.")
                    self.assertEqual(repo.invoke("test", {}), "Tests passed.")
                    self.assertTrue(repo.tested)
                repo.invoke("edit", dict(filePath="policy.py", oldString="PREFIX =", newString="OTHER ="))
                self.assertFalse(repo.tested)
                self.assertFalse(repo.check())

    def test_multifile_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows, log = [], ["dankattn: serving (cap 32768 tokens)"]
            seed = 400
            for task in ("contacts", "ledger"):
                project = root / task
                project.mkdir()
                repo = Project(project, task)
                stages = []
                for stage, target in enumerate(repo.targets):
                    paths = repo.files if stage else repo.files[:2]
                    events = [["read", paths[0]]]
                    events += [["edit" if stage else "write", p] for p in paths] + [["test", ""]]
                    turns = []
                    for name in [name for name, _ in events] + [None]:
                        turns.append(dict(seed=seed, tokens=3, seconds=.1, sha256=f"{seed:064x}",
                                          calls=[name] if name else [], finish="tool_calls" if name else "stop"))
                        log.append(f"EDIT_IDS {seed} 4 {seed:064x}")
                        seed += 1
                    stages.append(dict(seconds=1, turns=turns, events=events, passed=True, files=sorted(paths),
                                       hashes=[digest(s.encode()) for s in target], diff="diff --git a/f b/f"))
                rows.append(dict(task=task, stages=stages))
            (root / "x.log").write_text("\n".join(log))
            (root / "x.json").write_text(json.dumps(rows))
            self.assertEqual(session_results.multi(root, "x")[1]["turns"], len(log)-1)
            rows[1]["stages"][1]["hashes"][0] = "0"*64
            (root / "x.json").write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                session_results.multi(root, "x")

    def test_confidence_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for arm in ("plain", "prev", "edit", "edit2", "prev2"):
                base = root / ("confidence" + arm)
                log, turns = ["dankattn: serving (test)"], []
                for seed, (name, _, _, decision) in enumerate(edit_confidence.CASES, 600):
                    state, hits, misses = decision
                    if arm.startswith("edit"):
                        log.append(f"EDIT_CONFIDENCE state={state} hits={hits} misses={misses}")
                        if state in ("seed", "confirmed"):
                            log.append("EDIT_MEMORY lines=20")
                    if arm.startswith("prev") and name != "exception":
                        log.append("EDIT_MEMORY lines=20")
                    log.append(f"EDIT_IDS {seed} 5 {seed:064x}")
                    turns.append(dict(name=name, seed=seed, tokens=4, seconds=1, sha256="a"*64, passed=True))
                base.with_suffix(".log").write_text("\n".join(log))
                base.with_suffix(".json").write_text(json.dumps(turns))
            self.assertEqual(edit_confidence.compare(root)["confidenceedit"]["seconds"], 6)
            for file, old, new in [
                ("confidenceedit.log", "hits=19", "hits=20"),
                ("confidenceedit2.log", "EDIT_IDS 604", "EDIT_MEMORY lines=20\nEDIT_IDS 604"),
                ("confidenceprev2.json", '"passed": true', '"passed": false'),
                ("confidenceedit.json", '"sha256": "a', '"sha256": "b'),
            ]:
                path = root / file
                before = path.read_text()
                path.write_text(before.replace(old, new, 1))
                with self.subTest(file=file), self.assertRaises(ValueError):
                    edit_confidence.compare(root)
                path.write_text(before)

    def test_conflict_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            turns = [dict(seed=i, tokens=4, seconds=0.2, sha256="a"*64, passed=True)
                     for i in (500, 501)]
            for arm in ("conflictplain", "conflictedit"):
                memory = "EDIT_MEMORY lines=16\n" if arm.endswith("edit") else ""
                log = "dankattn: serving (test)\n" + "".join(
                    f"{memory}EDIT_IDS {i} 5 {i:064x}\n" for i in (500, 501))
                (root / f"{arm}.log").write_text(log)
                (root / f"{arm}.json").write_text(json.dumps(turns))
            self.assertEqual(session_results.compare_conflict(root)["conflictedit"]["tokens"], 8)
            path = root / "conflictedit.log"
            for line in ("EDIT_IDS 500 5", "EDIT_MEMORY lines=16"):
                path.write_text(log.replace(line, "", 1))
                with self.assertRaises(ValueError):
                    session_results.compare_conflict(root)

    def test_session_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = ["dankattn: serving (cap 32768 tokens)"]
            rows = []
            for i, task in enumerate(("parser", "wrap", "options")):
                turns = []
                for j, name in enumerate(["read", "edit" if i == 0 else "write", "test", None]):
                    seed = 300 + i*10 + j
                    turns.append(dict(seed=seed, seconds=0.1, tokens=5, calls=[name] if name else [],
                                      finish="tool_calls" if name else "stop", sha256=f"{seed:064x}"))
                    log += ["EDIT_RUN delay=0 compound=1", "EDIT_STATS proposed=2 accepted=1 passed=1",
                            f"EDIT_IDS {seed} 6 {seed:064x}"]
                rows.append(dict(task=task, seconds=1, passed=True, tests=True, writes=1,
                                 diff="diff --git a/f b/f", file_sha256="a"*64, turns=turns))
            for arm in ("plain", "stock", "edit", "prev", "edit2", "stock2"):
                (root / f"agent{arm}.json").write_text(json.dumps(rows))
                (root / f"agent{arm}.log").write_text("\n".join(log))
            self.assertEqual(session_results.compare(root)["agentedit"]["turns"], 12)
            for file, old, new in [
                ("agentstock.log", "EDIT_IDS 310 6", "EDIT_IDS 310 5"),
                ("agentedit.json", '"passed": true', '"passed": false'),
                ("agentprev.json", 'diff --git a/f', 'diff --git a/g'),
                ("agentplain.json", '"sha256": "0', '"sha256": "1'),
            ]:
                path = root / file
                before = path.read_text()
                path.write_text(before.replace(old, new))
                with self.subTest(file=file), self.assertRaises(ValueError):
                    session_results.compare(root)
                path.write_text(before)

    def test_sse(self):
        def chunk(value):
            return b"data: " + json.dumps(value).encode() + b"\n"
        def tool(name, args):
            call = dict(index=0, function=dict(name=name, arguments=args))
            return chunk(dict(choices=[dict(index=0, delta=dict(tool_calls=[call]))]))
        lines = [tool("edit", "{"), tool("", "}"),
                 chunk(dict(choices=[dict(index=0, delta={}, finish_reason="tool_calls")])),
                 chunk(dict(choices=[], usage=dict(completion_tokens=7))), b"data: [DONE]"]
        self.assertEqual(response(stream_events(lines))[2], [dict(name="edit", arguments="{}")])
        with self.assertRaises(ValueError):
            response(stream_events(lines[:-1]))

    def test_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for arm in ("stock", "edit", "edit2", "stock2", "off", "plain", "poolstock", "pooledit", "poolplain"):
                rows = []
                log = ["dankattn: serving (cap 32768 tokens, ...)", "dankattn: lane 0 req"]
                for c in suite(arm.startswith("pool")):
                    rows.append(dict(name=c.name, seed=c.seed, tokens=20, seconds=1, prompt=100,
                                     finish="stop", correct=True if c.expected else None, sha256=f"{c.seed:064x}"))
                    log.extend(["EDIT_STATS accepted=5", f"EDIT_IDS {c.seed} 21 {c.seed:064x}"])
                (root / (arm+".log")).write_text("\n".join(log))
                (root / (arm+".json")).write_text(json.dumps(dict(wall=10, rows=rows)))
            self.assertEqual(report(root)["edit"]["edit_tps"], 20)
            for file, old, new in [
                ("edit.log", "accepted=5", "accepted=0"),
                ("poolstock.log", "lane ", "slot "),
                ("pooledit.log", "EDIT_IDS 232 21", "EDIT_IDS 232 20"),
                ("plain.log", "EDIT_IDS 231", "EDIT_IDS 232"),
                ("edit2.json", '"seconds": 1', '"seconds": 0'),
                ("stock.json", '"correct": true', '"correct": false'),
            ]:
                path = root / file
                prev = path.read_text()
                path.write_text(prev.replace(old, new))
                with self.subTest(file=file), self.assertRaises(ValueError):
                    report(root)
                path.write_text(prev)


if __name__ == "__main__":
    unittest.main()
