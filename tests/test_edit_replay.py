import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from edit_replay import cases, response, stream_events, suite, valid
from edit_results import report
from edit_sessions import Repo, git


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
