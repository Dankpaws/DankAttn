"""Transcript-scoped migrations, without a model or server."""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from edit_memory import migration_draft
from qwen4_chat import draft_read


def code(pattern, name="field", start=0):
    return "# adapter\n" + "".join(f"    {name}_{n} = {pattern.format(n)}\n" for n in range(start, start+5))


def pair(key, name, result, **args):
    call = dict(id=key, function=dict(name=name, arguments=args))
    return [dict(role="assistant", tool_calls=[call]), dict(role="tool", tool_call_id=key, content=result)]


def read(key, path, text):
    lines = "".join(f"{n}: {line}" for n, line in enumerate(text.splitlines(True), 1))
    return pair(key, "read", "<content>\n" + lines + "</content>", filePath=path)


OLD = "parse(row[{}], scale=1)"
NEW = "validate(clean(row[{}]))"
SOURCE = code(OLD, "value", 30)


def history(target=NEW):
    a = read("a", "first.py", code(OLD))
    b = pair("b", "write", "File updated.", filePath="first.py", content=code(target).rstrip("\n"))
    return [dict(role="user", content="Migrate both")] + a + b + read("c", "second.py", SOURCE)


def draft(messages):
    source = draft_read(messages, [], 1024)
    return migration_draft(messages, source, 1024)


class Memory(unittest.TestCase):
    def test_first_proposal(self):
        for target in (NEW, "convert(row[{}], scale=100)", "row[{}]"):
            msgs = history(target)
            original = copy.deepcopy(msgs)
            self.assertEqual(draft(msgs), (code(target, "value", 30), 5))
            self.assertEqual(msgs, original)
            self.assertEqual(draft(msgs[:3]), (code(OLD), 0))

    def test_retries_and_intervening_tests(self):
        msgs = history()
        fn = msgs[3]["tool_calls"][0]["function"]
        fn["arguments"] = json.dumps(fn["arguments"])
        msgs[3:3] = pair("retry", "write", "Invalid arguments.", filePath="first.py")
        msgs[-2:-2] = pair("test", "test", "Tests passed.")
        self.assertEqual(draft(msgs), (code(NEW, "value", 30), 5))
        msgs[-3]["content"] = "Tests failed."
        self.assertEqual(draft(msgs), (SOURCE, 0))

    def test_scope(self):
        for change in (dict(role="user"), dict(role="system"), dict(role="assistant")):
            msgs = history()
            msgs.insert(-2, change)
            self.assertEqual(draft(msgs), (SOURCE, 0))
        for path in ("first.py", "second.rs", None):
            msgs = history()
            msgs[-2]["tool_calls"][0]["function"]["arguments"]["filePath"] = path
            self.assertEqual(draft(msgs), (SOURCE, 0))
        msgs = history()
        msgs[-2:-2] = sum((pair(str(i), "test", "Tests passed.") for i in range(6)), [])
        self.assertEqual(draft(msgs), (SOURCE, 0))

    def test_chain_uses_latest_pair(self):
        msgs = history()
        last = "convert(row[{}], scale=100)"
        msgs += pair("d", "write", "Wrote file successfully.", filePath="second.py",
                     content=code(last, "value", 30))
        msgs += read("e", "third.py", code(OLD, "other", 90))
        self.assertEqual(draft(msgs), (code(last, "other", 90), 5))
        msgs[-3]["content"] = "Write failed."
        self.assertEqual(draft(msgs), (code(OLD, "other", 90), 0))

    def test_budget_and_partial_reads(self):
        msgs = history("validate_and_normalize_with_an_extra_long_name(row[{}])")
        msgs[-2:] = read("c", "second.py", SOURCE * 4)
        self.assertEqual(draft_read(msgs, [], 120), SOURCE * 4)
        self.assertEqual(migration_draft(msgs, SOURCE * 4, 120), (SOURCE * 4, 0))
        msgs = history()
        msgs[1]["tool_calls"][0]["function"]["arguments"]["offset"] = 10
        self.assertEqual(draft(msgs), (SOURCE, 0))
        msgs = history()
        msgs[-1]["content"] = msgs[-1]["content"].replace("</content>", "")
        self.assertEqual(draft(msgs), (SOURCE, 0))

    def test_bad_evidence(self):
        for content in ("Invalid arguments.", "Write failed", None, ["File updated."]):
            msgs = history()
            msgs[4]["content"] = content
            self.assertEqual(draft(msgs), (SOURCE, 0))
        for args in (None, "{", 5, "null", "x"*20000, {}, dict(filePath="first.py", content=7)):
            msgs = history()
            msgs[3]["tool_calls"][0]["function"]["arguments"] = args
            self.assertEqual(draft(msgs), (SOURCE, 0))
        msgs = history()
        msgs[4]["tool_call_id"] = "wrong"
        self.assertEqual(draft(msgs), (SOURCE, 0))
        msgs = history()
        msgs[3]["tool_calls"] *= 2
        self.assertEqual(draft(msgs), (SOURCE, 0))

    def test_ambiguous_or_partial(self):
        for text in (code(NEW).replace(NEW.format(2), OLD.format(2)),
                     code(NEW).replace("row[2]", "row[0]"), code(NEW) + "extra\n",
                     code(NEW).replace("validate", "other", 1), code(NEW)*80):
            msgs = history()
            msgs[3]["tool_calls"][0]["function"]["arguments"]["content"] = text
            self.assertEqual(draft(msgs), (SOURCE, 0))

    def test_concurrent_forks_with_identical_ids(self):
        targets = [NEW, "convert(row[{}], scale=100)", OLD] * 10
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(draft, map(history, targets)))
        for target, result in zip(targets, results):
            self.assertEqual(result, (code(target, "value", 30), 0 if target == OLD else 5))


if __name__ == "__main__":
    unittest.main()
