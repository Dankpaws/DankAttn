"""Transcript-scoped migrations, without a model or server."""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from edit_memory import Draft, migration_draft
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


def decision(messages):
    return migration_draft(messages, draft_read(messages, [], 1024), 1024)


def draft(messages):
    value = decision(messages)
    return value.text, value.lines


def chain(second, third=None):
    msgs = history()
    msgs += pair("d", "write", "File updated.", filePath="second.py", content=second)
    msgs += read("e", "third.py", code(OLD, "other", 90))
    if third is not None:
        msgs += pair("f", "write", "File updated.", filePath="third.py", content=third)
        msgs += read("g", "fourth.py", code(OLD, "final", 100))
    return msgs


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

    def test_replay_is_bounded_and_request_local(self):
        corrected = code(NEW, "value", 30)
        conflict = code("convert(row[{}], scale=100)", "value", 30)
        # Identical paths and tool IDs must not share feedback.
        transcripts = [chain(corrected), chain(conflict), chain(SOURCE)] * 8
        originals = copy.deepcopy(transcripts)
        with ThreadPoolExecutor(max_workers=4) as pool:
            states = [d.state for d in pool.map(decision, transcripts)]
        self.assertEqual(states, ["confirmed", "split", "paused"] * 8)
        self.assertEqual(transcripts, originals)
        msgs = chain(conflict)
        msgs[5:5] = [dict(role="user", content="Use the new rule from here.")]
        self.assertEqual(decision(msgs).state, "seed")
        self.assertEqual(decision(msgs).hits, 0)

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

    def test_conflict_pauses_until_confirmed(self):
        msgs = history()
        last = "convert(row[{}], scale=100)"
        msgs += pair("d", "write", "Wrote file successfully.", filePath="second.py",
                     content=code(last, "value", 30))
        msgs += read("e", "third.py", code(OLD, "other", 90))
        self.assertEqual(decision(msgs)[:5], (code(OLD, "other", 90), 0, "split", 0, 5))
        recovered = chain(code(last, "value", 30), code(last, "other", 90))
        self.assertEqual(decision(recovered), Draft(code(last, "final", 100), 5, "confirmed", 5, 0))
        alternating = chain(code(last, "value", 30), code(NEW, "other", 90))
        self.assertEqual(decision(alternating)[:5], (code(OLD, "final", 100), 0, "split", 0, 5))
        msgs[-3]["content"] = "Write failed."
        self.assertEqual(draft(msgs), (code(OLD, "other", 90), 0))

    def test_split_stops_before_disagreement(self):
        from engine_frontend import _PRED_SENTINEL
        last = "convert(row[{}], scale=100)"
        split = decision(chain(code(last, "value", 30)))
        a, b = split.alternatives
        self.assertEqual(a, code(NEW, "other", 90))
        self.assertEqual(b, code(last, "other", 90))
        pos = a.index("validate")
        tokens = split.tokens(lambda text: list(text.encode()))
        self.assertEqual(tokens, [*a[:pos].encode(), _PRED_SENTINEL, *a[pos-2:].encode(),
                                  _PRED_SENTINEL, *b[pos-2:].encode()])
        self.assertEqual(split.tokens(lambda _: [1, 2]), [1, 2])

    def test_no_split_when_ambiguous_or_over_budget(self):
        msgs = chain(code("convert(row[{}], scale=100)", "value", 30))
        # Each complete draft fits, the two together do not.
        source = code(OLD, "other", 90) * 3
        msgs[-2:] = read("e", "third.py", source)
        self.assertEqual(draft_read(msgs, [], 128), source)
        self.assertEqual(migration_draft(msgs, source, 128), Draft(source, 0, "paused", 0, 5))
        msgs[-2:] = read("e", "third.py", code("unrelated(row[{}])"))
        self.assertEqual(decision(msgs).state, "paused")
        self.assertEqual(decision(msgs).alternatives, ())

    def test_exceptions_and_reversal(self):
        output = code(NEW, "value", 30)
        one = output.replace(NEW.format(30), OLD.format(30))
        two = one.replace(NEW.format(31), "special(row[31])")
        self.assertEqual(decision(chain(one)), Draft(code(NEW, "other", 90), 5, "confirmed", 4, 1))
        self.assertEqual(decision(chain(two)), Draft(code(OLD, "other", 90), 0, "paused", 3, 2))
        reverse = chain(output, code("other(row[{}])", "other", 90))
        self.assertEqual(decision(reverse)[:5], (code(OLD, "final", 100), 0, "split", 0, 5))
        self.assertEqual(decision(chain(SOURCE)).state, "paused")
        self.assertEqual(decision(chain(output + "extra\n")).state, "empty")

    def test_only_predicted_changes_earn_credit(self):
        for n, state in ((1, "paused"), (2, "confirmed")):
            before = "# padding\n" * 100 + "".join(SOURCE.splitlines(True)[1:n+1])
            after = before.replace(OLD.format(30), NEW.format(30)).replace(OLD.format(31), NEW.format(31))
            msgs = chain(after)
            msgs[5:7] = read("c", "second.py", before)
            result = decision(msgs)
            self.assertEqual((result.state, result.hits, result.misses), (state, n, 0))

    def test_unrelated_rule_starts_independently(self):
        msgs = chain(code("encode(x{})"))
        msgs[5:7] = read("c", "second.py", code("decode(x{})"))
        msgs[-2:] = read("e", "third.py", code("decode(x{})", "b"))
        self.assertEqual(decision(msgs), Draft(code("encode(x{})", "b"), 5, "seed"))

    def test_retry_counts_as_one_file(self):
        msgs = chain(code(NEW, "value", 30))
        msgs[7:7] = pair("retry", "write", "File updated.", filePath="second.py", content=SOURCE)
        self.assertEqual(decision(msgs), Draft(code(NEW, "other", 90), 5, "confirmed", 5, 0))

    def test_budget_and_partial_reads(self):
        msgs = history("validate_and_normalize_with_an_extra_long_name(row[{}])")
        msgs[-2:] = read("c", "second.py", SOURCE * 4)
        self.assertEqual(draft_read(msgs, [], 120), SOURCE * 4)
        self.assertEqual(migration_draft(msgs, SOURCE * 4, 120), Draft(SOURCE * 4, 0, "budget"))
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
