"""CPU tests for Smart Serve, including the real wire reader and FastAPI app."""
import asyncio
import json
import math
import os
from pathlib import Path
import runpy
import struct
import subprocess
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, mock_open, patch

from fastapi.testclient import TestClient
from tokenizers import Tokenizer, decoders, models

SERVER = Path(__file__).resolve().parents[1] / "server"
sys.path.insert(0, str(SERVER))
import engine_frontend as ef
import minds_solve as solve
from minds_grammar import (
    MindsGrammarDriver, PortfolioConstraintPredicate, PredicatePrunedGrammarDriver, compile_decisions,
)


def leaf(text, count=1, lp=0, reason="stop"):
    return dict(text=text, tokens=list(text.encode()), count=count, mean_logprob=lp, finish_reason=reason)


class Consensus(unittest.TestCase):
    def test_answers(self):
        for text, fmt, expected in [
            (r"<think>\boxed{42}</think>Final answer: -1,250.00", "auto", "-1250"),
            (r"\boxed{old} then $\boxed{\frac{1}{2}}$.", "boxed", r"\frac{1}{2}"),
            (r"\boxed{7.0}", "auto", "7"),
            ("ignore 77</think>output: +1.25e-2", "number", "0.0125"),
            ("<think>42</think>blue\nANSWER: green", "auto", "green"),
            (r"Earlier [1,2] or \boxed{9}. ANSWER: −42", "auto", "-42"),
            ("Step 1: consider options.\n(B).", "auto", "B"),
            ("<think>42", "number", ""),
            ("-0.00", "number", "0"),
            ("**Answer:** (b).", "choice", "B"),
            ("Choice c", "auto", "C"),
            ("The answer is D) red", "choice", "D"),
            ('<think>{"x":7}</think>\n```json\n{"z":[1,2],"a":{"x":0}}\n```', "auto",
             '{"a":{"x":0},"z":[1,2]}'),
            ('Old {"a":0}. ANSWER: [3, 4]', "json", "[3,4]"),
            ('```json\n{"x":"Answer: 3"}\n```', "auto", '{"x":"Answer: 3"}'),
            ("ANSWER: false", "json", "false"),
            ("No number", "number", ""),
            ("No box", "boxed", ""),
            ("<think>42</think>\nPlain text", "auto", "Plain text"),
        ]:
            with self.subTest(text=text, fmt=fmt):
                self.assertEqual(solve.extract_answer(text, fmt), expected)

    def test_vote_aggregates_weights_before_ranking(self):
        leaves = [leaf("ANSWER: 7", 2, -1), leaf(r"\boxed{7.0}", 1, -2),
                  leaf("8", 5, -3), leaf("9", 10, -400), leaf("99", 100, 0, "pruned"),
                  leaf("42", 100, 0, "cancelled")]
        result = solve.weighted_vote(leaves)
        a, b, c = result["votes"]
        self.assertEqual([(v["answer"], v["count"]) for v in (a, b, c)], [("7", 3), ("8", 5), ("9", 10)])
        self.assertAlmostEqual(a["mean_logprob"], -4 / 3)
        self.assertAlmostEqual(a["weight"], 2 + math.exp(-1))
        self.assertAlmostEqual(b["weight"], 5 * math.exp(-2))
        self.assertAlmostEqual(c["weight"], 10 * math.exp(-20))
        self.assertEqual(result["raw_text"], "ANSWER: 7")
        self.assertAlmostEqual(result["confidence"], a["weight"] / sum(v["weight"] for v in (a, b, c)))
        self.assertEqual(solve.weighted_vote([], "number")["confidence"], 0)

    def test_duplicate_json_and_adaptive_paths(self):
        leaves = [leaf('{"b":2,"a":1}'), leaf('{"a":1, "b":2}', 2)]
        self.assertEqual(solve.weighted_vote(leaves)["votes"][0]["count"], 3)
        fast = solve.adaptive([leaf("ANSWER: B", 16)], dict(early_exited=1, root_top1_prob=.98))
        self.assertEqual((fast["answer"], fast["confidence"], fast["votes"]), ("B", .98, []))
        self.assertEqual(solve.adaptive(leaves, dict(early_exited=0)), solve.weighted_vote(leaves))

    def test_exact_json_voting(self):
        first = '{"n":1.00000000000000000000000000001}'
        second = '{"n":1.00000000000000000000000000002}'
        leaves = [leaf(first), leaf(second, 2), leaf("Answer: " + first[:-1] + "0}", 3)]
        for fmt in ("json", "auto"):
            result = solve.weighted_vote(leaves, fmt)
            self.assertEqual([(v["answer"], v["count"]) for v in result["votes"]], [(first, 4), (second, 2)])
        self.assertEqual(solve.extract_answer('{"x":1e400}', "json"), '{"x":1E+400}')
        self.assertEqual(solve.extract_answer('{"x":NaN}', "json"), "")
        self.assertEqual(solve.extract_answer("[1.230,1.23e0,123e-2,-0.0]", "json"), "[1.23,1.23,1.23,0]")
        for raw in ['"Answer: 3"', '{"s":"<think>literal</think>"}']:
            self.assertEqual(solve.extract_answer(raw, "json"), raw)
            self.assertEqual(solve.extract_answer("```json\n" + raw + "\n```", "json"), raw)


class Verification(unittest.TestCase):
    def test_unique_code_in_rank_order_and_real_assertions(self):
        wrong = "def add(a, b): return a - b"
        right = "def add(a, b): return a + b"
        other = "def add(a, b): return sum([a, b])"
        candidates = [leaf(other, 3, -2), leaf(wrong, 4), leaf(right, 1, -1),
                      leaf(f"<think>bad</think>\n```python\n{right}\n```", 2, -.1)]
        with patch.object(subprocess, "run", wraps=subprocess.run) as run:
            result = solve.verify_code(candidates, "assert add(3, 4) == 7")
        self.assertEqual([json.loads(c.kwargs["input"])[0] for c in run.call_args_list], [wrong, right, other])
        self.assertEqual(run.call_args.args[0][:3], [sys.executable, "-I", "-c"])
        self.assertEqual(run.call_args.kwargs["timeout"], 2)
        self.assertEqual((result["answer"], result["verified"]), (right, True))
        self.assertEqual((result["candidates_tested"], result["candidates_passed"]), (3, 2))

    def test_timeout_syntax_error_and_early_exit_fail(self):
        bad = [leaf("while True: pass"), leaf("def x("), leaf("raise SystemExit(0)")]
        result = solve.verify_code(bad, "assert False", timeout_s=.3)
        self.assertFalse(result["verified"])
        self.assertEqual((result["answer"], result["candidates_tested"], result["candidates_passed"]), ("", 3, 0))

    def test_verifier_environment_and_file_access(self):
        result = solve.verify_code([leaf("from __future__ import annotations\nimport os, math\nx = math.factorial(5)")],
                                   "assert x == 120 and 'PATH' not in os.environ")
        self.assertTrue(result["verified"])
        self.assertFalse(solve.verify_code([leaf("open('/etc/hosts')")], "assert True")["verified"])


class CodeVote(unittest.TestCase):
    def test_unique_scripts_preserve_leaf_counts_and_weights(self):
        code = "print('ANSWER: 0')\nprint('  42  ')\nprint('   ')"
        winner = f"<think>guess 9</think>\n```python\n{code}\n```"
        leaves = [leaf(code, 1, -.5), leaf(winner, 2, -.75), leaf("print(7 * 6)", 1, -2.5),
                  leaf("print(41)", 5, -2), leaf("print(0)", 10, reason="pruned"),
                  leaf("print(1)", 10, reason="cancelled"), dict(leaf("print(2)", 10), complete=False)]
        with patch.object(subprocess, "run", wraps=subprocess.run) as run:
            result = solve.code_vote(leaves, timeout_s=1.5)
        self.assertEqual(run.call_count, 3)
        for call in run.call_args_list:
            self.assertEqual(call.args[0][:3], [sys.executable, "-I", "-c"])
            self.assertEqual(call.kwargs["timeout"], 1.5)
        self.assertEqual((result["candidates_tested"], result["candidates_passed"]), (3, 3))
        self.assertTrue(result["verified"])
        self.assertEqual((result["answer"], result["raw_text"]), ("42", winner))
        self.assertEqual(result["majority_answer"], "41")
        good, bad = result["votes"]
        self.assertEqual([(v["answer"], v["count"]) for v in (good, bad)], [("42", 4), ("41", 5)])
        self.assertEqual(result["top_candidates"], [dict(good, code=code, raw_text=winner),
                                                    dict(bad, code="print(41)", raw_text="print(41)")])
        self.assertAlmostEqual(good["weight"], 1 + 2 * math.exp(-.25) + math.exp(-2))
        self.assertAlmostEqual(good["mean_logprob"], -4.5 / 4)
        self.assertAlmostEqual(bad["weight"], 5 * math.exp(-1.5))
        self.assertAlmostEqual(result["confidence"], good["weight"] / (good["weight"] + bad["weight"]))

    def test_shortlist_keeps_high_logprob_outlier_and_all_votes(self):
        leaves = [leaf(f"print({i})", 4, -.5) for i in range(6, 2, -1)]
        leaves.extend([leaf("print(2)", 4, -.1), leaf("print(1)", 4, -.1), leaf("print(7)")])
        result = solve.code_vote(leaves)
        self.assertEqual(result["majority_answer"], "1")
        self.assertEqual([v["answer"] for v in result["votes"]], list("1234567"))
        self.assertEqual([v["answer"] for v in result["top_candidates"]], list("123457"))
        with self.assertRaises(ValueError):
            solve.code_vote([], judge_top_k=0)

    def test_failed_scripts_do_not_vote(self):
        crash = "print(99, flush=True)\nraise RuntimeError"
        slow = "import time\nprint(99, flush=True)\ntime.sleep(3)"
        leaves = [leaf(crash), leaf(f"```py\n{crash}\n```"), leaf(slow),
                  leaf("pass"), leaf("print('   ')"), leaf("print(open('/etc/hosts').read())")]
        with patch.object(subprocess, "run", wraps=subprocess.run) as run:
            result = solve.code_vote(leaves, timeout_s=.5)
        self.assertEqual(run.call_count, 5)
        self.assertEqual((result["candidates_tested"], result["candidates_passed"]), (5, 0))
        self.assertFalse(result["verified"])
        self.assertEqual((result["answer"], result["raw_text"], result["confidence"], result["votes"]),
                         ("", "", 0, []))
        self.assertEqual((result["majority_answer"], result["top_candidates"]), ("", []))

    def test_verbose_stdout_and_exit_status(self):
        # Write more than a pipe buffer before the answer, then exit normally.
        source = "print('x' * 1200000)\nprint('  Route 42  ')\nraise SystemExit(0)"
        failed = "print(7, flush=True)\nraise SystemExit(125)"
        oversized = "print(7)\nprint('x' * 1200000)"
        result = solve.code_vote([leaf(source), leaf(failed, 5), leaf(oversized, 5)])
        self.assertEqual((result["answer"], result["candidates_passed"]), ("Route 42", 2))
        self.assertEqual(result["votes"][0]["count"], 1)


class Feasibility(unittest.TestCase):
    def test_budget_conflicts_dependencies_and_bound(self):
        spec = dict(costs=[2, 3, 1, 1], values=[5, 6, -4, 5], budget=4)
        predicate = PortfolioConstraintPredicate(spec)
        self.assertFalse(predicate("11"))
        self.assertTrue(predicate([1, 0, 0]))
        self.assertIsNone(predicate.score("100"))
        self.assertEqual(predicate.score("1001"), 10)
        self.assertEqual(predicate.score("0000"), 0)
        predicate = PortfolioConstraintPredicate(dict(spec, budget=10, conflicts=[[0, 1]],
                                                       requires=[[2, 0], [1, 3]]))
        self.assertFalse(predicate("11"))
        self.assertFalse(predicate("001"))
        self.assertTrue(predicate("010"))
        self.assertFalse(predicate("0100"))
        self.assertEqual(predicate.score("0101"), 11)
        bound = PortfolioConstraintPredicate(spec, lower_bound=5)
        self.assertFalse(bound("00"))
        self.assertTrue(bound("10"))
        self.assertEqual(bound.score("1001"), 10)

    def test_frontier_forced_spans_and_multitoken_choices(self):
        grammar = compile_decisions(2, [[8, 0], [8, 1]], prefix=[77], suffix=[22])
        driver = PredicatePrunedGrammarDriver(grammar, lambda bits: bits != "1")
        self.assertEqual(driver.decide([(3, 0, 0, 0)]), [(3, 1, [77], [8])])
        self.assertEqual(driver.decide([(4, 3, 2, 8)]), [(4, 1, [], [0, 1])])
        self.assertEqual(driver.decide([(5, 4, 3, 1), (6, 4, 3, 0)]), [(5, 2, [], []), (6, 1, [], [8])])
        driver.decide([(7, 6, 4, 8)])
        self.assertEqual(driver.decide([(8, 7, 5, 1)]), [(8, 2, [22], [])])
        self.assertEqual(driver.pruned_prefixes, {"1"})
        self.assertEqual(driver.completed_bits([77, 8, 0, 8, 1, 22]), "01")
        self.assertIsNone(driver.completed_bits([77, 8, 0, 8, 1]))
        with self.assertRaises(ValueError):
            driver.decide([(9, 5, 4, 8)])

    def test_prune_root_or_token_prefix(self):
        grammar = compile_decisions(2, [25, 26, 27], prefix=[10])
        driver = PredicatePrunedGrammarDriver(grammar, lambda ids: 26 not in ids)
        driver.decide([(0, 0, 0, 0)])
        self.assertEqual(driver.decide([(1, 0, 2, 26), (2, 0, 2, 27)]),
                         [(1, 2, [], []), (2, 1, [], [25, 26, 27])])
        driver = PredicatePrunedGrammarDriver(grammar, lambda _: False)
        self.assertEqual(driver.decide([(0, 0, 0, 0)]), [(0, 2, [], [])])

    def test_generic_grammar_scores_only_completed_leaves(self):
        driver = MindsGrammarDriver(compile_decisions(2, [65, 66, 67]))
        result = solve.constrained_search([leaf("AC", 5, -2), leaf("BB", 1, -.5), leaf("B"), leaf("DD")], driver)
        self.assertEqual((result["answer"], result["score"], result["candidates_tested"]), ("BB", -.5, 2))
        self.assertFalse(solve.constrained_search([leaf("A")], driver)["verified"])


class Protocol(unittest.IsolatedAsyncioTestCase):
    async def test_v2_round_trip(self):
        # A separate wire peer checks OPUS before releasing any response frames.
        peer = """
import struct, sys
def read(layout):
    fmt = struct.Struct('<' + layout)
    return fmt.unpack(sys.stdin.buffer.read(fmt.size))
def send(layout, *values):
    sys.stdout.buffer.write(struct.pack('<' + layout, *values))
send('II', 0, 0xfffffffd)
magic, rid, n, prompt, limit, flags, stops, temp, p, k, seed = read('4s6IffIQ')
assert (magic, n, prompt, limit, flags, stops, seed) == (b'OPUS', 1, 77, 4, 0x4000, 0, 5)
assert read('7IfI2Q') == (48, 2, 2, 10, 4, 2, 2, .75, 2, 5, 7)
send('3I7If', rid, 0xfffffff5, 32, 91, 0, 2, 65, 66, 1, 0, -1.5)
send('3I6If', rid, 0xfffffff5, 28, 13, 3, 1, 67, 1, 1, -2.)
send('3I2I3Q4I5f2f2I', rid, 0xfffffff4, 84, 2, 2, 3, 2, 0, 2, 2, 1, 2, 1, 2, 0, 0, 3, .5, .625, 1, 0)
send('2I6I2f', rid, 0xffffffff, 0, 1, 3, 0, 0, 0, 1, 3)
sys.stdin.buffer.read()
"""
        command = [sys.executable, "-u", "-c", peer]
        with patch.object(ef.EngineProc, "_supervise", lambda self: None):
            engine = ef.EngineProc(command)
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            engine.engine = proc
            reader = threading.Thread(target=engine._demux, args=(proc,), daemon=True)
            reader.start()
            try:
                engine.ensure_awake(5)
                result = await asyncio.wait_for(engine.run_minds(
                    [77], [5, 7], max_new=4, pool_slots=10, batch_width=4, prune_beam=2,
                    prune_mode="mean_logprob", confidence_threshold=.75), timeout=5)
            finally:
                proc.stdin.close()
                reader.join(timeout=5)
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(result["seed_to_leaf"], [91, 13])
        a, b = result["leaves"]
        self.assertEqual((a["sum_logprob"], a["mean_logprob"]), (-1.5, -.75))
        self.assertEqual((b["finish_reason"], b["mean_logprob"]), ("pruned", -2))
        stats = result["stats"]
        self.assertEqual((stats["root_entropy"], stats["root_top1_prob"], stats["pruned_branches"],
                          stats["early_exited"]), (.5, .625, 1, 0))

    def test_optional_fields_and_validation(self):
        for mode, name in enumerate(("multiplicity", "logprob", "mean_logprob")):
            packet = ef.pack_minds_request(1, [2], [3], prune_mode=name)
            self.assertEqual(struct.unpack_from("<7IfIQ", packet, 48), (40, 2, 2, 0, 0, 0, mode, 0., 1, 3))
        packet = ef.pack_minds_request(1, [2], [3], confidence_threshold=0)
        self.assertEqual(struct.unpack_from("<I", packet, 52), (2,))
        for invalid in (dict(prune_mode=-1), dict(prune_mode=True), dict(confidence_threshold=1.01),
                        dict(prune_mode="random"), dict(confidence_threshold=float("nan"))):
            with self.assertRaises(ValueError):
                ef.pack_minds_request(1, [2], [3], **invalid)
        base = struct.pack("<5I", 0, 0, 0, 1, 0)
        _, v1 = ef._unpack_tree(ef.RESP_TREE_LEAF, base)
        self.assertEqual((v1["sum_logprob"], v1["mean_logprob"]), (0, 0))
        _, v2 = ef._unpack_tree(ef.RESP_TREE_LEAF, base + struct.pack("<ff", -1, 42))
        self.assertEqual((v2["sum_logprob"], v2["mean_logprob"]), (-1, -1))
        with self.assertRaises(ValueError):
            ef._unpack_tree(ef.RESP_TREE_LEAF, base + struct.pack("<f", float("nan")))

    async def test_dropped_branches_and_single_trajectory(self):
        with patch.object(ef.EngineProc, "_supervise", lambda self: None):
            engine = ef.EngineProc([])

        async def submit(*args, **kwargs):
            cb = args[-1]
            cb(("tree_leaf", dict(leaf_id=13, seed_indices=[0], tokens=[65], finish_reason="stop")))
            cb(("tree_stats", stats))
            cb({})
            return 5

        engine.submit_async = submit
        for stats, expected in [
            (dict(num_seeds=3, pruned_branches=2, early_exited=0), [13, None, None]),
            (dict(num_seeds=1, pruned_branches=0, early_exited=1), [13, 13, 13]),
        ]:
            result = await engine.run_minds([1], [2, 3, 4], confidence_threshold=.92)
            self.assertEqual(result["seed_to_leaf"], expected)


class Endpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Keep the real CLI routes, middleware, template rendering and tokenizer.
        server = str(SERVER / "dankattn_server.py")
        tok = Tokenizer(models.BPE({chr(t): t for t in range(128)}, []))
        tok.decoder = decoders.Fuse()
        tok.add_special_tokens(["<|im_end|>", "<|endoftext|>", "</think>"])

        async def submit(ids, limit, spec, temp, p, k, seed, cb, **kwargs):
            cb(88)
            cb(dict(generated=1, prompt=len(ids), reused=0, wall_ms=3, prefill_ms=1))
            return 7

        cls.engine = SimpleNamespace(run_minds=AsyncMock(), submit_async=AsyncMock(side_effect=submit),
                                     metered=lambda cb: cb)
        with patch.object(sys, "argv", [server, "--pack", ".", "--model-id", "test"]), \
             patch("tokenizers.Tokenizer") as factory, patch.object(ef, "EngineProc", return_value=cls.engine), \
             patch("builtins.open", mock_open(read_data="chat:{{ messages[-1].content }}")):
            factory.from_file.return_value = tok
            cls.module = runpy.run_path(server)
        cls.client = TestClient(cls.module["app"], base_url="http://localhost")
        cls.addClassCleanup(cls.client.close)

    def setUp(self):
        allow = patch.dict(os.environ, DANKATTN_MINDS_ALLOW_CODE="1")
        allow.start()
        self.addCleanup(allow.stop)
        self.run_minds = self.engine.run_minds
        self.run_minds.reset_mock(side_effect=True)
        self.engine.submit_async.reset_mock()
        self.chat = dict(messages=[dict(role="user", content="hi")])

    @staticmethod
    def tree(*outputs, **stats):
        leaves, mapping = [], []
        for i, output in enumerate(outputs):
            count = output["count"]
            lid = 10 + i
            leaves.append(dict(leaf_id=lid, tokens=output["tokens"], finish_reason=output["finish_reason"],
                               seed_indices=list(range(len(mapping), len(mapping) + count)),
                               sum_logprob=output["mean_logprob"] * len(output["tokens"])))
            mapping.extend([lid] * count)
        return dict(leaves=leaves, seed_to_leaf=mapping,
                    stats=dict(num_seeds=len(mapping), independent_evals=12, wall_ms=3, **stats))

    def post(self, body, url="/v1/minds/solve"):
        response = self.client.post(url, json=body)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_execution_requires_operator_opt_in(self):
        with patch.dict(os.environ, {}, clear=True):
            for strategy in ("verify_code", "code_vote", "code_judge"):
                response = self.client.post("/v1/minds/solve", json=dict(prompt="?", strategy=strategy, test_code="assert True"))
                self.assertEqual(response.status_code, 400)
                self.assertIn("disabled", response.text)
            response = self.client.post("/v1/chat/completions", json=dict(self.chat, minds={"strategy": "code_vote"}))
            self.assertEqual(response.status_code, 400)
        self.run_minds.assert_not_called()

    def test_weighted_vote_and_request_parameters(self):
        winner = leaf(r"\boxed{17}", 2, -.25)
        winner["tokens"].append(128)
        self.run_minds.return_value = self.tree(winner, leaf("ANSWER: 99", 4, -3), root_entropy=.8)
        data = self.post(dict(prompt="?", n=6, seed=42, strategy="weighted_vote",
                              max_tokens=32, pool_slots=128, batch_width=4, prune_beam=2, prune_mode="logprob"))
        self.assertEqual((data["answer"], data["raw_text"]), ("17", r"\boxed{17}"))
        self.assertEqual(data["minds_stats"]["root_entropy"], .8)
        self.assertEqual(self.run_minds.await_args.args, ([63], list(range(42, 48))))
        kw = self.run_minds.await_args.kwargs
        self.assertEqual((kw["prune_beam"], kw["prune_mode"], kw["confidence_threshold"]), (2, 1, 0.))
        self.assertEqual((kw["pool_slots"], kw["batch_width"], kw["max_new"]), (128, 4, 32))

    def test_verify_code(self):
        code = "def triple(x): return 3*x"
        self.run_minds.return_value = self.tree(leaf("def triple(x): return x", 3), leaf(f"```python\n{code}\n```"))
        result = self.post(dict(**self.chat, n=4, strategy="verify_code", test_code="assert triple(4) == 12"))
        self.assertTrue(result["verified"])
        self.assertEqual((result["answer"], result["candidates_tested"], result["candidates_passed"]), (code, 2, 1))

    def test_code_vote_combines_two_solutions_against_one_bug(self):
        self.run_minds.return_value = self.tree(leaf("print(6 * 7 - 1)", lp=-.1), leaf("print(6 * 7)", lp=-.2),
                                                leaf("print(sum([7] * 6))", lp=-.3), leaf("1 / 0"))
        result = self.post(dict(prompt="6 * 7?", n=4, strategy="code_vote"))
        self.run_minds.assert_awaited_once()
        self.assertEqual(len(self.run_minds.await_args.args[1]), 4)
        self.assertEqual((result["strategy"], result["answer"], result["raw_text"]),
                         ("code_vote", "42", "print(6 * 7)"))
        self.assertEqual((result["verified"], result["candidates_tested"], result["candidates_passed"]),
                         (True, 4, 3))
        self.assertEqual([(v["answer"], v["count"]) for v in result["votes"]], [("42", 2), ("41", 1)])
        self.assertAlmostEqual(result["votes"][1]["weight"], 1)
        self.assertEqual(result["minds_stats"]["num_seeds"], 4)
        self.assertIn("tree_summary", result)

    def test_code_vote_chat_opt_in_and_answer_format(self):
        self.run_minds.return_value = self.tree(leaf("print('b) blue')"), leaf("print('unknown')"))
        data = self.post(dict(**self.chat, minds=dict(strategy="code_vote", n=2, answer_format="choice")),
                         "/v1/chat/completions")
        self.assertEqual(data["choices"][0]["message"]["content"], "B")
        meta = data["minds_meta"]
        self.assertEqual((meta["strategy"], meta["confidence"], meta["candidates_passed"]), ("code_vote", 1, 2))
        self.assertEqual([v["answer"] for v in meta["votes"]], ["B"])
        self.assertNotIn("raw_text", meta)
        self.engine.submit_async.assert_not_awaited()

    def test_code_judge_skips_review_for_one_distinct_answer(self):
        self.run_minds.return_value = self.tree(leaf("print(6 * 7)", 15), leaf("print(42)"))
        result = self.post(dict(prompt="6 * 7?", strategy="code_judge"))
        self.run_minds.assert_awaited_once()
        self.assertEqual((result["strategy"], result["answer"], result["confidence"]), ("code_judge", "42", 1))
        self.assertEqual((result["stage1_majority_answer"], result["stage1_weighted_answer"]), ("42", "42"))
        self.assertEqual((result["judge_ms"], result["judge_wall_ms"], result["judge_votes"]), (0., 0., []))
        self.assertEqual(result["minds_stats"]["judge_num_seeds"], 0)

    def test_code_judge_skips_review_when_no_scripts_succeed(self):
        self.run_minds.return_value = self.tree(leaf("1 / 0", 16))
        result = self.post(dict(prompt="?", strategy="code_judge"))
        self.run_minds.assert_awaited_once()
        self.assertFalse(result["verified"])
        self.assertEqual((result["answer"], result["confidence"], result["votes"]), ("", 0, []))
        self.assertEqual((result["judge_wall_ms"], result["judge_votes"]), (0., []))

    def test_code_judge_overturns_zero_and_preserves_stage_one(self):
        problem = "Find the sum of sixteen tens."
        buggy = "print(sum(10 for _ in range(16, 0)))"
        correct = "terms = [10] * 16\nprint(sum(terms))"
        raw = f"<think>private</think>\n```python\n{correct}\n```"
        first = self.tree(leaf(buggy, 16), leaf(raw, 1, -.5), shared_evals=50)
        rejected = self.tree(leaf("The range is empty. The sum stays zero.\nB) BUGGY", 16), shared_evals=2)
        decision = leaf("There are sixteen terms. The answer is 160.\nA) CORRECT", 16)
        decision["tokens"].append(128)  # <|im_end|>
        accepted = self.tree(decision, shared_evals=5)
        accepted["stats"]["wall_ms"] = 198
        self.run_minds.side_effect = [first, rejected, accepted]
        result = self.post(dict(prompt=problem, strategy="code_judge", n=17))
        stage1, audit_zero, audit_160 = self.run_minds.await_args_list
        self.assertEqual(stage1.args[0], list(problem.encode()))
        self.assertEqual(len(stage1.args[1]), 17)
        for judge, code, answer, other in [(audit_zero, buggy, "0", correct), (audit_160, correct, "160", buggy)]:
            review = bytes(judge.args[0]).decode()
            self.assertTrue(review.startswith(f"chat:You are a strict mathematical code auditor.\n\nProblem:\n{problem}"))
            self.assertIn(f"Candidate Python script:\n```python\n{code}\n```\nExecuted stdout output: {answer}\n", review)
            self.assertIn("Write a brief 2-sentence audit", review)
            self.assertTrue(review.endswith("A) CORRECT\nor\nB) BUGGY"))
            self.assertNotIn(other, review)
            self.assertNotIn("votes", review.lower())
            self.assertNotIn("private", review)
            self.assertEqual(len(judge.args[1]), 16)
            kw = judge.kwargs
            self.assertEqual((kw["temp"], kw["top_p"], kw["max_new"]), (.6, .95, 180))
            self.assertEqual(kw["confidence_threshold"], 0.)  # v2 logprobs without early exit
            self.assertIsNone(kw["grammar_driver"])
        self.assertEqual((result["strategy"], result["answer"], result["raw_text"]), ("code_judge", "160", raw))
        self.assertEqual((result["verified"], result["confidence"]), (True, 1))
        self.assertEqual((result["judge_ms"], result["judge_wall_ms"]), (201, 201))
        self.assertEqual((result["stage1_majority_answer"], result["stage1_weighted_answer"]), ("0", "0"))
        self.assertEqual([(v["answer"], v["count"]) for v in result["votes"]], [("0", 16), ("160", 1)])
        self.assertEqual(result["votes"][0]["weight"], 16)
        self.assertAlmostEqual(result["votes"][1]["weight"], math.exp(-.5))
        self.assertEqual([c["code"] for c in result["top_candidates"]], [buggy, correct])
        winner, loser = result["judge_votes"]
        self.assertEqual((winner["answer"], winner["pass_rate"]), ("160", 1.))
        self.assertAlmostEqual(winner["combo"], math.exp(-.5) * 1.02)
        self.assertEqual((loser["answer"], loser["pass_rate"], loser["combo"]), ("0", 0., .32))
        self.assertEqual((result["candidates_tested"], result["candidates_passed"]), (2, 2))
        self.assertEqual(result["minds_stats"], dict(first["stats"], judge_wall_ms=201,
                                                     judge_shared_evals=7, judge_num_seeds=16))
        self.assertIn("tree_summary", result)

    def test_code_judge_keeps_consensus_when_both_scripts_pass(self):
        self.run_minds.side_effect = [
            self.tree(leaf("print(7186)", 28), leaf("print(590)")),
            self.tree(leaf("A) CORRECT", 16)),
            self.tree(leaf("A) CORRECT", 16)),
        ]
        result = self.post(dict(prompt="Find the sum.", strategy="code_judge", n=29))
        self.assertEqual((result["answer"], result["raw_text"], result["confidence"]), ("7186", "print(7186)", 1))
        self.assertEqual([(v["answer"], v["count"], v["pass_rate"], v["combo"]) for v in result["judge_votes"]],
                         [("7186", 28, 1., 28 * 1.02), ("590", 1, 1., 1.02)])

    def test_code_judge_only_counts_valid_verdicts_and_breaks_combo_tie_by_pass_rate(self):
        self.run_minds.side_effect = [
            self.tree(leaf("print(0)", 51), leaf("print(42)")),
            self.tree(leaf("A", 4, reason="cancelled"), leaf("A", 4, reason="pruned"),
                      leaf("C) Unknown", 4), leaf("No verdict", 4)),
            self.tree(leaf("A) CORRECT"), leaf("C) Unknown", 15)),
        ]
        result = self.post(dict(prompt=list(b"6 * 7?"), strategy="code_judge", n=52))
        self.assertEqual(result["answer"], "42")
        self.assertEqual([(v["answer"], v["pass_rate"], v["combo"]) for v in result["judge_votes"]],
                         [("42", 1., 1.02), ("0", 0., 1.02)])

    def test_code_judge_chat_weights_critic_votes_on_shortlist(self):
        self.run_minds.side_effect = [
            self.tree(leaf("print(160)", reason="pruned"), leaf("print(0)", 4, -1.2),
                      leaf("print(99)", 2, -.2), leaf("print(160)")),
            self.tree(leaf("A) CORRECT", 3, -2), leaf("B) BUGGY")),
            self.tree(leaf("B) BUGGY", 3, -2), leaf("A) CORRECT")),
        ]
        options = dict(strategy="code_judge", n=8, judge_top_k=2, judge_n=4, judge_temperature=.25,
                       answer_format="number")
        messages = [dict(role="user", content=[dict(type="text", text="Compute 8 * 20.")])]
        data = self.post(dict(messages=messages, minds=options), "/v1/chat/completions")
        _, audit_99, audit_160 = self.run_minds.await_args_list
        for judge, code in [(audit_99, "print(99)"), (audit_160, "print(160)")]:
            self.assertEqual((len(judge.args[1]), judge.kwargs["temp"]), (4, .25))
            review = bytes(judge.args[0]).decode()
            self.assertIn("Compute 8 * 20.", review)
            self.assertIn(code, review)
            self.assertNotIn("print(0)", review)
        self.assertEqual(data["choices"][0]["message"]["content"], "160")
        self.assertEqual(data["choices"][0]["finish_reason"], "stop")
        meta = data["minds_meta"]
        self.assertEqual((meta["stage1_majority_answer"], meta["stage1_weighted_answer"]), ("0", "99"))
        self.assertEqual([v["answer"] for v in meta["votes"]], ["99", "0", "160"])
        self.assertEqual([(v["choice"], v["answer"]) for v in meta["judge_votes"]], [("2", "160"), ("1", "99")])
        rate = 1 / (1 + 3 * math.exp(-2))
        self.assertAlmostEqual(meta["confidence"], rate)
        self.assertAlmostEqual(meta["judge_votes"][0]["pass_rate"], rate)
        self.assertAlmostEqual(meta["judge_votes"][1]["pass_rate"], 1 - rate)
        self.assertEqual(meta["minds_stats"]["judge_num_seeds"], 4)
        self.engine.submit_async.assert_not_awaited()

    def test_short_beam_prefixes_do_not_vote(self):
        self.run_minds.return_value = self.tree(leaf("9", 4, reason="length"), leaf("42", 1, reason="length"))
        result = self.post(dict(prompt="?", n=5, max_tokens=2, prune_beam=1))
        self.assertEqual((result["answer"], result["confidence"], result["finish_reason"]), ("42", 1, "length"))

    def test_constrained_search_live_predicate_and_terminal_recheck(self):
        async def walk(ids, seeds, *, grammar_driver, **kwargs):
            driver = grammar_driver
            self.assertIsInstance(driver, PredicatePrunedGrammarDriver)
            self.assertEqual(driver.decide([(1, 0, 0, 0)]), [(1, 1, [91], [48, 49])])
            driver.decide([(2, 1, 2, 49)])
            self.assertEqual(driver.decide([(3, 2, 3, 49), (4, 2, 3, 48)]),
                             [(3, 2, [], []), (4, 1, [], [48, 49])])
            self.assertEqual(driver.decide([(5, 4, 4, 49)]), [(5, 2, [93], [])])
            return self.tree(leaf("[11", 2), leaf("[101]", 1, -3), leaf("[010]", 4),
                             leaf("[111]"), leaf("[101", reason="length"), pruned_branches=1)

        self.run_minds.side_effect = walk
        result = self.post(dict(prompt="?", n=9, strategy="constrained_search",
                                decision_spec=dict(steps=3, prefix="[", suffix="]"),
                                constraints=dict(costs=[3, 4, 1], values=[8, 9, 5], budget=4)))
        self.assertTrue(result["verified"])
        self.assertEqual((result["answer"], result["score"], result["cost"]), ("101", 13, 4))
        self.assertEqual((result["raw_text"], result["candidates_tested"], result["candidates_passed"]),
                         ("[101]", 3, 2))
        tree = result["tree_summary"]
        self.assertEqual(tree["pruned_prefixes"], ["11"])
        self.assertEqual(tree["nodes"][0]["count"], 9)
        self.assertEqual([row["feasible"] for row in tree["leaves"]], [False, True, True, False, False])
        self.assertTrue(tree["nodes"][tree["leaves"][0]["node_id"]]["pruned"])
        self.assertTrue(tree["nodes"][tree["leaves"][1]["node_id"]]["winner"])

    def test_fractional_portfolio_constraints_on_the_wire(self):
        self.run_minds.return_value = self.tree(leaf("10"), leaf("01"))
        result = self.post(dict(prompt="?", n=2, strategy="constrained_search", decision_spec=dict(steps=2),
                                constraints=dict(costs=[0.75, 1], values=[2.5, 2], lower_bound=2.25, budget=1)))
        self.assertEqual((result["answer"], result["score"], result["cost"]), ("10", 2.5, 0.75))
        self.run_minds.return_value = self.tree(leaf("111"), leaf("110"))
        result = self.post(dict(prompt="?", n=2, strategy="constrained_search", decision_spec=dict(steps=3),
                                constraints=dict(costs=[.56, .33, .11], values=[.1, .2, .3],
                                                 lower_bound=.3, budget=1)))
        self.assertEqual((result["answer"], result["score"], result["cost"]), ("111", .6, 1.0))
        self.assertEqual(result["candidates_passed"], 1)

    def test_portfolio_rank_precedes_rounding_for_display(self):
        self.run_minds.return_value = self.tree(leaf("100", 2), leaf("010"), leaf("001"))
        body = (b'{"prompt":"?","n":4,"strategy":"constrained_search","decision_spec":{"steps":3},'
                b'"constraints":{"costs":[1,1,1.00000000000000001],"values":[1,1.00000000000000001,2],"budget":1}}')
        r = self.client.post("/v1/minds/solve", content=body, headers={"Content-Type": "application/json"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual((r.json()["answer"], r.json()["candidates_passed"]), ("010", 2))

    def test_adaptive_fast_and_full(self):
        self.run_minds.return_value = self.tree(leaf("ANSWER: C", 16), early_exited=1, root_top1_prob=.97)
        result = self.post(dict(**self.chat, strategy="adaptive"))
        self.assertEqual((result["answer"], result["confidence"]), ("C", .97))
        self.assertEqual(self.run_minds.await_args.kwargs["confidence_threshold"], .92)
        self.assertEqual(len(self.run_minds.await_args.args[1]), 16)
        self.run_minds.return_value = self.tree(leaf("C", 1), leaf("A", 3), early_exited=0)
        result = self.post(dict(prompt="?", strategy="adaptive", n=4, confidence_threshold=.8))
        self.assertEqual((result["answer"], result["confidence"]), ("A", .75))
        self.assertEqual(self.run_minds.await_args.kwargs["confidence_threshold"], .8)
        self.assertEqual(self.run_minds.await_count, 2)

    def test_chat_opt_in_and_ordinary_chat(self):
        url = "/v1/chat/completions"
        self.run_minds.return_value = self.tree(leaf("ANSWER: 42", 2), leaf("77"))
        data = self.post(dict(**self.chat, seed=4, max_completion_tokens=9, temperature=.3,
                              minds=dict(strategy="weighted_vote", n=3, answer_format="number")), url)
        self.assertEqual((data["object"], data["model"]), ("chat.completion", "test"))
        self.assertEqual(data["choices"], [dict(index=0, message=dict(role="assistant", content="42"),
                                                finish_reason="stop")])
        self.assertEqual(data["minds_meta"]["confidence"], 2/3)
        self.assertEqual(data["usage"], dict(prompt_tokens=7, completion_tokens=12, total_tokens=19))
        self.assertEqual(self.run_minds.await_args.args, (list(b"chat:hi"), [4, 5, 6]))
        self.assertEqual(self.run_minds.await_args.kwargs["max_new"], 9)
        self.engine.submit_async.assert_not_awaited()
        ordinary = self.post(self.chat, url)
        self.assertNotIn("minds_meta", ordinary)
        self.assertEqual(ordinary["choices"][0]["message"]["content"], "X")
        self.engine.submit_async.assert_awaited_once()
        self.run_minds.assert_awaited_once()

    def test_adaptive_chat_fast_path(self):
        self.run_minds.return_value = self.tree(leaf("<think>9</think>ANSWER: 3", 2),
                                                 early_exited=1, root_top1_prob=.96)
        data = self.post(dict(**self.chat, minds=dict(strategy="adaptive", n=2)), "/v1/chat/completions")
        self.assertEqual(data["choices"][0]["message"]["content"], "3")
        self.assertEqual(data["minds_meta"]["minds_stats"]["early_exited"], 1)
        self.assertNotIn("raw_text", data["minds_meta"])
        self.assertEqual(self.run_minds.await_args.kwargs["confidence_threshold"], .92)

    def test_invalid_options_rejected_before_submitting(self):
        for invalid in (dict(strategy="unknown"), dict(strategy="verify_code"),
                        dict(strategy="verify_code", test_code="assert True", timeout_s=0),
                        dict(strategy="code_vote", timeout_s=0),
                        dict(strategy="code_judge", timeout_s=0), dict(strategy="code_vote", judge_top_k=0),
                        dict(strategy="code_judge", judge_n=1025), dict(strategy="code_judge", judge_temperature=-1),
                        dict(strategy="constrained_search"), dict(answer_format="html"), dict(prune_mode="bad"),
                        dict(confidence_threshold=1.1), dict(stream=True), dict(constraints={}),
                        dict(strategy="constrained_search", decision_spec=dict(steps=1),
                             constraints=dict(costs=[1, 2], values=[3, 4], budget=1)),
                        dict(strategy="constrained_search", decision_spec=dict(steps=2),
                             constraints=dict(costs=[0, 0], values=[1e308, 1e308], budget=1)),
                        dict(strategy="constrained_search", decision_spec=dict(steps=1),
                             constraints=dict(costs=[1], values=[2], budget=1, requires=[[0, 3]]))):
            with self.subTest(invalid=invalid):
                r = self.client.post("/v1/minds/solve", json=dict(prompt="hi", **invalid))
                self.assertEqual(r.status_code, 400, r.text)
                self.assertIn("error", r.json())
        for bad in (False, None, [], {"prompt": "other"}, {"strategy": "bad"}):
            r = self.client.post("/v1/chat/completions", json=dict(**self.chat, minds=bad))
            self.assertEqual(r.status_code, 400, r.text)
        self.run_minds.assert_not_awaited()

    def test_engine_failures_and_ui(self):
        for error, status in [(ef.Unavailable("down"), 503), (ef.ClientGone(), 499)]:
            self.run_minds.side_effect = error
            r = self.client.post("/v1/minds/solve", json=dict(prompt="?"))
            self.assertEqual(r.status_code, status)
        ui = SERVER / "minds_ui.html"
        if ui.is_file():
            r = self.client.get("/minds-ui")
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.headers["content-type"].startswith("text/html"))
            self.assertEqual(r.content, ui.read_bytes())
        with patch.dict(self.module["minds_ui"].__globals__, _HERE=str(SERVER / "missing")):
            self.assertEqual(self.client.get("/minds-ui").status_code, 404)


if __name__ == "__main__":
    unittest.main()
