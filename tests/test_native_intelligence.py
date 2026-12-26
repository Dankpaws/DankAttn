"""CPU-only native tool contract tests using the real ASGI app and a fake engine."""
import asyncio
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from tokenizers import Tokenizer, decoders, models

SERVER = Path(__file__).resolve().parents[1] / "server"
sys.path.insert(0, str(SERVER))
import engine_frontend as ef
import native_intelligence as native


class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = SimpleNamespace(run_minds=AsyncMock())
        server = str(SERVER / "dankattn_server.py")
        with tempfile.TemporaryDirectory() as pack:
            tok = Tokenizer(models.BPE({chr(t): t for t in range(128)}, []))
            tok.decoder = decoders.Fuse()
            tok.add_special_tokens(["<|im_end|>", "<|endoftext|>", "</think>"])
            tok.save(str(Path(pack, "tokenizer.json")))
            Path(pack, "chat_template.jinja").write_text("chat:{{ messages[-1].content }}")
            with patch.object(sys, "argv", [server, "--pack", pack]), \
                 patch.object(ef, "EngineProc", return_value=cls.engine):
                module = runpy.run_path(server)
        cls.client = TestClient(module["app"], base_url="http://localhost")
        cls.addClassCleanup(cls.client.close)
        cls.scope = module["chat"].__globals__

    def setUp(self):
        env = patch.dict(os.environ, DANKATTN_MINDS_ALLOW_CODE="1", DANKATTN_NATIVE="auto")
        env.start()
        self.addCleanup(env.stop)
        self.engine.run_minds.reset_mock()
        self.steps = []
        self.messages = [dict(role="user", content="Solve 40 + 2.")]

        async def run(ids, seeds, **kwargs):
            outputs = self.steps.pop(0)
            if isinstance(outputs, Exception):
                raise outputs
            leaves = []
            mapping = [i % len(outputs) for i in range(len(seeds))]
            for i, text in enumerate(outputs):
                leaves.append(dict(leaf_id=i, tokens=list(map(ord, text)), finish_reason="stop",
                                   seed_indices=[j for j, k in enumerate(mapping) if k == i]))
            return dict(leaves=leaves, seed_to_leaf=mapping, stats=dict(shared_evals=5, independent_evals=7))

        self.engine.run_minds.side_effect = run

    def call(self, tool, prompt="Task", **opts):
        response = self.client.post("/v1/native/" + tool, json=dict(prompt=prompt, **opts))
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_candidate_allowance(self):
        for mode, requested, expected in [
            ("max", None, 4096), ("max", 8192, 8192), ("max", 65536, 8192),
            ("max", 80, 80), ("auto", 4096, 384), ("direct", 4096, 384),
        ]:
            with self.subTest(mode=mode, requested=requested):
                self.steps = [["42"]]
                opts = {} if requested is None else {"max_tokens": requested}
                result = self.call("solve", mode=mode, **opts)
                self.assertEqual(self.engine.run_minds.await_args.kwargs["max_new"], expected)
                self.assertEqual(result["metadata"]["stages"][0]["max_tokens"], expected)

    def test_max_solve_delivers_beyond_old_limit(self):
        answer = "a" * 768
        self.steps = [[answer]]
        result = self.call("solve", mode="max", max_tokens=1024)
        self.assertEqual(result["answer"], answer)
        self.assertEqual(result["finish_reason"], "stop")

    def test_max_chat_keeps_explicit_long_candidate(self):
        self.steps = [["42"]]
        response = self.client.post("/v1/chat/completions", json=dict(
            messages=self.messages, native=dict(tool="solve", mode="max"), max_tokens=4096))
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.engine.run_minds.await_args.kwargs["max_new"], 4096)

    def test_execution_requires_operator_opt_in(self):
        with patch.dict(os.environ):
            os.environ.pop("DANKATTN_MINDS_ALLOW_CODE", None)
            for tool in ("verify", "solve", "repair"):
                opts = dict(candidates=["x=1"], tests="assert x == 1")
                for path, body in [("/v1/native/" + tool, opts),
                                   ("/v1/chat/completions", dict(messages=self.messages,
                                                                native=dict(tool=tool, **opts)))]:
                    with self.subTest(tool=tool, path=path):
                        r = self.client.post(path, json=body)
                        self.assertEqual(r.status_code, 400, r.text)
                        self.assertIn("Python execution is disabled", r.text)
        self.engine.run_minds.assert_not_awaited()

    def test_automatic_streaming(self):
        self.steps = [["solve"], ["Answer: 42", "Answer: 43"], ["0"]]
        r = self.client.post("/v1/chat/completions", json=dict(messages=self.messages, stream=True,
                                                              stream_options=dict(include_usage=True)))
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.headers["x-dankattn-native"], "auto:router")
        lines = [line[6:] for line in r.text.splitlines() if line.startswith("data: ")]
        self.assertEqual(lines.pop(), "[DONE]")
        chunks = list(map(json.loads, lines))
        self.assertEqual(chunks[1]["choices"][0]["delta"]["content"], "Answer: 42")
        self.assertNotIn("Answer: 43", r.text)
        meta = chunks[-2]["native_meta"]
        self.assertEqual(meta["tool"], "solve")
        self.assertEqual([s["stage"] for s in meta["stages"]], ["route", "solve", "select"])
        self.assertEqual(chunks[-1]["usage"]["completion_tokens"], 21)

    def test_model_selected_direct_preserves_chat_budget(self):
        self.steps = [["direct"]]
        linear = AsyncMock(return_value={"choices": []})
        opts = dict(messages=self.messages, max_tokens=4096)
        with patch.dict(self.scope, {"_linear_chat": linear}):
            response = self.client.post("/v1/chat/completions", json=opts)
        self.assertEqual(response.headers["x-dankattn-native"], "auto:direct")
        self.assertEqual(response.json()["native_meta"]["tool"], "direct")
        self.assertEqual(linear.await_args.args[1], opts)
        self.assertEqual(linear.await_args.args[2]["max_new"], 4096)
        self.engine.run_minds.assert_awaited_once()

    def test_ordinary_chat_defaults_to_direct(self):
        with patch.dict(os.environ), patch.dict(self.scope, {"_linear_chat": AsyncMock(return_value={"choices": []})}):
            os.environ.pop("DANKATTN_NATIVE", None)
            r = self.client.post("/v1/chat/completions", json=dict(messages=self.messages))
            self.assertEqual(r.headers["x-dankattn-native"], "direct")
        self.engine.run_minds.assert_not_awaited()

    def test_bypass(self):
        with patch.dict(self.scope, {"_linear_chat": AsyncMock(return_value={"choices": []})}):
            for opts in (dict(native=False), dict(native="direct"), dict(stop="X"), dict(n=2),
                         dict(tools=[dict(type="function", function=dict(name="solve"))]),
                         dict(messages=[dict(role="user", content="Hello")]),
                         dict(messages=[dict(role="tool", content="ok"), *self.messages])):
                response = self.client.post("/v1/chat/completions", json={"messages": self.messages, **opts})
                self.assertTrue(response.headers["x-dankattn-native"].endswith("direct"))
        self.engine.run_minds.assert_not_awaited()

    def test_balanced_solve_and_max(self):
        self.steps = [["42", "41"], ["1"], ["42"]]
        result = self.call("solve")
        self.assertEqual(result["answer"], "41")
        self.assertFalse(result["metadata"]["verified"])
        opts = dict(mode="max", tool="solve")
        r = self.client.post("/v1/chat/completions", json=dict(messages=self.messages, native=opts))
        meta = r.json()["native_meta"]
        self.assertEqual(meta["budget_ms"], 120000)
        self.assertEqual(meta["stages"][0]["n"], 8)

    def test_adaptive_solve_requires_distinct_sources(self):
        self.steps = [["x=2"], ["x=2", "x = 1 + 1", "x = 4 // 2"]]
        result = self.call("solve", seed=100, tests="assert x == 2")
        evidence = result["metadata"]["evidence"]
        self.assertEqual(evidence["stop"], "three_passing_sources")
        self.assertEqual(evidence["sampled"], 32)
        self.assertEqual(evidence["passing_sources"], 3)
        self.assertEqual(evidence["tested_sources"], 3)
        self.assertEqual(evidence["agreement"], 0.5)
        self.assertEqual(evidence["targets"], [8, 32])
        self.assertEqual(result["answer"], "x=2")
        waves = [list(call.args[1]) for call in self.engine.run_minds.await_args_list]
        self.assertEqual(waves, [list(range(100, 108)), list(range(108, 132))])

    def test_adaptive_unanimous_pass(self):
        # Prime windows: two distinct solutions suffice when every seed passes.
        self.steps = [["x=2", "x=1+1"]]
        with patch.object(native, "_test", AsyncMock(return_value="pass")):
            evidence = self.call("solve", tests="assert x == 2")["metadata"]["evidence"]
        self.assertEqual(evidence["sampled"], 8)
        self.assertEqual(evidence["passing_samples"], 8)
        self.assertEqual(evidence["passing_sources"], 2)
        self.assertEqual(evidence["stop"], "unanimous_pass")

    def test_adaptive_consensus_passing(self):
        self.steps = [["x=2", "x=1"], ["x=1+1"]]
        with patch.object(native, "_test", AsyncMock(side_effect=["pass", "failed", "pass"])):
            evidence = self.call("solve", tests="assert x == 2")["metadata"]["evidence"]
        self.assertEqual(evidence["sampled"], 32)
        self.assertEqual(evidence["passing_samples"], 28)
        self.assertEqual(evidence["passing_sources"], 2)
        self.assertEqual(evidence["stop"], "consensus_passing")

    def test_adaptive_saturated(self):
        self.steps = [["x=2", "x=1"], ["x=2", "x=0"]]
        with patch.object(native, "_test", AsyncMock(side_effect=["pass", "failed", "failed"])):
            evidence = self.call("solve", tests="assert x == 2")["metadata"]["evidence"]
        self.assertEqual(evidence["sampled"], 32)
        self.assertEqual(evidence["passing_samples"], 16)
        self.assertEqual(evidence["passing_sources"], 1)
        self.assertEqual(evidence["stop"], "saturated")

    def test_adaptive_prompt_includes_checks_once(self):
        checks = "assert x == 2"
        self.steps = [["x=2", "x=1+1"]]
        with patch.object(native, "_test", AsyncMock(return_value="pass")):
            self.call("solve", prompt="Set x.\n" + checks, tests=checks)
        prompt = "".join(map(chr, self.engine.run_minds.await_args.args[0]))
        self.assertIn("Return only the complete Python solution. No explanation.", prompt)
        self.assertNotIn("Solve carefully", prompt)
        self.assertEqual(prompt.count(checks), 1)

    def test_adaptive_yields_to_foreground_and_uses_pool(self):
        self.steps = [["x=2"], ["x=1+1"]]
        wait = AsyncMock(return_value=False)

        async def sample_pool(engine, ids, seeds, params, width):
            return await self.engine.run_minds.side_effect(ids, seeds)

        with patch.multiple(self.engine, create=True, foreground_active=lambda: 1,
                            wait_foreground_idle=wait), \
             patch.object(native.native_pool, "capacity", return_value=2), \
             patch.object(native.native_pool, "sample_pool", side_effect=sample_pool) as pool, \
             patch.object(native, "_test", AsyncMock(return_value="pass")):
            evidence = self.call("solve", tests="assert x == 2")["metadata"]["evidence"]
        self.assertEqual(wait.await_count, 2)
        self.assertEqual([len(call.args[2]) for call in pool.await_args_list], [8, 8])
        self.engine.run_minds.assert_not_awaited()
        self.assertEqual(evidence["sampled"], 16)
        self.assertEqual(evidence["stop"], "unanimous_pass")

    def test_adaptive_seed_limit(self):
        self.steps = [["x=1"]] * 5
        with patch.object(native, "_test", AsyncMock(return_value="failed")) as test:
            result = self.call("solve", tests="assert x == 2")
            test.assert_awaited_once()
        evidence = result["metadata"]["evidence"]
        self.assertEqual(evidence["sampled"], 256)
        self.assertEqual(evidence["stop"], "seed_limit")
        stages = result["metadata"]["stages"]
        self.assertEqual([s["n"] for s in stages], [8, 24, 32, 64, 128])
        self.assertEqual(stages[1]["stage"], "repair")
        self.assertEqual(evidence["targets"], [8, 32, 64, 128, 256])
        self.assertEqual(evidence["feedback_repairs"], 1)
        self.assertFalse(result["metadata"]["verified"])

    def test_adaptive_budget_returns_passing_answer(self):
        self.steps = [["x=2"]]
        first = self.engine.run_minds.side_effect

        async def block_after_first(*args, **kwargs):
            if self.steps:
                return await first(*args, **kwargs)
            await asyncio.sleep(5)

        self.engine.run_minds.side_effect = block_after_first
        with patch.object(native, "_test", AsyncMock(return_value="pass")):
            result = self.call("solve", budget_ms=120, tests="assert x == 2")
        self.assertEqual(result["answer"], "x=2")
        self.assertEqual(result["metadata"]["evidence"]["stop"], "budget")
        self.assertTrue(result["metadata"]["verified"])

    def test_failed_selection_preserves_candidate(self):
        self.steps = [["alpha", "beta"], ef.Unavailable("failed")]
        result = self.call("solve")
        self.assertEqual(result["answer"], "alpha")
        self.assertIn("selection unavailable", result["metadata"]["failures"])

    def test_parallel(self):
        async def generate(ids, seeds, **kwargs):
            text = "".join(map(chr, ids)).splitlines()[-1]
            await asyncio.sleep(.01 if text == "first" else 0)
            return dict(leaves=[dict(leaf_id=0, tokens=list(map(ord, text)), finish_reason="stop",
                                     seed_indices=[0])], seed_to_leaf=[0], stats={})

        self.engine.run_minds.side_effect = generate
        result = self.call("parallel", jobs=["first", "second"])
        self.assertEqual(result["candidates"], ["first", "second"])

    def test_transform_reuses_edit(self):
        self.steps = [["rename foo to bar"], ['"bar"']]
        result = self.call("transform", examples=[dict(before="foo", after="bar")], schema={"enum": ["bar"]})
        self.assertTrue(result["metadata"]["verified"])
        self.assertIn("rename foo to bar", "".join(map(chr, self.engine.run_minds.await_args.args[0])))

    def test_verify_schema(self):
        result = self.call("verify", candidates=["1", "false", "oops"], schema={"type": "integer"})
        self.assertEqual(result["metadata"]["checks"], [["pass", "failed", "failed"]])
        self.engine.run_minds.assert_not_awaited()

    def test_verify_uses_exact_json_numbers(self):
        result = self.call("verify", candidates=["0.3", "0.30000000000000001", "NaN", "Infinity"],
                           schema={"type": "number", "multipleOf": .1})
        self.assertEqual(result["metadata"]["checks"], [["pass", "failed", "failed", "failed"]])
        r = self.client.post("/v1/native/verify", json=dict(candidates=["1"], schema={"$ref": "#/missing"}))
        self.assertEqual(r.status_code, 400)
        self.engine.run_minds.assert_not_awaited()

    def test_isolated_checks_and_repair(self):
        self.steps = [["x = 1"], ["x = 2"]]
        result = self.call("repair", candidates=["x = 0"], tests="assert x == 2")
        self.assertEqual(result["answer"], "x = 2")
        self.assertEqual(result["metadata"]["checks"], [["failed"], ["failed"], ["pass"]])
        result = self.call("verify", candidates=["x = 1", "x = 2"], tests="assert x == 2")
        self.assertFalse(result["metadata"]["verified"])
        self.assertEqual(result["metadata"]["checks"], [["failed", "pass"]])

    def test_sandbox_fail_closed(self):
        with patch.object(native.solve, "_VERIFIER", "raise SystemExit(125)"):
            response = self.client.post("/v1/native/verify", json=dict(candidates=["x=1"], tests="assert x"))
            self.assertEqual(response.status_code, 503)

    def test_reviews_are_not_verified(self):
        for tool in ("compare", "verify", "plan"):
            self.steps = [["review"]]
            result = self.call(tool, candidates=["a", "b"])
            self.assertFalse(result["metadata"]["verified"])
            self.assertEqual(result["answer"], "review")

    def test_budget_cancels_engine(self):
        cancelled = []

        async def block(*args, **kwargs):
            try:
                await asyncio.sleep(5)
            finally:
                cancelled.append(True)

        self.engine.run_minds.side_effect = block
        response = self.client.post("/v1/native/solve", json=dict(prompt="work", budget_ms=100))
        self.assertEqual(response.status_code, 504)
        self.assertEqual(cancelled, [True])

    def test_compatibility_envelopes(self):
        self.steps = [["solve"], ["42"], ["solve"], ["42"]]
        response = self.client.post("/v1/responses", json=dict(model="test", input="Solve 40 + 2."))
        self.assertEqual(response.json()["object"], "response")
        message = self.client.post("/v1/messages", json=dict(model="test", messages=self.messages, max_tokens=128))
        self.assertEqual(message.json()["type"], "message")
        self.assertEqual(message.json()["content"][0]["text"], "42")

    def test_compatibility_explicit_direct(self):
        reply = dict(choices=[dict(message=dict(role="assistant", content="42"), finish_reason="stop")])
        linear = AsyncMock(return_value=reply)
        with patch.dict(self.scope, {"_linear_chat": linear}):
            for path, args in (("messages", dict(messages=self.messages)), ("responses", dict(input="Solve 40+2"))):
                r = self.client.post("/v1/" + path, json=dict(model="test", native=False, **args))
                self.assertEqual(r.status_code, 200)
        self.assertEqual(linear.await_count, 2)
        self.engine.run_minds.assert_not_awaited()

    def test_invalid_chat_mode(self):
        response = self.client.post("/v1/chat/completions", json=dict(native="bogus", messages=self.messages))
        self.assertEqual(response.status_code, 400)

    def test_bounds(self):
        for opts in (dict(mode="other"), dict(budget_ms=30001), dict(mode="max", budget_ms=120001),
                     dict(candidates=[1]), dict(max_tokens=True), dict(tests=""), dict(jobs=["x"])):
            response = self.client.post("/v1/native/solve", json=dict(prompt="Task", **opts))
            self.assertEqual(response.status_code, 400, response.text)
        self.engine.run_minds.assert_not_awaited()


class Disconnect(unittest.IsolatedAsyncioTestCase):
    async def test_failed_wave_drains_siblings_before_return(self):
        started, drained = asyncio.Event(), asyncio.Event()

        async def check(code, tests):
            if code == "x=1":
                await started.wait()
                raise native.solve.VerifierUnavailable("cannot isolate verifier")
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                drained.set()

        body = dict(candidates=["x=1", "x=2"], tests="assert x == 1")
        job = native.Job("solve", body, engine=None, encode=None, decode=None, cap=2048, request=None)
        with patch.object(native, "_test", check), self.assertRaises(native.solve.VerifierUnavailable):
            await asyncio.wait_for(job.run(), 1)
        self.assertTrue(drained.is_set())

    async def test_disconnect_during_verification(self):
        checking = asyncio.Event()
        cancelled = asyncio.Event()

        async def check(*args):
            checking.set()
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.set()

        async def receive():
            await checking.wait()
            return {"type": "http.disconnect"}

        body = dict(candidates=["x=0"], tests="assert x == 1")
        job = native.Job("verify", body, engine=None, encode=None, decode=None, cap=2048,
                         request=SimpleNamespace(receive=receive))
        with patch.object(native, "_test", check), self.assertRaises(ef.ClientGone):
            await asyncio.wait_for(job.run(), 1)
        self.assertTrue(cancelled.is_set())


if __name__ == "__main__":
    unittest.main()
