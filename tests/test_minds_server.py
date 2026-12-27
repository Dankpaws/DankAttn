"""CPU tests for the TMG1 compiler and the multiplexed Thousand Minds protocol."""
import asyncio
from pathlib import Path
import runpy
import struct
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch


def words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def _mock_engine(scenario):
    """Independent wire fixture. Each frontier blocks on the exact expected OPBM."""
    read = sys.stdin.buffer.read
    send = sys.stdout.buffer.write

    def take(fmt):
        layout = struct.Struct("<" + fmt)
        return layout.unpack(read(layout.size))

    def request(flags):
        magic, rid, n_prompt, prompt, limit, actual_flags, n_stop, stop = take("4s7I")
        assert (magic, n_prompt, prompt, limit, actual_flags, n_stop, stop) == (
            b"OPUS", 1, 77, 4, flags, 1, 99)
        assert take("ffIQ") == (0.5, 1.0, 11, 5)
        return rid

    def frame(word, payload):
        send(words(rid, word, len(payload)) + payload)

    def end(target):
        send(words(target, 0xFFFFFFFF) + struct.pack("<6I2f", 0, 1, 2, 0, 0, 0, 2.0, 10.0))

    def frontier(seq, n, nodes, reply):
        frame(0xFFFFFFF6, words(seq, n, *nodes))
        expected = words(seq, n, *reply)
        assert take("4sII") == (b"OPBM", rid, len(expected))
        assert read(len(expected)) == expected

    send(words(0, 0xFFFFFFFD))
    if scenario in ("tree", "cancel"):
        linear = request(0)
    rid = request(0x4000)
    options = 3 if scenario in ("tree", "bad_parent") else 2
    assert take("7I3Q") == (48, 1, options, 0, 0, 0, 3, 5, 2**64 - 1, 5)
    if scenario == "crash":
        return
    if scenario == "error":
        frame(0xFFFFFFFE, b"tree failed")
    elif scenario == "bad_parent":
        frame(0xFFFFFFF6, words(1, 1, 5, 99, 1, 7))
        # A failed grammar must release the engine's wait for an OPBM.
        assert take("4sI") == (b"OPCX", rid)
        end(rid)
    elif scenario == "cancel":
        send(words(linear, 81))
        assert take("4sI") == (b"OPCX", rid)
        end(rid)
        end(linear)
    else:
        if scenario == "tree":
            # An abandoned request still has a complete frame to consume.
            send(words(987, 0xFFFFFFF5, 20, 0, 2, 0, 1, 0))
            send(words(linear, 81))
            frontier(13, 1, [7, 0, 0, 0], [7, 1, 1, 9, 2, 0, 1])
            frontier(14, 2, [8, 7, 2, 0, 9, 7, 2, 1],
                     [8, 1, 1, 41, 2, 3, 4, 9, 1, 0, 2, 5, 6])
            frame(0xFFFFFFF5, words(17, 1, 4, 9, 0, 41, 3, 2, 0, 2))
            send(words(linear, 82))
            end(linear)
            frontier(15, 1, [10, 9, 3, 6], [10, 2, 0, 0])
            frame(0xFFFFFFF5, words(3, 0, 3, 9, 1, 6, 1, 1))
        elif scenario == "bad_length":
            frame(0xFFFFFFF5, words(0, 2, 0xFFFFFFFF, 0))
        elif scenario == "bad_index":
            frame(0xFFFFFFF5, words(0, 2, 0, 3, 0, 1, 3))
        else:
            frame(0xFFFFFFF5, words(0, 2, 0, 3, 0, 1, 2))
        version = 2 if scenario == "bad_version" else 1
        frame(0xFFFFFFF4, struct.pack("<2I3Q4I5f", version, 3, 11, 6, 2**33 + 1,
                                     2, 2 if scenario == "tree" else 1, 4, 5, 2, 8, .5, .25, 10))
        end(rid)
    read()  # stay alive until the test closes stdin


if __name__ == "__main__" and sys.argv[1:2] == ["--mock-engine"]:
    _mock_engine(sys.argv[2])
    sys.exit()


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from fastapi.testclient import TestClient
from tokenizers import Tokenizer, decoders, models
import engine_frontend as ef
from json_schema_dfa import JsonSchemaDFA
from minds_grammar import FiniteGrammar, MindsGrammarDriver, compile_decisions, compile_enum


class Ascii:
    def get_vocab(self):
        return {chr(i): i for i in range(32, 127)}

    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=list(map(ord, text)))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))


class Grammar(unittest.TestCase):
    def test_tmg_layout_and_round_trip(self):
        grammar = compile_decisions(2, [7, 8, 9], prefix=[101, 102], suffix=[103])
        expected = words(0x31474D54, 3, 0,
                         0, 2, 101, 102, 3, 7, 1, 8, 1, 9, 1,
                         0, 0, 3, 7, 2, 8, 2, 9, 2,
                         1, 1, 103, 0)
        self.assertEqual(grammar.to_bytes(), expected)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "choices.tmg"
            grammar.save(path)
            self.assertEqual(FiniteGrammar.load(path).to_bytes(), expected)
        for invalid in (b"BAD!" + expected[4:], expected[:-1], expected + b"!",
                        words(0x31474D54, 1, 0, 0, 0, 1, 42, 1)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                FiniteGrammar.from_bytes(invalid)

    def test_binary_decisions(self):
        grammar = compile_decisions(8, tokenizer=Ascii(), prefix='{"selection": "', suffix='"}')
        driver = MindsGrammarDriver(grammar, eos_ids=(127,))
        self.assertEqual(driver.decide([(0, 0, 0, 0)]),
                         [(0, 1, list(map(ord, '{"selection": "')), [48, 49])])
        for i in range(1, 9):
            decision, = driver.decide([(i, i - 1, 15 + i, 48 + i % 2)])
            expected = (i, 2, [34, 125], []) if i == 8 else (i, 1, [], [48, 49])
            self.assertEqual(decision, expected)

    def test_enum_siblings_and_prefix_choice(self):
        grammar = compile_enum(["a", "ax", "by", "bz"], tokenizer=Ascii(), eos_id=127)
        driver = MindsGrammarDriver(FiniteGrammar.from_bytes(grammar.to_bytes()), eos_ids=(127,))
        self.assertEqual(driver.decide([(1, 0, 0, 0)]), [(1, 1, [], [97, 98])])
        left, right = driver.decide([(2, 1, 1, 97), (3, 1, 1, 98)])
        self.assertCountEqual(left[3], [120, 127])
        self.assertEqual(right, (3, 1, [], [121, 122]))
        self.assertEqual(driver.decide([(4, 2, 2, 120)]), [(4, 2, [], [])])
        for invalid in ((5, 2, 2, 121), (5, 99, 2, 120)):
            with self.assertRaises(ValueError):
                driver.decide([invalid])

    def test_multitoken_decisions_rejoin(self):
        driver = MindsGrammarDriver(compile_decisions(2, [[1], [2, 3]]))
        driver.decide([(1, 0, 0, 0)])
        self.assertEqual(driver.decide([(2, 1, 1, 1), (3, 1, 1, 2)]),
                         [(2, 1, [], [1, 2]), (3, 1, [], [3])])
        self.assertEqual(driver.decide([(4, 3, 2, 3)]), [(4, 1, [], [1, 2])])

    def test_forced_only_enum_and_ambiguous_inputs(self):
        grammar = compile_enum(["same", "same"], tokenizer=lambda s: s.encode())
        driver = MindsGrammarDriver(FiniteGrammar.from_bytes(grammar.to_bytes()))
        self.assertEqual(driver.decide([(1, 0, 0, 0)]), [(1, 2, list(b"same"), [])])
        with self.assertRaises(ValueError):
            compile_enum([[1], [1, 2]])  # no EOS token to choose the shorter answer
        with self.assertRaises(ValueError):
            compile_decisions(3, [[1], [1, 2]])
        with self.assertRaises(ValueError):
            compile_decisions(20, [1, 2], max_tokens=39)

    def test_schema_clones_and_advances_past_forced_spans(self):
        template = JsonSchemaDFA({"type": "boolean"})
        driver = MindsGrammarDriver(template, tokenizer=Ascii(), eos_ids=(127,))
        root, = driver.decide([(1, 0, 0, 0)])
        self.assertCountEqual(root[3], [32, 102, 116])
        self.assertEqual(driver.decide([(2, 1, 1, 116), (3, 1, 1, 102)]), [
            (2, 1, [114, 117], [101]), (3, 1, [97, 108, 115], [101])])
        self.assertEqual(driver.decide([(4, 2, 4, 101), (5, 3, 5, 101)]),
                         [(4, 2, [], []), (5, 2, [], [])])
        self.assertTrue(template.feed("false"))

    def test_printable_stop_id_cannot_terminate_inside_a_json_string(self):
        driver = MindsGrammarDriver(JsonSchemaDFA({"type": "string"}), tokenizer=Ascii(), eos_ids=(100,))
        driver.decide([(1, 0, 0, 0)])
        row, = driver.decide([(2, 1, 1, 34)])
        self.assertIn(99, row[3])
        self.assertNotIn(100, row[3])
        a, b = driver.decide([(3, 2, 2, 97), (4, 2, 2, 98)])
        self.assertIs(a[3], b[3])
        self.assertEqual(driver.decide([(5, 3, 3, 34)])[0][1], 2)

    def test_number_can_stop_or_extend_after_a_complete_digit(self):
        driver = MindsGrammarDriver(JsonSchemaDFA({"type": "number"}), tokenizer=Ascii(), eos_ids=(127,))
        row, = driver.decide([(1, 0, 0, 0)])
        for node, c in enumerate("12.5e-3 ", 2):
            self.assertIn(ord(c), row[3])
            row, = driver.decide([(node, node - 1, node - 1, ord(c))])
            if c == " ":
                self.assertEqual(row[1:], (2, [], []))
            else:
                self.assertEqual(row[3].count(127), int(c.isdigit()))

    def test_split_utf8_survives_sibling_frontiers(self):
        class Bytes(Ascii):
            def get_vocab(self):
                return {**super().get_vocab(), **{f"<0x{i:02X}>": i for i in range(128, 256)}}

            def decode(self, ids, **kwargs):
                return bytes(ids).decode("utf-8", "replace")

        driver = MindsGrammarDriver(JsonSchemaDFA({"type": "string", "maxLength": 1}),
                                    tokenizer=Bytes(), eos_ids=(127,))
        driver.decide([(1, 0, 0, 0), (2, 1, 1, 34)])
        a, b = driver.decide([(3, 2, 2, 0xC3), (4, 2, 2, 0xE9)])
        self.assertIn(0xA9, a[3])
        self.assertIn(0x9B, b[3])
        self.assertNotIn(34, a[3])
        driver.decide([(5, 4, 3, 0x9B), (6, 3, 3, 0xA9)])
        driver.decide([(7, 5, 4, 0xAA)])
        self.assertEqual(driver.decide([(8, 7, 5, 34), (9, 6, 4, 34)]),
                         [(8, 2, [], []), (9, 2, [], [])])


class Wire(unittest.TestCase):
    def test_minds_packet(self):
        seeds = [2**64 - 1, 0, 2**64 - 1]
        packet = ef.pack_minds_request(12, [17, 18], seeds, max_new=9, stops=[2],
                                       temp=.5, top_p=.75, top_k=61, min_p=.25,
                                       pool_slots=8, batch_width=4, prune_beam=2,
                                       native_sampler=False, has_grammar_cb=True)
        expected = (b"OPUS" + words(12, 2, 17, 18, 9, 0x4010, 1, 2)
                    + struct.pack("<ffIQf", .5, .75, 61, seeds[0], .25)
                    + words(48, 1, 1, 8, 4, 2, 3) + struct.pack("<3Q", *seeds))
        self.assertEqual(packet, expected)
        full = ef.pack_minds_request(1, [1], range(4096))
        self.assertEqual(struct.unpack_from("<Q", full, len(full) - 8), (4095,))
        for invalid in ([], [0] * 4097, [-1], [2**64]):
            with self.assertRaises(ValueError):
                ef.pack_minds_request(1, [1], invalid)

    def test_opbm_all_modes(self):
        packet = ef.pack_opbm(9, 33, [(17, 0, [], []), (18, 1, [11, 12], [1, 2, 3]), (19, 2, [], [])])
        self.assertEqual(packet, b"OPBM" + words(9, 76, 33, 3, 17, 0, 0, 0,
                                                 18, 1, 2, 11, 12, 3, 1, 2, 3, 19, 2, 0, 0))
        for mode, allowed in ((3, []), (1, range(ef.MAX_MASK_IDS + 1))):
            with self.assertRaises(ValueError):
                ef.pack_opbm(9, 33, [(17, mode, [], allowed)])


class Engine(unittest.IsolatedAsyncioTestCase):
    def engine(self, scenario):
        cmd = [sys.executable, "-u", __file__, "--mock-engine", scenario]
        # Suppress restarts, retaining the real demux, request IDs and pipe locks.
        with patch.object(ef.EngineProc, "_supervise", lambda self: None):
            eng = ef.EngineProc(cmd, default_stops=[99])
        proc = eng.engine = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        thread = threading.Thread(target=eng._demux, args=(proc,), daemon=True)
        thread.start()
        self.addCleanup(proc.stdout.close)
        self.addCleanup(thread.join, 5)
        self.addCleanup(lambda: self.assertEqual(proc.wait(5), 0))
        self.addCleanup(proc.stdin.close)
        eng.ensure_awake(5)
        return eng

    async def run_tree(self, eng, driver=None):
        return await asyncio.wait_for(eng.run_minds([77], [5, 2**64 - 1, 5], max_new=4,
                                                    temp=.5, top_p=1, top_k=11,
                                                    grammar_driver=driver), timeout=5)

    async def test_handshake_and_linear_stream(self):
        eng = self.engine("tree")
        linear = []
        eng.submit([77], 4, False, .5, 1, 11, 5, linear.append)
        driver = MindsGrammarDriver(compile_enum([[9, 0, 41, 3], [9, 0, 41, 4], [9, 1, 5], [9, 1, 6]]))
        result = await self.run_tree(eng, driver)
        self.assertEqual(linear[:-1], [81, 82])
        self.assertEqual(linear[-1]["generated"], 2)
        self.assertEqual(result["seed_to_leaf"], [17, 3, 17])
        leaves = {leaf["leaf_id"]: leaf for leaf in result["leaves"]}
        self.assertEqual(leaves[17], dict(leaf_id=17, finish_reason="length", tokens=[9, 0, 41, 3],
                                          seed_indices=[0, 2]))
        self.assertEqual(leaves[3], dict(leaf_id=3, finish_reason="stop", tokens=[9, 1, 6], seed_indices=[1]))
        stats = result["stats"]
        expected = dict(num_seeds=3, independent_evals=11, shared_evals=6, replay_evals=2**33 + 1,
                        max_active_branches=2, distinct_leaves=2, state_copies=4, pool_slots_used=5,
                        prefill_ms=2, decode_ms=8, sample_ms=.5, copy_ms=.25, wall_ms=10,
                        reduction_factor=11 / 6, effective_tok_s=1100)
        self.assertEqual({key: stats[key] for key in expected}, expected)
        self.assertGreaterEqual(result["wall_ms"], 0)
        self.assertFalse(eng.streams or eng.reqs)

    async def test_unconstrained_cancelled_leaf(self):
        result = await self.run_tree(self.engine("cancelled"))
        self.assertEqual(result["leaves"][0]["finish_reason"], "cancelled")
        self.assertEqual(result["seed_to_leaf"], [0, 0, 0])

    async def test_invalid_frontier_cancels_engine_wait(self):
        eng = self.engine("bad_parent")
        with self.assertRaisesRegex(ef.Unavailable, "unknown grammar parent"):
            await self.run_tree(eng, MindsGrammarDriver(compile_enum([[7], [8]])))

    async def test_task_cancel_sends_opcx_without_canceling_linear_stream(self):
        eng = self.engine("cancel")
        loop = asyncio.get_running_loop()
        ready, done = asyncio.Event(), asyncio.Event()

        def linear(item):
            # The child only issues its first token once it has read both OPUSes.
            loop.call_soon_threadsafe(ready.set if item == 81 else done.set)

        eng.submit([77], 4, False, .5, 1, 11, 5, linear)
        task = asyncio.create_task(self.run_tree(eng))
        await asyncio.wait_for(ready.wait(), 5)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(done.wait(), 5)
        self.assertFalse(eng.streams or eng.reqs)

    async def test_http_disconnect_cancels_silent_tree_only(self):
        eng = self.engine("cancel")
        loop = asyncio.get_running_loop()
        ready, done = asyncio.Event(), asyncio.Event()

        async def receive():
            await ready.wait()
            return {"type": "http.disconnect"}

        def linear(item):
            loop.call_soon_threadsafe(ready.set if item == 81 else done.set)

        eng.submit([77], 4, False, .5, 1, 11, 5, linear)
        request = SimpleNamespace(receive=receive, is_disconnected=AsyncMock(return_value=False))
        with self.assertRaises(ef.ClientGone):
            await asyncio.wait_for(eng.run_minds([77], [5, 2**64 - 1, 5], max_new=4,
                                                 temp=.5, top_p=1, top_k=11, request=request), 5)
        await asyncio.wait_for(done.wait(), 5)
        self.assertFalse(eng.streams or eng.reqs)

    async def test_tree_end_releases_http_reader(self):
        eng = self.engine("tree")
        eng.submit([77], 4, False, .5, 1, 11, 5, lambda item: None)
        driver = MindsGrammarDriver(compile_enum([[9, 0, 41, 3], [9, 0, 41, 4], [9, 1, 5], [9, 1, 6]]))
        stopped = asyncio.Event()

        async def receive():
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        result = await asyncio.wait_for(eng.run_minds(
            [77], [5, 2**64 - 1, 5], max_new=4, temp=.5, top_p=1, top_k=11,
            grammar_driver=driver, request=SimpleNamespace(receive=receive)), 5)
        self.assertEqual(result["seed_to_leaf"], [17, 3, 17])
        self.assertTrue(stopped.is_set())

    async def test_errors_and_no_crash_resume(self):
        for scenario in ("error", "bad_version", "bad_length", "bad_index", "crash"):
            with self.subTest(scenario=scenario):
                eng = self.engine(scenario)
                with self.assertRaises(ef.Unavailable):
                    await self.run_tree(eng)
                self.assertFalse(eng.pending or eng.reqs)


class Endpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load the real CLI app and its middleware with a tiny character-level pack.
        server = Path(ef.__file__).with_name("dankattn_server.py")
        cls.run_minds = AsyncMock()
        with tempfile.TemporaryDirectory() as pack:
            tok = Tokenizer(models.BPE({chr(t): t for t in range(128)}, []))
            tok.decoder = decoders.Fuse()
            tok.add_special_tokens(["<|im_end|>", "<|endoftext|>", "</think>"])
            tok.save(str(Path(pack, "tokenizer.json")))
            Path(pack, "chat_template.jinja").write_text("chat:{{ messages[-1].content }}")
            with patch.object(sys, "argv", [str(server), "--pack", pack]), \
                 patch.object(ef, "EngineProc", return_value=SimpleNamespace(run_minds=cls.run_minds)):
                app = runpy.run_path(str(server))["app"]
        cls.client = TestClient(app, base_url="http://localhost")
        cls.addClassCleanup(cls.client.close)

    def setUp(self):
        self.run_minds.reset_mock()
        self.run_minds.side_effect = None

    def result(self, outputs, seed_to_leaf):
        leaves = [dict(leaf_id=lid, tokens=ids, finish_reason="stop",
                       seed_indices=[i for i, k in enumerate(seed_to_leaf) if k == lid])
                  for lid, ids in outputs]
        stats = dict(num_seeds=len(seed_to_leaf), independent_evals=8, shared_evals=4,
                     reduction_factor=2, max_active_branches=2, distinct_leaves=len(leaves),
                     prefill_ms=2, decode_ms=8, wall_ms=10, effective_tok_s=800)
        self.run_minds.return_value = dict(leaves=leaves, seed_to_leaf=seed_to_leaf, stats=stats, wall_ms=12)

    def test_text_choices_and_seed_order(self):
        self.result([(42, [65, 128]), (7, [66]), (3, [65, 128])], [7, 3, 42, 7])
        response = self.client.post("/v1/minds/completions", json=dict(
            prompt="?", seeds=[8, 2, 4, 8], max_tokens=6, temperature=.5, top_p=.75, top_k=13, min_p=.2,
            batch_width=3, pool_slots=10, prune_beam=2, enum_choices=["A", "AB", "B"]))
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["seed_to_choice"], [1, 0, 0, 1])
        self.assertEqual(len(data["choices"]), 2)
        self.assertEqual(data["choices"][0], dict(index=0, text="A", token_ids=[65, 128], finish_reason="stop",
                                                  seed_indices=[1, 2], count=2, probability=.5))
        self.assertEqual(data["minds_stats"], dict(self.run_minds.return_value["stats"], distinct_leaves=2))
        args, kwargs = self.run_minds.await_args
        self.assertEqual(args, ([63], [8, 2, 4, 8]))
        opts = dict(max_new=6, temp=.5, top_p=.75, top_k=13, min_p=.2, batch_width=3, pool_slots=10, prune_beam=2)
        self.assertEqual({k: kwargs[k] for k in opts}, opts)
        driver = kwargs["grammar_driver"]
        self.assertEqual(driver.decide([(1, 0, 0, 0)]), [(1, 1, [], [65, 66])])
        self.assertCountEqual(driver.decide([(2, 1, 1, 65)])[0][3], [66, 128])

    def test_chat_decisions_and_base_seed_wraparound(self):
        self.result([(0, [91, 49, 48, 93])], [0] * 1024)
        response = self.client.post("/v1/minds/chat/completions", json=dict(
            messages=[dict(role="user", content="hi")], n=1024, seed=2**64 - 1,
            decision_spec=dict(steps=2, choices=["0", "1"], prefix="[", suffix="]")))
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["choices"][0]["text"], "[10]")
        args, kwargs = self.run_minds.await_args
        self.assertEqual(args, (list(b"chat:hi"), [2**64 - 1] + list(range(1023))))
        self.assertEqual(kwargs["grammar_driver"].decide([(1, 0, 0, 0)]), [(1, 1, [91], [48, 49])])

    def test_response_format(self):
        for schema, output in [({"enum": ["X", "Y"]}, b'"X"'), ({"type": "boolean"}, b"true")]:
            self.result([(9, list(output))], [9])
            rf = dict(type="json_schema", json_schema=dict(name="decision", schema=schema))
            r = self.client.post("/v1/minds/completions", json=dict(prompt=[77], response_format=rf))
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(r.json()["choices"][0]["schema"], {"valid": True})
            driver = self.run_minds.await_args.kwargs["grammar_driver"]
            root, = driver.decide([(1, 0, 0, 0)])
            if "enum" in schema:
                self.assertEqual(root, (1, 1, [34], [88, 89]))
            else:
                self.assertIn(116, root[3])
                self.assertNotIn(34, root[3])

    def test_schema_check_and_engine_error(self):
        self.result([(4, list(b'{"a":"other"}'))], [4])
        schema = dict(type="object", properties={"a": {"enum": ["valid"]}})
        rf = dict(type="json_schema", json_schema=dict(schema=schema))
        response = self.client.post("/v1/minds/completions", json=dict(prompt="choose", response_format=rf))
        self.assertEqual(response.json()["choices"][0]["schema"], {"valid": False})
        self.run_minds.side_effect = ef.Unavailable("engine exited")
        response = self.client.post("/v1/minds/completions", json=dict(prompt="hello"))
        self.assertEqual(response.status_code, 503)
        self.assertIsNone(self.run_minds.await_args.kwargs["grammar_driver"])

    def test_exact_enum_grammar_and_leaf_checks(self):
        # Distinct numbers can have the same nearest binary64 value.
        prefix = b"1.0000000000000000"
        outputs = [prefix + b"1", prefix + b"2", b"1.0"]
        self.result([(i, list(v)) for i, v in enumerate(outputs)], [0, 1, 2])
        raw = (b'{"prompt":[77],"n":3,"response_format":{"type":"json_schema","json_schema":'
               b'{"schema":{"enum":[' + b",".join(outputs[:2]) + b']}}}}')
        r = self.client.post("/v1/minds/completions", content=raw, headers={"Content-Type": "application/json"})
        self.assertEqual(r.status_code, 200, r.text)
        driver = self.run_minds.await_args.kwargs["grammar_driver"]
        self.assertEqual(driver.decide([(1, 0, 0, 0)]), [(1, 1, list(prefix), [49, 50])])
        self.assertEqual([c["schema"]["valid"] for c in r.json()["choices"]], [True, True, False])

    def test_decimal_multiple_and_non_json_constants(self):
        self.result([(0, list(b"0.3")), (1, list(b"NaN"))], [0, 1])
        rf = dict(type="json_schema", json_schema=dict(schema={"type": "number", "multipleOf": 0.1}))
        r = self.client.post("/v1/minds/chat/completions", json=dict(
            messages=[dict(role="user", content="choose")], n=2, response_format=rf))
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual([c["schema"]["valid"] for c in r.json()["choices"]], [True, False])

    def test_invalid_requests_never_reach_engine(self):
        for bad in (dict(n=0), dict(n=1025), dict(n=True), dict(seeds=[]), dict(seeds=[False]),
                    dict(seed=1, seeds=[1]), dict(n=1, seeds=[7, 7]), dict(seeds=[2**64]), dict(seed=-1),
                    dict(max_tokens=0), dict(batch_width=17), dict(pool_slots=-1), dict(prune_beam=-1),
                    dict(temperature=-1), dict(top_p=1.1), dict(min_p=-.2), dict(top_k=-1), dict(stream=True),
                    dict(prompt=[]), dict(prompt=[999]), dict(enum_choices=[]), dict(enum_choices=[[999]]),
                    dict(decision_spec=dict(steps=0)), dict(decision_spec=dict(steps=1), enum_choices=["A"]),
                    dict(response_format=dict(type="json_schema", json_schema={"schema": {"type": "nope"}}))):
            with self.subTest(bad=bad):
                r = self.client.post("/v1/minds/completions", json={"prompt": "hi", **bad})
                self.assertEqual(r.status_code, 400, r.text)
                self.assertIn("error", r.json())
        self.assertEqual(self.client.post("/v1/minds/chat/completions", json={"messages": []}).status_code, 400)
        self.run_minds.assert_not_awaited()

    def test_finite_grammar_checks_schema_before_submission(self):
        self.result([(4, [49])], [4])
        for spec in ({"schema": {"enum": [1], "$ref": "#/missing"}},
                     {"schema": {"const": 1}, "strict": "true"}):
            rf = dict(type="json_schema", json_schema=spec)
            r = self.client.post("/v1/minds/completions", json={"prompt": "hi", "response_format": rf})
            self.assertEqual(r.status_code, 400, r.text)
        self.run_minds.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
