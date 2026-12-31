"""Offline HY4.1 checks. Set HY41_TEST_PACK to the native pack, run with unittest.

The engine constructor is mocked before importing the front end. No network,
native engine, model weights, or Metal context are needed.
"""
from contextlib import ExitStack
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

SERVER = Path(__file__).resolve().parents[1] / "server"
sys.path.insert(0, str(SERVER))
import engine_frontend as ef
import hy41_chat

PACK = os.getenv("HY41_TEST_PACK")
TOOLS = [dict(type="function", function=dict(name="read", parameters=dict(type="object",
         properties=dict(path=dict(type="string"), lines=dict(type="integer")))))]
USER = dict(role="user", content="Read the file.")
CALL = ("<tool_calls:opensource><tool_call:opensource>read"
        "<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>123</arg_value:opensource>"
        "<arg_key:opensource>lines</arg_key:opensource><arg_value:opensource>12</arg_value:opensource>"
        "</tool_call:opensource></tool_calls:opensource>")


def load_server():
    spec = importlib.util.spec_from_file_location("hy41_test", SERVER / "hy4_server.py")
    module = importlib.util.module_from_spec(spec)
    with ExitStack() as stack:
        init = stack.enter_context(mock.patch.object(ef.EngineProc, "__init__", return_value=None))
        stack.enter_context(mock.patch.object(sys, "argv", ["hy4_server.py", "--pack", PACK]))
        stack.enter_context(mock.patch.dict(os.environ, {"HY4_TIMINGS": "1", "HY4_LOOKUP_ONLY": "1",
                                                      "HY4_CHAT_CACHE": "1"}))
        spec.loader.exec_module(module)
        module.test_env = init.call_args.kwargs["env"]
    return module


class TypedArguments(unittest.TestCase):
    def test_array_wire(self):
        from array import array
        import random
        rng = random.Random(385)
        tail = (224, 17, [13, 12848], .9, .97, 30, 2**50+7)
        for n in (0, 1, 6, 4097, 131072):
            ids = [rng.randrange(120832) for _ in range(n)]
            self.assertEqual(ef._opus_base(27, array('I', ids), *tail), ef._opus_base(27, ids, *tail))

    def test_json_like_strings(self):
        for value in ("true", "null", "001", "123", "[1, 2]", '{"lang":"λ"}', '"q"', "", "a\nb"):
            text = CALL.replace(">123<", ">" + value + "<")
            for width in (1, 7, len(text)):
                parser = ef.Hy4StreamToolParser(hy41_chat.string_fields(TOOLS))
                ds = [d for i in range(0, len(text), width) for d in parser.feed(text[i:i+width])]
                parser.finish()
                args = "".join(d["function"]["arguments"] for d in ds)
                self.assertEqual(json.loads(args), dict(path=value, lines=12))

    def test_live_values_hold_only_a_possible_close_tag(self):
        fields = hy41_chat.string_fields(TOOLS)
        parser = ef.Hy4StreamToolParser(fields, live_strings=True)
        start, end = CALL.split("123")
        def join(ds):
            return "".join(d["function"]["arguments"] for d in ds)
        out = join(parser.feed(start + "file.py</arg"))
        self.assertTrue(out.endswith("file.py"))
        self.assertEqual(parser.buf, "</arg")
        out += join(parser.feed("_key>λ" + end))
        parser.finish()
        self.assertEqual(json.loads(out), dict(path="file.py</arg_key>λ", lines=12))

    def test_all_argument_boundaries_keep_json_identical(self):
        for value in ("", "true", "λ\n漢字", "x<y>z", '"π"', '{"a":2}',
                      "<<<", "</arg_valu", "a</arg_value:opensourc<", "ab\\cd", "1234567" * 20):
            text = CALL.replace(">123<", ">" + value + "<")
            def output(live, chunks):
                parser = ef.Hy4StreamToolParser(hy41_chat.string_fields(TOOLS), live_strings=live)
                args = "".join(d["function"]["arguments"] for chunk in chunks for d in parser.feed(chunk))
                parser.finish()
                return args
            want = output(False, [text])
            self.assertEqual(json.loads(want), dict(path=value, lines=12))
            for split in range(len(text) + 1):
                self.assertEqual(output(True, [text[:split],text[split:]]), want)
            self.assertEqual(output(True, text), want)

    def test_invalid_history_fails(self):
        for value in ("[]", "not JSON", '{"v":NaN}'):
            call = dict(function=dict(name="read", arguments=value))
            with self.assertRaises(ef.BadRequest):
                hy41_chat.messages(dict(messages=[dict(role="assistant", tool_calls=[call])]))


@unittest.skipUnless(PACK, "set HY41_TEST_PACK to exercise the original HY4.1 tokenizer and chat template")
class NativeChat(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = load_server()

    def setUp(self):
        self.s.cache = hy41_chat.PromptCache(self.s.tok)

    async def issue(self, body, reply):
        s = self.s
        emitted = s.cache.encode(reply)
        engine = mock.Mock()
        engine.metered.side_effect = lambda fn: fn
        engine.default_stops = s.STOPS
        async def submit(ids, limit, spec, temp, top_p, top_k, seed, cb, **kwargs):
            self.assertTrue(spec)
            self.assertEqual(s.tok.decode(ids, skip_special_tokens=False), s.render(body))
            for tid in emitted:
                cb(tid)
            cb(dict(generated=len(emitted), length=False, reused=0, prompt=len(ids),
                    rounds=0, accepted=0, prefill_ms=1.0, wall_ms=2.0))
            return 1
        engine.submit_async = submit
        with mock.patch.object(s, "eng", engine), mock.patch.object(s, "json_body", mock.AsyncMock(return_value=body)):
            return await s.chat(mock.AsyncMock())

    def test_standalone_and_inline_vision(self):
        s = self.s
        self.assertTrue(s.HY41 and s._HAS_VISION)
        self.assertEqual(s.test_env["HY4_NO_DFLY"], "1")
        self.assertEqual(s.test_env["HY4_LOOKUP_ONLY"], "1")
        self.assertEqual(s.args.model_id, "hy4.1-flash")
        self.assertFalse(s.args.no_spec)
        vis = dict(role="user", content=[{"type":"image_url","image_url":{"url":"unused"} }])
        self.assertEqual(s.cache.encode(s.render(dict(messages=[vis]))).count(s.IMAGE_PAD_ID), 1)

    async def test_retry_tool_continuation_and_stats(self):
        s = self.s
        body = dict(messages=[USER], tools=TOOLS, enable_thinking=False)
        first = await self.issue(body, CALL)
        reply = first["choices"][0]["message"]
        fn = reply["tool_calls"][0]["function"]
        self.assertEqual(json.loads(fn["arguments"]), {"path":"123", "lines":12})
        second = await self.issue(body, CALL)
        timing = second["usage"]["dankattn"]
        self.assertEqual(timing["tokenizer_prompt_hits"], first["usage"]["prompt_tokens"])
        self.assertEqual(timing["reused_prompt_tokens"], 0)
        self.assertEqual(len(timing["token_gaps_ms"]), len(s.cache.encode(CALL))-1)
        result = dict(role="tool", content="File contents", tool_call_id=reply["tool_calls"][0]["id"])
        follow = dict(body, messages=[USER, reply, result])
        third = await self.issue(follow, "Done.")
        self.assertEqual(third["usage"]["dankattn"]["tokenizer_assistant_hits"], len(s.cache.encode(CALL)))
        self.assertEqual(s.cache.splice(s.render(follow))[0], s.cache.encode(s.render(follow)))

    async def test_thinking_is_never_reinserted(self):
        s = self.s
        body = dict(messages=[USER])
        first = await self.issue(body, "Private trace." + s.THINK_CLOSE + "Visible.")
        reply = first["choices"][0]["message"]
        self.assertEqual(reply["reasoning_content"], "Private trace.")
        follow = dict(messages=[USER, reply, USER])
        self.assertNotIn("Private trace.", s.render(follow))
        ids, hit, tail = s.cache.splice(s.render(follow))
        self.assertEqual((hit, tail), (len(s.cache.encode(s.render(body))), 0))
        self.assertEqual(ids, s.cache.encode(s.render(follow)))
        keep = dict(follow, chat_template_kwargs=dict(preserved_thinking=True))
        self.assertIn("Private trace.", s.render(keep))
        self.assertGreater(s.cache.splice(s.render(keep))[2], 0)

    def test_ordered_parallel_results_and_search(self):
        s = self.s
        calls = [dict(id=i, function=dict(name="read", arguments="{}")) for i in ("a","b")]
        tools = [dict(role="tool", tool_call_id=i, content="result-"+i) for i in ("b","a")]
        body = dict(messages=[USER, dict(role="assistant",content=None,tool_calls=calls), *tools], tools=TOOLS)
        text = s.render(body)
        self.assertLess(text.index("result-a"), text.index("result-b"))
        tools[1]["content"] = [dict(type="tool_search_output", tools=TOOLS)]
        self.assertIn("<tool_response:opensource><tools>\n",s.render(body))

    async def test_whitespace_and_exact_assistant_tail(self):
        s = self.s
        body = dict(messages=[USER], enable_thinking=False)
        text = "  λ😀 with indentation.\n\n"
        first = await self.issue(body, text)
        reply = first["choices"][0]["message"]
        self.assertEqual(reply["content"], text)
        follow = dict(body, messages=[USER, reply, USER])
        fresh = s.cache.encode(s.render(follow))
        ids, _, tail = s.cache.splice(s.render(follow))
        self.assertEqual(ids, fresh)
        self.assertEqual(tail, len(s.cache.encode(text)))

    def test_image_order_matches_tool_order(self):
        calls = [dict(id=i, function=dict(name="read", arguments="{}")) for i in ("a", "b")]
        replies = [dict(role="tool", tool_call_id=i,
                        content=[dict(type="image_url", image_url={"url":"url-"+i})]) for i in ("b", "a")]
        messages = [USER, dict(role="assistant", content=None, tool_calls=calls), *replies]
        self.assertEqual(self.s.extract_image_urls(hy41_chat.image_turns(messages)), ["url-a", "url-b"])
        replies[1].pop("tool_call_id")
        self.assertEqual(self.s.extract_image_urls(hy41_chat.image_turns(messages)), ["url-b", "url-a"])

    async def test_named_tool_reaches_dfa(self):
        s = self.s
        body = dict(messages=[USER], tools=TOOLS, enable_thinking=False,
                    tool_choice={"type":"function", "function":{"name":"read"}})
        with mock.patch.object(s, "hy4_tool_grammar", wraps=s.hy4_tool_grammar) as grammar, \
                mock.patch.object(s, "get_vocab_masker_async", mock.AsyncMock()), \
                mock.patch.object(s, "ConstrainedDriver"):
            reply = await self.issue(body, CALL)
        grammar.assert_called_once_with(TOOLS, "named", "read")
        self.assertEqual(reply["choices"][0]["finish_reason"], "tool_calls")

    def test_lookup_allowed_but_no_spec_wins(self):
        s = self.s
        with mock.patch.object(ef.EngineProc, "_submit") as submit:
            s.eng._submit([1], 2, True)
            self.assertTrue(submit.call_args.args[2])
            with mock.patch.object(s.args, "no_spec", True):
                s.eng._submit([1], 2, True)
                self.assertFalse(submit.call_args.args[2])

    def test_native_assistant_with_end_token(self):
        s = self.s
        prompt = s.render(dict(messages=[USER], enable_thinking=False))
        ids, reply = s.cache.encode(prompt), s.cache.encode("line 1\nline 2")
        end = s.tok.token_to_id(s.HY_END)
        s.cache.remember(prompt, ids, reply + [end])
        full = prompt + "line 1\nline 2" + s.HY_END + "next"
        self.assertEqual(s.cache.splice(full), (s.cache.encode(full), len(ids), len(reply)))
        s.cache.remember(prompt, ids, reply + [end, end])
        self.assertFalse(s.cache.held[0][2])

    def test_array_splice(self):
        from array import array
        s = self.s
        cache = hy41_chat.PromptCache(s.tok, packed=True, lines=hy41_chat.LineTokenCache(s.tok))
        prompt = s.render(dict(messages=[dict(role="user",content=" hello!\nword"*4096)], enable_thinking=False))
        ids, n, k = cache.splice(prompt)
        self.assertIsInstance(ids, array)
        self.assertEqual((list(ids), n, k), (s.tok.encode(prompt, add_special_tokens=False).ids, 0, 0))
        reply = "line 1\nline 2"
        emitted = cache.encode(reply)
        cache.remember(prompt, ids, emitted)
        retry, count, _ = cache.splice(prompt)
        self.assertEqual((retry, count), (ids, len(ids)))
        retry[0] += 1
        self.assertEqual(cache.splice(prompt)[0], ids)
        full = prompt + reply + s.HY_END + "next"
        got, n, k = cache.splice(full)
        self.assertEqual((list(got), n, k), (cache.encode(full), len(ids), len(emitted)))

    def test_noncanonical_assistant(self):
        s = self.s
        prompt = s.render(dict(messages=[USER], enable_thinking=False))
        ids = s.cache.encode("hel") + s.cache.encode("lo")
        self.assertNotEqual(ids, s.cache.encode("hello"))
        s.cache.remember(prompt, s.cache.encode(prompt), ids)
        text = prompt + "hello" + s.HY_END
        got, _, tail = s.cache.splice(text)
        self.assertEqual(tail, 0)
        self.assertEqual(got, s.cache.encode(text))

    def test_line_cache_matches_whole_encoding(self):
        from concurrent.futures import ThreadPoolExecutor
        s = self.s
        native = hy41_chat.LineTokenCache.for_pack(s.tok, Path(PACK)/"tokenizer.json")
        if native is None:
            self.skipTest("requires RC1 tokenizer")
        cases = ["plain", " \r\n\n", "12,400", "\t \n", "中文", "🗃️", "λ", "__x9()", " \u0301", s.HY_END,
                 "<think:opensource>", "\n\n###", "\u00a0", "...\r\n", "<arg_value:opensource>"]
        prompts = [("".join(cases[i:] + cases[:i]) + "\nA" + str(i) + "\n")*12 for i in range(len(cases))]
        want = [s.cache.encode(p) for p in prompts]
        for chunk in (1, 11, 64, 93, 256):
            pieces = hy41_chat.LineTokenCache(s.tok, chunk=chunk, capacity=8192)
            with ThreadPoolExecutor(8) as pool:
                self.assertEqual(list(pool.map(pieces.encode, prompts * 2)), want * 2)
            self.assertLessEqual(pieces.bytes, pieces.capacity)
            self.assertFalse(pieces.active)
        self.assertEqual(native.encode("".join(prompts)), s.cache.encode("".join(prompts)))

    def test_raw_continuation(self):
        s = self.s
        body = dict(messages=[USER, dict(role="assistant",content="unclosed pref")],
                    chat_template_kwargs={"raw_last_assistant":True})
        prefix = s.render(body)
        self.assertTrue(prefix.endswith("unclosed pref"))
        s.cache.remember(prefix, s.cache.encode(prefix), [])
        ids, p, a = s.cache.splice(prefix + "ix")
        self.assertEqual((p,a), (0,0))
        self.assertEqual(ids, s.cache.encode(prefix + "ix"))

    def test_no_partial_assistant_or_changed_history(self):
        s = self.s
        prompt = s.render(dict(messages=[USER],enable_thinking=False))
        s.cache.remember(prompt, s.cache.encode(prompt), s.cache.encode("Voilà 😀"))
        changed = prompt + "Voilà 👋" + s.HY_END
        ids, _, tail = s.cache.splice(changed)
        self.assertEqual(tail, 0)
        self.assertEqual(ids, s.cache.encode(changed))
        self.assertEqual(s.cache.splice(changed.replace("file", "book"))[1:], (0,0))
        cache = hy41_chat.PromptCache(s.tok, max_tokens=2)
        cache.remember(prompt, s.cache.encode(prompt), [])
        self.assertEqual(cache.splice(prompt)[1:], (0,0))


if __name__ == "__main__":
    unittest.main()
