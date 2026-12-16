"""Pack-free replay through the actual Qwen decoder, continuation, JSON and SSE paths."""
import asyncio
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_contracts import Engine, Request, tokens
from test_qwen4_tools import call
from test_streaming_tools_and_schema_qa import _ByteTok
import engine_frontend as ef
import qwen4_tools as qt
from qwen4_chat import Qwen4Reply

TOK = _ByteTok()
END, CLOSE = TOK.IM_END, TOK.THINK_CLOSE
MARKERS = {TOK.TOOL_OPEN: qt.CALL_OPEN, TOK.TOOL_CLOSE: qt.CALL_CLOSE}
SPECIAL = {value: [key] for key, value in MARKERS.items()}
TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {
    "type": "object", "required": ["path"], "additionalProperties": False,
    "properties": {"path": {"type": "string"}, "n": {"type": "integer", "minimum": 1},
                   "opts": {"type": "object"}, "flag": {"type": "boolean"},
                   "mode": {"enum": ["a", "b"]}, "tags": {"type": "array", "items": {"type": "string"}}}
}}}]
VALIDATORS = qt.validators_for(TOOLS)


def encode(text):
    """Only parser markers denote special tokens. Literal XML stays ordinary data."""
    return [i for ch in text for i in SPECIAL.get(ch, ch.encode())]


async def replay(first, stream, second=None, limit=18000):
    q = asyncio.Queue()
    sp = Qwen4Reply(TOK, True, CLOSE, [END], MARKERS)
    submitted = []

    def emit(ids):
        for item in [*ids, END, tokens("", generated=len(ids))[0]]:
            q.put_nowait(item)

    emit(first)

    async def submit(prefix, left):
        submitted.append((prefix, left))
        if second is None or len(submitted) != 1:
            raise AssertionError("unexpected continuation")
        emit(second)
        return 2

    async def on_end(choice, stats):
        return await sp.end(choice, stats, [9], limit, submit)

    response = await ef.run_chat_completion_n(
        Request(), {"stream": stream}, Engine(), [(1, q, sp)], rid="test", created=1,
        model_id="qwen4", max_new=20000, stop_strs=[], on_end=on_end, use_tools=True,
        tool_start=qt.CALL_OPEN, tool_strip_re=qt.STRIP_RE, tools_take_truncated=True,
        parse_tools_for_sp=lambda s, truncated: qt.parse_content(
            s.content, TOOLS, validators=VALIDATORS, truncated=truncated))
    if not stream:
        if isinstance(response, dict):
            return response["choices"][0], response["usage"], submitted
        return json.loads(response.body), response.status_code, submitted

    chunks = [chunk async for chunk in response.body_iterator]
    events = [json.loads(chunk[6:]) for chunk in chunks if chunk.strip() != "data: [DONE]"]
    if "error" in events[-1]:
        assert "[DONE]" not in chunks[-1] and not any(
            c["finish_reason"] or c["delta"].get("tool_calls") or c["delta"].get("content")
            for e in events[:-1] for c in e["choices"])
        return events[-1], None, submitted
    assert chunks[-1].strip() == "data: [DONE]"
    choices = [c for e in events for c in e["choices"]]
    msg = {k: "".join(c["delta"].get(k, "") for c in choices)
           for k in ("content", "reasoning_content")}
    msg["tool_calls"] = [t for c in choices for t in c["delta"].get("tool_calls", [])]
    return dict(message=msg, finish_reason=choices[-1]["finish_reason"]), events[-1]["usage"], submitted


class ToolValidity(unittest.TestCase):
    def test_openchamber_msg4(self):
        # Synthetic padding preserves the recorded count without storing session data.
        tail = "</parameter>\n</function>\n</tool_call><|im_end|>"
        suffix = encode("</parameter>\n</function>\n") + [TOK.TOOL_CLOSE]
        # The old splitter counted IM_END as reasoning. The engine excludes it.
        first = [ord("x")] * (16575 - len(suffix)) + suffix
        self.assertTrue(TOK.decode(first + [END]).endswith(tail))
        for stream in (False, True):
            second = encode(call(("path", "123")))
            result, usage, sent = asyncio.run(replay(first, stream, second))
            self.assertEqual(sent, [([9] + first + [CLOSE], 18000 - 16576)])
            self.assertEqual(usage["completion_tokens_details"]["reasoning_tokens"], 16576)
            self.assertEqual(usage["completion_tokens"], 16576 + len(second))
            self.assertEqual(usage["dankattn"]["answer_continuations"], 1)
            msg = result["message"]
            self.assertEqual(msg["reasoning_content"], TOK.decode(first))
            self.assertNotIn("<|im_end|>", msg["reasoning_content"])
            self.assertFalse(msg["content"])
            self.assertEqual(result["finish_reason"], "tool_calls")
            self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]), {"path": "123"})

    def test_visible_continuation_after_unclosed_tool_in_reasoning(self):
        hidden = [TOK.TOOL_OPEN] + encode("<function=read>")
        for stream in (False, True):
            result, _, sent = asyncio.run(replay(hidden, stream, encode("OK")))
            self.assertEqual(len(sent), 1)
            self.assertEqual(result["finish_reason"], "stop")
            self.assertEqual(result["message"]["content"], "OK")
            self.assertEqual(result["message"]["reasoning_content"], TOK.decode(hidden))

    def test_controls_inside_thinking(self):
        for stream in (False, True):
            for hidden in ([TOK.TOOL_OPEN], [TOK.TOOL_CLOSE], encode(call(("path", "hidden")))):
                result, _, sent = asyncio.run(replay(hidden + [CLOSE] + encode("OK"), stream))
                self.assertEqual(sent, [])
                self.assertEqual(result["message"]["content"], "OK")
                self.assertFalse(result["message"].get("tool_calls"))
                self.assertEqual(result["message"]["reasoning_content"], TOK.decode(hidden))

    def test_empty_twice_and_context_cap(self):
        for stream in (False, True):
            result, status, sent = asyncio.run(replay([65], stream, []))
            self.assertEqual((result["error"]["code"], status), ("empty_response", None if stream else 422))
            self.assertEqual(len(sent), 1)
            for cap in (1, 2):
                result, _, sent = asyncio.run(replay([65], stream, limit=cap))
                self.assertEqual((result["finish_reason"], sent), ("length", []))

    def test_parallel_parity_and_repair(self):
        raw = 'a&b <tag> "quoted" \\path'
        one = call(("path", raw), ("n", "2.0"), ("flag", "false"), ("tags", '["x"]'),
                   ("opts", '{"x":"a\\nb"}')).replace("</parameter>\n", "", 1)
        text = " Reading. " + one + "\n" + call(("path", "b"))
        for stream in (False, True):
            result, _, _ = asyncio.run(replay([CLOSE] + encode(text), stream))
            msg = result["message"]
            self.assertEqual(msg["content"], " Reading. \n")
            calls = msg["tool_calls"]
            self.assertEqual(len({c["id"] for c in calls}), 2)
            if stream:
                self.assertEqual([c["index"] for c in calls], [0, 1])
            self.assertEqual([json.loads(c["function"]["arguments"]) for c in calls],
                             [{"path": raw, "n": 2, "flag": False, "tags": ["x"], "opts": {"x": "a\nb"}},
                              {"path": "b"}])

    def test_fail_closed(self):
        good = call(("path", "x"))
        cases = [(qt.CALL_CLOSE, "malformed_tool_call"), (good[:-1], "incomplete_tool_call"),
                 (good.replace("</function>", ""), "malformed_tool_call"),
                 (call(name="unknown"), "malformed_tool_call"),
                 (call(("path", "a"), ("path", "b")), "malformed_tool_call"),
                 (call(), "invalid_tool_arguments")]
        for k, v in [("opts", r'{"a":"\q"}'), ("opts", "[]"), ("n", "false"), ("n", "0"),
                     ("tags", "[1]"), ("flag", "1"), ("mode", "c"), ("extra", "true"),
                     ("opts", '{"x":NaN}'), ("opts", r'{"x":"\ud800"}')]:
            cases.append((good + call(("path", "x"), (k, v)), "invalid_tool_arguments"))
        for text, code in cases:
            for stream in (False, True):
                with self.subTest(text=text, stream=stream):
                    result, _, _ = asyncio.run(replay([CLOSE] + encode(text), stream))
                    self.assertEqual(result["error"]["code"], code)

    def test_schema_contract(self):
        for schema in ({"type": ["integer", "null"]}, {"anyOf": [{"type": "null"}, {"type": "number"}]}):
            self.assertIsNone(qt.decode_value("null", schema))
        for tools in (TOOLS * 2, [{"name": "read", "parameters": {"type": "bad"}}]):
            with self.assertRaises(ef.BadRequest):
                qt.validators_for(tools)
        schema = {"properties": {"path": {"$ref": "#/$defs/path"}}, "$defs": {"path": {"type": "string"}}}
        tools = [{"name": "read", "parameters": schema}]
        qt.parse_content(call(("path", "abc")), tools, validators=qt.validators_for(tools))

    def test_history(self):
        for args in ("[1]", [], 1, "null", '{"x":NaN}', r'{"x":"\q"}'):
            body = {"messages": [{"role": "assistant", "tool_calls": [
                {"function": {"name": "read", "arguments": args}}]}]}
            with self.assertRaises(ef.BadRequest):
                ef.normalize_messages(body, object_arguments=True)


if __name__ == "__main__":
    unittest.main()
