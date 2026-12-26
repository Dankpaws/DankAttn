"""Qwen4 tool-call parsing (server/qwen4_tools.py), and the Qwen4 front end end to end on the fake engine.

The end-to-end class starts server/dankattn_server.py on tests/fake/fake_engine.py with scripted replies
built from real Qwen4 token ids; it needs a Qwen4 checkpoint directory ($QWEN4_DIR, see
test_qwen4_chat.py) and the server's dependencies (uvicorn).

  python3 -m unittest tests/test_qwen4_tools.py -v
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(_ROOT, "server"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine_frontend import ToolCallError
from qwen4_tools import CALL_CLOSE as C, CALL_OPEN as O, parse_content

TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"}, "n": {"type": "integer"}, "opts": {"type": "object"},
    "tags": {"type": "array", "items": {"type": "string"}}, "flag": {"type": "boolean"},
    "mode": {"enum": ["a", "b"]}, "maybe": {"anyOf": [{"type": "null"}, {"type": "number"}]}}}}}]


def call(*params, name="read", nl="\n"):
    body = "".join(f"<parameter={k}>{nl}{v}{nl}</parameter>{nl}" for k, v in params)
    return f"{O}{nl}<function={name}>{nl}{body}</function>{nl}{C}"


def args(calls, i=0):
    return json.loads(calls[i]["function"]["arguments"])


class TestParse(unittest.TestCase):
    def test_strict_string_literal_and_local_ref_survive_delivery(self):
        from qwen4_grammar import ToolGrammar
        from qwen4_tools import validators_for

        for raw in ("123", "true", "null"):
            for prop in ({"const": raw}, {"$ref": "#/$defs/string"}, {"type": ["string", "null"], "enum": [raw]}):
                schema = {"type": "object", "properties": {"path": prop}, "required": ["path"],
                          "$defs": {"string": {"type": "string", "enum": [raw]}}}
                tools = [{"type": "function", "function": {"name": "read", "strict": True, "parameters": schema}}]
                text = call(("path", raw))
                self.assertEqual(ToolGrammar(tools, required=True).forced_prefix(), text)
                _, calls = parse_content(text, tools, validators=validators_for(tools))
                self.assertEqual(args(calls), {"path": raw})

    def test_string_ref_and_const_inside_nullable_unions(self):
        from qwen4_grammar import ToolGrammar
        from qwen4_tools import validators_for

        for prop in ({"anyOf": [{"$ref": "#/$defs/string"}, {"type": "null"}]},
                     {"oneOf": [{"const": "123"}, {"type": "null"}]}):
            schema = {"properties": {"path": prop}, "required": ["path"], "$defs": {"string": {"type": "string"}}}
            tools = [{"name": "read", "strict": True, "parameters": schema}]
            validators = validators_for(tools)
            for raw, value in (("123", "123"), ("null", None)):
                text = call(("path", raw))
                g = ToolGrammar(tools, required=True)
                self.assertTrue(g.feed(text) and g.accepts_eos())
                _, calls = parse_content(text, tools, validators=validators)
                self.assertEqual(args(calls), {"path": value})

    def test_schema_aware_values(self):
        content, calls = parse_content(
            "Let me look." + call(("path", "123"), ("n", "5"), ("opts", '{"a": 1}'), ("tags", '["x"]'),
                                  ("flag", "true"), ("mode", "null"), ("maybe", "2.5"), ("extra", "[1, 2]")), TOOLS)
        self.assertEqual(content, "Let me look.")
        self.assertEqual(calls[0]["function"]["name"], "read")
        self.assertEqual(args(calls), {"path": "123", "n": 5, "opts": {"a": 1}, "tags": ["x"], "flag": True,
                                       "mode": "null", "maybe": 2.5, "extra": [1, 2]})

    def test_raw_string_when_value_does_not_fit_its_type(self):
        _, calls = parse_content(call(("n", "five"), ("path", "null")), TOOLS)
        self.assertEqual(args(calls), {"n": "five", "path": "null"})

    def test_python_booleans(self):
        # Qwen4 often writes a boolean as Python's True / False; a boolean schema decodes it to a JSON boolean
        _, calls = parse_content(call(("flag", "True")) + call(("flag", "False")) + call(("flag", " True ")), TOOLS)
        self.assertEqual([args(calls, i) for i in range(3)], [{"flag": True}, {"flag": False}, {"flag": True}])
        # only for a boolean schema, and only these two spellings
        _, calls = parse_content(call(("path", "True"), ("opts", "False")) + call(("flag", "TRUE")), TOOLS)
        self.assertEqual(args(calls, 0), {"path": "True", "opts": "False"})
        self.assertEqual(args(calls, 1), {"flag": "TRUE"})

    def test_multiline_values_crlf_and_parallel_calls(self):
        code = "def f():\n    return '<parameter=x>'\n"
        _, calls = parse_content(call(("path", code)) + "\n" + call(("path", "b"), nl="\r\n"), TOOLS)
        self.assertEqual([args(calls, 0), args(calls, 1)], [{"path": code}, {"path": "b"}])

    def test_zero_argument_call(self):
        _, calls = parse_content(f"{O}\n<function=now>\n</function>\n{C}", TOOLS)
        self.assertEqual((calls[0]["function"]["name"], args(calls)), ("now", {}))

    def test_repairs_missing_and_misspelled_close(self):
        txt = f"{O}\n<function=read>\n<parameter=path>\na.txt\n<parameter=n>\n3\n</parameter1>\n</function>\n{C}"
        self.assertEqual(args(parse_content(txt, TOOLS)[1]), {"path": "a.txt", "n": 3})
        txt = f"{O}\n<function=read>\n<parameter=path>\na.txt\n</function>\n{C}"
        self.assertEqual(args(parse_content(txt, TOOLS)[1]), {"path": "a.txt"})

    def test_whitespace_is_data(self):
        for value in ("    line", "\tline\n", "  ", "x\n\n", "\n    x  "):
            for enabled in (False, True):
                self.assertEqual(parse_content(value, TOOLS, enabled=enabled), (value, []))
            self.assertEqual(args(parse_content(call(("path", value)), TOOLS)[1])["path"], value)

    def test_quoted_tags_are_text(self):
        text = "Qwen writes <tool_call> then <function=x> as plain text."
        self.assertEqual(parse_content(text, TOOLS), (text, []))

    def test_fail_closed(self):
        for text, code in ((f"Sure.{O}\n<function=read>\n<parameter=path>\na", "incomplete_tool_call"),
                           (f"{O}\nnot a call\n{C}", "malformed_tool_call"),
                           (f"{O}\n<function=read>\njunk\n</function>\n{C}", "malformed_tool_call"),
                           (f"x{C}", "malformed_tool_call"),
                           (f"{O}{O}\n<function=read>\n</function>\n{C}", "malformed_tool_call")):
            with self.assertRaises(ToolCallError, msg=text) as cm:
                parse_content(text, TOOLS)
            self.assertEqual(cm.exception.code, code)

    def test_truncated_keeps_content_before_the_call(self):
        self.assertEqual(parse_content(f"Sure.{O}\n<function=read>\n<para", TOOLS, truncated=True), ("Sure.", []))
        two = call(("path", "a")) + f"{O}\n<function=re"
        self.assertEqual(len(parse_content(two, TOOLS, truncated=True)[1]), 1)

    def test_tools_disabled_spells_markers_out(self):
        self.assertEqual(parse_content(f"{O}x{C}", TOOLS, enabled=False), ("<tool_call>x</tool_call>", []))

    def test_strict_only_validators_pass_non_strict_and_enforce_strict(self):
        from qwen4_tools import validators_for
        tools = [
            {"type": "function", "function": {"name": "shell", "parameters": {
                "type": "object", "required": ["command"], "additionalProperties": False,
                "properties": {"command": {"type": "string"}},
            }}},
            {"type": "function", "function": {"name": "strict_edit", "strict": True, "parameters": {
                "type": "object", "required": ["path"], "additionalProperties": False,
                "properties": {"path": {"type": "string"}},
            }}},
        ]
        vals = validators_for(tools, strict_only=True)
        # Non-strict tool with extra field passes through to client so model can self-correct.
        extra = f"{O}\n<function=shell>\n<parameter=command>\nls\n</parameter>\n<parameter=background>\ntrue\n</parameter>\n</function>\n{C}"
        _, calls = parse_content(extra, tools, validators=vals)
        self.assertEqual(args(calls), {"command": "ls", "background": True})
        # Strict tool still fails closed on schema violation.
        bad_strict = f"{O}\n<function=strict_edit>\n<parameter=other>\nx\n</parameter>\n</function>\n{C}"
        with self.assertRaises(ToolCallError) as cm:
            parse_content(bad_strict, tools, validators=vals)
        self.assertEqual(cm.exception.code, "invalid_tool_arguments")
        # Unknown function still fails closed even under strict_only.
        unknown = f"{O}\n<function=nope>\n<parameter=x>\n1\n</parameter>\n</function>\n{C}"
        with self.assertRaises(ToolCallError) as cm:
            parse_content(unknown, tools, validators=vals)
        self.assertEqual(cm.exception.code, "malformed_tool_call")


from test_qwen4_chat import COMPAT  # noqa: E402

try:
    import uvicorn  # noqa: F401
    HAVE_SERVER_DEPS = True
except ImportError:
    HAVE_SERVER_DEPS = False


@unittest.skipIf(COMPAT is None or not HAVE_SERVER_DEPS, "needs a Qwen4 checkpoint directory and the server's dependencies")
class TestEndToEnd(unittest.TestCase):
    """Real front end, fake engine replaying scripted Qwen4 token ids (one reply per request, in order)."""

    @classmethod
    def setUpClass(cls):
        from qwen4_chat import SegmentTokenizer
        st = SegmentTokenizer(os.path.join(COMPAT, "tokenizer.json"))
        sp = lambda s: st.tokenize_segment(s, allow_special=True)  # noqa: E731
        dt = lambda s: st.tokenize_segment(s, allow_special=False)  # noqa: E731
        end = sp("<|im_end|>")
        good = (dt("Need the file.") + sp("</think>") + dt("Reading it.") + sp("<tool_call>")
                + dt("\n<function=read>\n<parameter=path>\n123\n</parameter>\n<parameter=n>\n5\n</parameter>\n</function>\n")
                + sp("</tool_call>") + end)
        quoted = dt("ok") + sp("</think>") + dt("Use <tool_call> tags </think> like this.") + end
        unclosed = (dt("hm") + sp("</think>") + dt("Calling.") + sp("<tool_call>")
                    + dt("\n<function=read>\n<parameter=path>\nx") + end)
        cls.code = "    x = 1  \n    y = 2\n"
        code = sp("</think>") + dt(cls.code) + end
        cls.replies = [good, good, quoted, unclosed, unclosed, unclosed, good, code, code]
        why = dt("Reason.")
        cls.reason_tokens = len(why)
        missing = why + end
        closed = why + sp("</think>") + sp("<|endoftext|>")
        answer = dt("OK") + end
        tool = good[good.index(sp("<tool_call>")[0]):]
        cls.replies.extend([missing, answer, closed, answer, missing, tool, missing, end, closed, end,
                            missing, missing, missing, missing, missing, good])
        cls.replies.extend([good] * 8)  # two adapters × JSON/SSE × strict/non-strict
        cls.tmp = tempfile.mkdtemp(prefix="q4fe-")
        pack = os.path.join(cls.tmp, "pack")
        os.mkdir(pack)
        for f in ("tokenizer.json", "chat_template.jinja"):
            shutil.copy(os.path.join(COMPAT, f), pack)
        engine = os.path.join(cls.tmp, "engine")
        shutil.copy(os.path.join(_ROOT, "tests", "fake", "fake_engine.py"), engine)
        os.chmod(engine, 0o755)
        with open(os.path.join(cls.tmp, "replies.json"), "w") as f:
            json.dump(cls.replies, f)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            cls.port = s.getsockname()[1]
        env = dict(os.environ, FAKE_REPLIES=os.path.join(cls.tmp, "replies.json"))
        cls.log = open(os.path.join(cls.tmp, "server.log"), "w")
        cls.proc = subprocess.Popen(
            [sys.executable, os.path.join(_ROOT, "server", "dankattn_server.py"), "--pack", pack,
             "--engine", engine, "--cap", "65536",
             "--port", str(cls.port)], env=env, stdout=cls.log, stderr=subprocess.STDOUT)
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{cls.port}/health", timeout=1)
                break
            except Exception:
                time.sleep(0.2)

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        try:
            cls.proc.wait(10)
        except subprocess.TimeoutExpired:
            cls.proc.kill()
            cls.proc.wait(10)
        cls.log.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def post(self, body, path="/v1/chat/completions"):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as f:
                raw = f.read().decode()
                status = f.status
        except urllib.error.HTTPError as e:
            raw, status = e.read().decode(), e.code
            e.close()
        if body.get("stream"):
            return status, [json.loads(line[6:]) for line in raw.splitlines()
                            if line.startswith("data: ") and line != "data: [DONE]"]
        return status, json.loads(raw)

    def body(self, **kw):
        return dict(messages=[{"role": "user", "content": "read 123"}], tools=TOOLS, **kw)

    def test_sequence(self):  # replies are consumed in order, so one test walks them
        # 1. complete call, non-streaming: string param stays a string
        st, r = self.post(self.body(max_tokens=200))
        m = r["choices"][0]
        self.assertEqual((st, m["finish_reason"], m["message"]["content"], m["message"]["reasoning_content"]),
                         (200, "tool_calls", "Reading it.", "Need the file."))
        self.assertEqual(json.loads(m["message"]["tool_calls"][0]["function"]["arguments"]), {"path": "123", "n": 5})
        # 2. same, streaming
        st, ev = self.post(self.body(max_tokens=200, stream=True))
        text = "".join((e["choices"][0]["delta"].get("content") or "") for e in ev if e.get("choices"))
        calls = [c for e in ev if e.get("choices") for c in e["choices"][0]["delta"].get("tool_calls", [])]
        self.assertEqual((st, text, len(calls)), (200, "Reading it.", 1))
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"path": "123", "n": 5})
        # 3. tags spelled in ordinary tokens stay text, in content and reasoning alike
        st, r = self.post(self.body(max_tokens=200))
        self.assertEqual(r["choices"][0]["message"]["content"], "Use <tool_call> tags </think> like this.")
        self.assertNotIn("tool_calls", r["choices"][0]["message"])
        # 4. unclosed call, model ended the turn: typed error, no markup as content
        st, r = self.post(self.body(max_tokens=200))
        self.assertEqual((st, r["error"]["code"]), (500, "incomplete_tool_call"))
        # 5. same, streaming: error event; the text before the call was already sent
        st, ev = self.post(self.body(max_tokens=200, stream=True))
        self.assertEqual(ev[-1]["error"]["code"], "incomplete_tool_call")
        self.assertNotIn("function=", json.dumps(ev))
        # 6. cut by max_tokens inside the call: content before it, finish_reason length
        st, r = self.post(self.body(max_tokens=len(self.replies[5]) - 2))
        m = r["choices"][0]
        self.assertEqual((st, m["finish_reason"], m["message"]["content"]), (200, "length", "Calling."))
        # 7. tools turned off for the request: the call stays visible text, nothing is parsed
        st, r = self.post(self.body(max_tokens=200, tool_choice="none"))
        self.assertIn("<tool_call>", r["choices"][0]["message"]["content"])
        self.assertNotIn("tool_calls", r["choices"][0]["message"])
        # 8/9. The same code must survive both transports byte for byte.
        st, r = self.post(self.body(max_tokens=200, tool_choice="none"))
        self.assertEqual((st, r["choices"][0]["message"]["content"]), (200, self.code))
        st, ev = self.post(self.body(max_tokens=200, stream=True))
        text = "".join((c["delta"].get("content") or "") for e in ev for c in e["choices"])
        self.assertEqual((st, text), (200, self.code))

        # One bounded continuation, no leaked control tokens or reasoning in the answer.
        st, reply = self.post(self.body(max_tokens=200))
        choice = reply["choices"][0]
        self.assertEqual((st, choice["finish_reason"], choice["message"]),
                         (200, "stop", dict(role="assistant", reasoning_content="Reason.", content="OK")))
        usage = reply["usage"]
        self.assertEqual(usage["completion_tokens_details"]["reasoning_tokens"], self.reason_tokens + 1)
        self.assertEqual(usage["completion_tokens"], self.reason_tokens + 2)
        self.assertEqual(usage["dankattn"]["answer_continuations"], 1)
        self.assertEqual(usage["dankattn"]["prefill_ms"], 2)
        st, stream = self.post(self.body(max_tokens=200, stream=True, stream_options={"include_usage": True}))
        chunks = [c for e in stream for c in e["choices"]]
        self.assertEqual([c["finish_reason"] for c in chunks if c.get("finish_reason")], ["stop"])
        self.assertEqual("".join(c["delta"].get("content", "") for c in chunks), "OK")
        self.assertEqual("".join(c["delta"].get("reasoning_content", "") for c in chunks), "Reason.")
        self.assertEqual(stream[-1]["usage"], usage)
        st, reply = self.post(self.body(max_tokens=200))
        choice = reply["choices"][0]
        self.assertEqual((st, choice["finish_reason"], choice["message"]["content"]), (200, "tool_calls", None))
        self.assertEqual(len(choice["message"]["tool_calls"]), 1)

        # Another stop instead of an answer is terminal. No recursive retry or success marker.
        st, reply = self.post(self.body(max_tokens=200))
        self.assertEqual((st, reply["error"]["type"], reply["error"]["code"]),
                         (422, "invalid_request_error", "empty_response"))
        st, stream = self.post(self.body(max_tokens=200, stream=True))
        self.assertEqual(stream[-1]["error"]["code"], "empty_response")
        self.assertFalse(any(c.get("finish_reason") for e in stream for c in e.get("choices", [])))
        for opts in (dict(dankattn_strict=True), dict(logprobs=True), dict(presence_penalty=1.0)):
            st, reply = self.post(self.body(max_tokens=200, **opts))
            self.assertEqual((st, reply["error"]["code"]), (422, "empty_response"))
        st, reply = self.post(self.body(max_tokens=self.reason_tokens + 1))
        self.assertEqual(reply["choices"][0]["finish_reason"], "length")
        st, reply = self.post(self.body(max_tokens=200, stop="<|im_end|>"))
        self.assertEqual(reply["choices"][0]["finish_reason"], "stop")
        st, reply = self.post(self.body(max_tokens=200))
        self.assertEqual(reply["choices"][0]["finish_reason"], "tool_calls")

        # Replay the same out-of-schema call through both adapters. The fake engine
        # ignores masks, so this exercises the final check before client delivery.
        schema = {"type": "object", "properties": {"path": {"type": "string"},
                                                   "n": {"type": "integer", "maximum": 4}}}
        for path in ("/v1/messages", "/v1/responses"):
            for stream in (False, True):
                for strict in (True, False):
                    with self.subTest(path=path, stream=stream, strict=strict):
                        if path == "/v1/messages":
                            body = dict(messages=[{"role": "user", "content": "read"}], max_tokens=200,
                                        tools=[dict(name="read", input_schema=schema, strict=strict)])
                        else:
                            body = dict(input="read", max_output_tokens=200,
                                        tools=[dict(type="function", name="read", parameters=schema, strict=strict)])
                        st, result = self.post(dict(body, stream=stream), path)
                        if strict:
                            if stream:
                                expected = "error" if path == "/v1/messages" else "response.failed"
                                self.assertEqual(result[-1]["type"], expected)
                                self.assertIn("invalid_tool_arguments", json.dumps(result[-1]))
                            else:
                                self.assertEqual(result["error"]["code"], "invalid_tool_arguments")
                            self.assertNotIn('"tool_use"', json.dumps(result))
                            self.assertNotIn('"function_call"', json.dumps(result))
                            continue
                        self.assertEqual(st, 200)
                        if path == "/v1/messages":
                            args = ([json.loads(e["delta"]["partial_json"]) for e in result
                                     if e.get("delta", {}).get("type") == "input_json_delta"] if stream else
                                    [b["input"] for b in result["content"] if b["type"] == "tool_use"])
                        else:
                            items = result if stream else result["output"]
                            kind = "response.function_call_arguments.done" if stream else "function_call"
                            args = [json.loads(e["arguments"]) for e in items if e["type"] == kind]
                        self.assertEqual(args, [{"path": "123", "n": 5}])


if __name__ == "__main__":
    unittest.main()
