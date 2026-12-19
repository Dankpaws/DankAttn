"""Offline fixtures for the synthetic concurrency benchmark."""

import asyncio
from io import BytesIO, StringIO
import json
from pathlib import Path
import plistlib
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import nc_concurrent as bench


def fixture(extra=None, answer="OK"):
    usage = dict(completion_tokens=4, prompt_tokens=300, prompt_tokens_details=dict(cached_tokens=40),
                 dankattn=extra or {})
    events = [
        dict(choices=[dict(delta=dict(role="assistant"))]),
        dict(choices=[dict(delta=dict(reasoning_content="test"))]),
        dict(choices=[dict(delta=dict(content=answer))]),
        dict(choices=[dict(delta={}, finish_reason="stop")]),
        dict(choices=[], usage=usage)]
    return b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events) + b"data: [DONE]\n"


def tool_stream(raw='{"page":7}', uid="one", finish="tool_calls"):
    events = []
    for index, args in enumerate((raw, '{"page":8}')):
        header = dict(index=index, id=f"{uid}{index}", type="function", function=dict(name="read_sensors"))
        for fragment in [header, dict(index=index, function=dict(arguments=args[:3])),
                         dict(index=index, function=dict(arguments=args[3:]))]:
            events.append(dict(choices=[dict(delta=dict(tool_calls=[fragment]))]))
    events.append(dict(choices=[dict(delta={}, finish_reason=finish)],
                       usage=dict(prompt_tokens=100, completion_tokens=20)))
    return BytesIO(b"".join(b"data: " + json.dumps(e).encode() + b"\n" for e in events) + b"data: [DONE]\n")


class Client:
    def __init__(self):
        self.bodies = []

    def records(self, context):
        return 10

    def request(self, path, data):
        assert path == "/v1/chat/completions"
        self.bodies.append(json.loads(data))
        return BytesIO(fixture())


class BenchmarkTests(unittest.TestCase):
    def test_measurement(self):
        extra = dict(accepted_drafts=2, draft_tokens=4, spec_rounds=3, verify_passes=2,
                     verified_tokens=4, token_gaps_ms=[10, 20, 70], first_token_monotonic_ms=250)
        with patch.object(bench, "monotonic", side_effect=[0.25, 0.5, 1]):
            row, msg = bench.read_reply(BytesIO(fixture(extra)), 0, threading.Event())
        self.assertEqual(msg["reasoning_content"], "test")
        self.assertEqual(row["first_chunk_ms"], 250)
        self.assertEqual(row["computed"], 260)
        self.assertEqual(row["chunks"], 2)
        self.assertEqual(row["chunk_gap_ms"]["p99"], 250)
        self.assertEqual(row["token_gap_ms"]["p50"], 20)
        self.assertEqual(row["decode_tokens_s"], 30)
        self.assertEqual(row["acceptance"], 0.5)
        self.assertEqual(row["tokens_per_verification"], 2)
        other = dict(row, first_token_monotonic_ms=300)
        self.assertEqual(bench.aggregate_decode([row, other]), 40)
        other["first_token_monotonic_ms"] = 500
        self.assertEqual(bench.aggregate_decode([row, other]), 30)

    def test_release_and_errors(self):
        row, _ = bench.read_reply(BytesIO(fixture()), 0, threading.Event())
        for key in ("token_gap_ms", "decode_tokens_s", "queue_ms", "acceptance"):
            self.assertIsNone(row[key])
        for data in (fixture()[:-10], fixture(dict(token_gaps_ms=[10])),
                     b'data: {"error": {}}\n', b'data: [DONE]\n'):
            with self.assertRaises(ValueError):
                bench.read_reply(BytesIO(data), 0, threading.Event())

    def test_traces(self):
        args = SimpleNamespace(serial=False, temperature=0, tokens=16, reserve=50000, rounds=3, tool_records=8)
        for case in bench.CASES:
            with self.subTest(case=case):
                client = Client()
                result = bench.trial(client, args, case, 8192, 3)
                bodies = client.bodies
                prompts = [b["messages"] for b in bodies]
                self.assertIsNone(result["aggregate_decode_tokens_s"])
                if case == "shared":
                    self.assertEqual(len({p[0]["content"] for p in prompts}), 1)
                if case == "warm-fork":
                    self.assertEqual(len(prompts), 4)
                    self.assertEqual(len({p[-1]["content"] for p in prompts[1:]}), 3)
                    self.assertEqual(len({p[-1]["content"].split("Reviewer")[0] for p in prompts[1:]}), 1)
                    for p in prompts[1:]:
                        self.assertEqual(p[:2], prompts[0])
                        self.assertEqual(p[2], dict(role="assistant", content="OK", reasoning_content="test"))
                        self.assertEqual(p[3]["role"], "user")
                    workers = [r for r in result["requests"] if r["id"] != "0.prime"]
                    self.assertEqual([r["cached"] for r in workers], [40, 40, 40])
                    self.assertLess(result["workers_seconds"], result["seconds"])
                    self.assertGreater(result["workers_seconds"], 0)
                if case == "independent":
                    self.assertEqual(len({p[0]["content"] for p in prompts}), 3)
                    self.assertEqual(sorted(b["max_tokens"] for b in bodies), [8, 16, 16])
                if case == "tools":
                    self.assertEqual(sorted(map(len, prompts)), [4]*3 + [6]*3 + [8]*3)
                    for p in prompts:
                        self.assertEqual(p[-2]["tool_calls"][0]["id"], p[-1]["tool_call_id"])
                if case == "parent":
                    self.assertEqual(len(prompts), 4)
                    self.assertEqual(prompts[0], prompts[-1][:2])
                    self.assertEqual(prompts[-1][-2]["content"], "OK")
                if case == "arrival":
                    self.assertGreater(len(prompts[-1][0]["content"]), len(prompts[0][0]["content"]))
                if case == "reserve":
                    self.assertTrue(all(b["max_tokens"] == 50000 for b in bodies))
                    self.assertTrue(all(r["correct"] for r in result["requests"]))
                args.serial = True
                reference = bench.trial(Client(), args, case, 8192, 3)
                args.serial = False
                self.assertEqual(bench.signature(reference), bench.signature(result))
                reference["requests"][0]["output_sha256"] = "changed"
                self.assertNotEqual(bench.signature(reference), bench.signature(result))

    def test_streamed_calls(self):
        def parse(**kwargs):
            return bench.read_reply(tool_stream(**kwargs), 0, threading.Event(), 2)
        row, msg = parse()
        self.assertEqual(row["tool_calls"], 2)
        self.assertEqual(row["chunks"], 6)
        self.assertFalse(msg["content"])
        self.assertEqual(row["output_sha256"], parse(uid="random")[0]["output_sha256"])
        self.assertNotEqual(row["output_sha256"], parse(raw='{"page":9}')[0]["output_sha256"])
        for bad in ('{"page":-1}', '{"page":false}', '{}', '{"page":'):
            with self.assertRaises(ValueError):
                parse(raw=bad)
        row, msg = parse(raw='{"page":', finish="length")
        self.assertTrue(row["truncated_tool_block"])
        self.assertNotIn("tool_calls", msg)
        with self.assertRaises(ValueError):
            parse(finish="stop")
        with self.assertRaises(ValueError):
            bench.read_reply(tool_stream(), 0, threading.Event())

    def test_tool_replay(self):
        class CallingClient(Client):
            def request(self, path, data):
                super().request(path, data)
                return tool_stream()

        args = SimpleNamespace(serial=True, temperature=0, tokens=64, rounds=2, tool_records=3)
        for case in ("tools", "session"):
            client = CallingClient()
            bench.trial(client, args, case, 8192, 2)
            for body in client.bodies:
                self.assertEqual(body["tools"], [bench.SENSOR_TOOL])
                messages = body["messages"]
                for i, msg in enumerate(messages):
                    calls = msg.get("tool_calls", [])
                    for j, call in enumerate(calls):
                        result = messages[i + j + 1]
                        self.assertEqual(result["role"], "tool")
                        self.assertEqual(result["tool_call_id"], call["id"])
                        self.assertEqual(result["content"].count("Sensor "), 3)
            history = max((b["messages"] for b in client.bodies), key=len)
            self.assertEqual([bench.page_number(c) for c in history[-3]["tool_calls"]], [7, 8])
            self.assertNotEqual(history[-1]["content"], history[-2]["content"])

    def test_safe_error(self):
        for code, expected in (("malformed_tool_call", "malformed_tool_call"), ("x" * 500, "unknown")):
            error = dict(code=code, message="sensitive text")
            line = b"data: " + json.dumps(dict(error=error)).encode()
            with self.assertRaises(ValueError) as exc:
                bench.read_reply([line], 0, threading.Event())
            self.assertEqual(str(exc.exception), f"server returned a stream error ({expected})")

    def test_session(self):
        progressed = threading.Event()

        class DelayedClient(Client):
            def request(self, path, data):
                reply = super().request(path, data)
                history = json.loads(data)["messages"]
                if len(history) == 4 and "Reviewer 2." in history[-1]["content"]:
                    if not progressed.wait(3):
                        raise AssertionError("unrelated worker stalled")
                if len(history) == 6 and "Reviewer 1." in history[3]["content"]:
                    progressed.set()
                return reply

        args = SimpleNamespace(serial=False, temperature=0.8, tokens=32, rounds=2, tool_records=5)
        client = DelayedClient()
        result = bench.trial(client, args, "session", 8192, 4)
        self.assertTrue(progressed.is_set())
        self.assertTrue(all(b["temperature"] == 0.8 and b["seed"] == 1 for b in client.bodies))
        prompts = [b["messages"] for b in client.bodies]
        self.assertEqual(len(prompts), 11)
        self.assertEqual(prompts[-1][:2], prompts[0])
        self.assertEqual(len(prompts[-1]), 4)
        self.assertEqual(prompts[-1][2]["reasoning_content"], "test")
        self.assertEqual(len({p[3]["content"].split("Reviewer")[0] for p in prompts[1:-1]}), 1)
        self.assertEqual(len({p[-1]["content"] for p in prompts if len(p) == 6}), 3)
        rows = {r["id"]: r for r in result["requests"]}
        for i in range(1, 4):
            self.assertIn(f"Reviewer {i} checked 10 readings", prompts[-1][-1]["content"])
            turns = [p for p in prompts[1:-1] if f"Reviewer {i}." in p[3]["content"]]
            self.assertEqual([len(p) for p in turns], [4, 6, 8])
            self.assertEqual(turns[0][:3], prompts[-1][:3])
            self.assertEqual([rows[f"{i}.{j}"]["limit"] for j in range(3)],
                             [16, 32, 16] if i % 2 else [32, 16, 32])
            for prev, new in zip(turns, turns[1:]):
                self.assertEqual(new[:-2], prev)
                self.assertEqual(new[-2]["content"], "OK")
                self.assertEqual(new[-2]["reasoning_content"], "test")
                self.assertEqual(new[-2]["tool_calls"][0]["id"], new[-1]["tool_call_id"])
            last = rows[f"{i}.2"]
            self.assertLessEqual(last["start_s"] + last["seconds"], rows["0.resume"]["start_s"])
        self.assertLess(result["workers_seconds"], result["seconds"])
        args.serial = True
        serial = bench.trial(Client(), args, "session", 8192, 4)
        self.assertEqual(bench.signature(result), bench.signature(serial))
        args.temperature = 0
        greedy = bench.trial(Client(), args, "session", 8192, 4)
        self.assertNotEqual(bench.signature(result), bench.signature(greedy))

    def test_server_templates(self):
        # Exercise the real route and formatter without weights or sockets.
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "server"), *sys.path]):
            try:
                from fastapi import FastAPI, Request
                from engine_frontend import register_common_routes
                from nemochonk_chat import encode_chat
            except ModuleNotFoundError as exc:
                self.skipTest(f"requires server dependencies: {exc}")

        controls = {}
        tok = SimpleNamespace(special=lambda name: controls.setdefault(name, 256 + len(controls)),
                              encode=lambda text: SimpleNamespace(ids=list(text.encode())))
        app = FastAPI()
        register_common_routes(app, object(), "nemochonk", 8192, lambda: 1, None, tok,
                               encode_fn=lambda body: encode_chat(tok, body)[0])
        tokenize = next(r.endpoint for r in app.routes if r.path == "/tokenize")

        async def encode(body):
            async def receive():
                return dict(type="http.request", body=json.dumps(body).encode())
            reply = await tokenize(Request(dict(type="http", app=app), receive))
            self.assertEqual(reply["count"], len(reply["tokens"]))
            self.assertEqual(reply["max_model_len"], 8192)
            return reply["tokens"]

        args = SimpleNamespace(serial=True, temperature=0, tokens=16, rounds=2, tool_records=3)
        client = Client()
        bench.trial(client, args, "warm-fork", 8192, 2)
        root, left, right = [asyncio.run(encode(body)) for body in client.bodies]
        self.assertEqual(left[:len(root)], root)
        self.assertEqual(right[:len(root)], root)
        self.assertEqual(left[len(root):len(root)+10],
                         [controls["[THINK]"], *b"test", controls["[/THINK]"], *b"OK",
                          controls["</s>"], controls["[INST]"]])
        self.assertNotEqual(left, right)
        client = Client()
        bench.trial(client, args, "tools", 8192, 1)
        first, second = [asyncio.run(encode(body)) for body in client.bodies]
        self.assertEqual(second[:len(first)], first)
        for marker in ("[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]"):
            self.assertEqual(second.count(controls[marker]), 2)

        client = Client()
        bench.trial(client, args, "session", 8192, 4)
        root, *turns, resume = [asyncio.run(encode(body)) for body in client.bodies]
        self.assertEqual(resume[:len(root)], root)
        self.assertNotIn(controls["[TOOL_CALLS]"], resume)
        self.assertEqual(len(turns), 9)
        for i in range(0, len(turns), 3):
            prior = root
            for j, ids in enumerate(turns[i:i+3]):
                self.assertEqual(ids[:len(prior)], prior)
                self.assertEqual(ids.count(controls["[THINK]"]), j + 1)
                for marker in ("[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]"):
                    self.assertEqual(ids.count(controls[marker]), j)
                prior = ids

    def test_cli_reference(self):
        answer = "OK"

        def respond(request, timeout):
            body = json.loads(request.data)
            if request.full_url.endswith("/tokenize"):
                n = body["messages"][0]["content"].count("Sensor ")
                return BytesIO(json.dumps(dict(count=60+15*n, max_model_len=2048)).encode())
            self.assertTrue(request.full_url.endswith("/v1/chat/completions"))
            self.assertTrue(body["stream_options"]["include_usage"])
            return BytesIO(fixture(answer=answer))

        def execute(*options):
            args = ["bench", "--contexts", "512", "--streams", "1", "--cases", "independent", *options]
            with patch.object(sys, "argv", args), patch.object(sys, "stdout", StringIO()) as out, \
                    patch.object(bench.urllib.request, "urlopen", side_effect=respond):
                code = bench.main()
            return code, out.getvalue()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "serial.jsonl"
            code, report = execute("--serial")
            self.assertEqual(code, 0)
            path.write_text(report)
            self.assertEqual(execute("--reference", str(path))[0], 0)
            self.assertEqual(execute("--reference", str(path), "--temperature", "0.0")[0], 0)
            self.assertEqual(execute("--reference", str(path), "--temperature", "0.8")[0], 1)
            answer = "different"
            code, report = execute("--reference", str(path))
            self.assertEqual(code, 1)
            self.assertFalse(json.loads(report)["match"])

    def test_samples(self):
        device = {"PerformanceStatistics": {"Device Utilization %": 72, "In use system memory": 80 * 2**30}}
        stop, samples = threading.Event(), []
        with patch.object(bench.sys, "platform", "darwin"), patch.object(
                bench.subprocess, "check_output", side_effect=[b"2048", plistlib.dumps([device])]), \
                patch.object(stop, "wait", side_effect=lambda _: stop.set()):
            bench.sample_resources(999, stop, samples)
        self.assertEqual(samples, [dict(rss_mib=2, gpu_pct=72, gpu_system_mib=81920)])


if __name__ == "__main__":
    unittest.main()
