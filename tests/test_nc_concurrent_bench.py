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
        args = SimpleNamespace(serial=False, tokens=16, reserve=50000, rounds=3, tool_records=8)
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
                    self.assertEqual(sorted(map(len, prompts)), [4]*3 + [7]*3 + [10]*3)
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

        args = SimpleNamespace(serial=True, tokens=16, rounds=2, tool_records=3)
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
            answer = "different"
            code, report = execute("--reference", str(path))
            self.assertEqual(code, 1)
            self.assertFalse(json.loads(report)["match"])

    def test_samples(self):
        device = {"PerformanceStatistics": {"Device Utilization %": 72}}
        stop, samples = threading.Event(), []
        with patch.object(bench.sys, "platform", "darwin"), patch.object(
                bench.subprocess, "check_output", side_effect=[b"2048", plistlib.dumps([device])]), \
                patch.object(stop, "wait", side_effect=lambda _: stop.set()):
            bench.sample_resources(999, stop, samples)
        self.assertEqual(samples, [dict(rss_mib=2, gpu_pct=72)])


if __name__ == "__main__":
    unittest.main()
