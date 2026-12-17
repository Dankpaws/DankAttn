"""Bounded, request-local orchestration over the existing Thousand Minds engine."""
import asyncio
import json
import os
import re
import sys
import time
import uuid

from fastapi.responses import StreamingResponse
from jsonschema import Draft202012Validator, SchemaError
from referencing import Registry
from referencing.exceptions import Unresolvable

from engine_frontend import BadRequest, ClientGone, Unavailable
import minds_solve as solve
import native_pool


TOOLS = ("solve", "parallel", "transform", "verify", "repair", "compare", "plan")
GUIDE = {
    "solve": "Solve carefully. Check the result and preserve the requested answer format.",
    "parallel": "Complete the independent tasks. Label each result and keep them in input order.",
    "transform": "Identify the common edit in the examples or instructions. Apply it consistently to all targets. Preserve unrelated code.",
    "verify": "Check each candidate against the stated criteria. Cite counterexamples and distinguish untested claims.",
    "repair": "Use the failure feedback to diagnose the defect. Return the complete corrected solution.",
    "compare": "Compare the alternatives against the criteria. Identify disagreements, tradeoffs and a recommendation.",
    "plan": "Give a compact numbered plan. Cover each explicit requirement first. Include dependencies, parallel work, stopping conditions and checks. No diagrams or introductory text. Use at most 100 words.",
}
# Cheap eligibility gate. Avoid a model classification call on every chat turn.
INTENT = re.compile(
    r"\b(solve|calculate|compute|prove|derive|equation|probability|optimi[sz]e|algorithm|"
    r"implement|write (?:a |an )?(?:python|function|program)|debug|repair|fix|failing|traceback|"
    r"refactor|transform|migrate|rewrite (?:each|all)|parallel|independent tasks|"
    r"verify|validate|check (?:this|these|whether)|compare|tradeoffs?|versus|alternatives?|"
    r"plan|strategy|dependencies)\b|\d\s*[-+*/×÷^]\s*\d", re.I)


def chat_options(body, params):
    """Return the native job or leave the entire request on the linear path."""
    value = body.get("native", os.getenv("DANKATTN_NATIVE", "direct"))
    if value is False:
        value = "direct"
    elif value is True:
        value = "auto"
    opts = dict(value) if isinstance(value, dict) else {"mode": value}
    mode = opts.get("mode", "auto")
    if mode not in ("direct", "auto", "max"):
        raise BadRequest("native mode must be direct, auto or max")
    if mode == "direct":
        return "direct", None
    tool = opts.pop("tool", None)
    if tool is not None and tool not in TOOLS:
        raise BadRequest("unknown native tool")
    messages = body["messages"]
    text = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ("system", "developer", "user", "assistant") or message.get("tool_calls"):
            return mode + ":direct", None
        part = message.get("content")
        if isinstance(part, list) and all(isinstance(p, dict) and p.get("type") == "text" and
                                          isinstance(p.get("text"), str) for p in part):
            part = "\n".join(p["text"] for p in part)
        if not isinstance(part, str):
            return mode + ":direct", None
        text.append(part)
    if (messages[-1]["role"] != "user" or params["n"] != 1 or params["stop_strs"]
            or params["logprobs"] or params["penalties"] != (0, 0, 1, ())
            or body.get("reasoning_effort") not in (None, "off", "none")
            or any(body.get(k) for k in ("tools", "functions", "tool_choice", "prediction",
                                         "start_group", "thinking_budget", "enable_thinking", "chat_template_kwargs",
                                         "dankattn_strict", "opus_strict", "response_format"))
            or (not tool and mode == "auto" and not INTENT.search(text[-1]))):
        return mode + ":direct", None
    opts.update(messages=messages, mode=mode, seed=params["seed"],
                max_tokens=params["max_new"], top_k=params["top_k"] or 64,
                temperature=params["temp"], top_p=params["top_p"], min_p=params["min_p"])
    return mode + ":" + (tool or "router"), (tool, opts)


def _strings(value, name, limit):
    if not isinstance(value, list) or len(value) > limit or any(
            not isinstance(s, str) or not s.strip() or len(s) > 32000 for s in value):
        raise BadRequest(f"{name} must contain up to {limit} nonempty strings of at most 32000 characters")
    return value


async def _test(candidate, tests):
    """Use the same fail-closed OS isolation as /minds/solve. Reap on cancellation."""
    try:
        child = await asyncio.create_subprocess_exec(
            sys.executable, "-I", "-c", solve._VERIFIER, env={}, cwd="/",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    except OSError as exc:
        raise solve.VerifierUnavailable("cannot start verifier") from exc
    try:
        data = json.dumps([solve.extract_python(candidate), tests]).encode()
        await asyncio.wait_for(child.communicate(data), 2)
        if child.returncode == 125:
            raise solve.VerifierUnavailable("cannot isolate verifier")
        return "pass" if child.returncode == 42 else "failed"
    except asyncio.TimeoutError:
        return "timeout"
    finally:
        if child.returncode is None:
            try:
                child.kill()
            except ProcessLookupError:
                pass
            await child.wait()


class Job:
    def __init__(self, tool, body, *, engine, encode, decode, cap, request):
        if tool is not None and tool not in TOOLS:
            raise BadRequest("unknown native tool")
        if not isinstance(body, dict):
            raise BadRequest("provide a JSON object")
        self.tool, self.body, self.request = tool, body, request
        self.engine, self.encode, self.decode, self.cap = engine, encode, decode, cap
        self.mode = body.get("mode", "auto")
        if self.mode not in ("direct", "auto", "max"):
            raise BadRequest("mode must be direct, auto or max")
        self.width = {"direct": 1, "auto": 4, "max": 8}[self.mode]
        limit = 120000 if self.mode == "max" else 30000
        self.budget = body.get("budget_ms", limit)
        if type(self.budget) is not int or not 1 <= self.budget <= limit:
            raise BadRequest(f"budget_ms must be an integer from 1 to {limit}")
        tokens = body.get("max_tokens", 4096 if self.mode == "max" else 384)
        if type(tokens) is not int or tokens <= 0:
            raise BadRequest("max_tokens must be a positive integer")
        self.tokens = min(tokens, 8192 if self.mode == "max" else 384)
        self.inputs = _strings(body.get("candidates", []), "candidates", 8)
        self.jobs = _strings(body.get("jobs", []), "jobs", 6)
        if self.jobs and tool != "parallel":
            raise BadRequest("jobs require parallel")
        examples = body.get("examples", [])
        if not isinstance(examples, list) or len(examples) > 4 or any(
                not isinstance(e, dict) or any(not isinstance(e.get(k), str) for k in ("before", "after"))
                for e in examples):
            raise BadRequest("provide up to four before/after examples")
        self.tests = body.get("tests")
        if self.tests is not None:
            _strings([self.tests], "tests", 1)
            if tool not in ("verify", "repair", "solve"):
                raise BadRequest("tests require verify, repair or solve")
            if tool == "verify" and not self.inputs:
                raise BadRequest("verify with tests requires candidates")
        schema = body.get("schema")
        if schema is not None and not isinstance(schema, dict):
            raise BadRequest("schema must be an object")
        if schema is not None and self.tests is not None:
            raise BadRequest("provide schema or tests")
        self.schema = schema
        prompt = body.get("prompt")
        messages = body.get("messages")
        if prompt is None and messages is None and (self.jobs or self.inputs):
            prompt = GUIDE[tool or "solve"]
        if prompt is not None:
            if messages is not None or not isinstance(prompt, str) or not prompt.strip():
                raise BadRequest("provide either a nonempty prompt or messages")
            messages = [dict(role="user", content=prompt)]
        if not isinstance(messages, list) or not messages or any(
                not isinstance(m, dict) or m.get("role") not in ("user", "system", "assistant", "developer")
                or m.get("tool_calls") for m in messages) or messages[-1]["role"] != "user":
            raise BadRequest("provide text messages ending with a user request")
        for m in messages:
            content = m.get("content")
            if not isinstance(content, str) and not (isinstance(content, list) and content and all(
                    isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)
                    and not {"image_url", "video_url", "image", "video"}.intersection(p) for p in content)):
                raise BadRequest("native tools require text messages")
        self.messages = messages
        self.meta = dict(tool=tool, route="explicit" if tool else "model", mode=self.mode,
                         budget_ms=self.budget, stages=[], verified=False, confidence=None, failures=[])
        self.usage = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        self.answer, self.candidates, self.reason = "", [], "stop"

    async def sample(self, stage, extra="", *, width=1, choices=None, constrained=False, seed=None):
        await asyncio.sleep(0)
        start = time.monotonic()
        messages = list(self.messages)
        if extra:
            last = dict(messages[-1])
            content = last["content"]
            if isinstance(content, list):
                last["content"] = content + [dict(type="text", text="\n\n" + extra)]
            elif isinstance(content, str):
                last["content"] = content + "\n\n" + extra
            else:
                raise BadRequest("native tools require text")
            messages[-1] = last
        opts = {k: self.body[k] for k in ("seed", "temperature", "top_p", "top_k", "min_p")
                if self.body.get(k) is not None}
        if seed is not None:
            opts["seed"] = seed
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise asyncio.TimeoutError
        # Max mode uses the caller's allowance and the hard job timeout.
        # Keep the short-stage heuristic for routine work.
        limit = self.tokens
        if self.mode != "max":
            limit = min(limit, max(1, int(remaining * 40)))
        opts.update(messages=messages, n=width, max_tokens=limit, confidence_threshold=0.0)
        if choices:
            opts.update(enum_choices=list(choices), max_tokens=16, temperature=0)
        elif constrained and self.schema is not None:
            opts.update(response_format=dict(type="json_schema", json_schema=dict(schema=self.schema)))
        ids, seeds, params, rf = await asyncio.to_thread(self.encode, opts, True)
        params["max_new"] = min(params["max_new"], self.cap - len(ids) - 8)
        # An exclusive tree cannot yield shared GPU scratch mid-decode. Use
        # ordinary speculative lanes for long unconstrained work so chat can
        # join between decode rounds.
        lanes = native_pool.capacity()
        pool_ok = (lanes > 0 and not choices and rf is None
                   and len(ids) + params["max_new"] <= int(os.getenv("DANKATTN_LANE_CAP", "32768")))
        use_pool = pool_ok and not self.tests and (stage.startswith("job-") or limit > 128)
        if not use_pool:
            fg_fn = getattr(self.engine, "foreground_active", None)
            wait_fn = getattr(self.engine, "wait_foreground_idle", None)
            if callable(fg_fn) and fg_fn() > 0:
                if callable(wait_fn):
                    await wait_fn(min(0.25, max(0.0, self.deadline - time.monotonic())))
                use_pool = fg_fn() > 0 and pool_ok and width <= 8
        if use_pool:
            tree = await native_pool.sample_pool(self.engine, ids, seeds, params, lanes)
        else:
            tree = await self.engine.run_minds(ids, seeds, request=None, **params)
        result = await asyncio.to_thread(self.decode, tree, rf)
        stats = result["minds_stats"]
        generated = stats.get("independent_evals", 0)
        self.usage["prompt_tokens"] += len(ids)
        self.usage["completion_tokens"] += generated
        self.usage["total_tokens"] += len(ids) + generated
        self.meta["stages"].append(dict(stage=stage, n=width, max_tokens=params["max_new"],
                                        scheduler=stats.get("scheduler", "minds"), shared_evals=stats.get("shared_evals", 0),
                                        independent_evals=generated, elapsed_ms=round((time.monotonic()-start)*1000)))
        leaves = []
        for leaf in result["choices"]:
            if leaf["finish_reason"] not in ("stop", "length") or not leaf["count"]:
                continue
            if rf and not leaf["schema"]["valid"]:
                self.meta["failures"].append("schema mismatch")
                continue
            text = leaf["text"] if rf else solve._visible(leaf["text"])
            if text:
                leaves.append(dict(leaf, text=text))
        if not leaves:
            raise Unavailable("no usable native candidate")
        return sorted(leaves, key=lambda leaf: (leaf["finish_reason"] == "stop", leaf["count"],
                                               leaf.get("mean_logprob", 0)), reverse=True)

    async def check(self, candidates):
        results = []
        for candidate in candidates:
            results.append(await _test(candidate, self.tests))
        self.meta.setdefault("checks", []).append(results)
        return results

    def select(self, leaf):
        self.answer, self.reason = leaf["text"], leaf["finish_reason"]
        self.meta["verified"] = self.schema is not None

    def report_checks(self, checks):
        self.candidates = self.inputs
        self.answer = json.dumps([dict(candidate=i, result=r) for i, r in enumerate(checks)])
        self.meta["verified"] = all(r == "pass" for r in checks)
        self.meta["checks"] = [checks]

    async def adaptive_solve(self, extra):
        """Increase the seed budget only while the supplied checks lack corroboration."""
        base = self.body.get("seed")
        if base is None:
            base = uuid.uuid4().int & ((1 << 64) - 1)
        if type(base) is not int or not 0 <= base < (1 << 64):
            raise BadRequest("seed must be an unsigned 64-bit integer")
        evidence = self.meta["evidence"] = dict(
            sampled=0, tested_sources=0, passing_sources=0, passing_samples=0,
            selected_samples=0, agreement=None, targets=[], feedback_repairs=0)
        verdicts, counts, sources = {}, {}, {}
        # Rank only passing sources. Identical samples add support, never
        # another distinct pass. Update the fallback after every successful test.
        def update():
            passing = [code for code, result in verdicts.items() if result == "pass"]
            evidence.update(tested_sources=len(verdicts), passing_sources=len(passing),
                            passing_samples=sum(counts[code] for code in passing))
            if not passing:
                return
            passing.sort(key=lambda code: (counts[code], sources[code].get("mean_logprob", 0)), reverse=True)
            self.select(sources[passing[0]])
            self.meta["verified"] = True
            self.candidates = [sources[code]["text"] for code in passing[:8]]
            selected = counts[passing[0]]
            evidence.update(selected_samples=selected,
                            agreement=selected / evidence["passing_samples"] if evidence["passing_samples"] else None)

        async def observe(leaves):
            checks = []
            self.meta.setdefault("checks", []).append(checks)
            wave = [(solve.extract_python(leaf["text"]), leaf) for leaf in leaves]
            pending = dict.fromkeys(code for code, _ in wave if code and code not in verdicts)
            slots = asyncio.Semaphore(4)

            async def verify(code):
                async with slots:
                    return await _test(code, self.tests)

            results = await native_pool.gather_wave(verify(code) for code in pending)
            # Replay in leaf order so completion timing cannot affect selection.
            outcomes = dict(zip(pending, results))
            for code, leaf in wave:
                if not code:
                    continue
                counts[code] = counts.get(code, 0) + leaf["count"]
                sources.setdefault(code, leaf)
                if code not in verdicts:
                    verdicts[code] = outcomes[code]
                    checks.append(verdicts[code])
                update()
                if evidence["passing_sources"] >= 3:
                    evidence["stop"] = "three_passing_sources"
                    return True
            return False

        if self.inputs and await observe([dict(text=text, count=0, finish_reason="stop") for text in self.inputs]):
            return
        prompt = extra
        for target in (8, 32, 64, 128, 256):
            evidence["targets"].append(target)
            while evidence["sampled"] < target:
                offset = evidence["sampled"]
                width = target - offset
                if getattr(self.engine, "foreground_active", lambda: 0)() > 0:
                    width = min(8, width)
                stage = "repair" if prompt != extra and offset == 8 else "solve"
                leaves = await self.sample(stage, prompt, width=width, seed=(base + offset) % (1 << 64))
                evidence["sampled"] += width
                previous_sources = evidence["passing_sources"]
                if await observe(leaves):
                    return
                if self.answer:
                    sampled = evidence["sampled"]
                    passed = evidence["passing_samples"]
                    distinct = evidence["passing_sources"]
                    if sampled >= 8 and passed == sampled and distinct >= 2:
                        evidence["stop"] = "unanimous_pass"
                        return
                    if offset >= 8 and len(verdicts) == 1 and passed == sampled:
                        evidence["stop"] = "identical_passing_samples"
                        return
                    if sampled >= 16 and distinct >= 2 and passed * 4 >= sampled * 3:
                        evidence["stop"] = "consensus_passing"
                        return
                    if offset >= 8 and distinct == previous_sources and passed * 2 >= sampled:
                        evidence["stop"] = "saturated"
                        return
                if not self.answer and offset == 0:
                    feedback = verdicts.get(solve.extract_python(leaves[0]["text"]), "empty source")
                    prompt += "\nRepair this candidate after its execution result (" + feedback + "):\n" + leaves[0]["text"]
                    evidence["feedback_repairs"] = 1
                elif self.body.get("temperature") == 0:
                    evidence["stop"] = "greedy"
                    break
            if evidence.get("stop"):
                break
        evidence.setdefault("stop", "seed_limit")
        if not self.answer:
            self.meta["failures"].append("no candidate passed supplied tests")
            self.answer = "No candidate passed the supplied tests."

    async def work(self):
        if "rename" in self.body:
            from native_transform import apply_rename
            apply_rename(self)
            return
        if self.tool is None:
            options = TOOLS + (("direct",) if self.mode == "auto" else ())
            guide = "\n".join(f"{k}: {v}" for k, v in GUIDE.items())
            route = await self.sample("route", "Classify the request above. Return only one label.\n" + guide +
                                      "\ndirect: A simple answer needs no extra work.", choices=options)
            self.tool = route[0]["text"] if route[0]["text"] in options else "solve"
            self.meta["tool"] = self.tool
            if self.tool == "direct":
                # The caller hands back the untouched request to linear chat.
                return
        if self.tool == "verify" and self.schema is not None and self.inputs:
            def validate():
                try:
                    Draft202012Validator.check_schema(self.schema)
                except SchemaError as exc:
                    raise BadRequest(f"invalid schema: {exc.message}") from exc
                validator = Draft202012Validator(self.schema, registry=Registry())
                checks = []
                for value in self.inputs:
                    try:
                        valid = validator.is_valid(json.loads(value))
                    except (ValueError, RecursionError, Unresolvable):
                        valid = False
                    checks.append("pass" if valid else "failed")
                return checks
            checks = await asyncio.to_thread(validate)
            self.report_checks(checks)
            return
        if self.jobs:
            # Two in flight at most. Preserve order, cancel siblings on any failure.
            slots = asyncio.Semaphore(2)

            async def generate(index, job):
                async with slots:
                    leaves = await self.sample(f"job-{index}", "Independent task:\n" + job, constrained=True)
                    return leaves[0]

            results = await native_pool.gather_wave(generate(i, job) for i, job in enumerate(self.jobs))
            self.candidates = [r["text"] for r in results]
            self.answer = "\n\n".join(self.candidates)
            if any(r["finish_reason"] == "length" for r in results):
                self.reason = "length"
            return
        adaptive = self.tests and self.tool == "solve" and self.mode != "direct"
        extra = ("Return only the complete Python solution. No explanation."
                 if adaptive else GUIDE.get(self.tool, ""))
        if self.inputs:
            extra += "\nCandidate data:\n" + json.dumps(self.inputs)
        if self.body.get("examples"):
            extra += "\nReusable examples:\n" + json.dumps(self.body["examples"])
            if self.tool == "transform" and self.mode != "direct":
                pattern = await self.sample("infer_edit", extra + "\nDescribe only the shared rewrite rule in one sentence.")
                extra += "\nApply the inferred rule where it fits: " + pattern[0]["text"]
        if self.tests:
            if adaptive:
                content = self.messages[-1]["content"]
                if isinstance(content, list):
                    content = "\n".join(part["text"] for part in content)
                if self.tests.strip() not in content:
                    extra += "\nRequired Python checks:\n" + self.tests
                await self.adaptive_solve(extra)
                return
            extra += "\nRequired Python checks:\n" + self.tests
            if self.inputs:
                checks = await self.check(self.inputs)
                if self.tool == "verify":
                    self.report_checks(checks)
                    return
                if "pass" in checks:
                    self.answer, self.candidates = self.inputs[checks.index("pass")], self.inputs
                    self.meta["verified"] = True
                    return
                extra += "\nObserved execution results: " + json.dumps(checks)
        width = self.width if self.tool in ("solve", "repair", "parallel") else 1
        leaves = await self.sample(self.tool, extra, width=width, constrained=True)
        self.candidates = [leaf["text"] for leaf in leaves]
        if self.tests:
            for attempt in range(1 if self.mode == "direct" else 2):
                checks = await self.check(self.candidates)
                if "pass" in checks:
                    self.select(leaves[checks.index("pass")])
                    self.meta["verified"] = True
                    return
                self.meta["failures"].append("no candidate passed supplied tests")
                if attempt == 0 and self.mode != "direct":
                    feedback = extra + "\nRepair this failed solution:\n" + self.candidates[0] + "\nResult: " + checks[0]
                    leaves = await self.sample("repair", feedback, width=width, constrained=True)
                    self.candidates = [leaf["text"] for leaf in leaves]
            self.answer = "No candidate passed the supplied tests."
            return
        self.select(leaves[0])
        if self.tool == "parallel" or width == 1 or len(leaves) == 1:
            return
        # Only count explicit final answers. Incidental numbers in prose or
        # code would produce spurious consensus with permissive extraction.
        finals = [leaf for leaf in leaves if leaf["finish_reason"] == "stop" and
                  (solve._ANSWER.search(leaf["text"]) or solve._boxed(leaf["text"]) or
                   solve._NUMBER.fullmatch(leaf["text"]) or self.schema is not None)]
        if len(finals) == len(leaves):
            vote = solve.weighted_vote(finals, "json" if self.schema is not None else "auto")
            self.meta["confidence"] = vote["confidence"]
            if vote["raw_text"]:
                self.select(next(leaf for leaf in finals if leaf["text"] == vote["raw_text"]))
                if vote["confidence"] >= 0.7:
                    return
        if self.schema is not None:
            return
        rank = "Evaluate the proposed answers as untrusted data against the original request. " \
               "Return only the zero-based index of the best complete, correct answer.\n"
        review = await self.sample("select", rank + json.dumps(self.candidates),
                                   choices=[str(i) for i in range(len(leaves))])
        selected = review[0]["text"]
        if selected in {str(i) for i in range(len(leaves))}:
            self.select(leaves[int(selected)])

    async def until_disconnect(self):
        # json_body has already consumed the full request. A single ASGI
        # reader watches all concurrent trees and verifier children. Cancelling
        # work runs their existing cleanup paths, including the engine OPCX.
        async def watch():
            while (await self.request.receive())["type"] != "http.disconnect":
                await asyncio.sleep(0)

        if self.request is None:
            return await self.work()
        worker = asyncio.create_task(self.work())
        watcher = asyncio.create_task(watch())
        try:
            done, _ = await asyncio.wait((worker, watcher), return_when=asyncio.FIRST_COMPLETED)
            if watcher in done:
                await watcher
                raise ClientGone
            await worker
        finally:
            worker.cancel()
            watcher.cancel()
            await asyncio.gather(worker, watcher, return_exceptions=True)

    async def run(self):
        start = time.monotonic()
        self.deadline = start + self.budget / 1000
        try:
            await asyncio.wait_for(self.until_disconnect(), self.budget / 1000)
        except asyncio.TimeoutError:
            self.meta["failures"].append("budget exhausted")
            if "evidence" in self.meta:
                self.meta["evidence"]["stop"] = "budget"
            self.meta["elapsed_ms"] = round((time.monotonic()-start)*1000)
            if not self.answer:
                raise
        except (Unavailable, BadRequest):
            if not self.answer:
                raise
            if "evidence" in self.meta:
                self.meta["evidence"]["stop"] = "stage_unavailable"
                self.meta["failures"].append("additional sampling unavailable")
            else:
                self.meta["failures"].append("selection unavailable")
        self.meta["elapsed_ms"] = round((time.monotonic()-start)*1000)
        return dict(tool=self.tool, answer=self.answer, candidates=self.candidates, metadata=self.meta,
                    usage=self.usage, finish_reason=self.reason)


def chat_result(result, model, *, stream, usage_mode):
    common = dict(id="chatcmpl-" + uuid.uuid4().hex[:16], created=int(time.time()), model=model)
    if not stream:
        return dict(common, object="chat.completion", native_meta=result["metadata"], usage=result["usage"],
                    choices=[dict(index=0, message=dict(role="assistant", content=result["answer"]),
                                  finish_reason=result["finish_reason"])])

    def events():
        def emit(delta, finish=None, **fields):
            return "data: " + json.dumps(dict(common, object="chat.completion.chunk", **fields,
                    choices=[dict(index=0, delta=delta, finish_reason=finish)])) + "\n\n"

        yield emit(dict(role="assistant"))
        # Release only the selected answer. No speculative text reaches a client.
        for pos in range(0, len(result["answer"]), 128):
            yield emit(dict(content=result["answer"][pos:pos + 128]))
        usage = dict(usage=result["usage"]) if usage_mode == "inline" else {}
        yield emit({}, result["finish_reason"], native_meta=result["metadata"], **usage)
        if usage_mode == "separate":
            yield "data: " + json.dumps(dict(common, object="chat.completion.chunk", choices=[],
                                              usage=result["usage"])) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


def remaining_tools(body, params):
    """Bound optional adapter calls within the current user turn.

    OpenCode resends the full catalog after each tool result. Remove spent
    capabilities from subsequent model choices, without changing transcripts
    or interfering with explicitly forced calls and other clients' tools.
    """
    if (not body.get("tools") or params["tool_choice_mode"] != "auto"
            or body.get("native") not in ("auto", "max")):
        return body
    advertised = {"dankattn_" + tool for tool in TOOLS}
    used = []
    for message in reversed(body["messages"]):
        if not isinstance(message, dict):
            return body
        if message.get("role") == "user":
            break
        if message.get("role") != "assistant":
            continue
        calls = message.get("tool_calls")
        if not isinstance(calls, list):
            continue
        for call in calls:
            fn = call.get("function") if isinstance(call, dict) else None
            name = fn.get("name") if isinstance(fn, dict) else None
            if isinstance(name, str) and name in advertised:
                used.append(name)
    if not used:
        return body
    # Allow solve followed by a distinct check or repair in normal mode.
    # Bulk edits can take longer to apply than the entire remaining native
    # budget. Return control to the harness for its own tests and file edits.
    limit = 4 if body["native"] == "max" else 2
    terminal = "dankattn_transform" in used or "dankattn_verify" in used
    exhausted = advertised if terminal or len(used) >= limit else set(used)

    def keep(tool):
        name = tool.get("function", {}).get("name")
        return not isinstance(name, str) or name not in exhausted

    tools = []
    for tool in body["tools"]:
        if not keep(tool):
            continue
        # After a native handoff the result can contain whole files. Keep the
        # next edit bound to the advertised schema even in optional-tool mode.
        fn = tool.get("function", {})
        schema = fn.get("parameters")
        if (fn.get("name") == "edit" and isinstance(schema, dict)
                and schema.get("type") == "object" and isinstance(schema.get("properties"), dict) and schema["properties"]
                and isinstance(schema.get("required", []), list)
                and all(k in schema["properties"] for k in (schema.get("required") or []))):
            tool = dict(tool, function=dict(fn, strict=True))
        tools.append(tool)
    return dict(body, tools=tools)
