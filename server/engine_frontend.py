"""Shared engine supervision, binary framing, prefix splicing, and OpenAI HTTP helpers for DankAttn front ends."""
import asyncio, collections, concurrent.futures, hashlib, hmac, itertools, json, os, re, struct, subprocess, sys, threading, time, urllib.parse, uuid

import jinja2
import jinja2.ext
import numpy as np
from jinja2.sandbox import ImmutableSandboxedEnvironment
from fastapi import Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from anthropic_compat import register_anthropic_routes
from json_schema_dfa import JsonSchemaDFA, VocabMasker, parse_response_format, schema_system_hint, validate_json_schema
from responses_compat import register_responses_routes

# Until 2026-12 the Qwen engine and its scripts used the OPUS_ prefix. Copy each OPUS_<X> to DANKATTN_<X>
# unless that is set, before any front end reads its settings; the engine child inherits the result.
for _k, _v in list(os.environ.items()):
    if _k.startswith("OPUS_"):
        os.environ.setdefault("DANKATTN_" + _k[5:], _v)


def env_alias(canonical: str, legacy: str | None = None, default: str = "") -> str:
    """Read DANKATTN_<NAME> with automatic fallback to a legacy engine prefix (HY4_*, INK_*, E5_*)."""
    v = os.environ.get(canonical)
    if v is not None:
        return v
    if legacy:
        v = os.environ.get(legacy)
        if v is not None:
            return v
    return default


class Unavailable(Exception):
    pass


class BadRequest(Exception):
    pass


class ClientGone(Exception):
    pass


class ToolCallError(Exception):
    """The model ended its turn with a tool call that can't be returned (code: incomplete_tool_call or
    malformed_tool_call). Answered as a typed error, never as raw markup in content."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code

    def body(self):
        return {"message": str(self), "type": "server_error", "param": None, "code": self.code}


class _GenerationTag(jinja2.ext.Extension):
    """transformers' {% generation %} ... {% endgeneration %} (assistant-mask marker, Qwen4 templates):
    renders its body unchanged."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def make_jinja_env():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=["jinja2.ext.loopcontrols", _GenerationTag])
    env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False, **k: json.dumps(
        x, indent=indent, ensure_ascii=ensure_ascii
    )
    def _raise(msg):
        raise jinja2.exceptions.TemplateError(msg)
    env.globals["raise_exception"] = _raise
    return env


def parse_tool_choice(body):
    """Parse and validate OpenAI `tool_choice` into (mode, forced_name).

    mode is one of: 'auto', 'none', 'required', 'function'.
    """
    tc = body.get("tool_choice")
    tools = body.get("tools") or []
    if tc is None or tc == "auto":
        return "auto", None
    if tc == "none":
        return "none", None
    if tc == "required":
        if not tools:
            raise BadRequest("tool_choice='required' requires non-empty tools")
        return "required", None
    if isinstance(tc, dict) and tc.get("type") == "function":
        fn = tc.get("function")
        name = fn.get("name") if isinstance(fn, dict) else tc.get("name")
        if not isinstance(name, str) or not name.strip():
            raise BadRequest("tool_choice function must specify a non-empty name")
        name = name.strip()
        avail = {
            (t.get("function") or {}).get("name")
            for t in tools
            if isinstance(t, dict) and t.get("type") == "function"
        }
        if name not in avail:
            raise BadRequest(f"tool_choice function {name!r} is not in tools")
        return "function", name
    raise BadRequest("tool_choice must be 'auto', 'none', 'required', or {type: 'function', function: {name}}")


_PRED_SENTINEL = 0xFFFFFFFF
_PRED_MAX_TOKS = 262144
_PRED_TOK_CACHE_MAX = 128
_PRED_TOK_CACHE: "collections.OrderedDict[tuple[int, bytes], list[int]]" = collections.OrderedDict()
_PRED_TOK_LOCK = threading.Lock()


def _encode_pred_cached(tok, text: str) -> list[int]:
    key = (id(tok), hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=16).digest())
    with _PRED_TOK_LOCK:
        hit = _PRED_TOK_CACHE.get(key)
        if hit is not None:
            _PRED_TOK_CACHE.move_to_end(key)
            return hit
    ids = tok.encode(text, add_special_tokens=False).ids
    with _PRED_TOK_LOCK:
        _PRED_TOK_CACHE[key] = ids
        _PRED_TOK_CACHE.move_to_end(key)
        while len(_PRED_TOK_CACHE) > _PRED_TOK_CACHE_MAX:
            _PRED_TOK_CACHE.popitem(last=False)
    return ids


def is_prediction_workset(body) -> bool:
    """True when the request supplied `speculate_buffers` without an explicit OpenAI `prediction`."""
    return bool(body.get("speculate_buffers")) and body.get("prediction") is None


def parse_prediction(body, tok):
    """Parse optional OpenAI `prediction` or DankAttn `speculate_buffers` into token IDs.

    Supports:
      - OpenAI standard: `{"prediction": {"type": "content", "content": "..."}}`
        (or `content` as a list of `{"type": "text", "text": "..."}` parts)
      - DankAttn multi-buffer extension: `{"speculate_buffers": ["file1...", "file2..."]}`
    Multiple buffers are separated by `_PRED_SENTINEL` (0xFFFFFFFF).
    When `response_format` is a JSON mode, also appends a JSON-string-escaped view of the
    prediction so JSON-wrapped edits still hit the burst verifier.
    """
    texts = []
    pred = body.get("prediction")
    if pred is not None:
        if isinstance(pred, str):
            if pred:
                texts.append(pred)
        elif isinstance(pred, dict):
            ptype = pred.get("type", "content")
            if ptype != "content":
                raise BadRequest("prediction.type must be 'content'")
            content = pred.get("content")
            if isinstance(content, str):
                if content:
                    texts.append(content)
            elif isinstance(content, list):
                parts = []
                for p in content:
                    if isinstance(p, str):
                        parts.append(p)
                    elif isinstance(p, dict) and isinstance(p.get("text"), str):
                        parts.append(p["text"])
                joined = "".join(parts)
                if joined:
                    texts.append(joined)
            elif content is not None:
                raise BadRequest("prediction.content must be a string or list of text parts")
        else:
            raise BadRequest("prediction must be an object or string")

    extra = body.get("speculate_buffers")
    if extra is not None:
        if not isinstance(extra, list) or not all(isinstance(x, str) for x in extra):
            raise BadRequest("speculate_buffers must be a list of strings")
        texts.extend(x for x in extra if x)

    if not texts:
        return None

    # If JSON output is requested, also index the JSON-escaped string view so
    # escaped code inside JSON fields matches during burst verification.
    rf = body.get("response_format")
    want_json_view = isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema")
    if want_json_view:
        escaped = [json.dumps(t, ensure_ascii=False)[1:-1] for t in texts]
        texts.extend(e for e, t in zip(escaped, texts) if e != t)

    out = []
    for t in texts:
        ids = _encode_pred_cached(tok, t)
        if not ids:
            continue
        if out:
            if len(out) + 1 >= _PRED_MAX_TOKS:
                break
            out.append(_PRED_SENTINEL)
        room = _PRED_MAX_TOKS - len(out)
        if room <= 0:
            break
        out.extend(ids[:room])
    return out or None


def effective_tools(body):
    """Return (tools_for_template, use_tools, mode, forced_name) honoring `tool_choice`."""
    mode, forced_name = parse_tool_choice(body)
    tools = body.get("tools")
    if not tools or mode == "none":
        return None, False, mode, None
    if mode == "function":
        filtered = [
            t for t in tools
            if isinstance(t, dict) and (t.get("function") or {}).get("name") == forced_name
        ]
        return filtered, True, mode, forced_name
    return tools, True, mode, None


def parse_stream_options(body) -> str:
    """Return 'inline' (default), 'separate' (include_usage=True), or 'none' (include_usage=False)."""
    so = body.get("stream_options")
    if so is None:
        return "inline"
    if not isinstance(so, dict):
        raise BadRequest("stream_options must be an object")
    if "include_usage" not in so or so["include_usage"] is None:
        return "inline"
    if not isinstance(so["include_usage"], bool):
        raise BadRequest("stream_options.include_usage must be a boolean")
    return "separate" if so["include_usage"] else "none"


def parse_logit_bias(body):
    """Parse OpenAI `logit_bias` dict {token_id_str: bias_float} into a sorted tuple of (int, float)."""
    lb = body.get("logit_bias")
    if lb is None:
        return ()
    if not isinstance(lb, dict):
        raise BadRequest("logit_bias must be an object mapping token IDs to floats")
    if len(lb) > 256:
        raise BadRequest("logit_bias supports at most 256 entries")
    out = []
    for k, v in lb.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise BadRequest(f"logit_bias[{k!r}] must be a number")
        try:
            tid = int(k)
        except (TypeError, ValueError):
            raise BadRequest(f"logit_bias key {k!r} must be an integer token ID")
        if tid < 0 or tid > 0xFFFFFFFF:
            raise BadRequest(f"logit_bias token ID {tid} out of range")
        fv = float(v)
        if not (-100.0 <= fv <= 100.0):
            raise BadRequest(f"logit_bias[{k!r}] must be between -100 and 100")
        if fv != 0.0:
            out.append((tid, fv))
    out.sort(key=lambda x: x[0])
    return tuple(out)


def normalize_messages(body, keep_vision=False):
    msgs = []
    rf = parse_response_format(body)
    hints = []
    if rf:
        h = schema_system_hint(rf)
        if h:
            hints.append(h)
    tc_mode, tc_name = parse_tool_choice(body)
    if tc_mode == "required":
        hints.append("You must call one of the provided tools in your response.")
    elif tc_mode == "function" and tc_name:
        hints.append(f'You must call the "{tc_name}" tool in your response.')
    hint = "\n\n".join(hints)
    for m in body["messages"]:
        if not isinstance(m, dict):
            raise BadRequest("each message must be an object")
        m = dict(m)
        if isinstance(m.get("content"), list):
            if not all(isinstance(p, dict) for p in m["content"]):
                raise BadRequest("content parts must be objects")
            if keep_vision and any(
                p.get("type") in ("image_url", "image", "video_url", "video")
                or "image_url" in p or "image" in p or "video_url" in p or "video" in p
                for p in m["content"]
            ):
                m["content"] = list(m["content"])
            else:
                m["content"] = "".join(p.get("text", "") for p in m["content"] if p.get("type") == "text")
        tcs = m.get("tool_calls") or []
        if not isinstance(tcs, list) or not all(isinstance(tc, dict) and isinstance(tc.get("function", {}), dict) for tc in tcs):
            raise BadRequest("tool_calls must be a list of {function: {...}} objects")
        for tc in tcs:
            f = tc.get("function", {})
            if isinstance(f.get("arguments"), str):
                try:
                    f["arguments"] = json.loads(f["arguments"])
                except Exception:
                    f["arguments"] = {}
        msgs.append(m)
    if hint:
        if msgs and msgs[0].get("role") == "system" and isinstance(msgs[0].get("content"), str):
            msgs[0] = dict(msgs[0], content=msgs[0]["content"] + "\n\n" + hint)
        else:
            msgs.insert(0, {"role": "system", "content": hint})
    return msgs


def read_exact(f, n):
    b = f.read(n)
    if len(b) < n:
        raise EOFError
    return b


class EngineProc:
    """Supervises a DankAttn engine subprocess and multiplexes its OPUS/OPCX binary stream.

    Stream resume: when the engine exits mid-request, a plain request (no group, no constrained decoding)
    is not failed. The front end keeps its prompt and the tokens already streamed, and once the restarted
    engine is ready it resubmits prompt + streamed tokens under the same rid, with the same seed and the
    remaining max_new / thinking budget. The client sees a pause, then the stream continues. Sampling is
    keyed by (seed, position), so the continuation draws from the same distribution; it is not guaranteed
    byte-identical to the uninterrupted run, because the streamed tokens are re-prefilled (prefill and
    decode kernels differ in the last bits). Each request resumes at most DANKATTN_RESUME times (default 1,
    0 = off), so a request that crashes the engine on its own fails on the second crash instead of looping."""

    CRASH_WINDOW_S = 300
    CRASH_MAX = max(1, int(os.environ.get("DANKATTN_CRASH_MAX", "3")))
    RESUME_MAX = max(0, int(os.environ.get("DANKATTN_RESUME", "1")))

    def __init__(self, cmd, env=None, default_stops=(), think_end=0, think_force=(), idle_unload_s=0):
        self.cmd = list(cmd)
        self.env = env
        self.default_stops = list(default_stops)
        self.think_end = think_end
        self.think_force = list(think_force)
        self.idle_unload_s = max(0.0, float(idle_unload_s or 0))
        self.write_lock = threading.Lock()
        self.streams_lock = threading.Lock()
        self.load_lock = threading.Lock()
        self.state_cv = threading.Condition()
        self._sleep_req = False
        self._wake_req = False
        self.last_active = time.monotonic()
        self.streams = {}
        self._burst_stats = {}
        self.reqs = {}        # rid -> resumable request record (guarded by streams_lock)
        self.pending = []     # rids waiting for the restarted engine (guarded by streams_lock)
        self.rids = itertools.count(1)
        self.engine = None
        self.state = {"state": "starting", "restarts": 0, "pid": 0, "since": time.time(), "idle_unload_s": self.idle_unload_s}
        self.load = {"instance": uuid.uuid4().hex, "running": 0, "waiting": 0, "decode": 0, "prefill": 0, "prefill_us": 0}
        self.metrics = {
            "requests_total": 0, "requests_errors": 0,
            "prompt_tokens_total": 0, "reused_prompt_tokens_total": 0,
            "generated_tokens_total": 0, "spec_rounds_total": 0, "accepted_drafts_total": 0,
            "prefill_ms_total": 0.0, "wall_ms_total": 0.0,
            "last_decode_tps": 0.0, "last_prefill_tps": 0.0,
            "requests_resumed_total": 0,
            "burst_tokens_total": 0, "burst_chunks_total": 0, "burst_rollbacks_total": 0,
        }
        threading.Thread(target=self._supervise, daemon=True).start()
        if self.idle_unload_s > 0:
            threading.Thread(target=self._idle_watchdog, daemon=True).start()

    def metered(self, cb):
        """Wrap a request callback to track waiting, running, decode, and prefill counters."""
        first = [True]
        with self.load_lock:
            self.load["waiting"] += 1

        def f(item):
            if isinstance(item, tuple):
                cb(item)
                return
            with self.load_lock:
                if isinstance(item, int):
                    if first[0]:
                        self.load["waiting"] -= 1
                        self.load["running"] += 1
                        first[0] = False
                    else:
                        self.load["decode"] += 1
                else:
                    if first[0]:
                        self.load["waiting"] -= 1
                        first[0] = False
                    else:
                        self.load["running"] -= 1
                    if "prompt" in item:
                        pf_toks = max(0, item["prompt"] - item["reused"])
                        self.load["prefill"] += pf_toks
                        self.load["prefill_us"] += int(item["prefill_ms"] * 1000)
                        self.metrics["requests_total"] += 1
                        self.metrics["prompt_tokens_total"] += item["prompt"]
                        self.metrics["reused_prompt_tokens_total"] += item["reused"]
                        self.metrics["generated_tokens_total"] += item["generated"]
                        self.metrics["spec_rounds_total"] += item["rounds"]
                        self.metrics["accepted_drafts_total"] += item["accepted"]
                        self.metrics["prefill_ms_total"] += float(item["prefill_ms"])
                        self.metrics["wall_ms_total"] += float(item["wall_ms"])
                        dec_ms = max(0.0, float(item["wall_ms"]) - float(item["prefill_ms"]))
                        if item["generated"] > 0 and dec_ms > 0:
                            self.metrics["last_decode_tps"] = round(item["generated"] * 1000.0 / dec_ms, 2)
                        if pf_toks > 0 and item["prefill_ms"] > 0:
                            self.metrics["last_prefill_tps"] = round(pf_toks * 1000.0 / float(item["prefill_ms"]), 2)
                        if "burst_tokens" in item:
                            self.metrics["burst_tokens_total"] += int(item.get("burst_tokens") or 0)
                            self.metrics["burst_chunks_total"] += int(item.get("burst_chunks") or 0)
                            self.metrics["burst_rollbacks_total"] += int(item.get("burst_rollbacks") or 0)
                    elif "error" in item:
                        self.metrics["requests_errors"] += 1
            cb(item)

        return f

    def _demux(self, proc):
        out = proc.stdout
        try:
            while True:
                rid, w = struct.unpack("<II", read_exact(out, 8))
                if w == 0xFFFFFFFD:
                    with self.state_cv:
                        self.state.update(state="up", since=time.time())
                        self.last_active = time.monotonic()
                        self.state_cv.notify_all()
                    print(f"dankattn: engine pid {proc.pid} ready", file=sys.stderr, flush=True)
                    with self.streams_lock:
                        resume = bool(self.pending)
                    if resume:
                        threading.Thread(target=self._resume_pending, daemon=True).start()
                    continue
                final = w >= 0xFFFFFFFE
                if w == 0xFFFFFFFF:
                    s = struct.unpack("<6I2f", read_exact(out, 32))
                    item = dict(
                        reused=s[0], prompt=s[1], generated=s[2], rounds=s[3], accepted=s[4],
                        length=bool(s[5] & 1), prefill_ms=s[6], wall_ms=s[7],
                    )
                    bs = self._burst_stats.pop(rid, None)
                    if bs is not None:
                        item["burst_tokens"], item["burst_chunks"], item["burst_rollbacks"] = bs
                elif w == 0xFFFFFFFE:
                    (n,) = struct.unpack("<I", read_exact(out, 4))
                    self._burst_stats.pop(rid, None)
                    item = {"error": read_exact(out, n).decode("utf-8", "replace")}
                elif w == 0xFFFFFFF8:
                    self._burst_stats[rid] = struct.unpack("<3I", read_exact(out, 12))
                    continue
                elif w == 0xFFFFFFFC:
                    conf, cflags = struct.unpack("<fI", read_exact(out, 8))
                    item = ("cand_sep", conf, cflags)
                elif w == 0xFFFFFFFB:
                    tok_id, lp, n_top = struct.unpack("<IfI", read_exact(out, 12))
                    tops = []
                    for _ in range(n_top):
                        tid, tlp = struct.unpack("<If", read_exact(out, 8))
                        tops.append((tid, tlp))
                    item = ("logprob", tok_id, lp, tops)
                elif w == 0xFFFFFFFA:
                    (n_drafts,) = struct.unpack("<I", read_exact(out, 4))
                    drafts = list(struct.unpack(f"<{n_drafts}I", read_exact(out, 4 * n_drafts))) if n_drafts else []
                    item = ("spec_probe", drafts)
                elif w == 0xFFFFFFF9:
                    (n_acc,) = struct.unpack("<I", read_exact(out, 4))
                    item = ("spec_accept", n_acc)
                else:
                    item = w
                with self.streams_lock:
                    cb = self.streams.pop(rid, None) if final else self.streams.get(rid)
                    rec = self.reqs.pop(rid, None) if final else self.reqs.get(rid)
                    if rec is not None and isinstance(item, int):
                        rec["gen"].append(item)
                        if rec["thinking"]:
                            if item == self.think_end:
                                rec["thinking"] = False
                            else:
                                rec["nthink"] += 1
                if final:
                    self.last_active = time.monotonic()
                    if rec is not None and rec["resumes"] and "prompt" in item:
                        item = self._resumed_stats(rec, item)
                if cb:
                    cb(item)
        except (EOFError, struct.error, OSError, ValueError):
            pass
        with self.state_cv:
            if not self._sleep_req:
                self.state["state"] = "down"
            self.state_cv.notify_all()
        dead, held = [], []
        with self.streams_lock:
            for rid, cb in list(self.streams.items()):
                rec = self.reqs.get(rid)
                if (rec is not None and not self._sleep_req and rec["resumes"] < self.RESUME_MAX
                        and len(rec["gen"]) < rec["max_new"]):
                    if rid not in self.pending:
                        self.pending.append(rid)
                    held.append(rid)
                else:
                    dead.append(cb)
                    del self.streams[rid]
                    self.reqs.pop(rid, None)
        if held:
            print(f"dankattn: engine exited with {len(held)} request(s) in flight; holding them to resume "
                  f"after the restart (rids {held})", file=sys.stderr, flush=True)
        for cb in dead:
            cb({"error": "engine exited"})

    def _resumed_stats(self, rec, item):
        """Final stats of a resumed request, counted from its original submission."""
        item = dict(item)
        n_prompt = len(rec["ids"])
        item["generated"] = len(rec["gen"])
        item["prompt"] = n_prompt
        item["reused"] = min(item["reused"], n_prompt)
        item["wall_ms"] = (time.monotonic() - rec["t0"]) * 1000.0
        item["resumed"] = rec["resumes"]
        return item

    def _resume_pending(self):
        """Resubmit the requests held when the engine exited, to the restarted engine."""
        while True:
            with self.streams_lock:
                if not self.pending:
                    return
                rid = self.pending.pop(0)
                rec = self.reqs.get(rid)
                cb = self.streams.get(rid)
                if rec is None or cb is None:
                    continue
                rec["resumes"] += 1
                gen = list(rec["gen"])
                budget = 0
                if rec["think_budget"] and rec["thinking"]:
                    # the engine counts the budget per submission; 1 is the floor so the flag stays meaningful
                    budget = max(1, rec["think_budget"] - rec["nthink"])
                pkt = self._pack(
                    rid, rec["ids"] + gen, rec["max_new"] - len(gen), rec["flags_base"] | (4 if budget else 0),
                    rec["stops"], rec["temp"], rec["top_p"], rec["top_k"], rec["seed"], None, None, budget,
                    rec["min_p"], rec["vision_imgs"], rec["top_logprobs"], rec.get("penalties"), rec.get("prediction"),
                )
            with self.load_lock:
                self.metrics["requests_resumed_total"] += 1
            print(f"dankattn: resuming rid {rid} after {len(gen)} streamed tokens "
                  f"(prompt {len(rec['ids'])}, remaining {rec['max_new'] - len(gen)})", file=sys.stderr, flush=True)
            try:
                with self.write_lock:
                    self.engine.stdin.write(pkt)
                    self.engine.stdin.flush()
            except (OSError, ValueError):
                with self.streams_lock:
                    self.streams.pop(rid, None)
                    self.reqs.pop(rid, None)
                cb({"error": "engine exited"})

    def _idle_watchdog(self):
        poll = min(5.0, max(0.5, self.idle_unload_s / 4.0))
        while True:
            time.sleep(poll)
            proc_to_close = None
            with self.state_cv:
                if self.state["state"] != "up" or self._sleep_req:
                    continue
                if time.monotonic() - self.last_active < self.idle_unload_s:
                    continue
                with self.streams_lock, self.load_lock:
                    if self.streams or self.load["waiting"] > 0 or self.load["running"] > 0:
                        continue
                self._sleep_req = True
                self.state.update(state="sleeping", since=time.time())
                self.state_cv.notify_all()
                proc_to_close = self.engine
            if proc_to_close is not None:
                try:
                    with self.write_lock:
                        proc_to_close.stdin.close()
                except (OSError, ValueError):
                    pass

    def ensure_awake(self, timeout=60.0):
        deadline = time.monotonic() + timeout
        with self.state_cv:
            self.last_active = time.monotonic()
            if self.state["state"] == "up" and not self._sleep_req:
                return
            if self.state["state"] == "sleeping" or self._sleep_req:
                self._wake_req = True
                self.state_cv.notify_all()
            while self.state["state"] != "up" or self._sleep_req:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise Unavailable(self.state["state"])
                if self.state["state"] == "down" and not self._wake_req and not self.RESUME_MAX:
                    raise Unavailable("down")
                # with resume on, "down" is the supervisor's restart gap: wait for it like for "starting"
                self.state_cv.wait(timeout=min(rem, 1.0))
            self.last_active = time.monotonic()

    def _supervise(self):
        exits = []
        while True:
            with self.state_cv:
                self.state.update(state="starting", since=time.time())
                self.state_cv.notify_all()
            self.engine = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=self.env)
            self.state["pid"] = self.engine.pid
            self._demux(self.engine)
            code = self.engine.wait()
            with self.state_cv:
                if self._sleep_req:
                    self._sleep_req = False
                    self.state.update(state="sleeping", pid=0, since=time.time())
                    self.state_cv.notify_all()
                    print(
                        f"dankattn: engine sleeping after {self.idle_unload_s:.0f}s idle (RAM released, exit={code})",
                        file=sys.stderr, flush=True,
                    )
                    while not self._wake_req:
                        self.state_cv.wait()
                    self._wake_req = False
                    print("dankattn: waking engine...", file=sys.stderr, flush=True)
                    continue
            now = time.time()
            exits = [t for t in exits if now - t < self.CRASH_WINDOW_S] + [now]
            print(
                f"dankattn: engine pid {self.engine.pid} exited with {code} ({len(exits)} in {self.CRASH_WINDOW_S} s)",
                file=sys.stderr, flush=True,
            )
            if len(exits) >= self.CRASH_MAX:
                print("dankattn: engine keeps exiting; stopping the front end", file=sys.stderr, flush=True)
                os._exit(1)
            self.state["restarts"] += 1
            time.sleep(2)

    def submit(self, ids, max_new, spec, temp, top_p, top_k, seed, cb,
               group=None, think_budget=0, strict=False, min_p=None, extra_stops=(),
               vision_imgs=None, fpr_suffixes=None, constrained=False, top_logprobs=None,
               penalties=None, prediction=None, prediction_workset=False):
        self.ensure_awake()
        rid = next(self.rids)
        stops = list(self.default_stops)
        for t in extra_stops:
            if t not in stops:
                stops.append(t)
        has_pen = False
        if penalties is not None:
            fp, pp, rp, lb = penalties
            has_pen = (fp != 0.0) or (pp != 0.0) or (rp != 1.0) or bool(lb)
        pred_arg = list(prediction) if prediction else None
        flags_base = (
            (1 if spec else 0)
            | (2 if group else 0)
            | (8 if strict else 0)
            | (16 if min_p is not None else 0)
            | (32 if vision_imgs else 0)
            | (64 if constrained else 0)
            | (128 if top_logprobs is not None else 0)
            | (256 if has_pen else 0)
            | (512 if pred_arg else 0)
            | (1024 if (pred_arg and prediction_workset) else 0)
        )
        pen_arg = penalties if has_pen else None
        req = self._pack(rid, ids, max_new, flags_base | (4 if think_budget else 0), stops, temp, top_p, top_k, seed,
                         group, fpr_suffixes, think_budget, min_p, vision_imgs, top_logprobs, pen_arg, pred_arg)
        with self.streams_lock:
            self.streams[rid] = cb
            if self.RESUME_MAX and not group and not constrained:
                self.reqs[rid] = dict(
                    ids=list(ids), max_new=max_new, flags_base=flags_base, stops=stops, temp=temp, top_p=top_p,
                    top_k=top_k, seed=seed, think_budget=think_budget, min_p=min_p, vision_imgs=vision_imgs,
                    top_logprobs=top_logprobs, penalties=pen_arg, prediction=pred_arg, gen=[], thinking=bool(think_budget),
                    nthink=0, resumes=0, t0=time.monotonic(),
                )
        try:
            with self.write_lock:
                self.engine.stdin.write(req)
                self.engine.stdin.flush()
        except (OSError, ValueError):
            with self.streams_lock:
                self.streams.pop(rid, None)
                self.reqs.pop(rid, None)
            raise Unavailable("engine exited")
        return rid

    async def submit_async(self, *args, **kwargs):
        """Offload ensure_awake(), packet packing, and stdin.write() off the asyncio event loop."""
        return await asyncio.to_thread(self.submit, *args, **kwargs)

    def _pack(self, rid, ids, max_new, flags, stops, temp, top_p, top_k, seed,
              group, fpr_suffixes, think_budget, min_p, vision_imgs, top_logprobs, penalties=None, prediction=None):
        """Encode one OPUS request record."""
        req = struct.pack("<III", 0x5355504F, rid, len(ids)) + struct.pack(f"<{len(ids)}I", *ids)
        req += struct.pack("<III", max_new, flags, len(stops)) + struct.pack(f"<{len(stops)}I", *stops)
        req += struct.pack("<ffIQ", temp, top_p, top_k, seed)
        if group:
            req += struct.pack("<III", *group)
            if (group[2] & 0xF) == 2 and fpr_suffixes is not None:
                for suf in fpr_suffixes:
                    req += struct.pack("<I", len(suf)) + (struct.pack(f"<{len(suf)}I", *suf) if suf else b"")
        if think_budget:
            req += struct.pack("<III", think_budget, self.think_end, len(self.think_force))
            req += struct.pack(f"<{len(self.think_force)}I", *self.think_force)
        if min_p is not None:
            req += struct.pack("<f", min_p)
        if vision_imgs:
            parts = [req, struct.pack("<I", len(vision_imgs))]
            for im in vision_imgs:
                parts.append(struct.pack("<IIIIQ", im["T"], im["h"], im["w"], im["tok_off"], im["hash_u64"]))
                parts.append(im["pixels_bf16"])
            req = b"".join(parts)
        if top_logprobs is not None:
            req += struct.pack("<I", max(0, min(20, int(top_logprobs))))
        if penalties is not None:
            fp, pp, rp, lb = penalties
            parts = [req, struct.pack("<fffI", float(fp), float(pp), float(rp), len(lb))]
            for tid, bias in lb:
                parts.append(struct.pack("<If", int(tid), float(bias)))
            req = b"".join(parts)
        if prediction:
            req += struct.pack("<I", len(prediction)) + struct.pack(f"<{len(prediction)}I", *prediction)
        return req

    def send_mask(self, rid, allowed_ids):
        """Send an OPMK allowed-token-ID list for a constrained-decoding request."""
        n = len(allowed_ids)
        pkt = struct.pack("<III", 0x4B4D504F, rid, n) + (struct.pack(f"<{n}I", *allowed_ids) if n else b"")
        try:
            with self.write_lock:
                self.engine.stdin.write(pkt)
                self.engine.stdin.flush()
        except (OSError, ValueError):
            pass

    def send_ff(self, rid, tok_ids):
        """Send an OPFF jump-forward forced token span for a constrained-decoding request."""
        n = len(tok_ids)
        if not n:
            return
        pkt = struct.pack("<III", 0x4646504F, rid, n) + struct.pack(f"<{n}I", *tok_ids)
        try:
            with self.write_lock:
                self.engine.stdin.write(pkt)
                self.engine.stdin.flush()
        except (OSError, ValueError):
            pass

    def send_spec_masks(self, rid, masks):
        """Send an OPSM speculative verify allowed-token mask batch."""
        parts = [struct.pack("<III", 0x4D53504F, rid, len(masks))]
        for m in masks:
            n = len(m)
            parts.append(struct.pack("<I", n))
            if n:
                parts.append(struct.pack(f"<{n}I", *m))
        pkt = b"".join(parts)
        try:
            with self.write_lock:
                self.engine.stdin.write(pkt)
                self.engine.stdin.flush()
        except (OSError, ValueError):
            pass

    def cancel(self, rid):
        with self.streams_lock:
            if rid not in self.streams:
                return
            if rid in self.pending:
                # held for resume: nothing in the engine to cancel; end the request here
                self.pending.remove(rid)
                cb = self.streams.pop(rid)
                rec = self.reqs.pop(rid)
            else:
                cb = None
        if cb is not None:
            cb(self._resumed_stats(rec, dict(reused=0, prompt=0, generated=0, rounds=0, accepted=0,
                                             length=False, prefill_ms=0.0, wall_ms=0.0)))
            return
        try:
            with self.write_lock:
                self.engine.stdin.write(struct.pack("<II", 0x5843504F, rid))
                self.engine.stdin.flush()
        except (OSError, ValueError):
            pass


class Splitter:
    """Incremental detokeniser that routes text inside thinking tags to reasoning.

    With `think_close_id`, only that control token ends the reasoning: `</think>` spelled in ordinary
    tokens (the model quoting it) stays reasoning text. Without it the text `think_close` ends it."""

    CTX = 6

    def __init__(self, tok, thinking, think_close, strip_tokens=(), think_close_id=None, markers=None):
        self.tok = tok
        self.think_close = think_close
        self.think_close_id = think_close_id
        # control token id -> text that stands for it in content (Qwen4 tool-call delimiters)
        self.markers = markers or {}
        self.strip_tokens = strip_tokens
        self.ids, self.think = [], thinking
        self.prefix, self.read = 0, 0
        self.reasoning, self.content = "", ""
        self.n_reasoning = 0

    def _flush_at(self, t):
        """Text still held before control token t (an incomplete UTF-8 tail); decoding restarts after t."""
        before = self.tok.decode(self.ids[self.prefix:self.read], skip_special_tokens=False)
        text = self.tok.decode(self.ids[self.prefix:], skip_special_tokens=False)
        self.ids.append(t)
        self.prefix = self.read = len(self.ids)
        return text[len(before):] if len(text) > len(before) else ""

    def push(self, t):
        if self.think and self.think_close_id is not None and t == self.think_close_id:
            r = self._flush_at(t)
            self.n_reasoning += 1
            self.think = False
            self.reasoning += r
            return r, ""
        if not self.think and t in self.markers:
            c = self._flush_at(t)
            for s in self.strip_tokens:
                c = c.replace(s, "")
            c += self.markers[t]
            self.content += c
            return "", c
        self.ids.append(t)
        self.n_reasoning += self.think
        before = self.tok.decode(self.ids[self.prefix:self.read], skip_special_tokens=False)
        text = self.tok.decode(self.ids[self.prefix:], skip_special_tokens=False)
        if text.endswith("\ufffd") or len(text) <= len(before):
            return "", ""
        new = text[len(before):]
        self.read = len(self.ids)
        self.prefix = max(0, self.read - self.CTX)
        r = c = ""
        while new:
            if self.think and self.think_close_id is not None:
                r += new
                break
            if self.think:
                i = new.find(self.think_close)
                if i < 0:
                    r += new
                    break
                r += new[:i]
                new = new[i + len(self.think_close):]
                self.think = False
            else:
                c += new
                break
        for s in self.strip_tokens:
            c = c.replace(s, "")
        self.reasoning += r
        self.content += c
        return r, c


class PrefixSplicer:
    """Reuses recent request token ids as far as decoded text matches, avoiding BPE boundary drift."""

    def __init__(self, tok, max_held=16):
        self.tok = tok
        self.max_held = max_held
        self.held = []
        self.lock = threading.Lock()

    @staticmethod
    def _lcp(a, b):
        n = min(len(a), len(b))
        if n == 0:
            return 0
        d = np.flatnonzero(a[:n] != b[:n])
        return int(d[0]) if len(d) else n

    def splice(self, prompt):
        ids = self.tok.encode(prompt, add_special_tokens=False).ids
        with self.lock:
            cands = list(self.held)
        if not cands:
            return ids
        a = np.asarray(ids, dtype=np.uint32)
        lcp, held = max(((self._lcp(h, a), h) for h in cands), key=lambda x: x[0])
        if lcp >= len(held) - 1:
            return ids
        lo, hi = lcp, len(held)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if prompt.startswith(self.tok.decode(held[:mid].tolist(), skip_special_tokens=False)):
                lo = mid
            else:
                hi = mid - 1
        if lo <= lcp + 8:
            return ids
        text = self.tok.decode(held[:lo].tolist(), skip_special_tokens=False)
        if text.endswith("\ufffd") or not prompt.startswith(text):
            return ids
        return held[:lo].tolist() + self.tok.encode(prompt[len(text):], add_special_tokens=False).ids

    def hold(self, ids):
        a = np.asarray(ids, dtype=np.uint32)
        with self.lock:
            self.held[:] = [
                h for h in self.held if not (len(h) <= len(a) and self._lcp(h, a) == len(h))
            ][-(self.max_held - 1):]
            self.held.append(a)


CTX_RE = re.compile(r"prompt of (\d+) tokens exceeds the context capacity of (\d+)")


def unavailable(why):
    return JSONResponse(
        {"error": {"message": f"DankAttn is not serving ({why}); retry shortly",
                   "type": "server_error", "param": None, "code": "engine_unavailable"}},
        status_code=503, headers={"Retry-After": "10"},
    )


def api_error(msg):
    m = CTX_RE.search(msg)
    if m:
        return 400, {
            "message": f"This model's maximum context length is {m.group(2)} tokens. However, your messages "
                       f"resulted in {m.group(1)} tokens. ({msg})",
            "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded",
        }
    if msg.startswith("empty prompt"):
        return 400, {"message": msg, "type": "invalid_request_error", "param": None, "code": "invalid_request"}
    if msg.startswith("group"):
        return 409, {"message": msg, "type": "group_refused", "param": "start_group", "code": "group_refused"}
    return 500, {"message": msg, "type": "server_error", "param": None, "code": "engine_error"}


def error_response(msg):
    if msg == "engine exited":
        return unavailable(msg)
    status, err = api_error(msg)
    return JSONResponse({"error": err}, status_code=status)


def tool_call_error(e: ToolCallError):
    return JSONResponse({"error": e.body()}, status_code=500)


def bad_request(msg):
    return JSONResponse(
        {"error": {"message": msg, "type": "invalid_request_error", "param": None, "code": "invalid_request"}},
        status_code=400,
    )


class PayloadTooLarge(Exception):
    pass


DEFAULT_MAX_BODY_MB = 128
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_RESERVED_TEMPLATE_KWARGS = frozenset({"messages", "tools", "add_generation_prompt"})


def add_security_args(ap):
    """Register shared HTTP security CLI flags on an ArgumentParser."""
    ap.add_argument(
        "--allow-host", action="append", default=[],
        help="additional allowed Host/Origin hostname for reverse proxies (repeatable, or '*' to disable; env DANKATTN_ALLOW_HOSTS)",
    )
    ap.add_argument(
        "--api-key", default=os.environ.get("DANKATTN_API_KEY", ""),
        help="require Authorization: Bearer <key> on API routes (env DANKATTN_API_KEY; default: off)",
    )
    ap.add_argument(
        "--max-body-mb", type=int, default=int(os.environ.get("DANKATTN_MAX_BODY_MB", str(DEFAULT_MAX_BODY_MB))),
        help=f"maximum HTTP request body size in MiB (default: {DEFAULT_MAX_BODY_MB}; env DANKATTN_MAX_BODY_MB)",
    )


def _normalize_host(raw: str) -> str:
    h = (raw or "").strip().lower()
    if not h:
        return ""
    if h.startswith("["):
        end = h.find("]")
        return h[1:end] if end > 0 else h
    if ":" in h:
        return h.rsplit(":", 1)[0]
    return h


def _parse_allow_hosts(cli_hosts) -> set[str]:
    out = set(_LOCAL_HOSTS)
    env_val = os.environ.get("DANKATTN_ALLOW_HOSTS", "")
    for item in list(cli_hosts or ()) + env_val.split(","):
        tok = _normalize_host(item)
        if tok:
            out.add(tok)
    return out


def install_security_middleware(app, allow_hosts=(), api_key="", max_body_mb=DEFAULT_MAX_BODY_MB):
    """Enforce Host/Origin checks (DNS rebinding & CSRF), Content-Type on POST, optional Bearer auth, and body size cap."""
    allowed = _parse_allow_hosts(allow_hosts)
    allow_any_host = "*" in allowed
    max_mb = max(1, int(max_body_mb))
    max_bytes = max_mb * 1024 * 1024
    app.state.max_body_bytes = max_bytes

    @app.middleware("http")
    async def _security_mw(request: Request, call_next):
        if not allow_any_host:
            host = _normalize_host(request.headers.get("host", ""))
            if host not in allowed:
                return JSONResponse(
                    {"error": {"message": "forbidden Host header (pass --allow-host or DANKATTN_ALLOW_HOSTS for reverse proxies)",
                               "type": "invalid_request_error", "param": None, "code": "invalid_host"}},
                    status_code=403,
                )
            origin = request.headers.get("origin")
            if origin:
                ohost = (urllib.parse.urlparse(origin).hostname or "").lower()
                if ohost not in allowed:
                    return JSONResponse(
                        {"error": {"message": "forbidden Origin header",
                                   "type": "invalid_request_error", "param": None, "code": "invalid_origin"}},
                        status_code=403,
                    )

        if api_key and request.url.path != "/health":
            auth = request.headers.get("authorization", "")
            if not auth.startswith("Bearer ") or not hmac.compare_digest(auth[7:], api_key):
                return JSONResponse(
                    {"error": {"message": "invalid or missing API key",
                               "type": "authentication_error", "param": None, "code": "invalid_api_key"}},
                    status_code=401, headers={"WWW-Authenticate": "Bearer"},
                )

        if request.method == "POST":
            ctype = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                return JSONResponse(
                    {"error": {"message": "Content-Type must be application/json",
                               "type": "invalid_request_error", "param": None, "code": "unsupported_media_type"}},
                    status_code=415,
                )
            cl = (request.headers.get("content-length") or "").strip()
            if cl and cl.isdigit() and int(cl) > max_bytes:
                return JSONResponse(
                    {"error": {"message": f"request body exceeds {max_mb} MiB limit",
                               "type": "invalid_request_error", "param": None, "code": "payload_too_large"}},
                    status_code=413,
                )

        return await call_next(request)


def safe_template_kwargs(body):
    kw = body.get("chat_template_kwargs") or {}
    if not isinstance(kw, dict):
        raise BadRequest("chat_template_kwargs must be an object")
    return {k: v for k, v in kw.items() if k not in _RESERVED_TEMPLATE_KWARGS}


async def json_body(request: Request):
    max_bytes = getattr(getattr(request.app, "state", None), "max_body_bytes", DEFAULT_MAX_BODY_MB * 1024 * 1024)
    chunks = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            raise PayloadTooLarge(f"request body exceeds {max_bytes // (1024 * 1024)} MiB limit")
        chunks.append(chunk)
    try:
        return json.loads(b"".join(chunks))
    except ValueError:
        return None


def payload_too_large(msg):
    return JSONResponse(
        {"error": {"message": msg, "type": "invalid_request_error", "param": None, "code": "payload_too_large"}},
        status_code=413,
    )


def num(body, key, kind, default, lo=None, hi=None):
    v = body.get(key)
    if v is None:
        return default
    try:
        if isinstance(v, bool) or (kind is int and isinstance(v, float) and not v.is_integer()):
            raise ValueError
        v = kind(v)
    except (TypeError, ValueError):
        raise BadRequest(f"{key} must be a{'n integer' if kind is int else ' number'}")
    if v != v or (lo is not None and v < lo) or (hi is not None and v > hi):
        raise BadRequest(f"{key} {v} is out of range" + (f" [{lo}, {hi}]" if lo is not None and hi is not None else ""))
    return v


class Watch:
    """Reads request items while checking ~1/s whether the HTTP client is still connected."""

    def __init__(self, q, request):
        self.q, self.request, self.at = q, request, time.monotonic()

    async def get(self):
        while True:
            if time.monotonic() - self.at >= 1.0:
                self.at = time.monotonic()
                if await self.request.is_disconnected():
                    raise ClientGone
            try:
                return await asyncio.wait_for(self.q.get(), timeout=1.0)
            except asyncio.TimeoutError:
                pass


def register_common_routes(app, eng: EngineProc, model_id: str, cap: int, lanes_fn, render_fn, tok,
                           extra_model_fields=None, encode_fn=None):
    # encode_fn(body) -> prompt ids, for front ends that build prompts in token space (Qwen4);
    # default: tokenize render_fn's string
    if encode_fn is None:
        encode_fn = lambda body: tok.encode(render_fn(body), add_special_tokens=False).ids
    # Upper bound for client-supplied token IDs (/v1/completions); the engines check against their own vocab too.
    try:
        vocab_n = int(tok.get_vocab_size(with_added_tokens=True))
    except (AttributeError, TypeError, ValueError):
        vocab_n = 1 << 32  # tokenizer without a size: only the uint32 range here, the engine checks the rest

    @app.get("/health")
    def health():
        st = dict(eng.state, since=round(time.time() - eng.state["since"], 1))
        return JSONResponse(st, status_code=200 if eng.state["state"] in ("up", "sleeping") else 503)

    @app.get("/v1/models")
    def models():
        if eng.state["state"] not in ("up", "sleeping"):
            return unavailable(eng.state["state"])
        entry = {"id": model_id, "object": "model", "owned_by": "DankAttn", "max_model_len": cap}
        if extra_model_fields:
            entry.update(extra_model_fields)
        return {"object": "list", "data": [entry]}

    @app.get("/v1/load")
    def load():
        with eng.load_lock:
            return {
                "model": model_id, "instance": eng.load["instance"], "parked": eng.state["state"] == "sleeping", "lanes": lanes_fn(),
                "running": eng.load["running"], "waiting": eng.load["waiting"],
                "tokens": {"decode": eng.load["decode"], "prefill_compute": eng.load["prefill"]},
                "busy_us": {"prefill": eng.load["prefill_us"]},
            }

    def _prom_escape(val: str) -> str:
        return str(val).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')

    def _metrics_snapshot():
        with eng.load_lock:
            m = dict(eng.metrics)
            ld = dict(eng.load)
        st = dict(eng.state)
        uptime_s = round(max(0.0, time.time() - st["since"]), 1)
        lanes_cap = int(lanes_fn())
        lane_util = round(ld["running"] / lanes_cap, 4) if lanes_cap > 0 else 0.0
        acc_rate = round(m["accepted_drafts_total"] / m["spec_rounds_total"], 3) if m["spec_rounds_total"] > 0 else 0.0
        reuse_rate = round(m["reused_prompt_tokens_total"] / m["prompt_tokens_total"], 4) if m["prompt_tokens_total"] > 0 else 0.0
        return {
            "model": model_id,
            "state": st["state"],
            "pid": st["pid"],
            "uptime_seconds": uptime_s,
            "restarts_total": st["restarts"],
            "lanes_capacity": lanes_cap,
            "lane_utilization": lane_util,
            "requests_running": ld["running"],
            "requests_waiting": ld["waiting"],
            "spec_acceptance_per_round": acc_rate,
            "prefix_reuse_ratio": reuse_rate,
            "prefill_seconds_total": round(float(m.get("prefill_ms_total", 0.0)) / 1000.0, 6),
            "wall_seconds_total": round(float(m.get("wall_ms_total", 0.0)) / 1000.0, 6),
            "burst_tokens_total": int(m.get("burst_tokens_total", 0)),
            "burst_chunks_total": int(m.get("burst_chunks_total", 0)),
            "burst_rollbacks_total": int(m.get("burst_rollbacks_total", 0)),
            **m,
        }

    @app.get("/v1/metrics")
    def metrics_json():
        return _metrics_snapshot()

    @app.get("/metrics")
    def metrics_prom(request: Request):
        snap = _metrics_snapshot()
        if request.query_params.get("format") == "json" or "application/json" in request.headers.get("accept", ""):
            return JSONResponse(snap)
        up = 1 if snap["state"] == "up" else 0
        lbl = f'model="{_prom_escape(model_id)}"'
        specs = (
            ("dankattn_up", "gauge", "Engine readiness (1=up, 0=sleeping/down)", up),
            ("dankattn_uptime_seconds", "gauge", "Seconds since current engine state began", snap["uptime_seconds"]),
            ("dankattn_restarts_total", "counter", "Total engine subprocess restarts", snap["restarts_total"]),
            ("dankattn_lanes_capacity", "gauge", "Configured concurrent serving lanes", snap["lanes_capacity"]),
            ("dankattn_lane_utilization", "gauge", "Ratio of running requests to configured lane capacity", snap["lane_utilization"]),
            ("dankattn_requests_running", "gauge", "Currently executing requests", snap["requests_running"]),
            ("dankattn_requests_waiting", "gauge", "Requests queued waiting for first token", snap["requests_waiting"]),
            ("dankattn_requests_total", "counter", "Total completed requests", snap["requests_total"]),
            ("dankattn_requests_errors_total", "counter", "Total failed requests", snap["requests_errors"]),
            ("dankattn_requests_resumed_total", "counter", "Total requests resumed after engine restart", snap["requests_resumed_total"]),
            ("dankattn_prompt_tokens_total", "counter", "Total prompt tokens processed", snap["prompt_tokens_total"]),
            ("dankattn_reused_prompt_tokens_total", "counter", "Total prompt tokens served from prefix cache", snap["reused_prompt_tokens_total"]),
            ("dankattn_generated_tokens_total", "counter", "Total output tokens generated", snap["generated_tokens_total"]),
            ("dankattn_spec_rounds_total", "counter", "Total speculative verification rounds", snap["spec_rounds_total"]),
            ("dankattn_accepted_drafts_total", "counter", "Total accepted speculative draft tokens", snap["accepted_drafts_total"]),
            ("dankattn_spec_acceptance_per_round", "gauge", "Cumulative mean accepted draft tokens per verification round", snap["spec_acceptance_per_round"]),
            ("dankattn_prefix_reuse_ratio", "gauge", "Cumulative fraction of prompt tokens reused from cache", snap["prefix_reuse_ratio"]),
            ("dankattn_prefill_seconds_total", "counter", "Cumulative prompt prefill time in seconds", snap["prefill_seconds_total"]),
            ("dankattn_wall_seconds_total", "counter", "Cumulative request wall time in seconds", snap["wall_seconds_total"]),
            ("dankattn_last_decode_tps", "gauge", "Decode throughput (tok/s) of most recent completed request", snap["last_decode_tps"]),
            ("dankattn_last_prefill_tps", "gauge", "Prefill throughput (tok/s) of most recent completed request", snap["last_prefill_tps"]),
            ("dankattn_burst_tokens_total", "counter", "Total tokens accepted via burst speculative editing", snap["burst_tokens_total"]),
            ("dankattn_burst_chunks_total", "counter", "Total burst speculative editing chunks", snap["burst_chunks_total"]),
            ("dankattn_burst_rollbacks_total", "counter", "Total burst speculative editing rollbacks", snap["burst_rollbacks_total"]),
        )
        lines = []
        for name, mtype, help_text, value in specs:
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} {mtype}")
            lines.append(f"{name}{{{lbl}}} {value}")
        return Response("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.post("/tokenize")
    async def tokenize(request: Request):
        try:
            body = await json_body(request)
        except PayloadTooLarge as e:
            return payload_too_large(str(e))
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
            return bad_request("messages must be a non-empty list")
        try:
            ids = await asyncio.to_thread(encode_fn, body)
        except BadRequest as e:
            return bad_request(str(e))
        except jinja2.exceptions.TemplateError as e:
            return bad_request(f"chat template: {e}")
        return {"tokens": ids, "count": len(ids), "max_model_len": cap}

    register_anthropic_routes(app, model_id, render_fn, tok, json_body, payload_too_large, PayloadTooLarge, encode_fn)
    register_responses_routes(app, model_id, json_body, payload_too_large, PayloadTooLarge)

    @app.post("/v1/completions")
    async def text_completions(request: Request):
        try:
            body = await json_body(request)
        except PayloadTooLarge as e:
            return payload_too_large(str(e))
        if not isinstance(body, dict):
            return bad_request("the request body must be a JSON object")
        raw_prompt = body.get("prompt")
        if raw_prompt is None:
            return bad_request("prompt is required")
        prompt_text = None
        if isinstance(raw_prompt, str):
            prompt_text = raw_prompt
            ids = await asyncio.to_thread(lambda: tok.encode(raw_prompt, add_special_tokens=False).ids)
        elif isinstance(raw_prompt, list) and raw_prompt:
            if all(isinstance(x, int) and not isinstance(x, bool) for x in raw_prompt):
                ids = list(raw_prompt)
            elif len(raw_prompt) == 1 and isinstance(raw_prompt[0], str):
                prompt_text = raw_prompt[0]
                ids = await asyncio.to_thread(lambda: tok.encode(raw_prompt[0], add_special_tokens=False).ids)
            elif len(raw_prompt) == 1 and isinstance(raw_prompt[0], list) and all(isinstance(x, int) and not isinstance(x, bool) for x in raw_prompt[0]):
                ids = list(raw_prompt[0])
            else:
                return bad_request("prompt must be a string, token-ID list, or single-element list")
        else:
            return bad_request("prompt must be a non-empty string or token-ID list")
        if not ids:
            return bad_request("empty prompt")
        if prompt_text is None and not all(0 <= x < vocab_n for x in ids):
            return bad_request(f"prompt token IDs must be integers in [0, {vocab_n})")
        try:
            max_new = num(body, "max_tokens", int, 16, 1, 0xFFFFFFFF)
            temp = num(body, "temperature", float, 1.0, 0.0, 100.0)
            top_p = num(body, "top_p", float, 1.0, 0.0, 1.0)
            top_k = max(0, num(body, "top_k", int, 0, -1, 0xFFFFFFFF))
            min_p = num(body, "min_p", float, None, 0.0, 1.0)
            seed = body.get("seed")
            seed = (num(body, "seed", int, 0) if seed is not None else uuid.uuid4().int) & ((1 << 64) - 1)
            n_choices = num(body, "n", int, 1, 1, 16)
            freq_pen = num(body, "frequency_penalty", float, 0.0, -2.0, 2.0)
            pres_pen = num(body, "presence_penalty", float, 0.0, -2.0, 2.0)
            rep_pen = num(body, "repetition_penalty", float, 1.0, 0.01, 10.0)
            logit_bias = parse_logit_bias(body)
            stream_usage_mode = parse_stream_options(body)
            raw_stop = body.get("stop")
            if raw_stop is None:
                stop_strs = []
            elif isinstance(raw_stop, str):
                stop_strs = [raw_stop] if raw_stop else []
            elif isinstance(raw_stop, list) and all(isinstance(s, str) for s in raw_stop) and len(raw_stop) <= 16:
                stop_strs = [s for s in raw_stop if s]
            else:
                raise BadRequest("stop must be a string or list of up to 16 strings")
            lp_n = body.get("logprobs")
            top_lp = None
            if lp_n is not None and lp_n is not False:
                if isinstance(lp_n, bool):
                    top_lp = 0
                else:
                    top_lp = num(body, "logprobs", int, 0, 0, 20)
        except BadRequest as e:
            return bad_request(str(e))

        echo = bool(body.get("echo", False))
        echo_prefix = (prompt_text if prompt_text is not None else tok.decode(ids, skip_special_tokens=False)) if echo else ""
        try:
            await asyncio.to_thread(eng.ensure_awake)
        except Unavailable as e:
            return unavailable(str(e))
        extra_stops = []
        for s in stop_strs:
            sids = tok.encode(s, add_special_tokens=False).ids
            if len(sids) == 1:
                extra_stops.append(sids[0])
        penalties = (freq_pen, pres_pen, rep_pen, logit_bias)
        rid, created = "cmpl-" + uuid.uuid4().hex[:16], int(time.time())
        loop = asyncio.get_running_loop()
        max_stop_len = max((len(s) for s in stop_strs), default=0)

        def _submit_one(choice_idx: int):
            q: asyncio.Queue = asyncio.Queue()
            cb = eng.metered(lambda item: loop.call_soon_threadsafe(q.put_nowait, item))
            c_seed = (seed + choice_idx) & ((1 << 64) - 1)
            eid = eng.submit(
                ids, max_new, True, temp, top_p, top_k, c_seed, cb,
                min_p=min_p, extra_stops=extra_stops, top_logprobs=top_lp, penalties=penalties,
            )
            return eid, q

        lanes = []
        try:
            for i in range(n_choices):
                lanes.append(await asyncio.to_thread(_submit_one, i))
        except Unavailable as e:
            for eid, _ in lanes:
                eng.cancel(eid)
            return unavailable(str(e))
        except struct.error as e:
            for eid, _ in lanes:
                eng.cancel(eid)
            return bad_request(f"request does not fit the engine protocol: {e}")

        def _cmpl_chunk(choice_obj, usage=None):
            d = {
                "id": rid, "object": "text_completion", "created": created, "model": model_id,
                "choices": [choice_obj] if choice_obj is not None else [],
            }
            if usage is not None:
                d["usage"] = usage
            return "data: " + json.dumps(d, ensure_ascii=False) + "\n\n"

        def _fmt_cmpl_lp(entries):
            if not entries:
                return None
            tokens, token_lps, top_lps, offsets = [], [], [], []
            off = len(echo_prefix)
            for e in entries:
                tokens.append(e["token"])
                token_lps.append(e["logprob"])
                top_lps.append({t["token"]: t["logprob"] for t in e.get("top_logprobs") or []})
                offsets.append(off)
                off += len(e["token"])
            return {"tokens": tokens, "token_logprobs": token_lps, "top_logprobs": top_lps, "text_offset": offsets}

        if body.get("stream"):
            async def _gen():
                done = False
                try:
                    merged_q: asyncio.Queue = asyncio.Queue()
                    async def _pump(idx, q):
                        while True:
                            it = await q.get()
                            await merged_q.put((idx, it))
                            if isinstance(it, dict):
                                return
                    tasks = [asyncio.create_task(_pump(i, q)) for i, (_, q) in enumerate(lanes)]
                    try:
                        sps = [Splitter(tok, False, "", ()) for _ in range(n_choices)]
                        helds = ["" for _ in range(n_choices)]
                        stopped = [False for _ in range(n_choices)]
                        pending_lps = [None for _ in range(n_choices)]
                        if echo_prefix:
                            for i in range(n_choices):
                                yield _cmpl_chunk({"index": i, "text": echo_prefix, "logprobs": None, "finish_reason": None})
                        finished = 0
                        agg_st = None
                        while finished < n_choices:
                            idx, item = await merged_q.get()
                            if isinstance(item, tuple) and item and item[0] == "logprob":
                                if top_lp is not None:
                                    pending_lps[idx] = format_logprob_entry(tok, item[1], item[2], item[3])
                                continue
                            if isinstance(item, dict):
                                finished += 1
                                if "error" in item:
                                    yield "data: " + json.dumps({"error": api_error(item["error"])[1]}, ensure_ascii=False) + "\n\n"
                                    done = True
                                    return
                                if agg_st is None:
                                    agg_st = dict(item)
                                else:
                                    agg_st["generated"] += item["generated"]
                                    agg_st["rounds"] += item["rounds"]
                                    agg_st["accepted"] += item["accepted"]
                                    agg_st["wall_ms"] = max(agg_st["wall_ms"], item["wall_ms"])
                                if helds[idx] and not stopped[idx]:
                                    yield _cmpl_chunk({"index": idx, "text": helds[idx], "logprobs": None, "finish_reason": None})
                                fr = "stop" if stopped[idx] else ("length" if item.get("length") or item["generated"] >= max_new else "stop")
                                inline_u = make_usage(agg_st, 0) if (finished == n_choices and stream_usage_mode == "inline") else None
                                yield _cmpl_chunk({"index": idx, "text": "", "logprobs": None, "finish_reason": fr}, usage=inline_u)
                                continue
                            if stopped[idx]:
                                continue
                            _, c = sps[idx].push(item)
                            lp_obj = _fmt_cmpl_lp([pending_lps[idx]]) if pending_lps[idx] is not None else None
                            pending_lps[idx] = None
                            if c:
                                helds[idx] += c
                                if stop_strs:
                                    cut_at = find_stop_cut(helds[idx], stop_strs)
                                    if cut_at is not None:
                                        if cut_at > 0:
                                            yield _cmpl_chunk({"index": idx, "text": helds[idx][:cut_at], "logprobs": lp_obj, "finish_reason": None})
                                        helds[idx] = ""
                                        stopped[idx] = True
                                        eng.cancel(lanes[idx][0])
                                        continue
                                keep = max_stop_len - 1 if max_stop_len > 1 else 0
                                if len(helds[idx]) > keep:
                                    emit_s = helds[idx][:-keep] if keep else helds[idx]
                                    helds[idx] = helds[idx][-keep:] if keep else ""
                                    yield _cmpl_chunk({"index": idx, "text": emit_s, "logprobs": lp_obj, "finish_reason": None})
                        if stream_usage_mode == "separate" and agg_st is not None:
                            yield _cmpl_chunk(None, usage=make_usage(agg_st, 0))
                        yield "data: [DONE]\n\n"
                        done = True
                    finally:
                        for t in tasks:
                            t.cancel()
                finally:
                    if not done:
                        for eid, _ in lanes:
                            eng.cancel(eid)
            return StreamingResponse(_gen(), media_type="text/event-stream")

        async def _collect(idx, eid, q):
            watch = Watch(q, request)
            sp = Splitter(tok, False, "", ())
            lps = []
            stopped_by_str = False
            while True:
                item = await watch.get()
                if isinstance(item, tuple) and item and item[0] == "logprob":
                    if top_lp is not None:
                        lps.append(format_logprob_entry(tok, item[1], item[2], item[3]))
                    continue
                if isinstance(item, dict):
                    return idx, item, sp.content, stopped_by_str, lps
                if stopped_by_str:
                    continue
                sp.push(item)
                if stop_strs and sp.content:
                    cut_at = find_stop_cut(sp.content, stop_strs)
                    if cut_at is not None:
                        sp.content = sp.content[:cut_at]
                        stopped_by_str = True
                        eng.cancel(eid)

        try:
            results = await asyncio.gather(*(_collect(i, eid, q) for i, (eid, q) in enumerate(lanes)))
        except ClientGone:
            for eid, _ in lanes:
                eng.cancel(eid)
            return Response(status_code=499)
        except asyncio.CancelledError:
            for eid, _ in lanes:
                eng.cancel(eid)
            raise

        choices_out = []
        agg_st = None
        for idx, item, text, stopped_by_str, lps in sorted(results, key=lambda x: x[0]):
            if "error" in item:
                return error_response(item["error"])
            if agg_st is None:
                agg_st = dict(item)
            else:
                agg_st["generated"] += item["generated"]
                agg_st["rounds"] += item["rounds"]
                agg_st["accepted"] += item["accepted"]
                agg_st["wall_ms"] = max(agg_st["wall_ms"], item["wall_ms"])
            fr = "stop" if stopped_by_str else ("length" if item.get("length") or item["generated"] >= max_new else "stop")
            choices_out.append({
                "index": idx,
                "text": echo_prefix + text,
                "logprobs": _fmt_cmpl_lp(lps) if top_lp is not None else None,
                "finish_reason": fr,
            })
        return {
            "id": rid, "object": "text_completion", "created": created, "model": model_id,
            "choices": choices_out,
            "usage": make_usage(agg_st, 0),
        }


def parse_chat_params(body, *, default_max_new=4096, default_temp=1.0, default_top_p=1.0,
                      default_top_k=0, default_min_p=None, parse_stops=True):
    """Parse common OpenAI sampling, budget, and stop-sequence fields from a chat request body."""
    max_new = num(body, "max_tokens", int, 0, 0, 0xFFFFFFFF) or num(body, "max_completion_tokens", int, 0, 0, 0xFFFFFFFF) or default_max_new
    temp = num(body, "temperature", float, default_temp, 0.0, 100.0)
    top_p = num(body, "top_p", float, default_top_p, 0.0, 1.0)
    top_k = max(0, num(body, "top_k", int, default_top_k, -1, 0xFFFFFFFF))
    min_p = num(body, "min_p", float, default_min_p, 0.0, 1.0)
    seed = body.get("seed")
    seed = (num(body, "seed", int, 0) if seed is not None else uuid.uuid4().int) & ((1 << 64) - 1)
    tb = num(body, "thinking_budget", int, None, 0, 0xFFFFFFFF)
    n_choices = num(body, "n", int, 1, 1, 16)
    freq_pen = num(body, "frequency_penalty", float, 0.0, -2.0, 2.0)
    pres_pen = num(body, "presence_penalty", float, 0.0, -2.0, 2.0)
    rep_pen = num(body, "repetition_penalty", float, 1.0, 0.01, 10.0)
    logit_bias = parse_logit_bias(body)
    stream_usage_mode = parse_stream_options(body)
    tc_mode, tc_name = parse_tool_choice(body)
    stop_strs = []
    if parse_stops:
        raw_stop = body.get("stop")
        if raw_stop is None:
            stop_strs = []
        elif isinstance(raw_stop, str):
            stop_strs = [raw_stop] if raw_stop else []
        elif isinstance(raw_stop, list) and all(isinstance(s, str) for s in raw_stop) and len(raw_stop) <= 16:
            stop_strs = [s for s in raw_stop if s]
        else:
            raise BadRequest("stop must be a string or list of up to 16 strings")
    logprobs = bool(body.get("logprobs"))
    top_logprobs = num(body, "top_logprobs", int, 0, 0, 20) if logprobs else None
    rf = parse_response_format(body)
    return {
        "max_new": max_new, "temp": temp, "top_p": top_p, "top_k": top_k,
        "min_p": min_p, "seed": seed, "thinking_budget": tb, "stop_strs": stop_strs,
        "logprobs": logprobs, "top_logprobs": top_logprobs, "response_format": rf,
        "n": n_choices, "frequency_penalty": freq_pen, "presence_penalty": pres_pen,
        "repetition_penalty": rep_pen, "logit_bias": logit_bias,
        "penalties": (freq_pen, pres_pen, rep_pen, logit_bias),
        "stream_usage_mode": stream_usage_mode,
        "tool_choice_mode": tc_mode, "tool_choice_name": tc_name,
    }


_MASKER_CACHE: dict[int, VocabMasker] = {}
_MASKER_LOCK = threading.Lock()
_MASK_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="dankattn-mask")


def get_vocab_masker(tok) -> VocabMasker:
    key = id(tok)
    m = _MASKER_CACHE.get(key)
    if m is not None:
        return m
    with _MASKER_LOCK:
        m = _MASKER_CACHE.get(key)
        if m is None:
            m = VocabMasker(tok)
            _MASKER_CACHE[key] = m
        return m


async def get_vocab_masker_async(tok) -> VocabMasker:
    """Return the cached VocabMasker without blocking the asyncio event loop on cold build."""
    m = _MASKER_CACHE.get(id(tok))
    if m is not None:
        return m
    return await asyncio.to_thread(get_vocab_masker, tok)


class ConstrainedDriver:
    """Drives OPMK token-level JSON-schema masks and OPFF jump-forward spans off the demux thread.

    Events from start() and on_token() are queued per driver and drained in strict FIFO order on
    _MASK_POOL so expensive VocabMasker scans never stall _demux for other concurrent lanes.
    """

    def __init__(self, eng: EngineProc, tok, rf: dict, eos_ids: tuple[int, ...], thinking: bool = False,
                 think_close: str = "", allow_ff: bool = True, masker: VocabMasker | None = None, dfa=None,
                 ff_hold_last: bool | None = None):
        self.eng = eng
        self.tok = tok
        self.masker = masker if masker is not None else get_vocab_masker(tok)
        # dfa: any grammar with JsonSchemaDFA's interface (Qwen4 tool calls: qwen4_grammar.ToolGrammar)
        self.dfa = dfa if dfa is not None else JsonSchemaDFA(rf.get("schema"))
        self.eos_ids = tuple(int(x) for x in eos_ids if x is not None)
        self.in_think = bool(thinking and think_close)
        self.think_close = think_close
        self.allow_ff = bool(allow_ff)
        # A jump-forward span never includes its last token: the model writes it under the mask, so it can
        # merge the forced text with what follows. Forcing a span to its end can leave a token boundary the
        # model never produces (Qwen4: a forced lone "<" between tool parameters, continued as "parameter"
        # instead of "</function>", so the call never closed). DANKATTN_FF_HOLD_LAST=0 restores full spans.
        if ff_hold_last is None:
            ff_hold_last = os.environ.get("DANKATTN_FF_HOLD_LAST", "1") != "0"
        self.ff_hold_last = bool(ff_hold_last)
        self._think_buf = ""
        self._skip_ff = 0
        self._skip_send = 0
        self._mask_cache: dict[tuple, list[int]] = {}
        self.rid: int | None = None
        self._q: collections.deque = collections.deque()
        self._qlock = threading.Lock()
        self._running = False
        self._closed = False

    def _send_next(self):
        if self.rid is None or self._closed:
            return
        ff = self._valid_ff(self.dfa)
        if ff is not None:
            fp, ff_ids = ff
            self.dfa.feed(fp)
            self._skip_ff += len(ff_ids)
            self.eng.send_ff(self.rid, ff_ids)
        if not self._closed:
            self.eng.send_mask(self.rid, self.masker.allowed_ids(self.dfa, self.eos_ids, self._mask_cache))

    def _handle_start(self, rid: int):
        self.rid = rid
        if self.in_think:
            self.eng.send_mask(rid, ())
        else:
            self._send_next()

    def _valid_ff(self, dfa: JsonSchemaDFA):
        if not self.allow_ff:
            return None
        fp = dfa.forced_prefix()
        if not fp:
            return None
        ff_ids = self.tok.encode(fp, add_special_tokens=False).ids
        if not ff_ids or any(tid in self.eos_ids for tid in ff_ids) or self.tok.decode(ff_ids, skip_special_tokens=False) != fp:
            return None
        if self.ff_hold_last:
            ff_ids = ff_ids[:-1]
            fp = self.tok.decode(ff_ids, skip_special_tokens=False) if ff_ids else ""
            if not ff_ids or not fp or not dfa.clone().feed(fp):
                return None
        return fp, ff_ids

    def _handle_token(self, tok_id: int):
        if self.rid is None or self._closed:
            return
        if self._skip_ff > 0:
            self._skip_ff -= 1
            return
        skip_send = self._skip_send > 0
        if skip_send:
            self._skip_send -= 1
        if tok_id in self.eos_ids:
            return
        piece = self.tok.decode([tok_id], skip_special_tokens=False)
        if self.in_think:
            self._think_buf += piece
            if self.think_close in self._think_buf:
                idx = self._think_buf.find(self.think_close) + len(self.think_close)
                tail = self._think_buf[idx:]
                self.in_think = False
                self._think_buf = ""
                if tail:
                    self.dfa.feed(tail)
                if not skip_send:
                    self._send_next()
            elif not skip_send:
                self.eng.send_mask(self.rid, ())
            return
        self.dfa.feed(piece)
        if not skip_send:
            self._send_next()

    def _handle_spec_probe(self, drafts):
        if self.rid is None or self._closed:
            return
        c_dfa = self.dfa.clone()
        c_think = self.in_think
        c_buf = self._think_buf
        masks = []
        n = len(drafts)
        i = 0
        while i < n:
            tid = drafts[i]
            if tid in self.eos_ids:
                break
            piece = self.tok.decode([tid], skip_special_tokens=False)
            if c_think:
                c_buf += piece
                if self.think_close in c_buf:
                    idx = c_buf.find(self.think_close) + len(self.think_close)
                    tail = c_buf[idx:]
                    c_think = False
                    c_buf = ""
                    if tail and not c_dfa.feed(tail):
                        break
                else:
                    masks.append(())
                    i += 1
                    continue
            else:
                if not c_dfa.feed(piece):
                    break
            # If OPFF would fire here, match the full forced span in-place against upcoming drafts.
            ff_blocked = False
            while True:
                ff = self._valid_ff(c_dfa)
                if ff is None:
                    break
                fp, ff_ids = ff
                m = len(ff_ids)
                if i + 1 + m <= n and drafts[i + 1 : i + 1 + m] == ff_ids:
                    for fid in ff_ids:
                        masks.append((fid,))
                    c_dfa.feed(fp)
                    i += m
                else:
                    ff_blocked = True
                    break
            if ff_blocked:
                break
            masks.append(self.masker.allowed_ids(c_dfa, self.eos_ids, self._mask_cache))
            i += 1
        if not self._closed:
            self.eng.send_spec_masks(self.rid, masks)

    def _handle_spec_accept(self, count: int):
        if self.rid is None or self._closed:
            return
        self._skip_send += int(count)

    def _drain(self):
        while True:
            with self._qlock:
                if self._closed or not self._q:
                    self._q.clear()
                    self._running = False
                    return
                kind, val = self._q.popleft()
            try:
                if kind == 0:
                    self._handle_start(val)
                elif kind == 1:
                    self._handle_token(val)
                elif kind == 2:
                    self._handle_spec_probe(val)
                elif kind == 3:
                    self._handle_spec_accept(val)
            except Exception as e:
                print(f"dankattn: constrained driver error on rid {self.rid}: {e}", file=sys.stderr, flush=True)
                self.close()
                return

    def _enqueue(self, kind: int, val):
        with self._qlock:
            if self._closed:
                return
            self._q.append((kind, val))
            if self._running:
                return
            self._running = True
        _MASK_POOL.submit(self._drain)

    def start(self, rid: int):
        self._enqueue(0, rid)

    def on_token(self, tok_id: int):
        self._enqueue(1, tok_id)

    def on_spec_probe(self, drafts):
        self._enqueue(2, drafts)

    def on_spec_accept(self, count: int):
        self._enqueue(3, count)

    def close(self):
        with self._qlock:
            self._closed = True
            self._q.clear()


def format_logprob_entry(tok, tok_id: int, lp: float, tops) -> dict:
    s = tok.decode([tok_id], skip_special_tokens=False)
    top_list = []
    for tid, tlp in tops:
        ts = tok.decode([tid], skip_special_tokens=False)
        top_list.append({"token": ts, "logprob": round(float(tlp), 6), "bytes": list(ts.encode("utf-8"))})
    return {
        "token": s, "logprob": round(float(lp), 6), "bytes": list(s.encode("utf-8")),
        "top_logprobs": top_list,
    }


def find_stop_cut(text: str, stop_strs) -> int | None:
    cut_at = None
    for s in stop_strs:
        pos_s = text.find(s)
        if pos_s >= 0 and (cut_at is None or pos_s < cut_at):
            cut_at = pos_s
    return cut_at


def finish_reason_of(item, calls, max_new: int) -> str:
    return "tool_calls" if calls else ("length" if item.get("length") or item["generated"] >= max_new else "stop")


_NUM_PREFIX_RE = re.compile(r"^-?(?:0|[1-9][0-9]*)?(?:\.[0-9]*)?(?:[eE][+-]?[0-9]*)?$")


class Hy4StreamToolParser:
    """Incremental streaming parser for Hy4 <tool_calls:opensource> XML tool blocks.

    Emits OpenAI streaming `delta.tool_calls` objects as tokens arrive:
      - First delta per tool call carries {index, id, type: 'function', function: {name, arguments: '{'}}.
      - Argument keys and string values stream live as valid JSON fragments.
      - JSON literals (numbers, booleans, null, objects, arrays) buffer only until </arg_value:opensource>
        so the concatenated `arguments` string matches `hy4_server.parse_tools()` identically.
    """

    TC_OPEN = "<tool_call:opensource>"
    TC_CLOSE = "</tool_call:opensource>"
    AK_OPEN = "<arg_key:opensource>"
    AK_CLOSE = "</arg_key:opensource>"
    AV_OPEN = "<arg_value:opensource>"
    AV_CLOSE = "</arg_value:opensource>"
    AV_HOLD = len("</arg_value:opensource>") - 1

    def __init__(self):
        self.buf = ""
        self.state = "outside"  # outside | name | args | key | val_wait | val
        self.call_idx = -1
        self.arg_count = 0
        self.val_mode = "decide"  # decide | stream_str
        self.val_buf = ""
        self.open_obj = False

    @staticmethod
    def _may_be_json_prefix(raw: str) -> bool:
        s = raw.lstrip()
        if not s:
            return True
        c = s[0]
        if c in "{[\"":
            return True
        if c == "t":
            return len(s) <= 4 and "true".startswith(s)
        if c == "f":
            return len(s) <= 5 and "false".startswith(s)
        if c == "n":
            return len(s) <= 4 and "null".startswith(s)
        if c == "-" or ("0" <= c <= "9"):
            return len(s) <= 32 and bool(_NUM_PREFIX_RE.match(s))
        return False

    @staticmethod
    def _esc_inner(s: str) -> str:
        return json.dumps(s, ensure_ascii=False)[1:-1]

    def _emit_arg(self, out: list, frag: str):
        if frag:
            out.append({"index": self.call_idx, "function": {"arguments": frag}})

    def feed(self, text: str) -> list[dict]:
        self.buf += text
        out: list[dict] = []
        while True:
            if self.state == "outside":
                i = self.buf.find(self.TC_OPEN)
                if i < 0:
                    keep = len(self.TC_OPEN) - 1
                    if len(self.buf) > keep:
                        self.buf = self.buf[-keep:]
                    break
                self.buf = self.buf[i + len(self.TC_OPEN):]
                self.state = "name"

            elif self.state == "name":
                s = self.buf.lstrip()
                self.buf = s
                if not s:
                    break
                end = -1
                for idx, ch in enumerate(s):
                    if ch in " \t\r\n<":
                        end = idx
                        break
                if end < 0:
                    break
                name = s[:end]
                self.buf = s[end:]
                self.call_idx += 1
                self.arg_count = 0
                self.open_obj = True
                out.append({
                    "index": self.call_idx,
                    "id": "call_" + uuid.uuid4().hex[:12],
                    "type": "function",
                    "function": {"name": name, "arguments": "{"},
                })
                self.state = "args"

            elif self.state == "args":
                i_ak = self.buf.find(self.AK_OPEN)
                i_tc = self.buf.find(self.TC_CLOSE)
                if i_ak < 0 and i_tc < 0:
                    keep = max(len(self.AK_OPEN), len(self.TC_CLOSE)) - 1
                    if len(self.buf) > keep:
                        self.buf = self.buf[-keep:]
                    break
                if i_tc >= 0 and (i_ak < 0 or i_tc < i_ak):
                    self.buf = self.buf[i_tc + len(self.TC_CLOSE):]
                    self._emit_arg(out, "}")
                    self.open_obj = False
                    self.state = "outside"
                else:
                    self.buf = self.buf[i_ak + len(self.AK_OPEN):]
                    self.state = "key"

            elif self.state == "key":
                i = self.buf.find(self.AK_CLOSE)
                if i < 0:
                    break
                key = self.buf[:i].strip()
                self.buf = self.buf[i + len(self.AK_CLOSE):]
                prefix = ("," if self.arg_count > 0 else "") + json.dumps(key, ensure_ascii=False) + ":"
                self.arg_count += 1
                self._emit_arg(out, prefix)
                self.state = "val_wait"

            elif self.state == "val_wait":
                i = self.buf.find(self.AV_OPEN)
                if i < 0:
                    keep = len(self.AV_OPEN) - 1
                    if len(self.buf) > keep:
                        self.buf = self.buf[-keep:]
                    break
                self.buf = self.buf[i + len(self.AV_OPEN):]
                self.val_mode = "decide"
                self.val_buf = ""
                self.state = "val"

            elif self.state == "val":
                i = self.buf.find(self.AV_CLOSE)
                if i >= 0:
                    chunk = self.buf[:i]
                    self.buf = self.buf[i + len(self.AV_CLOSE):]
                    if self.val_mode == "stream_str":
                        self._emit_arg(out, self._esc_inner(chunk) + '"')
                    else:
                        full = self.val_buf + chunk
                        try:
                            parsed = json.loads(full)
                            self._emit_arg(out, json.dumps(parsed, ensure_ascii=False))
                        except Exception:
                            self._emit_arg(out, json.dumps(full, ensure_ascii=False))
                    self.val_buf = ""
                    self.state = "args"
                else:
                    if len(self.buf) <= self.AV_HOLD:
                        break
                    safe = self.buf[:-self.AV_HOLD]
                    self.buf = self.buf[-self.AV_HOLD:]
                    if self.val_mode == "stream_str":
                        self._emit_arg(out, self._esc_inner(safe))
                    else:
                        self.val_buf += safe
                        if not self._may_be_json_prefix(self.val_buf):
                            self.val_mode = "stream_str"
                            self._emit_arg(out, '"' + self._esc_inner(self.val_buf))
                            self.val_buf = ""
                    break
        return out

    def finish(self) -> list[dict]:
        out: list[dict] = []
        if self.state == "val":
            rem = self.val_buf + self.buf
            self.val_buf = ""
            self.buf = ""
            if self.val_mode == "stream_str":
                self._emit_arg(out, self._esc_inner(rem) + '"')
            else:
                try:
                    parsed = json.loads(rem)
                    self._emit_arg(out, json.dumps(parsed, ensure_ascii=False))
                except Exception:
                    self._emit_arg(out, json.dumps(rem, ensure_ascii=False))
            self.state = "args"
        elif self.state == "val_wait":
            self._emit_arg(out, "null")
            self.state = "args"
        if self.open_obj:
            self._emit_arg(out, "}")
            self.open_obj = False
        return out


def make_sse_chunk(rid: str, created: int, model_id: str, delta: dict, finish=None, usage=None, logprobs=None, index: int = 0) -> str:
    choice = {"index": index, "delta": delta, "finish_reason": finish}
    if logprobs is not None:
        choice["logprobs"] = logprobs
    d = {
        "id": rid, "object": "chat.completion.chunk", "created": created, "model": model_id,
        "choices": [choice],
    }
    if usage:
        d["usage"] = usage
    return "data: " + json.dumps(d, ensure_ascii=False) + "\n\n"


def make_sse_usage_chunk(rid: str, created: int, model_id: str, usage: dict) -> str:
    d = {
        "id": rid, "object": "chat.completion.chunk", "created": created, "model": model_id,
        "choices": [], "usage": usage,
    }
    return "data: " + json.dumps(d, ensure_ascii=False) + "\n\n"


def make_usage(st: dict, n_reasoning: int) -> dict:
    return {
        "prompt_tokens": st["prompt"],
        "completion_tokens": st["generated"],
        "total_tokens": st["prompt"] + st["generated"],
        "prompt_tokens_details": {"cached_tokens": st["reused"]},
        "completion_tokens_details": {"reasoning_tokens": n_reasoning},
        "dankattn": {
            "reused_prompt_tokens": st["reused"],
            "prefill_ms": round(st["prefill_ms"], 1),
            "wall_ms": round(st["wall_ms"], 1),
            "spec_rounds": st["rounds"],
            "accepted_drafts": st["accepted"],
            **({"burst_tokens": st["burst_tokens"], "burst_chunks": st["burst_chunks"],
                "burst_rollbacks": st["burst_rollbacks"]} if st.get("burst_chunks") else {}),
            **({"resumed": st["resumed"]} if st.get("resumed") else {}),
        },
    }


async def run_chat_completion(
    request: Request,
    body: dict,
    eng: EngineProc,
    eid: int,
    q: asyncio.Queue,
    sp,
    *,
    rid: str,
    created: int,
    model_id: str,
    max_new: int,
    stop_strs,
    parse_tools_fn,
    use_tools: bool,
    tool_start: str | None = None,
    tool_strip_re=None,
    tool_lookback: int = 24,
    tool_stream_parser=None,
    stream_usage_mode: str | None = None,
    tools_take_truncated: bool = False,
):
    """Shared streaming and non-streaming OpenAI chat completion driver.

    parse_tools_fn() -> (content, calls) may raise ToolCallError (answered as a typed error); with
    tools_take_truncated it is called as parse_tools_fn(truncated=...), truncated meaning the reply
    was cut (max_tokens, capacity or a stop string) rather than ended by the model."""
    watch = Watch(q, request)

    def run_parse(item, cut):
        if not tools_take_truncated:
            return parse_tools_fn()
        truncated = bool(cut or item.get("length") or item.get("generated", 0) >= max_new)
        return parse_tools_fn(truncated=truncated)
    max_stop_len = max((len(s) for s in stop_strs), default=0)
    if stream_usage_mode is None:
        try:
            stream_usage_mode = parse_stream_options(body)
        except BadRequest:
            stream_usage_mode = "inline"

    def chunk(delta, finish=None, usage=None, lp=None):
        return make_sse_chunk(rid, created, model_id, delta, finish, usage, logprobs=lp)

    def usage_of(st):
        return make_usage(st, sp.n_reasoning)

    tok_ref = getattr(sp, "tok", None)
    want_lp = bool(body.get("logprobs")) and tok_ref is not None
    lp_content: list[dict] = []

    if body.get("stream"):
        try:
            first = await watch.get()
        except ClientGone:
            eng.cancel(eid)
            return Response(status_code=499)
        except asyncio.CancelledError:
            eng.cancel(eid)
            raise
        if isinstance(first, dict) and "error" in first:
            return error_response(first["error"])

        async def gen():
            done = False
            try:
                yield chunk({"role": "assistant", "content": ""})
                held = ""
                in_tool_call = False
                stopped_by_str = False
                pending = [first]
                pending_lp = None
                while True:
                    item = pending.pop() if pending else await q.get()
                    if isinstance(item, tuple) and item and item[0] == "logprob":
                        if want_lp:
                            pending_lp = format_logprob_entry(tok_ref, item[1], item[2], item[3])
                        continue
                    if isinstance(item, dict):
                        if "error" in item:
                            yield "data: " + json.dumps({"error": api_error(item["error"])[1]}, ensure_ascii=False) + "\n\n"
                            done = True
                            break
                        u = usage_of(item)
                        inline_u = u if stream_usage_mode == "inline" else None
                        if stopped_by_str:
                            yield chunk({}, "stop", inline_u)
                            if stream_usage_mode == "separate":
                                yield make_sse_usage_chunk(rid, created, model_id, u)
                            yield "data: [DONE]\n\n"
                            break
                        if in_tool_call and tool_stream_parser is not None:
                            tail_deltas = tool_stream_parser.finish()
                            if tail_deltas:
                                yield chunk({"tool_calls": tail_deltas})
                            has_calls = tool_stream_parser.call_idx >= 0
                            fr = "tool_calls" if has_calls else ("length" if item.get("length") or item["generated"] >= max_new else "stop")
                            yield chunk({}, fr, inline_u)
                            if stream_usage_mode == "separate":
                                yield make_sse_usage_chunk(rid, created, model_id, u)
                            yield "data: [DONE]\n\n"
                            break
                        try:
                            _, calls = run_parse(item, False)
                        except ToolCallError as e:
                            yield "data: " + json.dumps({"error": e.body()}, ensure_ascii=False) + "\n\n"
                            done = True
                            break
                        if calls:
                            if tool_strip_re is not None:
                                rest = tool_strip_re.sub("", held).strip()
                                if rest:
                                    yield chunk({"content": rest})
                            elif held:
                                yield chunk({"content": held})
                            yield chunk({"tool_calls": [dict(c, index=i) for i, c in enumerate(calls)]})
                        elif held:
                            rest = tool_strip_re.sub("", held) if (tool_strip_re is not None and in_tool_call) else held
                            if rest:
                                yield chunk({"content": rest})
                        yield chunk({}, finish_reason_of(item, calls, max_new), inline_u)
                        if stream_usage_mode == "separate":
                            yield make_sse_usage_chunk(rid, created, model_id, u)
                        yield "data: [DONE]\n\n"
                        break
                    if stopped_by_str:
                        continue
                    r, c = sp.push(item)
                    lp_obj = {"content": [pending_lp]} if pending_lp is not None else None
                    pending_lp = None
                    if r:
                        yield chunk({"reasoning_content": r}, lp=lp_obj)
                        lp_obj = None
                    if c:
                        if in_tool_call and tool_stream_parser is not None:
                            deltas = tool_stream_parser.feed(c)
                            if deltas:
                                yield chunk({"tool_calls": deltas}, lp=lp_obj)
                            continue
                        held += c
                        if stop_strs:
                            cut_at = find_stop_cut(held, stop_strs)
                            if cut_at is not None:
                                if cut_at > 0:
                                    yield chunk({"content": held[:cut_at]}, lp=lp_obj)
                                held = ""
                                stopped_by_str = True
                                eng.cancel(eid)
                                continue
                        if tool_start and use_tools and not in_tool_call and tool_start in held:
                            in_tool_call = True
                            if tool_stream_parser is not None:
                                ts_idx = held.find(tool_start)
                                pre = held[:ts_idx]
                                rest_tool = held[ts_idx:]
                                held = ""
                                if pre:
                                    yield chunk({"content": pre}, lp=lp_obj)
                                    lp_obj = None
                                deltas = tool_stream_parser.feed(rest_tool)
                                if deltas:
                                    yield chunk({"tool_calls": deltas}, lp=lp_obj)
                                continue
                        if not in_tool_call:
                            keep = 0
                            if tool_start and use_tools and tool_lookback > 0 and "<" in held[-tool_lookback:]:
                                keep = max(keep, len(held) - held.rfind("<"))
                            if max_stop_len > 1:
                                keep = max(keep, max_stop_len - 1)
                            if len(held) > keep:
                                emit_s = held[:-keep] if keep else held
                                held = held[-keep:] if keep else ""
                                yield chunk({"content": emit_s}, lp=lp_obj)
                done = True
            finally:
                if not done:
                    eng.cancel(eid)

        return StreamingResponse(gen(), media_type="text/event-stream")

    stopped_by_str = False
    try:
        while True:
            item = await watch.get()
            if isinstance(item, tuple) and item and item[0] == "logprob":
                if want_lp:
                    lp_content.append(format_logprob_entry(tok_ref, item[1], item[2], item[3]))
                continue
            if isinstance(item, dict):
                if "error" in item:
                    return error_response(item["error"])
                break
            if stopped_by_str:
                continue
            sp.push(item)
            if stop_strs and sp.content:
                cut_at = find_stop_cut(sp.content, stop_strs)
                if cut_at is not None:
                    sp.content = sp.content[:cut_at]
                    stopped_by_str = True
                    eng.cancel(eid)
    except ClientGone:
        eng.cancel(eid)
        return Response(status_code=499)
    except asyncio.CancelledError:
        eng.cancel(eid)
        raise

    try:
        content, calls = run_parse(item, stopped_by_str)
    except ToolCallError as e:
        return tool_call_error(e)
    rf = parse_response_format(body)
    schema_meta = None
    if rf and content:
        cleaned = content.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if len(lines) >= 3 and lines[-1].strip() == "```":
                cleaned = "\n".join(lines[1:-1]).strip()
        try:
            parsed_obj = json.loads(cleaned)
            ok, err = validate_json_schema(parsed_obj, rf.get("schema"))
            content = cleaned
            schema_meta = {"valid": ok, **({"error": err} if err else {})}
        except Exception as e:
            schema_meta = {"valid": False, "error": f"invalid json: {e}"}
    msg = {"role": "assistant", "content": content or None}
    if sp.reasoning:
        msg["reasoning_content"] = sp.reasoning
    if calls:
        msg["tool_calls"] = calls
    usage = usage_of(item)
    if schema_meta is not None:
        usage["dankattn"]["schema"] = schema_meta
    choice_obj = {
        "index": 0, "message": msg,
        "finish_reason": "stop" if stopped_by_str else finish_reason_of(item, calls, max_new),
    }
    if want_lp:
        choice_obj["logprobs"] = {"content": lp_content}
    return {
        "id": rid, "object": "chat.completion", "created": created, "model": model_id,
        "choices": [choice_obj],
        "usage": usage,
    }


async def run_chat_completion_n(
    request: Request,
    body: dict,
    eng: EngineProc,
    lanes: list[tuple[int, asyncio.Queue, object]],
    *,
    rid: str,
    created: int,
    model_id: str,
    max_new: int,
    stop_strs,
    parse_tools_for_sp,
    use_tools: bool,
    tool_start: str | None = None,
    tool_strip_re=None,
    tool_lookback: int = 24,
    tool_stream_parser_factory=None,
    stream_usage_mode: str | None = None,
    tools_take_truncated: bool = False,
):
    """Multi-choice (n > 1) streaming and non-streaming OpenAI chat completion driver."""
    n_choices = len(lanes)
    if n_choices == 1:
        eid, q, sp = lanes[0]
        return await run_chat_completion(
            request, body, eng, eid, q, sp,
            rid=rid, created=created, model_id=model_id, max_new=max_new,
            stop_strs=stop_strs,
            parse_tools_fn=(lambda truncated=False: parse_tools_for_sp(sp, truncated)) if tools_take_truncated else (lambda: parse_tools_for_sp(sp)),
            use_tools=use_tools, tool_start=tool_start, tool_strip_re=tool_strip_re,
            tool_lookback=tool_lookback,
            tool_stream_parser=tool_stream_parser_factory() if tool_stream_parser_factory else None,
            stream_usage_mode=stream_usage_mode,
            tools_take_truncated=tools_take_truncated,
        )

    if stream_usage_mode is None:
        try:
            stream_usage_mode = parse_stream_options(body)
        except BadRequest:
            stream_usage_mode = "inline"
    max_stop_len = max((len(s) for s in stop_strs), default=0)
    want_lp = bool(body.get("logprobs"))

    if body.get("stream"):
        async def _gen():
            done = False
            try:
                merged_q: asyncio.Queue = asyncio.Queue()
                async def _pump(idx, q):
                    while True:
                        it = await q.get()
                        await merged_q.put((idx, it))
                        if isinstance(it, dict):
                            return
                tasks = [asyncio.create_task(_pump(i, q)) for i, (_, q, _) in enumerate(lanes)]
                try:
                    for i in range(n_choices):
                        yield make_sse_chunk(rid, created, model_id, {"role": "assistant", "content": ""}, index=i)
                    helds = ["" for _ in range(n_choices)]
                    in_tc = [False for _ in range(n_choices)]
                    stopped = [False for _ in range(n_choices)]
                    parsers = [tool_stream_parser_factory() if tool_stream_parser_factory else None for _ in range(n_choices)]
                    pending_lps = [None for _ in range(n_choices)]
                    finished = 0
                    agg_st = None
                    while finished < n_choices:
                        idx, item = await merged_q.get()
                        eid, _, sp = lanes[idx]
                        tok_ref = getattr(sp, "tok", None)
                        if isinstance(item, tuple) and item and item[0] == "logprob":
                            if want_lp and tok_ref is not None:
                                pending_lps[idx] = format_logprob_entry(tok_ref, item[1], item[2], item[3])
                            continue
                        if isinstance(item, dict):
                            finished += 1
                            if "error" in item:
                                yield "data: " + json.dumps({"error": api_error(item["error"])[1]}, ensure_ascii=False) + "\n\n"
                                done = True
                                return
                            if agg_st is None:
                                agg_st = dict(item)
                            else:
                                agg_st["generated"] += item["generated"]
                                agg_st["rounds"] += item["rounds"]
                                agg_st["accepted"] += item["accepted"]
                                agg_st["wall_ms"] = max(agg_st["wall_ms"], item["wall_ms"])
                            total_r = sum(getattr(s, "n_reasoning", 0) for _, _, s in lanes)
                            inline_u = make_usage(agg_st, total_r) if (finished == n_choices and stream_usage_mode == "inline") else None
                            if stopped[idx]:
                                yield make_sse_chunk(rid, created, model_id, {}, "stop", inline_u, index=idx)
                                continue
                            if in_tc[idx] and parsers[idx] is not None:
                                tail_d = parsers[idx].finish()
                                if tail_d:
                                    yield make_sse_chunk(rid, created, model_id, {"tool_calls": tail_d}, index=idx)
                                fr = "tool_calls" if parsers[idx].call_idx >= 0 else ("length" if item.get("length") or item["generated"] >= max_new else "stop")
                                yield make_sse_chunk(rid, created, model_id, {}, fr, inline_u, index=idx)
                                continue
                            _, calls = parse_tools_for_sp(sp)
                            if calls:
                                if tool_strip_re is not None:
                                    rest = tool_strip_re.sub("", helds[idx]).strip()
                                    if rest:
                                        yield make_sse_chunk(rid, created, model_id, {"content": rest}, index=idx)
                                elif helds[idx]:
                                    yield make_sse_chunk(rid, created, model_id, {"content": helds[idx]}, index=idx)
                                yield make_sse_chunk(rid, created, model_id, {"tool_calls": [dict(c, index=i) for i, c in enumerate(calls)]}, index=idx)
                            elif helds[idx]:
                                yield make_sse_chunk(rid, created, model_id, {"content": helds[idx]}, index=idx)
                            yield make_sse_chunk(rid, created, model_id, {}, finish_reason_of(item, calls, max_new), inline_u, index=idx)
                            continue
                        if stopped[idx]:
                            continue
                        r, c = sp.push(item)
                        lp_obj = {"content": [pending_lps[idx]]} if pending_lps[idx] is not None else None
                        pending_lps[idx] = None
                        if r:
                            yield make_sse_chunk(rid, created, model_id, {"reasoning_content": r}, logprobs=lp_obj, index=idx)
                            lp_obj = None
                        if c:
                            if in_tc[idx] and parsers[idx] is not None:
                                ds = parsers[idx].feed(c)
                                if ds:
                                    yield make_sse_chunk(rid, created, model_id, {"tool_calls": ds}, logprobs=lp_obj, index=idx)
                                continue
                            helds[idx] += c
                            if stop_strs:
                                cut_at = find_stop_cut(helds[idx], stop_strs)
                                if cut_at is not None:
                                    if cut_at > 0:
                                        yield make_sse_chunk(rid, created, model_id, {"content": helds[idx][:cut_at]}, logprobs=lp_obj, index=idx)
                                    helds[idx] = ""
                                    stopped[idx] = True
                                    eng.cancel(eid)
                                    continue
                            if tool_start and use_tools and not in_tc[idx] and tool_start in helds[idx]:
                                in_tc[idx] = True
                                if parsers[idx] is not None:
                                    ts_i = helds[idx].find(tool_start)
                                    pre, rest_t = helds[idx][:ts_i], helds[idx][ts_i:]
                                    helds[idx] = ""
                                    if pre:
                                        yield make_sse_chunk(rid, created, model_id, {"content": pre}, logprobs=lp_obj, index=idx)
                                        lp_obj = None
                                    ds = parsers[idx].feed(rest_t)
                                    if ds:
                                        yield make_sse_chunk(rid, created, model_id, {"tool_calls": ds}, logprobs=lp_obj, index=idx)
                                    continue
                            if not in_tc[idx]:
                                keep = 0
                                if tool_start and use_tools and "<" in helds[idx][-tool_lookback:]:
                                    keep = max(keep, len(helds[idx]) - helds[idx].rfind("<"))
                                if max_stop_len > 1:
                                    keep = max(keep, max_stop_len - 1)
                                if len(helds[idx]) > keep:
                                    emit_s = helds[idx][:-keep] if keep else helds[idx]
                                    helds[idx] = helds[idx][-keep:] if keep else ""
                                    yield make_sse_chunk(rid, created, model_id, {"content": emit_s}, logprobs=lp_obj, index=idx)
                    if stream_usage_mode == "separate" and agg_st is not None:
                        total_r = sum(getattr(s, "n_reasoning", 0) for _, _, s in lanes)
                        yield make_sse_usage_chunk(rid, created, model_id, make_usage(agg_st, total_r))
                    yield "data: [DONE]\n\n"
                    done = True
                finally:
                    for t in tasks:
                        t.cancel()
            finally:
                if not done:
                    for eid, _, _ in lanes:
                        eng.cancel(eid)
        return StreamingResponse(_gen(), media_type="text/event-stream")

    async def _collect(idx, eid, q, sp):
        watch = Watch(q, request)
        tok_ref = getattr(sp, "tok", None)
        lps = []
        stopped_by_str = False
        while True:
            item = await watch.get()
            if isinstance(item, tuple) and item and item[0] == "logprob":
                if want_lp and tok_ref is not None:
                    lps.append(format_logprob_entry(tok_ref, item[1], item[2], item[3]))
                continue
            if isinstance(item, dict):
                return idx, item, sp, stopped_by_str, lps
            if stopped_by_str:
                continue
            sp.push(item)
            if stop_strs and sp.content:
                cut_at = find_stop_cut(sp.content, stop_strs)
                if cut_at is not None:
                    sp.content = sp.content[:cut_at]
                    stopped_by_str = True
                    eng.cancel(eid)

    try:
        results = await asyncio.gather(*(_collect(i, eid, q, sp) for i, (eid, q, sp) in enumerate(lanes)))
    except ClientGone:
        for eid, _, _ in lanes:
            eng.cancel(eid)
        return Response(status_code=499)
    except asyncio.CancelledError:
        for eid, _, _ in lanes:
            eng.cancel(eid)
        raise

    choices_out = []
    agg_st = None
    total_r = 0
    for idx, item, sp, stopped_by_str, lps in sorted(results, key=lambda x: x[0]):
        if "error" in item:
            return error_response(item["error"])
        total_r += getattr(sp, "n_reasoning", 0)
        if agg_st is None:
            agg_st = dict(item)
        else:
            agg_st["generated"] += item["generated"]
            agg_st["rounds"] += item["rounds"]
            agg_st["accepted"] += item["accepted"]
            agg_st["wall_ms"] = max(agg_st["wall_ms"], item["wall_ms"])
        content, calls = parse_tools_for_sp(sp)
        msg = {"role": "assistant", "content": content or None}
        if sp.reasoning:
            msg["reasoning_content"] = sp.reasoning
        if calls:
            msg["tool_calls"] = calls
        ch_obj = {
            "index": idx, "message": msg,
            "finish_reason": "stop" if stopped_by_str else finish_reason_of(item, calls, max_new),
        }
        if want_lp:
            ch_obj["logprobs"] = {"content": lps}
        choices_out.append(ch_obj)
    return {
        "id": rid, "object": "chat.completion", "created": created, "model": model_id,
        "choices": choices_out,
        "usage": make_usage(agg_st, total_r),
    }
