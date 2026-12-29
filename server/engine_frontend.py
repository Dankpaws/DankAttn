"""Shared engine supervision, binary framing, prefix splicing, and OpenAI HTTP helpers for DankAttn front ends."""
import codecs
import asyncio, collections, concurrent.futures, hashlib, hmac, itertools, json, math, os, re, struct, subprocess, sys, threading, time, urllib.parse, uuid

from decimal import Decimal
from functools import lru_cache

import jinja2
import jinja2.ext
import numpy as np
from jinja2.sandbox import ImmutableSandboxedEnvironment
from fastapi import Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from anthropic_compat import register_anthropic_routes
from json_schema_dfa import (token_bytes, JsonSchemaDFA, MaskIds, VocabMasker, WireFloat, pack_u32_ids,
                             parse_response_format, schema_system_hint, schema_validator, validate_json_schema)
from request_json import decode_request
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


class OwnedEventStream(StreamingResponse):
    """Release already acquired resources even if sending headers fails."""

    def __init__(self, source, release, *, model_id=None):
        self.model_id = model_id
        self._source = source
        self._release = release
        super().__init__(self._events(), media_type="text/event-stream")

    @classmethod
    async def with_initial_event(cls, source, *, model_id=None):
        """Arm a generator's cleanup before headers when its first event is immediate."""
        first = await anext(source)

        async def events():
            yield first
            async for event in source:
                yield event

        return cls(events(), source.aclose, model_id=model_id)

    async def aclose(self):
        release, self._release = self._release, None
        if release is not None:
            try:
                await self._source.aclose()
            finally:
                await release()

    async def _events(self):
        # Some adapters consume body_iterator directly without calling ASGI.
        try:
            async for event in self._source:
                yield event
        finally:
            await self.aclose()

    async def __call__(self, scope, receive, send):
        try:
            # Starlette listens for disconnects before ASGI 2.4. On newer
            # transports it waits for a send failure, which cannot arrive
            # while the engine is quiet.
            spec = tuple(map(int, scope.get("asgi", {}).get("spec_version", "2.0").split(".")))
            if spec >= (2, 4):
                try:
                    await while_connected(receive, super().__call__(scope, receive, send))
                except ClientGone:
                    return
            else:
                await super().__call__(scope, receive, send)
        finally:
            # An unstarted async generator never enters its finally block.
            await self.aclose()


class Unavailable(Exception):
    pass


class BadRequest(Exception):
    pass


class ClientGone(Exception):
    pass


async def _wait_for_disconnect(receive):
    # A nonblocking Request.is_disconnected() probe can miss a disconnect
    # inside HTTP middleware. Keep one read outstanding after body consumption.
    try:
        while (await receive())["type"] != "http.disconnect":
            await asyncio.sleep(0)
    except OSError:
        pass  # transport closed


async def while_connected(receive, work):
    """Cancel work on disconnect and relinquish receive before returning."""
    if receive is None:
        return await work
    worker = asyncio.ensure_future(work)
    # A reply or a first event may be buffered already. Give the worker its
    # first turn before starting a receive through every HTTP middleware.
    try:
        await asyncio.sleep(0)
    except asyncio.CancelledError:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        raise
    if worker.done():
        return worker.result()
    watcher = asyncio.create_task(_wait_for_disconnect(receive))
    try:
        done, _ = await asyncio.wait((worker, watcher), return_when=asyncio.FIRST_COMPLETED)
        if worker in done:
            # Preserve errors (including ASGI 2.4 send failures) even when
            # receive observes the disconnect in the same event loop turn.
            result = worker.result()
            if watcher not in done:
                return result
        watcher.result()
        raise ClientGone
    finally:
        worker.cancel()
        watcher.cancel()
        await asyncio.gather(worker, watcher, return_exceptions=True)


class ModelOutputError(Exception):
    """An unusable model response. JSON and SSE report the same typed error."""

    def __init__(self, code: str, message: str, *, status=500):
        super().__init__(message)
        self.code = code
        self.status = status

    def body(self):
        kind = "invalid_request_error" if self.status < 500 else "server_error"
        return {"message": str(self), "type": kind, "param": None, "code": self.code}


class ToolCallError(ModelOutputError):
    """Incomplete or malformed tool calls must never become visible markup."""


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
    if not isinstance(tools, list) or any(
            not isinstance(t, dict) or not isinstance(t.get("function", {}), dict) for t in tools):
        raise BadRequest("tools must be a list of tool definitions")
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
        if not any(t.get("type") == "function" and t.get("function", {}).get("name") == name
                   for t in tools):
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


def normalize_messages(body, keep_vision=False, *, object_arguments=False):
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
        content = m.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    raise BadRequest("content parts must be objects")
                if part.get("type") == "text" and not isinstance(part.get("text"), str):
                    raise BadRequest("text content parts require a text string")
            if keep_vision and any(
                p.get("type") in ("image_url", "image", "video_url", "video")
                or "image_url" in p or "image" in p or "video_url" in p or "video" in p
                for p in content
            ):
                m["content"] = list(content)
            else:
                m["content"] = "".join(p["text"] for p in content if p.get("type") == "text")
        elif content is not None and not isinstance(content, str):
            raise BadRequest("message content must be a string, a list of parts, or null")
        tcs = m.get("tool_calls") or []
        if not isinstance(tcs, list) or not all(isinstance(tc, dict) and isinstance(tc.get("function", {}), dict) for tc in tcs):
            raise BadRequest("tool_calls must be a list of {function: {...}} objects")
        if tcs:
            m["tool_calls"] = []
        for tc in tcs:
            f = dict(tc.get("function", tc))
            args = f.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (ValueError, RecursionError):
                    if object_arguments:
                        raise BadRequest("tool call arguments must be a valid JSON object")
                    args = {}
                f["arguments"] = args
            if object_arguments:
                if not isinstance(args, dict):
                    raise BadRequest("tool call arguments must be a JSON object")
                try:
                    json.dumps(args, allow_nan=False, ensure_ascii=False).encode("utf-8")
                except (ValueError, RecursionError) as exc:
                    raise BadRequest("tool call arguments must be valid UTF-8 JSON") from exc
            m["tool_calls"].append(dict(tc, function=f) if "function" in tc else f)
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


FLAG_THOUSAND_MINDS = 0x4000
FLAG_LORA_ID = 0x8000
FLAG_MONGREL_KV = 0x10000
OPBM = 0x4D42504F
RESP_TREE_FRONTIER = 0xFFFFFFF6
RESP_TREE_LEAF = 0xFFFFFFF5
RESP_TREE_STATS = 0xFFFFFFF4
MAX_MINDS_SEEDS = 4096
MAX_MASK_IDS = 1 << 20
MAX_OPBM_BYTES = 256 << 20
_MINDS_PRUNE_MODES = ("multiplicity", "logprob", "mean_logprob")
_TREE_STATS_BASE = struct.Struct("<2I3Q4I5f")
_TREE_STATS_V2 = struct.Struct("<ffII")


def _opus_base(rid, ids, max_new, flags, stops, temp, top_p, top_k, seed):
    req = struct.pack("<III", 0x5355504F, rid, len(ids)) + struct.pack(f"<{len(ids)}I", *ids)
    req += struct.pack("<III", max_new, flags, len(stops)) + struct.pack(f"<{len(stops)}I", *stops)
    return req + struct.pack("<ffIQ", temp, top_p, top_k, seed)


def minds_prune_mode(value):
    """Convert the API name or wire value to a PruneMode integer."""
    if type(value) is int and 0 <= value < len(_MINDS_PRUNE_MODES):
        return value
    if value in _MINDS_PRUNE_MODES:
        return _MINDS_PRUNE_MODES.index(value)
    raise ValueError("prune_mode must be multiplicity, logprob or mean_logprob")


def pack_minds_request(rid, ids, seeds, *, max_new=64, temp=0.8, top_p=0.95, top_k=64,
                       min_p=None, stops=(), pool_slots=0, batch_width=0, prune_beam=0,
                       prune_mode=None, confidence_threshold=None, has_grammar_cb=False, native_sampler=True):
    """Encode v2 when either v2 option is supplied, including explicit zero.

    Old calls omit both options and can still talk to v1-only engines.
    """
    # Exceeding a vector limit on the wire would make the native reader exit.
    if len(ids) > 4 << 20 or len(stops) > 4096:
        raise ValueError("prompt or stop list exceeds the OPUS limit")
    if not 1 <= len(seeds) <= MAX_MINDS_SEEDS:
        raise ValueError(f"expected 1..{MAX_MINDS_SEEDS} seeds")
    if any(type(s) is not int or not 0 <= s < 1 << 64 for s in seeds):
        raise ValueError("seeds must be unsigned 64-bit integers")
    if not 0 <= batch_width <= 16:
        raise ValueError("batch_width must be in 0..16")
    flags = FLAG_THOUSAND_MINDS | (16 if min_p is not None else 0)
    req = _opus_base(rid, ids, max_new, flags, stops, temp, top_p, top_k, seeds[0])
    if min_p is not None:
        req += struct.pack("<f", min_p)
    options = (1 if has_grammar_cb else 0) | (2 if native_sampler else 0)
    version = 1 if prune_mode is None and confidence_threshold is None else 2
    ext = struct.pack("<5I", version, options, pool_slots, batch_width, prune_beam)
    if version == 2:
        mode = 0 if prune_mode is None else minds_prune_mode(prune_mode)
        threshold = 0.0 if confidence_threshold is None else confidence_threshold
        if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
            raise ValueError("confidence_threshold must be in [0, 1]")
        ext += struct.pack("<If", mode, threshold)
    ext += struct.pack(f"<I{len(seeds)}Q", len(seeds), *seeds)
    return req + struct.pack("<I", len(ext)) + ext


def pack_opbm(rid, seq, decisions):
    """Encode (node_id, mode, forced_ids, allowed_ids) decisions as a single OPBM."""
    if len(decisions) > MAX_MINDS_SEEDS:
        raise ValueError("too many OPBM nodes")
    size = 8 + sum(16 + 4 * (len(forced) + len(allowed)) for _, _, forced, allowed in decisions)
    if size > MAX_OPBM_BYTES:
        raise ValueError("batched grammar masks exceed the OPBM payload limit")
    parts = [struct.pack("<5I", OPBM, rid, size, seq, len(decisions))]
    masks = {}
    for node, mode, forced, allowed in decisions:
        if mode not in (0, 1, 2) or max(len(forced), len(allowed)) > MAX_MASK_IDS:
            raise ValueError("invalid OPBM mode or mask size")
        parts.append(struct.pack(f"<3I{len(forced)}I", node, mode, len(forced), *forced))
        # Equivalent JSON states share a list. Pack a large vocabulary mask once
        # per frontier, even though the wire needs one copy per node.
        key = id(allowed)
        if key not in masks:
            masks[key] = struct.pack(f"<I{len(allowed)}I", len(allowed), *allowed)
        parts.append(masks[key])
    return b"".join(parts)


def _unpack_tree(word, payload):
    """Decode within the frame so even corrupt inner counts cannot consume the next rid."""
    if word == RESP_TREE_FRONTIER:
        seq, n = struct.unpack_from("<II", payload)
        if n > MAX_MINDS_SEEDS or len(payload) != 8 + 16 * n:
            raise ValueError("invalid TREE_FRONTIER size")
        return "tree_frontier", seq, list(struct.iter_unpack("<4I", payload[8:]))
    if word == RESP_TREE_LEAF:
        leaf_id, reason, n = struct.unpack_from("<3I", payload)
        (k,) = struct.unpack_from("<I", payload, 12 + 4 * n)
        end = 16 + 4 * (n + k)
        if reason > 3 or not 1 <= k <= MAX_MINDS_SEEDS or len(payload) < end:
            raise ValueError("invalid TREE_LEAF")
        total = struct.unpack_from("<f", payload, end)[0] if len(payload) - end >= 4 else 0.0
        if not math.isfinite(total):
            raise ValueError("invalid TREE_LEAF logprob")
        return "tree_leaf", dict(leaf_id=leaf_id, finish_reason=("stop", "length", "cancelled", "pruned")[reason],
                                 tokens=list(struct.unpack_from(f"<{n}I", payload, 12)),
                                 seed_indices=list(struct.unpack_from(f"<{k}I", payload, 16 + 4 * n)),
                                 sum_logprob=total, mean_logprob=total / max(1, n))
    if word != RESP_TREE_STATS:
        raise ValueError("unknown tree response")
    version, num_seeds, independent, shared, replay, active, distinct, copies, slots, *ms = (
        _TREE_STATS_BASE.unpack_from(payload))
    if version < 1 or not all(math.isfinite(t) and t >= 0 for t in ms):
        raise ValueError("unsupported TREE_STATS version or invalid timings")
    stats = dict(num_seeds=num_seeds, independent_evals=independent, shared_evals=shared,
                 replay_evals=replay, max_active_branches=active, distinct_leaves=distinct,
                 state_copies=copies, pool_slots_used=slots, prefill_ms=ms[0], decode_ms=ms[1],
                 sample_ms=ms[2], copy_ms=ms[3], wall_ms=ms[4],
                 reduction_factor=independent / max(1, shared),
                 effective_tok_s=1000 * independent / ms[4] if ms[4] else 0.0)
    if version >= 2:
        if len(payload) - _TREE_STATS_BASE.size < _TREE_STATS_V2.size:
            raise ValueError("truncated TREE_STATS v2 telemetry")
        entropy, top1, pruned, exited = _TREE_STATS_V2.unpack_from(payload, _TREE_STATS_BASE.size)
        if not math.isfinite(entropy) or entropy < 0 or not 0 <= top1 <= 1 or exited > 1:
            raise ValueError("invalid TREE_STATS v2 telemetry")
        stats.update(root_entropy=entropy, root_top1_prob=top1, pruned_branches=pruned, early_exited=exited)
    return "tree_stats", stats


def _mask_wire(ids, vocab_size=0):
    """OPMK counts IDs, OPMB counts little-endian uint32 words, bit 0 = token 0."""
    if isinstance(ids, MaskIds):
        if ids.wire is not None:
            return ids.wire
        vocab_size = ids.vocab_size
    n = len(ids)
    words = (vocab_size + 31) // 32
    wide = 0 < words < n and words <= MAX_MASK_IDS // 32
    if wide:
        indices = np.asarray(ids, dtype=np.intp)
        wide = indices.min() >= 0 and indices.max() < vocab_size
    if wide:
        bits = np.zeros(words * 32, dtype=np.uint8)
        bits[indices] = 1
        wire = (b"OPMB", words, np.packbits(bits, bitorder="little").tobytes())
    else:
        wire = (b"OPMK", n, pack_u32_ids(ids))
    if isinstance(ids, MaskIds):
        ids.wire = wire
    return wire


class EngineProc:
    """Supervises a DankAttn engine subprocess and multiplexes its OPUS/OPCX binary stream.

    Stream resume: when the engine exits mid-request, a plain request (no group, constraints, penalties or explicit strict mode)
    is not failed. The front end keeps its prompt and the tokens already streamed, and once the restarted
    engine is ready it resubmits prompt + streamed tokens under the same rid, with the same seed and the
    remaining max_new / thinking budget. The client sees a pause, then the stream continues. Sampling is
    keyed by (seed, position), so the continuation draws from the same distribution; it is not guaranteed
    byte-identical to the uninterrupted run, because the streamed tokens are re-prefilled (prefill and
    decode kernels differ in the last bits). Each request resumes at most DANKATTN_RESUME times (default 1,
    0 = off), so a request that crashes the engine on its own fails on the second crash instead of looping."""

    mask_vocab_size = 0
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

    # Guarded by streams_lock. Allocate the per-engine set on first admission.
    _foreground_rids = None
    _foreground_active = 0

    def foreground_active(self) -> int:
        with self.streams_lock:
            return self._foreground_active

    async def wait_foreground_idle(self, timeout_s: float = 0.25) -> bool:
        deadline = time.monotonic() + timeout_s
        while self.foreground_active():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            await asyncio.sleep(min(0.01, remaining))
        return True

    def _release_foreground_locked(self, rid):
        # Cancellation can precede a terminal packet for the same request.
        if self._foreground_rids and rid in self._foreground_rids:
            self._foreground_rids.remove(rid)
            self._foreground_active -= 1

    def metered(self, cb):
        """Wrap a request callback to track waiting, running, decode, and prefill counters."""
        first = [True]
        ended = False
        with self.load_lock:
            self.load["waiting"] += 1

        def f(item):
            nonlocal ended
            if isinstance(item, tuple):
                cb(item)
                return
            with self.load_lock:
                if ended:
                    return
                ended = isinstance(item, dict)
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

        f.reject = lambda: f({"error": "submission failed"})
        return f

    def _demux(self, proc):
        out = proc.stdout
        timings = {}
        try:
            while True:
                rid, w = struct.unpack("<II", read_exact(out, 8))
                if w == 0xFFFFFFFD:
                    if rid:
                        self.reported_lanes = rid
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
                if w == 0xFFFFFFF3:  # optional per-request verification and queue counters
                    drafts, passes, emitted, wait = struct.unpack("<3If", read_exact(out, 16))
                    timings[rid] = dict(draft_tokens=drafts, verify_passes=passes,
                                        verified_tokens=emitted, queue_ms=wait)
                    continue
                final = w >= 0xFFFFFFFE
                if w == 0xFFFFFFFF:
                    s = struct.unpack("<6I2f", read_exact(out, 32))
                    item = dict(
                        reused=s[0], prompt=s[1], generated=s[2], rounds=s[3], accepted=s[4],
                        length=bool(s[5] & 1), prefill_ms=s[6], wall_ms=s[7],
                    )
                    if rid in timings:
                        item["timings"] = timings.pop(rid)
                    bs = self._burst_stats.pop(rid, None)
                    if bs is not None:
                        item["burst_tokens"], item["burst_chunks"], item["burst_rollbacks"] = bs
                elif w == 0xFFFFFFFE:
                    (n,) = struct.unpack("<I", read_exact(out, 4))
                    self._burst_stats.pop(rid, None)
                    timings.pop(rid, None)
                    item = {"error": read_exact(out, n).decode("utf-8", "replace")}
                elif w in (RESP_TREE_FRONTIER, RESP_TREE_LEAF, RESP_TREE_STATS):
                    (n,) = struct.unpack("<I", read_exact(out, 4))
                    payload = read_exact(out, n)
                    try:
                        item = _unpack_tree(w, payload)
                    except (ValueError, struct.error) as e:
                        # Only END/ERR retire the rid. Fail this tree without killing other streams.
                        item = ("tree_error", str(e))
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
                    if final:
                        self._release_foreground_locked(rid)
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
                if (rec is not None and not rec["cancelled"] and not self._sleep_req
                        and rec["resumes"] < self.RESUME_MAX
                        and len(rec["gen"]) < rec["max_new"]):
                    if rid not in self.pending:
                        self.pending.append(rid)
                    held.append(rid)
                else:
                    dead.append(cb)
                    self._release_foreground_locked(rid)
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
            # Match _reply_frontier's lock order. Until we own the writer,
            # cancel can remove the pending RID locally. After the pop its
            # OPCX must wait for this OPUS, even if the pipe blocks.
            with self.write_lock:
                with self.streams_lock:
                    if not self.pending:
                        return
                    rid = self.pending.pop(0)
                    rec = self.reqs.get(rid)
                    cb = self.streams.get(rid)
                    if rec is None or rec["cancelled"] or cb is None:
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
                        lora_id=rec.get("lora_id"),
                    )
                try:
                    self.engine.stdin.write(pkt)
                    self.engine.stdin.flush()
                except Exception:
                    with self.streams_lock:
                        self._release_foreground_locked(rid)
                        cb = self.streams.pop(rid, None)
                        self.reqs.pop(rid, None)
                    if cb is None:  # demux already delivered the terminal event
                        continue
                else:
                    cb = None
            if cb is not None:
                cb({"error": "engine exited"})
                continue
            with self.load_lock:
                self.metrics["requests_resumed_total"] += 1
            print(f"dankattn: resuming rid {rid} after {len(gen)} streamed tokens "
                  f"(prompt {len(rec['ids'])}, remaining {rec['max_new'] - len(gen)})", file=sys.stderr, flush=True)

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

    def submit(self, ids, max_new, spec, temp, top_p, top_k, seed, cb, *args, foreground=True, **options):
        try:
            return self._submit(ids, max_new, spec, temp, top_p, top_k, seed, cb, *args, foreground=foreground, **options)
        except Exception:
            if hasattr(cb, "reject"):
                cb.reject()
            raise

    def _submit(self, ids, max_new, spec, temp, top_p, top_k, seed, cb,
               group=None, think_budget=0, strict=False, min_p=None, extra_stops=(),
               vision_imgs=None, fpr_suffixes=None, constrained=False, top_logprobs=None,
               penalties=None, prediction=None, prediction_workset=False,
               minds=None, lora_id=None, mongrel_kv=None, *, foreground=True):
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
        if mongrel_kv is not None:
            spec = False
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
            | (FLAG_LORA_ID if lora_id is not None else 0)
            | (FLAG_MONGREL_KV if mongrel_kv is not None else 0)
        )
        pen_arg = penalties if has_pen else None
        if minds is not None:
            req = pack_minds_request(rid, ids, max_new=max_new, stops=stops, temp=temp, top_p=top_p,
                                     top_k=top_k, min_p=min_p, **minds)
        else:
            req = self._pack(rid, ids, max_new, flags_base | (4 if think_budget else 0), stops, temp, top_p, top_k, seed,
                             group, fpr_suffixes, think_budget, min_p, vision_imgs, top_logprobs, pen_arg, pred_arg,
                             lora_id=lora_id, mongrel_kv=mongrel_kv)
        with self.streams_lock:
            if (
                self.RESUME_MAX
                and minds is None
                and mongrel_kv is None
                and not group
                and not constrained
                and not has_pen
                and not strict
            ):
                self.reqs[rid] = dict(
                    ids=list(ids), max_new=max_new, flags_base=flags_base, stops=stops, temp=temp, top_p=top_p,
                    top_k=top_k, seed=seed, think_budget=think_budget, min_p=min_p, vision_imgs=vision_imgs,
                    top_logprobs=top_logprobs, penalties=pen_arg, prediction=pred_arg, lora_id=lora_id, gen=[],
                    thinking=bool(think_budget), nthink=0, resumes=0, cancelled=False, t0=time.monotonic(),
                )
            self.streams[rid] = cb
            if foreground and minds is None:
                if self._foreground_rids is None:
                    self._foreground_rids = set()
                self._foreground_rids.add(rid)
                self._foreground_active += 1
        try:
            with self.write_lock:
                self.engine.stdin.write(req)
                self.engine.stdin.flush()
        except BaseException as exc:
            with self.streams_lock:
                self._release_foreground_locked(rid)
                self.streams.pop(rid, None)
                self.reqs.pop(rid, None)
            if isinstance(exc, (OSError, ValueError)):
                raise Unavailable("engine exited")
            raise
        return rid

    async def submit_async(self, *args, foreground=True, **kwargs):
        """Offload ensure_awake(), packet packing, and stdin.write() off the asyncio event loop."""
        task = asyncio.create_task(asyncio.to_thread(self.submit, *args, foreground=foreground, **kwargs))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            def abandon(t):
                if not t.cancelled() and t.exception() is None:
                    self.cancel(t.result())
            task.add_done_callback(abandon)
            raise

    def _reply_frontier(self, rid, seq, nodes, driver):
        # A full vocabulary scan and a large pipe write must leave both the demux
        # thread and the HTTP event loop free to service unrelated requests.
        decisions = driver.decide(nodes)
        pkt = pack_opbm(rid, seq, decisions)
        with self.write_lock:
            with self.streams_lock:
                if rid not in self.streams:
                    return
            self.engine.stdin.write(pkt)
            self.engine.stdin.flush()

    async def run_minds(self, ids, seeds, *, max_new=64, temp=0.8, top_p=0.95, top_k=64,
                        min_p=None, stops=(), pool_slots=0, batch_width=0, prune_beam=0,
                        prune_mode=None, confidence_threshold=None,
                        grammar_driver=None, native_sampler=True, request=None):
        """Run one tree to END. Seed membership refers to positions, even for duplicate seeds.

        If a pruned branch emits no leaf, its seed_to_leaf entries remain None.
        """
        start = time.monotonic()
        q = asyncio.Queue()

        async def watch_disconnect():
            try:
                await _wait_for_disconnect(request.receive)
            except Exception as exc:
                q.put_nowait(exc)
                return
            q.put_nowait(ClientGone())

        watcher = None
        deliver = queue_callback(asyncio.get_running_loop(), q)
        # After cancellation the demux can still receive a final ERR/END for this rid.
        closed = False
        cb = self.metered(lambda item: None if closed else deliver(item))
        minds = dict(seeds=seeds, pool_slots=pool_slots, batch_width=batch_width, prune_beam=prune_beam,
                     prune_mode=prune_mode, confidence_threshold=confidence_threshold,
                     has_grammar_cb=grammar_driver is not None, native_sampler=native_sampler)
        leaves = {}
        seed_to_leaf = [None] * len(seeds)
        stats = None
        rid = None
        try:
            rid = await self.submit_async(ids, max_new, False, temp, top_p, top_k, 0, cb,
                                          min_p=min_p, extra_stops=stops, minds=minds)
            if request is not None:
                watcher = asyncio.create_task(watch_disconnect())
            while True:
                item = await q.get()
                if isinstance(item, Exception):
                    raise item
                if isinstance(item, dict):
                    rid = None
                    if "error" in item:
                        raise Unavailable(item["error"])
                    if stats is None:
                        raise Unavailable("missing TREE_STATS")
                    collapsed = stats.get("early_exited") and len(leaves) == 1
                    if stats["num_seeds"] != len(seeds) and not (collapsed and stats["num_seeds"] == 1):
                        raise Unavailable("mismatched TREE_STATS seed count")
                    if collapsed:
                        seed_to_leaf = [next(iter(leaves))] * len(seeds)
                    elif None in seed_to_leaf and not stats.get("pruned_branches"):
                        raise Unavailable("missing TREE_LEAF seed indices")
                    if "root_entropy" not in stats:
                        if prune_mode is None and confidence_threshold is None:
                            # Preserve the exact v1 result schema for legacy callers and engines.
                            for leaf in leaves.values():
                                leaf.pop("sum_logprob")
                                leaf.pop("mean_logprob")
                        else:
                            stats.update(root_entropy=0.0, root_top1_prob=0.0, pruned_branches=0, early_exited=0)
                    return dict(leaves=list(leaves.values()), seed_to_leaf=seed_to_leaf, stats=stats,
                                wall_ms=(time.monotonic() - start) * 1000)
                if not isinstance(item, tuple):
                    raise Unavailable("unexpected token in tree response")
                if item[0] == "tree_frontier" and grammar_driver is not None:
                    try:
                        await asyncio.to_thread(self._reply_frontier, rid, item[1], item[2], grammar_driver)
                    except (ValueError, OSError, struct.error) as e:
                        raise Unavailable(f"tree grammar failed: {e}") from e
                elif item[0] == "tree_leaf":
                    leaf = item[1]
                    lid = leaf["leaf_id"]
                    if lid in leaves:
                        raise Unavailable("duplicate TREE_LEAF id")
                    for i in leaf["seed_indices"]:
                        if i >= len(seeds) or seed_to_leaf[i] is not None:
                            raise Unavailable("invalid or duplicate TREE_LEAF seed index")
                        seed_to_leaf[i] = lid
                    leaves[lid] = leaf
                elif item[0] == "tree_stats" and stats is None:
                    stats = item[1]
                elif item[0] == "tree_error":
                    raise Unavailable(item[1])
                else:
                    raise Unavailable(f"unexpected tree response: {item[0]}")
        finally:
            closed = True
            if watcher is not None:
                watcher.cancel()
            try:
                if rid is not None:
                    await asyncio.to_thread(self.cancel, rid)
            finally:
                if watcher is not None:
                    await asyncio.gather(watcher, return_exceptions=True)

    def _pack(self, rid, ids, max_new, flags, stops, temp, top_p, top_k, seed,
              group, fpr_suffixes, think_budget, min_p, vision_imgs, top_logprobs, penalties=None, prediction=None,
              lora_id=None, mongrel_kv=None):
        """Encode one OPUS request record."""
        req = _opus_base(rid, ids, max_new, flags, stops, temp, top_p, top_k, seed)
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
        if lora_id is not None:
            req += struct.pack("<I", int(lora_id))
        if mongrel_kv is not None:
            pos_offset, wire_bytes = mongrel_kv
            req += struct.pack("<II", int(pos_offset), len(wire_bytes)) + bytes(wire_bytes)
        return req

    def send_mask(self, rid, allowed_ids):
        magic, count, payload = _mask_wire(allowed_ids, getattr(self, "mask_vocab_size", 0))
        hdr = struct.pack("<4sII", magic, rid, count)
        try:
            with self.write_lock:
                eng = self.engine
                stdin = eng.stdin if eng is not None else None
                if stdin is None:
                    return
                stdin.write(hdr)
                if payload:
                    stdin.write(payload)
                stdin.flush()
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
                eng = self.engine
                stdin = eng.stdin if eng is not None else None
                if stdin is None:
                    return
                stdin.write(pkt)
                stdin.flush()
        except (OSError, ValueError):
            pass

    def send_spec_masks(self, rid, masks):
        """Send an OPSM speculative verify allowed-token mask batch."""
        hdr = struct.pack("<III", 0x4D53504F, rid, len(masks))
        chunks = []
        for m in masks:
            n = len(m)
            chunks.append(struct.pack("<I", n))
            if n:
                chunks.append(pack_u32_ids(m))
        try:
            with self.write_lock:
                eng = self.engine
                stdin = eng.stdin if eng is not None else None
                if stdin is None:
                    return
                stdin.write(hdr)
                for c in chunks:
                    stdin.write(c)
                stdin.flush()
        except (OSError, ValueError):
            pass

    def fail_constraint(self, rid):
        # A dead mask worker otherwise leaves the native step waiting for OPMK.
        with self.streams_lock:
            self._release_foreground_locked(rid)
            cb = self.streams.pop(rid, None)
            self.reqs.pop(rid, None)
        if cb is not None:
            self._send_cancel(rid)
            cb({"error": "constrained decoding failed"})

    def cancel(self, rid):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_loop = False
        else:
            on_loop = True
        # Update replay eligibility immediately when possible. If a resume is
        # packing a large request under the lock, defer the whole operation.
        if not self.streams_lock.acquire(blocking=not on_loop):
            _CANCEL_WRITER.submit(self.cancel, rid)
            return
        try:
            if rid not in self.streams:
                return
            # Permanently disable replay, keeping active stats and callback until END/ERR or EOF.
            rec = self.reqs.get(rid)
            if rec is not None:
                rec["cancelled"] = True
            self._release_foreground_locked(rid)
            if rid in self.pending:
                # held for resume: nothing in the engine to cancel; end the request here
                self.pending.remove(rid)
                cb = self.streams.pop(rid)
                del self.reqs[rid]
            else:
                cb = None
        finally:
            self.streams_lock.release()
        if cb is not None:
            cb(self._resumed_stats(rec, dict(reused=0, prompt=0, generated=0, rounds=0, accepted=0,
                                             length=False, prefill_ms=0.0, wall_ms=0.0)))
            return
        # submit_async publishes the RID after the initial write. Resume
        # takes write_lock before removing the RID from pending.
        if on_loop:
            _CANCEL_WRITER.submit(self._send_cancel, rid)
        else:
            self._send_cancel(rid)

    def _send_cancel(self, rid):
        try:
            with self.write_lock:
                eng = self.engine
                if eng is not None and eng.stdin is not None:
                    eng.stdin.write(struct.pack("<II", 0x5843504F, rid))
                    eng.stdin.flush()
        except (OSError, ValueError, AttributeError):
            pass


_CANCEL_WRITER = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="engine-cancel")


class Splitter:
    """Incremental detokeniser that routes text inside thinking tags to reasoning.

    With `think_close_id`, only that control token ends the reasoning: `</think>` spelled in ordinary
    tokens (the model quoting it) stays reasoning text. Without it the text `think_close` ends it."""

    def __init__(self, tok, thinking, think_close, strip_tokens=(), think_close_id=None, markers=None):
        self.tok = tok
        self.think_close = think_close
        self.think_close_id = think_close_id
        # control token id -> text that stands for it in content (Qwen4 tool-call delimiters)
        self.markers = markers or {}
        self.strip_tokens = strip_tokens
        self.ids, self.think = [], thinking
        self.reasoning, self.content = "", ""
        self.n_reasoning = 0
        self.channel = None
        self.decoder = codecs.getincrementaldecoder("utf8")("replace")

    def flush_text(self):
        text = self.decoder.decode(b"", final=True)
        if self.think:
            self.reasoning += text
            return text, ""
        self.content += text
        return "", text

    def _flush_at(self, t):
        """Text still held before control token t (an incomplete UTF-8 tail); decoding restarts after t."""
        text = self.decoder.decode(b"", final=True)
        self.decoder.reset()
        self.ids.append(t)
        return text

    def push(self, t):
        self.channel = None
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
        text = self.tok.decode([t], skip_special_tokens=False)
        new = self.decoder.decode(token_bytes(self.tok, t, text))
        if self.decoder.getstate()[0]:
            self.channel = "reasoning" if self.think else "content"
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
        if r:
            self.channel = "reasoning"
        elif c:
            self.channel = "content"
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


def model_output_error(e: ModelOutputError):
    return JSONResponse({"error": e.body()}, status_code=e.status)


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
        help="additional allowed Host/Origin hostname for reverse proxies, or host:port for a browser app on "
             "another loopback port (repeatable, or '*' to disable; env DANKATTN_ALLOW_HOSTS)",
    )
    ap.add_argument(
        "--api-key", default=os.environ.get("DANKATTN_API_KEY", ""),
        help="require Authorization: Bearer <key> on API routes (env DANKATTN_API_KEY; default: off)",
    )
    ap.add_argument(
        "--max-body-mb", type=int, default=int(os.environ.get("DANKATTN_MAX_BODY_MB", str(DEFAULT_MAX_BODY_MB))),
        help=f"maximum HTTP request body size in MiB (default: {DEFAULT_MAX_BODY_MB}; env DANKATTN_MAX_BODY_MB)",
    )
    ap.add_argument(
        "--enable-mongrel-kv-dir", default=os.environ.get("DANKATTN_MONGREL_KV_DIR", ""),
        help="opt-in allowlisted directory for MongrelKV binary memory pages (env DANKATTN_MONGREL_KV_DIR; default: disabled)",
    )
    ap.add_argument(
        "--mongrel-kv-hmac-key", default=os.environ.get("DANKATTN_MONGREL_KV_HMAC_KEY", ""),
        help="optional in-memory HMAC-SHA256 verification key for MongrelKV manifests (env DANKATTN_MONGREL_KV_HMAC_KEY)",
    )
    ap.add_argument(
        "--mongrel-kv-hmac-key-file", default=os.environ.get("DANKATTN_MONGREL_KV_HMAC_KEY_FILE", ""),
        help="optional 0600 key file containing HMAC-SHA256 verification key for MongrelKV manifests (env DANKATTN_MONGREL_KV_HMAC_KEY_FILE)",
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


_DEFAULT_PORTS = {"http": 80, "https": 443}


def _split_host_port(raw: str):
    """'[::1]:8344' -> ('::1', 8344), 'Example.com' -> ('example.com', None). Bare IPv6 has no port."""
    h = (raw or "").strip().lower()
    if h.startswith("["):
        end = h.find("]")
        if end < 0:
            return h, None
        host, rest = h[1:end], h[end + 1:]
        port = rest[1:] if rest.startswith(":") else ""
    elif h.count(":") == 1:
        host, port = h.split(":")
    else:
        host, port = h, ""
    return host, (int(port) if port.isdigit() else None)


def _parse_allow_origins(cli_hosts) -> set[tuple[str, int]]:
    """--allow-host entries that carry a port, e.g. localhost:3000, allow that exact browser origin."""
    out = set()
    for item in list(cli_hosts or ()) + os.environ.get("DANKATTN_ALLOW_HOSTS", "").split(","):
        host, port = _split_host_port(item)
        if host and port is not None:
            out.add((host, port))
    return out


def _origin_allowed(origin: str, host_header: str, scheme: str, allowed: set, explicit: set) -> bool:
    """A loopback Origin must be this server (same port as Host) or listed with its port in --allow-host.

    Matching the hostname alone would let a page served from any other loopback port, such as a local dev
    server, act as this server's own origin. A non-loopback hostname listed in --allow-host (reverse proxy)
    keeps hostname-only matching, since the proxy's public port differs from the server's.
    """
    try:
        u = urllib.parse.urlsplit(origin)
        ohost = (u.hostname or "").lower()
        oport = u.port or _DEFAULT_PORTS.get(u.scheme)
    except ValueError:
        return False
    if not ohost or oport is None:
        return False
    if (ohost, oport) in explicit:
        return True
    if ohost not in allowed:
        return False
    if ohost not in _LOCAL_HOSTS:
        return True
    hhost, hport = _split_host_port(host_header)
    return hhost in _LOCAL_HOSTS and oport == (hport or _DEFAULT_PORTS.get(scheme))


def install_security_middleware(app, allow_hosts=(), api_key="", max_body_mb=DEFAULT_MAX_BODY_MB):
    """Enforce Host/Origin checks (DNS rebinding & CSRF), Content-Type on POST, optional Bearer auth, and body size cap."""
    @app.exception_handler(BadRequest)
    async def invalid_request(request, exc):
        return bad_request(str(exc))

    allowed = _parse_allow_hosts(allow_hosts)
    allowed_origins = _parse_allow_origins(allow_hosts)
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
                if not _origin_allowed(origin, request.headers.get("host", ""), request.url.scheme,
                                       allowed, allowed_origins):
                    return JSONResponse(
                        {"error": {"message": "forbidden Origin header (for a browser app on another port, "
                                              "pass --allow-host <host>:<port> or DANKATTN_ALLOW_HOSTS)",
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


async def json_body(request: Request, *, return_raw=False):
    max_bytes = getattr(getattr(request.app, "state", None), "max_body_bytes", DEFAULT_MAX_BODY_MB * 1024 * 1024)
    chunks = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > max_bytes:
            raise PayloadTooLarge(f"request body exceeds {max_bytes // (1024 * 1024)} MiB limit")
        chunks.append(chunk)
    raw = b"".join(chunks)
    try:
        body = decode_request(raw)
    except (ValueError, RecursionError):
        body = None
    return (body, raw) if return_raw else body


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
        if isinstance(v, bool):
            raise ValueError
        if kind is int and isinstance(v, float):
            if not v.is_integer():
                raise ValueError
            if isinstance(v, WireFloat):
                # A decimal can round onto an integer or a different seed.
                # The finite float check above also bounds integer expansion.
                v = Decimal(v.lexeme)
                if v != v.to_integral_value():
                    raise ValueError
        v = kind(v)
    except (TypeError, ValueError, ArithmeticError):
        raise BadRequest(f"{key} must be a{'n integer' if kind is int else ' number'}")
    if (isinstance(v, float) and not math.isfinite(v)) or (lo is not None and v < lo) or (hi is not None and v > hi):
        raise BadRequest(f"{key} {v} is out of range" + (f" [{lo}, {hi}]" if lo is not None and hi is not None else ""))
    return v


def queue_callback(loop, q):
    """Wake the loop immediately for the first record, sharing that wakeup
    with any more records received before the loop runs. No timer or lookahead.
    """
    lock = threading.Lock()
    pending = []

    def drain():
        nonlocal pending
        with lock:
            batch, pending = pending, []
        for item in batch:
            q.put_nowait(item)

    def deliver(item):
        with lock:
            pending.append(item)
            if len(pending) > 1:
                return
        loop.call_soon_threadsafe(drain)

    return deliver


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
            if not self.q.empty():
                return self.q.get_nowait()
            try:
                return await asyncio.wait_for(self.q.get(), timeout=1.0)
            except asyncio.TimeoutError:
                pass


def register_common_routes(app, eng: EngineProc, model_id: str, cap: int, lanes_fn, render_fn, tok,
                           extra_model_fields=None, encode_fn=None, extra_models=None, resolve_model=None,
                           config_fn=None, mongrel_kv_policy=None, mongrel_kv_policy_fn=None):
    from mongrel_kv_bridge import MongrelKVPageStore, mongrel_kv_capabilities
    app.state.mongrel_kv_page_store = MongrelKVPageStore()
    def _mk_policy():
        return mongrel_kv_policy_fn() if mongrel_kv_policy_fn is not None else mongrel_kv_policy
    # Start indexing Tekken while the native engine loads. A racing request
    # joins the same build via get_vocab_masker's lock.
    if type(tok).__name__ == "Tekken":
        _MASK_POOL.submit(get_vocab_masker, tok)
    # encode_fn(body) -> prompt ids, for front ends that build prompts in token space (Qwen4);
    # default: tokenize render_fn's string
    if encode_fn is None:
        encode_fn = lambda body: tok.encode(render_fn(body), add_special_tokens=False).ids
    # Upper bound for client-supplied token IDs (/v1/completions); the engines check against their own vocab too.
    try:
        vocab_n = int(tok.get_vocab_size(with_added_tokens=True))
    except (AttributeError, TypeError, ValueError):
        vocab_n = 1 << 32  # tokenizer without a size: only the uint32 range here, the engine checks the rest

    if hasattr(eng, "mask_vocab_size"):
        eng.mask_vocab_size = vocab_n  # specialized maskers such as Q4 return plain lists

    @app.get("/health")
    def health():
        st = dict(eng.state, since=round(time.time() - eng.state["since"], 1))
        return JSONResponse(st, status_code=200 if eng.state["state"] in ("up", "sleeping") else 503)

    @app.get("/props")
    def props():
        mk_caps = mongrel_kv_capabilities(_mk_policy())
        return {
            "model_alias": model_id,
            "default_generation_settings": {"n_ctx": cap},
            "total_slots": int(lanes_fn()),
            **mk_caps,
        }

    @app.post("/v1/mongrelkv/pages")
    async def register_mongrelkv_page(request: Request):
        import base64
        from mongrel_kv_bridge import MongrelKVRequestError
        try:
            body = await json_body(request)
        except PayloadTooLarge as e:
            return payload_too_large(str(e))
        if not isinstance(body, dict):
            return bad_request("the request body must be a JSON object")
        b64 = body.get("page_b64") or body.get("page_base64")
        if not isinstance(b64, str) or not b64:
            return bad_request("page_b64 is required")
        try:
            raw = base64.b64decode(b64.encode("ascii"), validate=True)
        except Exception:
            return bad_request("invalid RFC 4648 base64 payload")
        hdr_tenant = request.headers.get("X-Tenant-Id") or ""
        raw_body_tenant = body.get("tenant_id")
        if raw_body_tenant is not None and not isinstance(raw_body_tenant, str):
            return bad_request("tenant_id must be a string")
        body_tenant = raw_body_tenant or ""
        if hdr_tenant and body_tenant and hdr_tenant != body_tenant:
            return bad_request("X-Tenant-Id conflicts with tenant_id")
        tenant = hdr_tenant or body_tenant
        try:
            entry = await asyncio.to_thread(
                app.state.mongrel_kv_page_store.register,
                raw,
                policy=_mk_policy(),
                tenant_id=tenant,
                handle=body.get("handle"),
            )
        except MongrelKVRequestError as exc:
            return bad_request(str(exc))
        return {
            "handle": entry.handle,
            "format": entry.page_format,
            "sha256": entry.sha256,
            "crc32": f"{entry.crc32:08x}",
            "n_tokens": entry.n_pos,
            "bytes": len(entry.wire_bytes),
        }

    @app.delete("/v1/mongrelkv/pages/{handle}")
    def delete_mongrelkv_page(handle: str, request: Request):
        pol = _mk_policy()
        if pol is None or not pol.allowed_dir or pol.supported_arch != "qwen4":
            return bad_request("MongrelKV page cache is disabled or unsupported on this server")
        tenant = request.headers.get("X-Tenant-Id") or ""
        if "\x00" in tenant or len(tenant) > 256:
            return bad_request("invalid X-Tenant-Id header")
        if not app.state.mongrel_kv_page_store.delete(tenant, handle):
            return JSONResponse({"error": {"message": "page handle not found", "type": "invalid_request_error"}}, status_code=404)
        return {"deleted": True, "handle": handle}

    @app.get("/v1/models")
    def models():
        if eng.state["state"] not in ("up", "sleeping"):
            return unavailable(eng.state["state"])
        ids = [model_id] + [m for m in (extra_models or ()) if m != model_id]
        data = []
        for mid in ids:
            entry = {"id": mid, "object": "model", "owned_by": "DankAttn", "max_model_len": cap}
            if extra_model_fields:
                entry.update(extra_model_fields)
            data.append(entry)
        return {"object": "list", "data": data}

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

    @app.get("/v1/config")
    def config_json():
        if config_fn is not None:
            return config_fn()
        return {
            "schema_version": 1,
            "model": model_id,
            "configured": {"cap": cap},
            "runtime": {"state": eng.state["state"], "lanes": int(lanes_fn())},
            "overrides": {"cli": [], "env": [], "internal_count": 0},
            "warnings": [],
        }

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
        # Every engine needs room for at least one new token. Reject before
        # starting any choices or committing streaming headers.
        if len(ids) >= cap:
            return JSONResponse({"error": {
                "message": f"The {len(ids)}-token prompt leaves no room for generation in a {cap}-token context.",
                "type": "invalid_request_error", "param": "prompt", "code": "context_length_exceeded",
            }}, status_code=400)
        try:
            selected_model, slot = resolve_model(body) if resolve_model else (model_id, None)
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

        mk_arg = None
        from mongrel_kv_bridge import (
            MongrelKVRequestError,
            has_mongrel_kv_fields,
            prepare_mongrel_kv_request,
        )
        if has_mongrel_kv_fields(body):
            if slot is not None:
                return bad_request("MongrelKV injection cannot be combined with LoRA adapters")
            if n_choices != 1:
                return bad_request("MongrelKV injection requires n=1 on /v1/completions")
            try:
                prepared_mk = await asyncio.to_thread(
                    prepare_mongrel_kv_request,
                    body,
                    _mk_policy(),
                    model_key=selected_model,
                    num_prompt_tokens=len(ids),
                    is_chat=False,
                    page_store=getattr(app.state, "mongrel_kv_page_store", None),
                    tenant_header=request.headers.get("X-Tenant-Id"),
                )
            except MongrelKVRequestError as exc:
                return bad_request(str(exc))
            if prepared_mk is not None:
                mk_arg = (prepared_mk.pos_offset, prepared_mk.wire_bytes)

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
        adapter = {"lora_id": slot} if slot is not None else {}
        if mk_arg is not None:
            adapter["mongrel_kv"] = mk_arg
        rid, created = "cmpl-" + uuid.uuid4().hex[:16], int(time.time())
        loop = asyncio.get_running_loop()

        lanes = []
        try:
            for i in range(n_choices):
                q = asyncio.Queue()
                cb = eng.metered(queue_callback(loop, q))
                # submit_async owns a late result until we take the RID here.
                eid = await eng.submit_async(
                    ids, max_new, mk_arg is None, temp, top_p, top_k, (seed + i) & ((1 << 64) - 1), cb,
                    min_p=min_p, extra_stops=extra_stops, top_logprobs=top_lp, penalties=penalties, **adapter,
                )
                lanes.append((eid, q))
        except BaseException as e:
            for eid, _ in lanes:
                eng.cancel(eid)
            if isinstance(e, Unavailable):
                return unavailable(str(e))
            if isinstance(e, struct.error):
                return bad_request(f"request does not fit the engine protocol: {e}")
            raise

        from completion import complete_text
        return await complete_text(request, body, eng, lanes, tok, rid, created, selected_model,
                                   max_new, stop_strs, top_lp, echo_prefix, stream_usage_mode)


def parse_chat_params(body, *, default_max_new=4096, default_temp=1.0, default_top_p=1.0,
                      default_top_k=0, default_min_p=None, parse_stops=True):
    """Parse common OpenAI sampling, budget, and stop-sequence fields from a chat request body."""
    max_new = num(body, "max_tokens", int, None, 1, 0xFFFFFFFF) or num(body, "max_completion_tokens", int, default_max_new, 1, 0xFFFFFFFF)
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
    if rf and rf["type"] == "json_schema":
        if not isinstance(rf["strict"], bool):
            raise BadRequest("response_format.json_schema.strict must be a boolean")
        try:
            schema_validator(rf["schema"])
            rf["schema"].template = JsonSchemaDFA(rf["schema"])
        except ValueError as exc:
            raise BadRequest(f"invalid response_format schema: {exc}") from exc
    raw_format = body.get("response_format")
    if raw_format is not None and rf is None and not (
            isinstance(raw_format, dict) and raw_format.get("type") == "text"):
        raise BadRequest("response_format must specify text, json_object or json_schema with a schema")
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
            # Normally one tokenizer per server. Also bound retained indexes
            # when applications are repeatedly created in the same process.
            if len(_MASKER_CACHE) >= 4:
                _MASKER_CACHE.pop(next(iter(_MASKER_CACHE)))
            _MASKER_CACHE[key] = m
        return m


async def get_vocab_masker_async(tok) -> VocabMasker:
    """Return the cached VocabMasker without blocking the asyncio event loop on cold build."""
    m = _MASKER_CACHE.get(id(tok))
    if m is not None:
        return m
    return await asyncio.to_thread(get_vocab_masker, tok)


def _advance_think(buf: str, piece: str, close: str) -> tuple[bool, str, str]:
    """Scan `buf + piece` for `close`, retaining at most `len(close) - 1` trailing chars."""
    window = buf + piece
    pos = window.find(close)
    if pos >= 0:
        return True, "", window[pos + len(close):]
    keep = len(close) - 1
    return False, (window[-keep:] if keep else ""), ""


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
        # Grammar templates may be shared by every choice in the request.
        if isinstance(dfa, JsonSchemaDFA):
            self.dfa = dfa.for_choice()
        else:
            self.dfa = dfa.clone() if dfa is not None else JsonSchemaDFA(rf.get("schema"))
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
            allowed = self.masker.allowed_ids(self.dfa, self.eos_ids, self._mask_cache)
            if not allowed:
                raise ValueError("grammar has no legal continuation")
            self.eng.send_mask(self.rid, allowed)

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
            if not ff_ids or not fp or fp.endswith("\ufffd") or not dfa.clone().feed(fp):
                return None
        return fp, ff_ids

    def _piece(self, dfa, tid, piece):
        raw = getattr(self.masker, "fragments", {}).get(tid)
        if raw is not None and (isinstance(dfa, JsonSchemaDFA) or getattr(dfa, "accepts_bytes", False)):
            return raw
        return piece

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
            closed, self._think_buf, tail = _advance_think(self._think_buf, piece, self.think_close)
            if closed:
                self.in_think = False
                if tail:
                    self.dfa.feed(tail)
                if not skip_send:
                    self._send_next()
            elif not skip_send:
                self.eng.send_mask(self.rid, ())
            return
        self.dfa.feed(self._piece(self.dfa, tok_id, piece))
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
                closed, c_buf, tail = _advance_think(c_buf, piece, self.think_close)
                if closed:
                    c_think = False
                    if tail and not c_dfa.feed(tail):
                        break
                else:
                    masks.append(())
                    i += 1
                    continue
            else:
                if not c_dfa.feed(self._piece(c_dfa, tid, piece)):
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
            allowed = self.masker.allowed_ids(c_dfa, self.eos_ids, self._mask_cache)
            if not allowed:
                break  # empty wire masks mean unrestricted sampling
            masks.append(allowed)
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
                if self.rid is not None:
                    self.eng.fail_constraint(self.rid)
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
        top_list.append({"token": ts, "logprob": round(float(tlp), 6), "bytes": list(token_bytes(tok, tid, ts))})
    return {
        "token": s, "logprob": round(float(lp), 6), "bytes": list(token_bytes(tok, tok_id, s)),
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

    BLOCK_OPEN = "<tool_calls:opensource>"
    BLOCK_CLOSE = "</tool_calls:opensource>"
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
        self.in_block = False
        self.closed_calls = 0
        self.block_start = 0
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
                # Keep a partial delimiter across token boundaries. A tool name
                # or an argument fragment alone never commits a call.
                markers = (self.BLOCK_OPEN, self.BLOCK_CLOSE, self.TC_OPEN)
                i, marker = min(((i, m) for m in markers if (i := self.buf.find(m)) >= 0),
                                default=(-1, ""))
                if i < 0:
                    self.buf = self.buf[-(max(map(len, markers)) - 1):]
                    break
                self.buf = self.buf[i + len(marker):]
                if marker == self.BLOCK_OPEN:
                    if self.in_block:
                        raise ToolCallError("malformed_tool_call", "nested Hy4 tool block")
                    self.in_block = True
                    self.block_start = self.closed_calls
                    continue
                if marker == self.BLOCK_CLOSE:
                    if not self.in_block or self.closed_calls == self.block_start:
                        raise ToolCallError("malformed_tool_call", "unexpected or empty Hy4 tool block")
                    self.in_block = False
                    continue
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
                    self.closed_calls += 1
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
        # Never invent a value, quote or closing brace for an unfinished tool.
        if self.in_block or self.state != "outside" or self.open_obj:
            raise ToolCallError("incomplete_tool_call", "the model ended inside a Hy4 tool call")
        return []


@lru_cache(maxsize=64)
def _text_envelope(rid, created, model_id, index, field):
    # Only cache metadata. The final empty JSON string is the delta value,
    # even if earlier metadata contains quotes or is itself empty.
    frame = _encode_chunk(rid, created, model_id, {field: ""}, None, None, None, index)
    prefix, _, suffix = frame.rpartition('""')
    return prefix, suffix


def make_sse_chunk(rid: str, created: int, model_id: str, delta: dict, finish=None, usage=None, logprobs=None, index: int = 0, stop_sequence=None) -> str:
    if finish is None and usage is None and logprobs is None and len(delta) == 1:
        field, value = next(iter(delta.items()))
        if field in ("content", "reasoning_content") and isinstance(value, str):
            prefix, suffix = _text_envelope(rid, created, model_id, index, field)
            return prefix + json.encoder.encode_basestring(value) + suffix
    return _encode_chunk(rid, created, model_id, delta, finish, usage, logprobs, index, stop_sequence)


def _encode_chunk(rid, created, model_id, delta, finish, usage, logprobs, index, stop_sequence=None):
    choice = {"index": index, "delta": delta, "finish_reason": finish}
    if stop_sequence:
        choice["stop_sequence"] = stop_sequence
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
            **({"answer_continuations": st["answer_continuations"]} if st.get("answer_continuations") else {}),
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
    def parse(_sp, truncated=False):
        return parse_tools_fn(truncated=truncated) if tools_take_truncated else parse_tools_fn()

    return await run_chat_completion_n(
        request, body, eng, [(eid, q, sp)], rid=rid, created=created, model_id=model_id,
        max_new=max_new, stop_strs=stop_strs, parse_tools_for_sp=parse, use_tools=use_tools,
        tool_start=tool_start, tool_strip_re=tool_strip_re, tool_lookback=tool_lookback,
        tool_stream_parser_factory=lambda: tool_stream_parser, stream_usage_mode=stream_usage_mode,
        tools_take_truncated=tools_take_truncated,
    )


async def run_chat_completion_n(request, body, eng, lanes, **options):
    from completion import complete
    return await complete(request, body, eng, lanes, **options)
