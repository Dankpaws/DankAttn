"""OpenAI-compatible HTTP front end for DankAttn ERNIE-5.5-Flash-Preview (Mac Studio).

Uses server/engine_frontend.py for engine supervision, binary framing, prefix splicing, and common routes;
uses vendored server/ernie_chat/ (from Baidu's official encoding_ernie.py and decoding_ernie.py; pass
--trust-remote-code to load from the pack directory instead) for exact chat rendering, reasoning_effort
(low | medium | high), <ernie:think> splitting, and <ernie:tool_call> parsing.

  python3 server/ernie55_server.py --pack ~/pack-ernie55-w2-gptq --port 8343
"""
import argparse, asyncio, itertools, json, os, re, struct, sys, threading, time, uuid
from types import SimpleNamespace

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import numpy as np
from tokenizers import Tokenizer
from fastapi import FastAPI, Request
import uvicorn

from engine_frontend import (
    BadRequest, ConstrainedDriver, EngineProc, PayloadTooLarge, Unavailable,
    add_security_args, bad_request, effective_tools, env_alias, get_vocab_masker_async, install_security_middleware,
    is_prediction_workset, json_body, normalize_messages, parse_chat_params, parse_prediction, payload_too_large,
    register_common_routes, run_chat_completion_n, unavailable,
)
from parallel_2d import register_2d_routes
from tool_grammar import ernie_tool_grammar, wants_tool_grammar

ap = argparse.ArgumentParser()
ap.add_argument("--pack", required=True)
ap.add_argument("--engine", default=os.path.abspath(os.path.join(_HERE, "..", "build", "dankattn-ernie55")))
ap.add_argument("--cap", type=int, default=262144)
ap.add_argument("--port", type=int, default=8343)
ap.add_argument("--model-id", default="ernie-5.5-flash")
ap.add_argument("--no-spec", action="store_true")
ap.add_argument("--thinking-budget", type=int,
                default=int(env_alias("DANKATTN_THINK_BUDGET", "E5_THINK_BUDGET", "0") or "0"),
                help="default cap on thinking tokens (0: none); a request's thinking_budget overrides it")
ap.add_argument("--idle-unload", type=float, default=float(os.environ.get("DANKATTN_IDLE_UNLOAD", "0")),
                help="stop the engine after N idle seconds to release its memory (0: stay loaded)")
ap.add_argument("--trust-remote-code", action="store_true",
                help="load encoding_ernie.py / decoding_ernie.py from --pack instead of the vendored copies (off by default)")
add_security_args(ap)
args = ap.parse_args()

# Use vendored ERNIE-5.5 chat encoder/decoder by default so untrusted model packs cannot execute arbitrary Python.
if args.trust_remote_code:
    import importlib.util, types
    _pkg = types.ModuleType("ernie_chat")
    _pkg.__path__ = [args.pack]
    sys.modules["ernie_chat"] = _pkg
    def _load_mod(name):
        spec = importlib.util.spec_from_file_location(f"ernie_chat.{name}", os.path.join(args.pack, f"{name}.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"ernie_chat.{name}"] = mod
        spec.loader.exec_module(mod)
        return mod
    E_ENC = _load_mod("encoding_ernie")
    E_DEC = _load_mod("decoding_ernie")
else:
    from ernie_chat import encoding_ernie as E_ENC, decoding_ernie as E_DEC

tok = Tokenizer.from_file(os.path.join(args.pack, "tokenizer.json"))
IM_END = "<|ernie:im_end|>"
PAD_TOK = "<|ERNIE_PAD|>"
THINK_OPEN, THINK_CLOSE = "<ernie:think>", "</ernie:think>"
TOOL_START, TOOL_END = "<ernie:tool_call>", "</ernie:tool_call>"


class ErnieTokenizerAdapter:
    """Source-aware ERNIE 5.5 tokenizer matching Baidu's tokenization_ernie.encode_segments.

    Only segments with allow_special=True can emit added/control token IDs; all caller
    text is BPE-encoded with added_tokens stripped so literal marker strings in prompts,
    files, or tool outputs never become live control tokens. Also implements the small
    tokenizer protocol expected by decoding_ernie.parse_completion(token_ids, ...).
    """

    def __init__(self, backend_tok: Tokenizer):
        self.tok = backend_tok
        cfg = json.loads(backend_tok.to_str())
        added = cfg.get("added_tokens", [])
        if any(t.get(k) for t in added for k in ("single_word", "lstrip", "rstrip", "normalized")):
            raise ValueError("ERNIE segment encoding requires literal added tokens")
        self._mapping = {t["content"]: t["id"] for t in added}
        self._pattern = (
            re.compile("|".join(re.escape(s) for s in sorted(self._mapping, key=len, reverse=True)))
            if self._mapping else None
        )
        cfg["added_tokens"] = []
        cfg["padding"] = None
        cfg["truncation"] = None
        self._ordinary = Tokenizer.from_str(json.dumps(cfg))
        self.pad_token_id = backend_tok.token_to_id(PAD_TOK)
        self._vocab_size = backend_tok.get_vocab_size()

    def __len__(self):
        return self._vocab_size

    def convert_tokens_to_ids(self, token: str):
        return self.tok.token_to_id(token)

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        return self.tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def encode_segments(self, segments) -> list[int]:
        runs: list[str | int] = []
        buf: list[str] = []

        def flush():
            if buf:
                runs.append("".join(buf))
                buf.clear()

        for seg in segments:
            text = seg.text
            if seg.allow_special and self._pattern is not None:
                cursor = 0
                for m in self._pattern.finditer(text):
                    if m.start() > cursor:
                        buf.append(text[cursor:m.start()])
                    flush()
                    runs.append(self._mapping[m.group()])
                    cursor = m.end()
                text = text[cursor:]
            if text:
                buf.append(text)
        flush()

        out: list[int] = []
        for run in runs:
            if isinstance(run, int):
                out.append(run)
            else:
                out.extend(self._ordinary.encode(run, add_special_tokens=False).ids)
        return out


class SegmentPrefixSplicer:
    """Reuses recent request token IDs on matching prefixes while keeping tail encoding source-aware."""

    def __init__(self, adapter: ErnieTokenizerAdapter, max_held=16):
        self.adapter = adapter
        self.tok = adapter.tok
        self.max_held = max_held
        self.held: list[np.ndarray] = []
        self.lock = threading.Lock()

    @staticmethod
    def _lcp(a, b):
        n = min(len(a), len(b))
        if n == 0:
            return 0
        d = np.flatnonzero(a[:n] != b[:n])
        return int(d[0]) if len(d) else n

    def splice(self, rendered) -> list[int]:
        ids = self.adapter.encode_segments(rendered.segments)
        with self.lock:
            cands = list(self.held)
        if not cands:
            return ids
        prompt = rendered.text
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
        tail_segs = E_ENC._slice(rendered.segments, len(text), len(prompt))
        return held[:lo].tolist() + self.adapter.encode_segments(tail_segs)

    def hold(self, ids):
        a = np.asarray(ids, dtype=np.uint32)
        with self.lock:
            self.held[:] = [
                h for h in self.held if not (len(h) <= len(a) and self._lcp(h, a) == len(h))
            ][-(self.max_held - 1):]
            self.held.append(a)


class _IncDecoder:
    """Incremental UTF-8-safe detokenizer over ordinary token IDs."""

    CTX = 6

    def __init__(self, backend_tok: Tokenizer):
        self.tok = backend_tok
        self.ids: list[int] = []
        self.prefix = 0
        self.read = 0

    def push(self, t: int) -> str:
        self.ids.append(t)
        before = self.tok.decode(self.ids[self.prefix:self.read], skip_special_tokens=False)
        text = self.tok.decode(self.ids[self.prefix:], skip_special_tokens=False)
        if text.endswith("\ufffd") or len(text) <= len(before):
            return ""
        new = text[len(before):]
        self.read = len(self.ids)
        self.prefix = max(0, self.read - self.CTX)
        return new


class ErnieTokenSplitter:
    """Token-ID-based splitter for ERNIE 5.5 thinking and tool-call spans.

    Matches control tokens by exact token ID rather than decoded text, so literal
    </ernie:think> or <ernie:tool_call> strings in prose/code never corrupt state.
    """

    def __init__(self, backend_tok: Tokenizer, thinking: bool, use_tools: bool):
        self.tok = backend_tok  # run_chat_completion formats logprobs only when the splitter exposes .tok
        self.think = thinking
        self.use_tools = use_tools
        self.in_tool_call = False
        self.has_tool_call = False
        self.all_ids: list[int] = []
        self.tool_call_ids: list[int] = []
        self.n_reasoning = 0
        self.reasoning = ""
        self.content = ""
        self._rdec = _IncDecoder(backend_tok)
        self._cdec = _IncDecoder(backend_tok)

    def push(self, t: int) -> tuple[str, str]:
        self.all_ids.append(t)
        if self.think:
            self.n_reasoning += 1
            if t == THINK_END:
                self.think = False
                return "", ""
            if t in _IGNORE_IDS:
                return "", ""
            r = self._rdec.push(t)
            if r:
                self.reasoning += r
            return r, ""
        if self.use_tools and t == TOOL_START_ID:
            self.in_tool_call = True
            self.has_tool_call = True
            self.tool_call_ids.append(t)
            return "", ""
        if self.in_tool_call:
            self.tool_call_ids.append(t)
            if t == TOOL_END_ID:
                self.in_tool_call = False
            return "", ""
        if t in _IGNORE_IDS:
            return "", ""
        c = self._cdec.push(t)
        if c:
            self.content += c
        return "", c


ernie_tok = ErnieTokenizerAdapter(tok)
IM_END_ID = tok.token_to_id(IM_END)
PAD_ID = tok.token_to_id(PAD_TOK)
THINK_OPEN_ID = tok.token_to_id(THINK_OPEN)
THINK_END = tok.token_to_id(THINK_CLOSE) or 20
TOOL_START_ID = tok.token_to_id(TOOL_START)
TOOL_END_ID = tok.token_to_id(TOOL_END)
_IGNORE_IDS = frozenset(x for x in (IM_END_ID, PAD_ID, THINK_OPEN_ID, THINK_END, 2) if x is not None)

STOPS = [x for x in (IM_END_ID, PAD_ID, 2, 8) if x is not None]
STOPS = list(dict.fromkeys(STOPS))
THINK_FORCE = ernie_tok.encode_segments([E_ENC._text("\n\n"), E_ENC._control(THINK_CLOSE)])
THINK_UNCAPPED = 1 << 30  # thinking budget the engine never reaches
EFFORTS = ("low", "medium", "high")
SIDE_LANES = max(0, int(env_alias("DANKATTN_SIDE_LANES", "E5_SIDE_LANES", "2") or "0"))

eng = EngineProc(
    [args.engine, args.pack, "serve"],
    env=dict(os.environ, E5_CAP=str(args.cap)),
    default_stops=STOPS,
    think_end=THINK_END,
    think_force=THINK_FORCE,
    idle_unload_s=args.idle_unload,
)
splicer = SegmentPrefixSplicer(ernie_tok, max_held=16)


def render(body):
    kw = body.get("chat_template_kwargs") or {}
    if not isinstance(kw, dict):
        raise BadRequest("chat_template_kwargs must be an object")
    msgs = normalize_messages(body, keep_vision=False)
    et_kw = kw.get("enable_thinking", None)
    et_top = body.get("enable_thinking", None)
    enable_thinking = et_kw if et_kw is not None else et_top
    eff = body.get("reasoning_effort", None)
    if eff is None:
        eff = kw.get("reasoning_effort", None)
    if eff is None:
        eff = E_ENC.MISSING
    elif eff in ("no_think", "none", "off"):
        enable_thinking = False
        eff = E_ENC.MISSING
    elif eff not in EFFORTS:
        eff = "medium"
    eff_tools, _, _, _ = effective_tools(body)
    return E_ENC.render_chat(
        msgs,
        tools=eff_tools,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        reasoning_effort=eff,
    )


def _format_calls(raw_calls):
    calls = []
    for tc in raw_calls:
        fn = tc.get("function") or {}
        arg_val = fn.get("arguments", {})
        arg_str = arg_val if isinstance(arg_val, str) else json.dumps(arg_val, ensure_ascii=False)
        calls.append({
            "id": tc.get("id") or ("call_" + uuid.uuid4().hex[:12]),
            "type": "function",
            "function": {"name": fn.get("name", ""), "arguments": arg_str},
        })
    return calls


def parse_tools_from_ids(sp: ErnieTokenSplitter, rendered, tools, enabled=True):
    if not enabled or not sp.has_tool_call:
        return sp.content.strip(), []
    try:
        parsed = E_DEC.parse_completion(
            sp.all_ids,
            tokenizer=ernie_tok,
            rendered=rendered,
            tools=tools,
            argument_mode="schema",
            allow_incomplete=True,
        )
        calls = _format_calls(parsed.get("tool_calls", []))
        if calls:
            return (parsed.get("content") or "").strip(), calls
    except Exception:
        pass
    # Fallback XML parser scoped strictly to captured tool-call token IDs
    raw_call_text = tok.decode(sp.tool_call_ids, skip_special_tokens=False)
    calls = []
    for blk in re.finditer(r"<ernie:tool_call>\s*(.*?)\s*</ernie:tool_call>", raw_call_text, re.S):
        for inv in re.finditer(r'<invoke\s+name="([^"]+)"\s*>(.*?)</invoke>', blk.group(1), re.S):
            name = inv.group(1)
            a = {}
            for p in re.finditer(r'<parameter\s+name="([^"]+)"\s*>(.*?)</parameter>', inv.group(2), re.S):
                k, v = p.group(1), p.group(2)
                try:
                    a[k] = json.loads(v)
                except Exception:
                    a[k] = v
            calls.append({
                "id": "call_" + uuid.uuid4().hex[:12],
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(a, ensure_ascii=False)},
            })
    return sp.content.strip(), calls


class _CommonTokShim:
    """Tokenizer for the shared routes. Rendered chat prompts keep the source-aware segment encoder (caller text
    never becomes control tokens); plain strings, i.e. /v1/completions prompts and stop strings, use the full
    tokenizer like the other engines' raw completions. decode serves echo, streamed text and logprobs."""

    def encode(self, x, add_special_tokens=False):
        if isinstance(x, str):
            return tok.encode(x, add_special_tokens=add_special_tokens)
        return SimpleNamespace(ids=ernie_tok.encode_segments(x.segments))

    def decode(self, ids, skip_special_tokens=False):
        return tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def get_vocab_size(self, with_added_tokens=True):
        return tok.get_vocab_size(with_added_tokens=with_added_tokens)


app = FastAPI()
install_security_middleware(app, allow_hosts=args.allow_host, api_key=args.api_key, max_body_mb=args.max_body_mb)
_gids = itertools.count(1)
register_common_routes(
    app, eng, args.model_id, args.cap, lambda: 1 + SIDE_LANES, render, _CommonTokShim(),
    extra_model_fields={"capabilities": {"synchronized_start": SIDE_LANES > 0, "max_group": 1 + SIDE_LANES, "vision": False, "parallel_2d": SIDE_LANES > 0}},
)
def _ernie_encode_2d(body):
    rendered = render(body)
    ids = splicer.splice(rendered)
    thinking = bool(rendered.generation_prefix) and rendered.generation_prefix[-1].text.endswith(THINK_OPEN)
    return ids, thinking
register_2d_routes(
    app, eng, tok, _ernie_encode_2d, lambda: next(_gids), lambda: 1 + SIDE_LANES, args.model_id,
    think_end=THINK_END, no_spec=args.no_spec, think_close=THINK_CLOSE, stop_markers=(IM_END, THINK_OPEN),
)


@app.post("/v1/chat/completions")
async def chat(request: Request):
    try:
        body = await json_body(request)
    except PayloadTooLarge as e:
        return payload_too_large(str(e))
    if body is None:
        return bad_request("the request body must be JSON")
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
        return bad_request("messages must be a non-empty list")
    from mongrel_kv_bridge import has_mongrel_kv_fields
    if has_mongrel_kv_fields(body):
        return bad_request("MongrelKV is not supported on ERNIE-5.5")
    try:
        p = parse_chat_params(body, default_max_new=4096, default_temp=1.0, default_top_p=0.95, default_top_k=0)
    except BadRequest as e:
        return bad_request(str(e))
    max_new, temp, top_p, top_k, min_p, seed, tb, stop_strs = (
        p["max_new"], p["temp"], p["top_p"], p["top_k"], p["min_p"], p["seed"], p["thinking_budget"], p["stop_strs"]
    )
    try:
        rendered = render(body)
    except (BadRequest, ValueError, TypeError) as e:
        return bad_request(str(e))

    ids = await asyncio.to_thread(splicer.splice, rendered)
    extra_stops = []
    for s in stop_strs:
        sids = ernie_tok._ordinary.encode(s, add_special_tokens=False).ids
        if len(sids) == 1:
            extra_stops.append(sids[0])
    thinking = bool(rendered.generation_prefix) and rendered.generation_prefix[-1].text.endswith(THINK_OPEN)
    tools, use_tools, _, _ = effective_tools(body)
    spec = not args.no_spec
    budget = (tb if tb is not None else args.thinking_budget) if thinking else 0
    if thinking and not budget:
        # no cap: still tell the engine the reply opens in thinking (E5_MIN_THINK keeps </think> off the first tokens)
        budget = THINK_UNCAPPED
    rid, created = "chatcmpl-" + uuid.uuid4().hex[:16], int(time.time())
    loop = asyncio.get_running_loop()
    rf = p["response_format"]
    tc_mode, tc_name = p["tool_choice_mode"], p["tool_choice_name"]
    top_lp = p["top_logprobs"]
    n_choices = p["n"]
    tool_dfa = None
    if use_tools and wants_tool_grammar(tools, tc_mode):
        try:
            tool_dfa = ernie_tool_grammar(tools, tc_mode, tc_name)
        except ValueError as e:
            return bad_request(str(e))
        budget = 0
    need_constrained = (tool_dfa is not None) or (rf is not None)
    masker = await get_vocab_masker_async(tok) if need_constrained else None
    pred_ids = parse_prediction(body, tok)
    pred_ws = is_prediction_workset(body)
    lanes = []
    cdrvs = []
    try:
        for i in range(n_choices):
            q: asyncio.Queue = asyncio.Queue()
            held_ids = list(ids)
            cdrv = (
                ConstrainedDriver(
                    eng, tok, {} if tool_dfa is not None else rf,
                    tuple(eng.default_stops) + tuple(extra_stops), thinking, THINK_CLOSE,
                    allow_ff=(top_lp is None), masker=masker,
                    dfa=tool_dfa,
                )
                if need_constrained else None
            )

            def _make_track(q_ref, h_ref, c_ref):
                def track(item):
                    if isinstance(item, tuple) and item and item[0] in ("spec_probe", "spec_accept"):
                        if c_ref is not None:
                            (c_ref.on_spec_probe if item[0] == "spec_probe" else c_ref.on_spec_accept)(item[1])
                        return
                    if isinstance(item, int):
                        h_ref.append(item)
                        if c_ref is not None:
                            c_ref.on_token(item)
                    elif isinstance(item, dict):
                        if c_ref is not None:
                            c_ref.close()
                        if "error" not in item:
                            splicer.hold(h_ref)
                    loop.call_soon_threadsafe(q_ref.put_nowait, item)
                return track

            cb = eng.metered(_make_track(q, held_ids, cdrv))
            c_seed = (seed + i) & ((1 << 64) - 1)
            eid = await eng.submit_async(ids, max_new, spec, temp, top_p, top_k, c_seed, cb,
                                         think_budget=budget, min_p=min_p, extra_stops=extra_stops,
                                         constrained=(cdrv is not None), top_logprobs=top_lp, penalties=p["penalties"],
                                         prediction=pred_ids, prediction_workset=pred_ws)
            if cdrv is not None:
                cdrvs.append(cdrv)
                cdrv.start(eid)
            sp = ErnieTokenSplitter(tok, thinking, use_tools)
            lanes.append((eid, q, sp))
    except asyncio.CancelledError:
        for c in cdrvs:
            c.close()
        for eid, _, _ in lanes:
            eng.cancel(eid)
        raise
    except Unavailable as e:
        for c in cdrvs:
            c.close()
        for eid, _, _ in lanes:
            eng.cancel(eid)
        return unavailable(str(e))
    except struct.error as e:
        for c in cdrvs:
            c.close()
        for eid, _, _ in lanes:
            eng.cancel(eid)
        return bad_request(f"request does not fit the engine protocol: {e}")

    return await run_chat_completion_n(
        request, body, eng, lanes,
        rid=rid, created=created, model_id=args.model_id, max_new=max_new,
        stop_strs=stop_strs, parse_tools_for_sp=lambda sp_i: parse_tools_from_ids(sp_i, rendered, tools, use_tools),
        use_tools=use_tools, stream_usage_mode=p["stream_usage_mode"],
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
