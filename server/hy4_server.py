"""OpenAI-compatible HTTP front end for DankAttn Hy4 (Hy4-flash on DankAttn, Mac Studio).

Uses server/engine_frontend.py for engine supervision, binary framing, prefix splicing, and common routes;
this module carries Hy4's chat template (reasoning_effort high | no_think; max -> high, enable_thinking: false -> no_think), <think:opensource> reasoning
split, <tool_call:opensource> tool parsing, and user stop sequences.

  python3 server/hy4_server.py --pack ./pack-g64-gptq-v3 --port 8341
"""
import argparse, asyncio, itertools, json, os, re, struct, sys, time, uuid

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import jinja2
import hy41_chat
from tokenizers import Tokenizer
from fastapi import FastAPI, Request
import uvicorn

from engine_frontend import (
    BadRequest, ConstrainedDriver, EngineProc, Hy4StreamToolParser, PayloadTooLarge, PrefixSplicer, Splitter, Unavailable,
    add_security_args, bad_request, effective_tools, env_alias, get_vocab_masker_async, install_security_middleware,
    is_prediction_workset, json_body, make_jinja_env, normalize_messages, parse_chat_params, parse_prediction, payload_too_large,
    register_common_routes, run_chat_completion_n, safe_template_kwargs, unavailable,
)
from vision_preproc import MAX_IMAGES, extract_image_urls, preprocess_image
from parallel_2d import register_2d_routes
from tool_grammar import hy4_tool_grammar, wants_tool_grammar

ap = argparse.ArgumentParser()
ap.add_argument("--pack", required=True)
ap.add_argument("--engine", default=os.path.abspath(os.path.join(_HERE, "..", "build", "dankattn-hy4")))
ap.add_argument("--cap", type=int, default=262144)
ap.add_argument("--port", type=int, default=8341)
ap.add_argument("--model-id")
ap.add_argument("--no-spec", action="store_true")
ap.add_argument("--thinking-budget", type=int,
                default=int(os.environ.get("DANKATTN_THINK_BUDGET", "0")),
                help="default cap on thinking tokens (0: none); a request's thinking_budget overrides it")
ap.add_argument("--idle-unload", type=float,
                default=float(os.environ.get("DANKATTN_IDLE_UNLOAD", "0")),
                help="stop engine to release GPU RAM after N idle seconds (0: stay loaded; wakes via pcache)")
ap.add_argument("--allow-local-media", default=os.environ.get("DANKATTN_ALLOW_LOCAL_MEDIA", ""),
                help="optional directory from which file:// or local image paths may be loaded (default: disabled)")
add_security_args(ap)
args = ap.parse_args()

# The native HY4.1 target supports an optional external DFly2.1 sidecar.
# Never interpret the older pack-integrated drafter as a 2.1 head.
with open(os.path.join(args.pack, "manifest.json")) as f:
    _manifest = json.load(f)
HY41 = (_manifest.get("source") or {}).get("repo") == "tencent/Hy4.1-flash"
TIMINGS = os.environ.get("HY4_TIMINGS") == "1"
if HY41:
    if _manifest.get("dfly"):
        ap.error("HY4.1 requires the standalone target pack, without a legacy DFly overlay")
if args.model_id is None:
    args.model_id = "hy4.1-flash" if HY41 else "hy4-flash"

tok = Tokenizer.from_file(os.path.join(args.pack, "tokenizer.json"))
STREAM_HY41_STRINGS = HY41 and os.environ.get("HY4_TOOL_STREAM") == "1"
CACHE_HY41_TOOLS = HY41 and os.environ.get("HY4_TOOL_CACHE") == "1"
CACHE_HY41_JSON = HY41 and os.environ.get("HY4_JSON_MASKS") == "1"
if CACHE_HY41_TOOLS or CACHE_HY41_JSON:
    import threading
    import hy41_masks
    from engine_frontend import get_vocab_masker

    def _prepare_hy41_tools():
        source = get_vocab_masker(tok)
        if CACHE_HY41_TOOLS:
            hy41_masks.cached(source)
        if CACHE_HY41_JSON:
            hy41_masks.json_cached(source)

    threading.Thread(target=_prepare_hy41_tools, name="hy41-masks", daemon=True).start()
with open(os.path.join(args.pack, "chat_template.jinja")) as f:
    template = make_jinja_env().from_string(f.read())
HY_END = "<｜hy_end:opensource｜>"
IMAGE_PAD = "<｜hy_image▁pad:opensource｜>"
THINK_OPEN, THINK_CLOSE = "<think:opensource>", "</think:opensource>"
STOPS = [tok.token_to_id(HY_END)]
IMAGE_PAD_ID = tok.token_to_id(IMAGE_PAD)
THINK_END = tok.token_to_id(THINK_CLOSE)
THINK_FORCE = tok.encode("\n\n" + THINK_CLOSE, add_special_tokens=False).ids
# Upstream tencent/Hy4-flash (b2498eba, 2026-11-19) dropped 'max' from chat_template.jinja;
# map legacy 'max' -> 'high' and OpenAI-style 'none'/'off' -> 'no_think'.
EFFORT_MAP = {"max": "high", "high": "high", "no_think": "no_think", "none": "no_think", "off": "no_think"}

class Hy41Engine(EngineProc):
    packed_spec_masks = os.environ.get("HY4_TOOL_BITS") == "1"

    def _submit(self, ids, max_new, spec, *params, **options):
        return super()._submit(ids, max_new, spec and not args.no_spec, *params, **options)


engine_env = dict(os.environ, HY4_CAP=str(args.cap))
if HY41 and (args.no_spec or not engine_env.get("HY4_DFLY21_DIR")):
    engine_env["HY4_NO_DFLY"] = "1"

eng = (Hy41Engine if HY41 else EngineProc)(
    [args.engine, args.pack, "serve"],
    env=engine_env,
    default_stops=STOPS,
    think_end=THINK_END,
    think_force=THINK_FORCE,
    idle_unload_s=args.idle_unload,
)
splicer = PrefixSplicer(tok, max_held=16)
cache = None
if HY41 and os.getenv("HY4_CHAT_CACHE", "1") != "0":
    lines = None
    if os.getenv("HY4_TOKEN_LINES") == "1":
        lines = hy41_chat.LineTokenCache.for_pack(tok, os.path.join(args.pack, "tokenizer.json"))
    cache = hy41_chat.PromptCache(tok, lines=lines, packed=os.getenv("HY4_PROMPT_ARRAY") == "1")


def render(body):
    kw = safe_template_kwargs(body)
    msgs = hy41_chat.messages(body) if HY41 else normalize_messages(body, keep_vision=True)
    eff_tools, _, _, _ = effective_tools(body)
    et_kw = kw.pop("enable_thinking", None)
    et_top = body.get("enable_thinking", None)
    et = et_kw if et_kw is not None else et_top
    if HY41:
        effort = kw.get("reasoning_effort", body.get("reasoning_effort"))
        if effort is not None and not isinstance(effort, str):
            raise BadRequest("reasoning_effort must be a string")
    if "reasoning_effort" in kw:
        if kw["reasoning_effort"] in EFFORT_MAP:
            kw["reasoning_effort"] = EFFORT_MAP[kw["reasoning_effort"]]
    else:
        eff = body.get("reasoning_effort")
        if eff in EFFORT_MAP:
            kw["reasoning_effort"] = EFFORT_MAP[eff]
    if et is False and "reasoning_effort" not in kw:
        kw["reasoning_effort"] = "no_think"
    return template.render(messages=msgs, tools=eff_tools, add_generation_prompt=True, **kw)


TOOL_RE = re.compile(r"<tool_call:opensource>\s*([^<\s]+)\s*(.*?)</tool_call:opensource>", re.S)
PARAM_RE = re.compile(r"<arg_key:opensource>(.*?)</arg_key:opensource>\s*<arg_value:opensource>(.*?)</arg_value:opensource>", re.S)
CALLS_RE = re.compile(r"<tool_calls:opensource>.*?(</tool_calls:opensource>|$)", re.S)
TOOL_START = "<tool_calls:opensource>"


def parse_tools(text, enabled=True, string_fields=()):
    calls = []
    if not enabled:
        return (text if HY41 else text.strip()), calls
    for m in TOOL_RE.finditer(text):
        a = {}
        for p in PARAM_RE.finditer(m.group(2)):
            k, v = p.group(1).strip(), p.group(2)
            if (m.group(1), k) in string_fields:
                a[k] = v
                continue
            try:
                a[k] = json.loads(v)
            except Exception:
                a[k] = v
        calls.append({"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
                      "function": {"name": m.group(1), "arguments": json.dumps(a, ensure_ascii=False)}})
    content = CALLS_RE.sub("", text) if calls else text
    if not HY41:
        content = content.strip()
    return content, calls


def _hy4_lanes():
    side_cap = int(env_alias("DANKATTN_SIDE_CAP", "HY4_SIDE_CAP", "32768") or "0")
    n_side = int(env_alias("DANKATTN_SIDE_LANES", "HY4_SIDE_LANES", "3") or "0") if side_cap > 0 else 0
    return 1 + max(0, n_side)


app = FastAPI()
install_security_middleware(app, allow_hosts=args.allow_host, api_key=args.api_key, max_body_mb=args.max_body_mb)
_gids = itertools.count(1)
_HAS_VISION = bool(_manifest.get("vision")) or os.path.exists(os.path.join(args.pack, "vision", "manifest.json")) or os.path.exists(os.path.join(args.pack, "vit.bin"))
del _manifest
register_common_routes(
    app, eng, args.model_id, args.cap, _hy4_lanes, render, tok,
    extra_model_fields={"capabilities": {"synchronized_start": _hy4_lanes() > 1, "max_group": _hy4_lanes(), "vision": _HAS_VISION, "parallel_2d": _hy4_lanes() >= 2}},
)
register_2d_routes(
    app, eng, tok, lambda body: (splicer.splice(render(body)), render(body).endswith(THINK_OPEN)),
    lambda: next(_gids), _hy4_lanes, args.model_id,
    think_end=THINK_END, no_spec=args.no_spec, think_close=THINK_CLOSE, stop_markers=(HY_END, THINK_OPEN),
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
    try:
        p = parse_chat_params(body, default_max_new=4096, default_temp=0.9, default_top_p=1.0, default_top_k=0)
    except BadRequest as e:
        return bad_request(str(e))
    max_new, temp, top_p, top_k, min_p, seed, tb, stop_strs = (
        p["max_new"], p["temp"], p["top_p"], p["top_k"], p["min_p"], p["seed"], p["thinking_budget"], p["stop_strs"]
    )
    start = time.monotonic()
    try:
        prompt = render(body)
        imgs = body["messages"]
        img_urls = extract_image_urls(imgs)
        if HY41 and img_urls:
            if not _HAS_VISION:
                raise BadRequest("this pack has no vision tower")
            img_urls = extract_image_urls(hy41_chat.image_turns(imgs))
    except (BadRequest, ValueError) as e:
        return bad_request(str(e))
    except jinja2.exceptions.TemplateError as e:
        return bad_request(f"chat template: {e}")
    rendered = time.monotonic()
    vision_imgs = None
    if img_urls:
        if len(img_urls) > MAX_IMAGES:
            return bad_request(f"too many images ({len(img_urls)} > {MAX_IMAGES})")
        try:
            vision_imgs = await asyncio.to_thread(
                lambda: [preprocess_image(u, allow_local_media=args.allow_local_media) for u in img_urls]
            )
        except Exception as e:
            return bad_request(f"image preprocessing failed: {e}")
    media_ready = time.monotonic()
    text_cache = cache if not vision_imgs else None
    saved_prompt = saved_reply = 0
    if text_cache:
        raw_ids, saved_prompt, saved_reply = await asyncio.to_thread(text_cache.splice, prompt)
    elif HY41:
        raw_ids = await asyncio.to_thread(lambda: tok.encode(prompt, add_special_tokens=False).ids)
    else:
        raw_ids = await asyncio.to_thread(splicer.splice, prompt)
    encoded = time.monotonic()
    # A saved text prompt passed this exact image check before admission.
    # Its emitted reply has not, so always check that and any new suffix.
    check_ids = raw_ids[saved_prompt:] if saved_prompt else raw_ids
    if HY41 and check_ids.count(IMAGE_PAD_ID) != len(img_urls):
        return bad_request("rendered image placeholders do not match supplied images")
    if vision_imgs:
        ids = []
        img_i = 0
        for tid in raw_ids:
            if tid == IMAGE_PAD_ID and img_i < len(vision_imgs):
                im = vision_imgs[img_i]
                im["tok_off"] = len(ids)
                ids.extend([IMAGE_PAD_ID] * im["n_tokens"])
                img_i += 1
            else:
                ids.append(tid)
        if img_i != len(vision_imgs):
            return bad_request(f"image placeholder mismatch: template emitted {img_i}, request had {len(vision_imgs)}")
    else:
        ids = raw_ids
    if HY41 and len(ids) >= args.cap:
        return bad_request("prompt exceeds context capacity")
    try:
        await asyncio.to_thread(eng.ensure_awake)
    except Unavailable as e:
        return unavailable(str(e))
    extra_stops = []
    for s in stop_strs:
        sids = tok.encode(s, add_special_tokens=False).ids
        if len(sids) == 1:
            extra_stops.append(sids[0])
    thinking = prompt.endswith(THINK_OPEN)
    eff_tools, use_tools, _, _ = effective_tools(body)
    strings = hy41_chat.string_fields(eff_tools) if HY41 else ()
    spec = not args.no_spec
    budget = (tb if tb is not None else args.thinking_budget) if thinking else 0
    rid, created = "chatcmpl-" + uuid.uuid4().hex[:16], int(time.time())
    loop = asyncio.get_running_loop()

    rf = p["response_format"]
    tc_mode, tc_name = p["tool_choice_mode"], p["tool_choice_name"]
    if HY41 and tc_mode == "function":
        tc_mode = "named"  # parse_tool_choice and the tool DFA use different names
    top_lp = p["top_logprobs"]
    penalties = p["penalties"]
    n_choices = p["n"]
    tool_dfa = None
    if use_tools and wants_tool_grammar(eff_tools, tc_mode):
        try:
            tool_dfa = hy4_tool_grammar(eff_tools, tc_mode, tc_name)
        except ValueError as e:
            return bad_request(str(e))
        budget = 0
    need_constrained = (tool_dfa is not None) or (rf is not None)
    masker = await get_vocab_masker_async(tok) if need_constrained else None
    if CACHE_HY41_TOOLS and tool_dfa is not None:
        masker = hy41_masks.cached(masker)
    elif CACHE_HY41_JSON and rf is not None:
        masker = hy41_masks.json_cached(masker)
    pred_ids = parse_prediction(body, tok)
    pred_ws = is_prediction_workset(body)
    lanes = []
    cdrvs = []
    try:
        for i in range(n_choices):
            q: asyncio.Queue = asyncio.Queue()
            held_ids = None if HY41 else list(ids)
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
                stamps = []
                submitted = time.monotonic()

                def track(item):
                    if isinstance(item, tuple) and item:
                        tag = item[0]
                        if tag == "spec_probe":
                            if c_ref is not None:
                                c_ref.on_spec_probe(item[1])
                            return
                        if tag == "spec_accept":
                            if c_ref is not None:
                                c_ref.on_spec_accept(item[1])
                            return
                    if isinstance(item, int):
                        if h_ref is not None:
                            h_ref.append(item)
                        if TIMINGS:
                            stamps.append(time.monotonic())
                        if c_ref is not None:
                            c_ref.on_token(item)
                    elif isinstance(item, dict):
                        if c_ref is not None:
                            c_ref.close()
                        if "error" not in item:
                            if h_ref is not None:
                                splicer.hold(h_ref)
                            if TIMINGS:
                                metrics = item.setdefault("timings", {})
                                metrics.update(render_ms=round(1000 * (rendered - start), 3),
                                               media_ms=round(1000 * (media_ready - rendered), 3),
                                               encode_ms=round(1000 * (encoded - media_ready), 3),
                                               tokenizer_prompt_hits=saved_prompt,
                                               tokenizer_assistant_hits=saved_reply)
                                if stamps and len(stamps) == item.get("generated"):
                                    metrics.update(first_token_ms=1000 * (stamps[0] - submitted),
                                                   first_token_monotonic_ms=1000 * stamps[0],
                                                   token_gaps_ms=[round(1000 * (b - a), 4)
                                                                  for a, b in zip(stamps, stamps[1:])])
                    loop.call_soon_threadsafe(q_ref.put_nowait, item)
                return track

            cb = eng.metered(_make_track(q, held_ids, cdrv))
            c_seed = (seed + i) & ((1 << 64) - 1)
            eid = await eng.submit_async(ids, max_new, spec, temp, top_p, top_k, c_seed, cb,
                                         think_budget=budget, min_p=min_p, extra_stops=extra_stops, vision_imgs=vision_imgs,
                                         constrained=(cdrv is not None), top_logprobs=top_lp, penalties=penalties,
                                         prediction=pred_ids, prediction_workset=pred_ws)
            if cdrv is not None:
                cdrvs.append(cdrv)
                cdrv.start(eid)
            sp = Splitter(tok, thinking, THINK_CLOSE, (HY_END, THINK_OPEN),
                          think_close_id=THINK_END if HY41 else None)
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

    async def remember(choice, stats):
        # Completion owns all emitted IDs. Keep the demux thread free for other lanes.
        if not choice.stopped and not stats.get("resumed"):
            await asyncio.to_thread(text_cache.remember, prompt, ids, choice.sp.ids)
        return stats

    return await run_chat_completion_n(
        request, body, eng, lanes,
        rid=rid, created=created, model_id=args.model_id, max_new=max_new,
        stop_strs=stop_strs, parse_tools_for_sp=lambda sp_i: parse_tools(sp_i.content, use_tools, strings),
        use_tools=use_tools, tool_start=TOOL_START, tool_strip_re=CALLS_RE, tool_lookback=24,
        tool_stream_parser_factory=(lambda: Hy4StreamToolParser(strings, live_strings=STREAM_HY41_STRINGS)) if use_tools else None,
        on_end=remember if text_cache else None,
        stream_usage_mode=p["stream_usage_mode"], response_format=rf,
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
