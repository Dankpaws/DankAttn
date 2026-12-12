"""OpenAI-compatible HTTP front end for DankAttn's Qwen engine (build/dankattn): Qwen4 (MoE and dense)
and Qwen3.8-Flash-Next packs.

Uses server/engine_frontend.py for engine supervision, binary framing, and common routes;
this module carries the prompt encoding (Qwen's token-space encoder for Qwen4 packs, the Jinja
template otherwise), fanout start_group support, <think> split, and tool-call parsing.

  python3 server/dankattn_server.py --pack ./pack --port 8340
"""
import argparse, asyncio, itertools, json, os, re, struct, sys, time, uuid

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import jinja2
from tokenizers import Tokenizer
from fastapi import FastAPI, Request
import uvicorn

from engine_frontend import (
    BadRequest, ConstrainedDriver, EngineProc, is_prediction_workset, parse_chat_params, parse_prediction, PayloadTooLarge, Splitter, Unavailable,
    add_security_args, bad_request, effective_tools, install_security_middleware,
    json_body, make_jinja_env, normalize_messages, payload_too_large,
    register_common_routes, run_chat_completion_n, safe_template_kwargs, unavailable,
)
from parallel_2d import register_2d_routes

ap = argparse.ArgumentParser()
ap.add_argument("--pack", required=True)
ap.add_argument("--engine", default=os.path.abspath(os.path.join(_HERE, "..", "build", "dankattn")))
ap.add_argument("--cap", type=int, default=131072)
ap.add_argument("--port", type=int, default=8340)
ap.add_argument("--model-id", default=None, help="id in /v1/models (default: from the pack's source repo)")
ap.add_argument("--no-spec", action="store_true")
ap.add_argument("--thinking-budget", type=int,
                default=int(os.environ.get("DANKATTN_THINK_BUDGET", "0")),
                help="default cap on thinking tokens (0: none); a request's thinking_budget or reasoning_effort overrides it")
ap.add_argument("--idle-unload", type=float, default=float(os.environ.get("DANKATTN_IDLE_UNLOAD", "0")),
                help="stop the engine after N idle seconds to release its memory (0: stay loaded); the next request "
                     "restarts it and prefills its prompt again")
ap.add_argument("--allow-local-media", default=os.environ.get("DANKATTN_ALLOW_LOCAL_MEDIA", ""),
                help="optional directory from which file:// or local image paths may be loaded (default: disabled)")
add_security_args(ap)
args = ap.parse_args()


def default_model_id(pack):
    """Hub repo name of the checkpoint the pack was converted from (manifest source.repo), lowercased:
    Qwen/Qwen4-35B-A3B -> qwen4-35b-a3b. Packs without one keep the old default."""
    try:
        repo = (json.load(open(os.path.join(pack, "manifest.json"))).get("source") or {}).get("repo") or ""
    except (OSError, ValueError):
        repo = ""
    return repo.rsplit("/", 1)[-1].lower() if "/" in repo else "qwen38-flash-next"


if args.model_id is None:
    args.model_id = default_model_id(args.pack)

tok = Tokenizer.from_file(os.path.join(args.pack, "tokenizer.json"))
template_src = open(os.path.join(args.pack, "chat_template.jinja")).read()
template = make_jinja_env().from_string(template_src)
STOPS = [tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")]
THINK_END = tok.token_to_id("</think>")
THINK_FORCE = tok.encode("\n\n</think>\n\n", add_special_tokens=False).ids
EFFORT_BUDGET = {"low": 2048, "medium": 8192}

LANES = int(os.environ.get("DANKATTN_LANES", "0"))
if not 0 <= LANES <= 16:
    ap.error("DANKATTN_LANES must be between 0 and 16")
groups = {}
gids = itertools.count(1)

eng = EngineProc(
    [args.engine, args.pack, "serve", str(args.cap)],
    default_stops=STOPS,
    think_end=THINK_END,
    think_force=THINK_FORCE,
    idle_unload_s=args.idle_unload,
)


def group_of(body):
    g = body.get("start_group")
    if g is None:
        return None
    count, index = g["count"], g["index"]
    if type(count) is not int or type(index) is not int or not 2 <= count <= 16:
        raise ValueError("invalid group")
    key = str(g["id"])
    if key not in groups:
        if len(groups) > 1024:
            groups.pop(next(iter(groups)))
        groups[key] = next(gids)
    return groups[key], count, index


# Qwen4 templates take reasoning_effort in {xhigh, high, low, off} and fail on anything else; map the
# OpenAI top-level field onto that scale (an explicit chat_template_kwargs value wins)
QWEN4_EFFORT = "Supported efforts are xhigh, high, low and off" in template_src
# Qwen4 packs build prompts in token space with Qwen's reference encoder (server/qwen4_chat.py), so
# message text can't become a control token; DANKATTN_QWEN4_ENCODER=0 falls back to the Jinja template
QWEN4 = None
if QWEN4_EFFORT and os.environ.get("DANKATTN_QWEN4_ENCODER", "1") != "0":
    from qwen4_chat import EFFORT_ALIASES, Qwen4Prompt, draft_read
    from edit_memory import migration_draft
    import qwen4_tools
    QWEN4 = Qwen4Prompt(os.path.join(args.pack, "tokenizer.json"))
    EFFORT_QWEN4 = EFFORT_ALIASES
    # tool calls are delimited by these control tokens only (server/qwen4_tools.py)
    TOOL_MARKERS = {tok.token_to_id("<tool_call>"): qwen4_tools.CALL_OPEN,
                    tok.token_to_id("</tool_call>"): qwen4_tools.CALL_CLOSE}
    # constrained decoding (strict / required / named tool calls, JSON response formats): server/qwen4_grammar.py
    import qwen4_grammar
    from json_schema_dfa import JsonSchemaDFA, parse_response_format
    Q4VIEW = qwen4_grammar.TokView(QWEN4.tok.full, QWEN4.tok.plain)
    Q4MASKER = qwen4_grammar.Q4Masker(Q4VIEW)
else:
    EFFORT_QWEN4 = {"none": "off", "minimal": "off", "off": "off", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh"}

# Images: a pack with a vision tower (<pack>/vision, convert/pack_vision.py) on the Qwen4 encoder path.
# Text-only packs must never answer as if they saw an image.
VISION = QWEN4 is not None and os.path.exists(os.path.join(args.pack, "vision", "manifest.json")) and \
    os.environ.get("DANKATTN_VISION", "1") != "0"
if VISION:
    from vision_preproc import MAX_IMAGES, extract_image_specs, preprocess_images_qwen
    IMAGE_PAD_ID = tok.token_to_id("<|image_pad|>")
    VIDEO_PAD_ID = tok.token_to_id("<|video_pad|>")


def encode_with_vision(body):
    """Request body -> (prompt ids, starts inside thinking, vision_imgs or None).

    Expands <|image_pad|> runs using the exact normalized/reordered messages rendered by Qwen4ChatEncoder,
    so /v1/chat/completions, /tokenize, and /v1/messages/count_tokens all agree on token counts and order."""
    if not VISION:
        for m in body.get("messages", []):
            parts = m.get("content") if isinstance(m, dict) else None
            if isinstance(parts, list) and any(isinstance(p, dict) and (
                p.get("type") in ("image", "image_url", "video", "video_url")
                or any(k in p for k in ("image", "image_url", "video", "video_url"))
            ) for p in parts):
                raise BadRequest("this pack has no active vision tower; use a vision-enabled pack")
    if QWEN4 is None:
        prompt = render(body)
        return tok.encode(prompt, add_special_tokens=False).ids, prompt.rstrip().endswith("<think>"), None
    ids, thinking, norm_msgs = QWEN4.encode_with_messages(body, keep_vision=VISION)
    if not VISION:
        return ids, thinking, None
    if VIDEO_PAD_ID is not None and VIDEO_PAD_ID in ids:
        raise BadRequest("video input is not supported yet; pass still images instead")
    if IMAGE_PAD_ID not in ids:
        return ids, thinking, None
    try:
        specs = extract_image_specs(norm_msgs)
    except ValueError as e:
        raise BadRequest(str(e))
    if len(specs) > MAX_IMAGES:
        raise BadRequest(f"too many images ({len(specs)} > {MAX_IMAGES})")
    if ids.count(IMAGE_PAD_ID) != len(specs):
        raise BadRequest(f"image placeholder mismatch: encoder emitted {ids.count(IMAGE_PAD_ID)}, request had {len(specs)}")
    try:
        vision_imgs = preprocess_images_qwen(specs, allow_local_media=args.allow_local_media)
    except Exception as e:
        raise BadRequest(f"image preprocessing failed: {e}")
    out, k = [], 0
    for t in ids:
        if t == IMAGE_PAD_ID:
            vision_imgs[k]["tok_off"] = len(out)
            out.extend([IMAGE_PAD_ID] * vision_imgs[k]["n_tokens"])
            k += 1
        else:
            out.append(t)
    return out, thinking, vision_imgs


def encode(body):
    """Request body -> (prompt ids, whether generation starts inside a thinking block)."""
    ids, thinking, _ = encode_with_vision(body)
    return ids, thinking


def render(body):
    kw = safe_template_kwargs(body)
    if QWEN4_EFFORT and "reasoning_effort" not in kw and "enable_thinking" not in kw:
        e = body.get("reasoning_effort")
        if e is not None:
            if e not in EFFORT_QWEN4:
                raise BadRequest(f"reasoning_effort must be one of {sorted(EFFORT_QWEN4)}")
            kw["reasoning_effort"] = EFFORT_QWEN4[e]
    msgs = normalize_messages(body)
    eff_tools, _, _, _ = effective_tools(body)
    return template.render(messages=msgs, tools=eff_tools, add_generation_prompt=True, **kw)


TOOL_RE = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def parse_tools(text, enabled=True):
    calls = []
    if not enabled:
        return text.strip(), calls
    for m in TOOL_RE.finditer(text):
        a = {}
        for p in PARAM_RE.finditer(m.group(2)):
            v = p.group(2)
            try:
                a[p.group(1)] = json.loads(v)
            except Exception:
                a[p.group(1)] = v
        calls.append({"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
                      "function": {"name": m.group(1), "arguments": json.dumps(a, ensure_ascii=False)}})
    content = TOOL_RE.sub("", text).strip() if calls else text.strip()
    return content, calls


app = FastAPI()
install_security_middleware(app, allow_hosts=args.allow_host, api_key=args.api_key, max_body_mb=args.max_body_mb)
register_common_routes(
    app, eng, args.model_id, args.cap, lambda: max(LANES, 1), render, tok,
    extra_model_fields={"capabilities": {"synchronized_start": LANES > 1, "max_group": LANES, "vision": VISION, "parallel_2d": LANES >= 2,
                                           "infill": LANES >= 1, "max_choices": 16,
                                           "structured_outputs": QWEN4 is not None}},
    encode_fn=lambda body: encode(body)[0],
)
register_2d_routes(
    app, eng, tok, encode, lambda: next(gids), lambda: LANES, args.model_id,
    think_end=THINK_END, no_spec=args.no_spec,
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
        p = parse_chat_params(body, default_temp=1.0, default_top_p=0.95, default_top_k=20)
        max_new = p["max_new"]
        temp, top_p = p["temp"], p["top_p"]
        top_k = p["top_k"] if p["top_k"] > 0 else 64
        min_p, seed, tb = p["min_p"], p["seed"], p["thinking_budget"]
        top_lp, penalties = p["top_logprobs"], p["penalties"]
        stop_strs, stream_usage_mode = p["stop_strs"], p["stream_usage_mode"]
        tc_mode, tc_name, rf = p["tool_choice_mode"], p["tool_choice_name"], p["response_format"]
    except BadRequest as e:
        return bad_request(str(e))
    try:
        ids, thinking, vision_imgs = await asyncio.to_thread(encode_with_vision, body)
    except BadRequest as e:
        return bad_request(str(e))
    except jinja2.exceptions.TemplateError as e:
        return bad_request(f"chat template: {e}")
    eff_tools, use_tools, _, _ = effective_tools(body)
    spec = not args.no_spec
    budget = 0
    if thinking:
        if tb is not None:
            budget = tb
        elif not QWEN4_EFFORT and body.get("reasoning_effort") in EFFORT_BUDGET:
            budget = EFFORT_BUDGET[body["reasoning_effort"]]
        else:
            budget = args.thinking_budget
    rid, created = "chatcmpl-" + uuid.uuid4().hex[:16], int(time.time())
    loop = asyncio.get_running_loop()
    try:
        grp = group_of(body)
    except (TypeError, ValueError, KeyError, AttributeError):
        return bad_request("start_group must be {id, count, index} with integer count (2 to 16) and index")
    if grp and (p["n"] != 1 or not 0 <= grp[2] < grp[1]):
        return bad_request("start_group requires n=1 and 0 <= index < count")
    n_choices = p["n"]
    extra_stops = []
    for s in stop_strs:
        sids = tok.encode(s, add_special_tokens=False).ids
        if len(sids) == 1:
            extra_stops.append(sids[0])
    dfa = None
    if QWEN4 is not None:
        try:
            if use_tools and qwen4_grammar.wants_tool_grammar(body, eff_tools, tc_mode):
                dfa = qwen4_grammar.tool_grammar(body, eff_tools, tc_mode, tc_name)
            elif rf is not None:
                dfa = JsonSchemaDFA(rf.get("schema"))
        except (BadRequest, ValueError) as e:
            return bad_request(str(e))
        if dfa is not None:
            if tb and budget:
                return bad_request("explicit thinking_budget cannot force tokens inside a grammar")
            budget = 0  # forced closing tokens would bypass the grammar

    if grp and vision_imgs:
        return bad_request("start_group does not support images")
    pred_ids = await asyncio.to_thread(parse_prediction, body, tok)
    pred_ws = is_prediction_workset(body)
    if (QWEN4 is not None and spec and use_tools and grp is None
            and "prediction" not in body and "speculate_buffers" not in body
            and os.getenv("DANKATTN_TRANSFORM") == "1" and not vision_imgs and n_choices == 1
            and os.getenv("DANKATTN_BURST_EDIT", "1") != "0"
            and os.getenv("DANKATTN_LK", "1") != "0"):
        # Keep line numbers in the real prompt. Only the verifier's proposals
        # see this additional view, tokenized as data without control tokens.
        source = draft_read(body["messages"], eff_tools, max_new)
        if source:
            if os.getenv("DANKATTN_TRANSFORM_MEMORY") == "1":
                draft = await asyncio.to_thread(migration_draft, body["messages"], source, max_new)
                pred_ids = await asyncio.to_thread(draft.tokens, QWEN4.tok.tokenize_segment)
                if draft.state != "empty" and os.getenv("DANKATTN_EDIT_STATS") == "1":
                    print(f"EDIT_CONFIDENCE state={draft.state} hits={draft.hits} misses={draft.misses}",
                          file=sys.stderr, flush=True)
                    if draft.lines:
                        print(f"EDIT_MEMORY lines={draft.lines}", file=sys.stderr, flush=True)
            else:
                pred_ids = await asyncio.to_thread(QWEN4.tok.tokenize_segment, source)
    lanes = []
    cdrvs = []
    try:
        for i in range(n_choices):
            q: asyncio.Queue = asyncio.Queue()
            cdrv = ConstrainedDriver(eng, Q4VIEW, {}, tuple(eng.default_stops) + tuple(extra_stops), thinking, qwen4_grammar.THINK_END,
                                     allow_ff=(top_lp is None), masker=Q4MASKER, dfa=dfa) if dfa is not None else None

            def _make_track(q_ref, c_ref):
                def track(item):
                    if c_ref is not None:
                        if isinstance(item, tuple) and item and item[0] in ("spec_probe", "spec_accept"):
                            (c_ref.on_spec_probe if item[0] == "spec_probe" else c_ref.on_spec_accept)(item[1])
                            return
                        if isinstance(item, int):
                            c_ref.on_token(item)
                        elif isinstance(item, dict):
                            c_ref.close()
                    loop.call_soon_threadsafe(q_ref.put_nowait, item)
                return track

            cb = eng.metered(_make_track(q, cdrv))
            c_seed = (seed + i) & ((1 << 64) - 1)
            eid = await eng.submit_async(ids, max_new, spec, temp, top_p, top_k, c_seed, cb,
                                         group=grp, think_budget=budget, strict=(body.get("dankattn_strict", body.get("opus_strict")) is True),
                                         min_p=min_p, extra_stops=extra_stops, constrained=cdrv is not None, top_logprobs=top_lp, penalties=penalties,
                                         vision_imgs=vision_imgs, prediction=pred_ids, prediction_workset=pred_ws)
            if cdrv is not None:
                cdrvs.append(cdrv)
                cdrv.start(eid)
            if QWEN4 is not None:
                sp = Splitter(tok, thinking, "</think>", ("<|im_end|>", "<|endoftext|>"),
                              think_close_id=THINK_END, markers=TOOL_MARKERS if use_tools else None)
            else:
                sp = Splitter(tok, thinking, "</think>", ("<|im_end|>", "<|endoftext|>"))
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
    if QWEN4 is not None:
        return await run_chat_completion_n(
            request, body, eng, lanes,
            rid=rid, created=created, model_id=args.model_id, max_new=max_new, stop_strs=stop_strs,
            parse_tools_for_sp=lambda sp_i, truncated=False: qwen4_tools.parse_content(
                sp_i.content, eff_tools, enabled=use_tools, truncated=truncated),
            use_tools=use_tools, tool_start=qwen4_tools.CALL_OPEN, tool_strip_re=qwen4_tools.STRIP_RE,
            tool_lookback=0, stream_usage_mode=stream_usage_mode, tools_take_truncated=True,
        )
    return await run_chat_completion_n(
        request, body, eng, lanes,
        rid=rid, created=created, model_id=args.model_id, max_new=max_new,
        stop_strs=stop_strs, parse_tools_for_sp=lambda sp_i: parse_tools(sp_i.content, use_tools),
        use_tools=use_tools, tool_start="<tool_call>", tool_strip_re=TOOL_RE, tool_lookback=12,
        stream_usage_mode=stream_usage_mode,
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
