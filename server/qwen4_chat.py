"""Qwen4 prompts built in token space with Qwen's reference encoder (server/qwen4_encoding.py).

Rendering a chat template to one string and tokenizing it lets any message text that spells a
control token (`<think>`, `</think>`, `<tool_call>`, `<|im_end|>`, ...) become that token: a user, a
web page or a tool result could close the reasoning block or forge a turn. Qwen's encoder emits
segments instead; only protocol scaffolding is tokenized with control tokens recognized, message
text never is. Token ids for ordinary conversations are the same as the Jinja path's.

SegmentTokenizer reproduces Qwen's tiktoken tokenizer with the pack's tokenizer.json: the stock
tokenizer for scaffolding, and the same tokenizer without its added tokens for data (checked
id-for-id against `Qwen4Tokenizer.tokenize_segment` on 3,003 fuzz strings, tests/test_qwen4_chat.py).
"""
from __future__ import annotations

from collections import OrderedDict
import json
import threading

from tokenizers import Tokenizer

from engine_frontend import (BadRequest, ModelOutputError, Splitter, effective_tools,
                             normalize_messages, safe_template_kwargs)
from qwen4_encoding import Qwen4ChatEncoder
from qwen4_tools import CALL_CLOSE, CALL_OPEN, ToolCallError

# OpenAI / Anthropic effort names onto Qwen4's four levels (as SGLang's Qwen4 cookbook maps them)
EFFORT_ALIASES = {
    "xhigh": "xhigh", "max": "xhigh", "ultra": "xhigh",
    "high": "high", "medium": "high",
    "low": "low", "minimal": "low",
    "off": "off", "none": "off",
}


class SegmentTokenizer:
    """`tokenize_segment(text, allow_special)` over a tokenizer.json, as Qwen4ChatEncoder needs."""

    def __init__(self, path: str, *, cache_max_entries: int = 4096, cache_max_chars: int = 2_000_000):
        with open(path, encoding="utf-8") as f:
            spec = json.load(f)
        self.full = Tokenizer.from_str(json.dumps(spec))
        # without its added tokens the tokenizer reads control-token spellings as ordinary text
        self.plain = Tokenizer.from_str(json.dumps(dict(spec, added_tokens=[])))
        self._cache: OrderedDict[tuple[bool, str], tuple[int, ...]] = OrderedDict()
        self._cache_chars = 0
        self._cache_max_entries = cache_max_entries
        self._cache_max_chars = cache_max_chars
        self._cache_lock = threading.Lock()

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not text:
            return []
        key = (allow_special, text)
        with self._cache_lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return list(hit)
        ids = tuple((self.full if allow_special else self.plain).encode(text, add_special_tokens=False).ids)
        if self._cache_max_entries > 0 and len(text) <= self._cache_max_chars:
            with self._cache_lock:
                if key in self._cache:
                    self._cache.move_to_end(key)
                else:
                    self._cache[key] = ids
                    self._cache_chars += len(text)
                    while len(self._cache) > self._cache_max_entries or self._cache_chars > self._cache_max_chars:
                        (_, old_text), _ = self._cache.popitem(last=False)
                        self._cache_chars -= len(old_text)
        return list(ids)

    def decode(self, token_ids, **kwargs) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        return self.full.decode(ids, skip_special_tokens=False)


def _effort(value, where: str):
    if value is None:
        return None
    if not isinstance(value, str) or value.lower() not in EFFORT_ALIASES:
        raise BadRequest(f"{where} must be one of {sorted(EFFORT_ALIASES)}")
    return EFFORT_ALIASES[value.lower()]


def _flag(value, where: str):
    if value is not None and not isinstance(value, bool):
        raise BadRequest(f"{where} must be true or false")
    return value


def thinking_controls(body: dict) -> tuple[bool | None, str | None, bool | None]:
    """(enable_thinking, reasoning_effort, preserve_thinking) for Qwen4ChatEncoder.encode.

    Sources, strongest first: chat_template_kwargs; top-level enable_thinking (the Anthropic
    adapter's), then an Anthropic-style `thinking: {type}`; top-level reasoning_effort. An effort in
    chat_template_kwargs is checked against the toggle and a contradiction is rejected; a top-level
    effort tier only applies when thinking was not turned off (as SGLang resolves them).
    """
    kw = safe_template_kwargs(body)
    enable = _flag(kw.get("enable_thinking"), "chat_template_kwargs.enable_thinking")
    if enable is None:
        enable = _flag(body.get("enable_thinking"), "enable_thinking")
    if enable is None:
        th = body.get("thinking")
        if th is not None:
            t = th.get("type") if isinstance(th, dict) else None
            if t not in ("enabled", "disabled", "adaptive"):
                raise BadRequest("thinking.type must be 'enabled', 'disabled' or 'adaptive'")
            enable = {"enabled": True, "disabled": False}.get(t)
    effort = _effort(kw.get("reasoning_effort"), "chat_template_kwargs.reasoning_effort")
    if effort is None and enable is not False:
        effort = _effort(body.get("reasoning_effort"), "reasoning_effort")
    preserve = _flag(kw.get("preserve_thinking"), "chat_template_kwargs.preserve_thinking")
    try:
        Qwen4ChatEncoder.normalize_thinking_controls(enable, effort)
    except ValueError:
        raise BadRequest(f"contradictory thinking settings: enable_thinking={enable}, reasoning_effort={effort!r}")
    return enable, effort, preserve


def prompt_tools(tools):
    """Tools as the model sees them. `strict` is a decoding option (qwen4_grammar reads it from the request), not
    part of the function signature, so it is left out of the prompt: a strict tool renders exactly like the same
    tool without it. The request's own tool dicts are not modified."""
    if not isinstance(tools, list):
        return tools

    def drop(d):
        return {k: v for k, v in d.items() if k != "strict"} if isinstance(d, dict) else d

    return [drop({**t, "function": drop(t["function"])}) if isinstance(t, dict) and "function" in t else drop(t)
            for t in tools]


class Qwen4Prompt:
    def __init__(self, tokenizer_json: str):
        self.tok = SegmentTokenizer(tokenizer_json)
        self.enc = Qwen4ChatEncoder(self.tok)

    def encode_with_messages(self, body: dict, keep_vision: bool = False) -> tuple[list[int], bool, list[dict]]:
        """Request body -> (prompt ids, starts inside thinking, normalized/reordered messages).

        The returned message list is the exact view rendered by Qwen4ChatEncoder (including tool-result
        reordering), so media extraction stays aligned with emitted <|image_pad|> placeholders."""
        enable, effort, preserve = thinking_controls(body)
        msgs = normalize_messages(body, keep_vision=keep_vision, object_arguments=True)
        tools = prompt_tools(effective_tools(body)[0])
        try:
            norm_msgs = self.enc.normalize_messages(msgs, preserve_thinking=preserve)
            segs = self.enc.encode(norm_msgs, tools, add_generation_prompt=True, enable_thinking=enable,
                                   reasoning_effort=effort, preserve_thinking=preserve)
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise BadRequest(f"messages: {e}")
        thinking = Qwen4ChatEncoder.normalize_thinking_controls(enable, effort) != "off"
        return self.enc.to_tokens(segs), thinking, norm_msgs

    def encode(self, body: dict, keep_vision: bool = False) -> tuple[list[int], bool]:
        """Request body -> (prompt ids, whether generation starts inside a thinking block).

        keep_vision: image parts render as <|vision_start|><|image_pad|><|vision_end|> (one pad per image,
        expanded by the caller to the image's token count); otherwise they are dropped, as before."""
        ids, thinking, _ = self.encode_with_messages(body, keep_vision=keep_vision)
        return ids, thinking


class Qwen4Reply(Splitter):
    """Only a real end token can trigger recovery. A quoted marker is ordinary text."""

    def __init__(self, tok, thinking, close_id, stops, markers):
        super().__init__(tok, thinking, "</think>", think_close_id=close_id, markers=markers)
        self.stops = stops
        self.eos = None
        self.first = None
        self.in_call = False

    def push(self, token):
        self.channel = None
        if token in self.stops:
            # The engine emits the terminal id but excludes it from its token count.
            self.eos = token
            return "", ""
        # Do not stream an unmatched closing marker before the EOF parser
        # can reject it. Inside reasoning both tool controls are just text.
        if not self.think and token in self.markers:
            if self.markers[token] == CALL_CLOSE and CALL_OPEN not in self.content:
                raise ToolCallError("malformed_tool_call", "the model closed a tool call it never opened")
        control = not self.think and token in self.markers
        returned = super().push(token)
        if control or self.in_call:
            self.channel = "tool"
        if control:
            self.in_call = self.markers[token] == CALL_OPEN
        return returned

    async def end(self, choice, stats, prompt, limit, submit, user_stops=()):
        """Keep one choice, its original prompt charge and its remaining allowance."""
        if self.first is not None:
            # The continuation's prompt includes earlier generation. Charge it once.
            stats = dict(stats, prompt=self.first["prompt"], reused=self.first["reused"],
                         answer_continuations=1)
            for key in ("generated", "prefill_ms", "wall_ms", "rounds", "accepted",
                        "burst_tokens", "burst_chunks", "burst_rollbacks", "resumed"):
                stats[key] = self.first.get(key, 0) + stats.get(key, 0)
        # The context cap can be lower than max_new used by Choice.finish.
        if stats["generated"] >= limit:
            return dict(stats, length=True)
        if (choice.stopped or self.eos is None or self.eos in user_stops or self.content.strip()
                or stats.get("length")):
            return stats
        if self.first is not None or submit is None:
            # A transient server error can trigger a client replay of the entire turn.
            raise ModelOutputError("empty_response", "Qwen4 ended without an answer or tool call. "
                                   "Try reducing reasoning_effort or setting a thinking_budget.", status=422)
        # Match Qwen4's tight <think>...</think> format. If the model already closed
        # and stopped, replaying that identical prefix can select the same stop.
        # In that case use the empty thinking block of a direct-answer request.
        spent = stats["generated"] + int(self.think)
        if spent >= limit:
            return dict(stats, length=True)
        if self.think:
            self.push(self.think_close_id)
            prefix = prompt + self.ids
        else:
            prefix = prompt + [self.think_close_id]
        self.first = dict(stats, generated=spent)
        self.eos = None
        choice.eid = await submit(prefix, limit - spent)
        return None
