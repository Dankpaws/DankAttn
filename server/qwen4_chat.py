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

import json

from tokenizers import Tokenizer

from engine_frontend import BadRequest, effective_tools, normalize_messages, safe_template_kwargs
from qwen4_encoding import Qwen4ChatEncoder

# OpenAI / Anthropic effort names onto Qwen4's four levels (as SGLang's Qwen4 cookbook maps them)
EFFORT_ALIASES = {
    "xhigh": "xhigh", "max": "xhigh", "ultra": "xhigh",
    "high": "high", "medium": "high",
    "low": "low", "minimal": "low",
    "off": "off", "none": "off",
}


class SegmentTokenizer:
    """`tokenize_segment(text, allow_special)` over a tokenizer.json, as Qwen4ChatEncoder needs."""

    def __init__(self, path: str):
        with open(path, encoding="utf-8") as f:
            spec = json.load(f)
        self.full = Tokenizer.from_str(json.dumps(spec))
        # without its added tokens the tokenizer reads control-token spellings as ordinary text
        self.plain = Tokenizer.from_str(json.dumps(dict(spec, added_tokens=[])))

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        return (self.full if allow_special else self.plain).encode(text, add_special_tokens=False).ids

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


class Qwen4Prompt:
    def __init__(self, tokenizer_json: str):
        self.tok = SegmentTokenizer(tokenizer_json)
        self.enc = Qwen4ChatEncoder(self.tok)

    def encode_with_messages(self, body: dict, keep_vision: bool = False) -> tuple[list[int], bool, list[dict]]:
        """Request body -> (prompt ids, starts inside thinking, normalized/reordered messages).

        The returned message list is the exact view rendered by Qwen4ChatEncoder (including tool-result
        reordering), so media extraction stays aligned with emitted <|image_pad|> placeholders."""
        enable, effort, preserve = thinking_controls(body)
        msgs = normalize_messages(body, keep_vision=keep_vision)
        tools, _, _, _ = effective_tools(body)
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


def draft_read(messages, tools, budget):
    """Skip building a second token index for small or local edits.

    Bound work before splitting the read. Eight characters per output token
    allows slack for dense source and the line numbers in a tool response.
    """
    if budget < 96:
        return None
    fields = [_tool_fields(t) for t in tools or ()]
    # A read or test tool can accompany a local edit. Give a whole-file
    # writer precedence when the same request offers both kinds of edit.
    if any({"oldString", "newString"} <= f for f in fields) and not any("content" in f for f in fields):
        return None
    return numbered_read(messages, limit=min(131072, 8 * budget))


def _tool_fields(tool):
    fn = tool.get("function") if isinstance(tool, dict) else None
    params = fn.get("parameters") if isinstance(fn, dict) else None
    props = params.get("properties") if isinstance(params, dict) else None
    return props.keys() if isinstance(props, dict) else frozenset()


def numbered_read(messages, *, limit=131072):
    """Recover a draft-only copy of a recent OpenCode read result."""
    for msg in reversed(messages[-4:]):
        if not isinstance(msg, dict) or msg.get("role") != "tool":
            break
        text = msg.get("content")
        if not isinstance(text, str) or len(text) > limit:
            continue
        _, tag, block = text.replace("\r\n", "\n").partition("<content>\n")
        if not tag:
            continue
        lines = []
        expected = None
        for line in block.split("\n", 2048)[:2048]:
            number, sep, code = line.partition(": ")
            if not sep or len(number) > 8 or not number.isascii() or not number.isdecimal():
                break
            if expected is not None and int(number) != expected:
                lines.clear()
                break
            lines.append(code)
            expected = int(number) + 1
        if len(lines) >= 4:
            return "\n".join(lines) + "\n"
    return None
