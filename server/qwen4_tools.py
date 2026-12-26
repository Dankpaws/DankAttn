"""Qwen4 tool calls: delimited by control tokens, decoded against the tool's schema, failing closed.

Qwen4 writes a call as

    <tool_call>                      <- control token
    <function=NAME>
    <parameter=KEY>
    VALUE
    </parameter>
    </function>
    </tool_call>                     <- control token

The Splitter replaces the two control tokens with CALL_OPEN / CALL_CLOSE (Unicode noncharacters) in
the content stream, so only real control tokens delimit a call: the model quoting `<tool_call>` in
prose or inside a parameter value stays text.

- Values are decoded with the parameter's JSON Schema in view (from Qwen's own SGLang detector,
  qwen4_detector.py in Qwen/Qwen4-35B-A3B, Apache-2.0): a `string` parameter keeps its text
  verbatim ("123" and "null" stay strings); a value that doesn't parse to its declared type is
  returned as the raw string.
- CRLF line ends are accepted. A missing or misspelled `</parameter>` line (`</parameter1>`) is
  repaired when the next `<parameter=` or `</function>` makes the value's end unambiguous.
- A call that can't be read never reaches the client as text: if generation was cut by max_tokens
  the reply keeps the content before it (finish_reason "length"); if the model ended the turn
  itself, ToolCallError (`incomplete_tool_call` / `malformed_tool_call`) so clients can retry
  instead of taking a turn with no call as finished.
"""
from __future__ import annotations

import json
import re
import sys
import uuid
from decimal import Decimal
from typing import Any

from json_schema_dfa import _resolve_ref, exact_dumps, schema_validator
from referencing.exceptions import Unresolvable

from engine_frontend import BadRequest, ToolCallError

CALL_OPEN, CALL_CLOSE = "﷐", "﷑"
OPEN_TEXT, CLOSE_TEXT = "<tool_call>", "</tool_call>"

_FUNC_RE = re.compile(r"\s*<function=(?P<name>[^>\n]*)>\r?\n(?P<body>.*?)(?:\r?\n)?</function>\s*\Z", re.S)
_PARAM_OPEN_RE = re.compile(r"<parameter=(?P<key>[^>\n]*)>\r?\n")
_PARAM_EMPTY_CLOSE_RE = re.compile(r"</parameter[0-9]*>(?:\r?\n|\Z)")
_PARAM_CLOSE_RE = re.compile(r"\r?\n</parameter[0-9]*>(?:\r?\n|\Z)")
_PARAM_NEXT_RE = re.compile(r"\r?\n(?=<parameter=)|\Z")
# complete calls, and (for streamed content) a trailing call that never closed
STRIP_RE = re.compile(re.escape(CALL_OPEN) + r".*?(?:" + re.escape(CALL_CLOSE) + r"|\Z)", re.S)


def _parameter_schema(schema, root):
    """Resolve the same local type information for masking and delivery."""
    if not isinstance(schema, dict):
        return {}
    if "$ref" in schema or "allOf" in schema or "anyOf" in schema or "oneOf" in schema:
        return _resolve_ref(schema, root)
    return schema


def _schema_type(schema: Any) -> str | None:
    if not isinstance(schema, dict):
        return None
    direct = schema.get("type")
    if isinstance(direct, str):
        return direct.lower()
    if isinstance(direct, list):
        return next((str(item).lower() for item in direct if item != "null"), "null")
    for union_key in ("anyOf", "oneOf"):
        choices = schema.get(union_key)
        if isinstance(choices, list):
            types = [_schema_type(choice) for choice in choices]
            return next((item for item in types if item and item != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    if isinstance(schema.get("enum"), list):
        values = [item for item in schema["enum"] if item is not None]
        if not values:
            return "null"
        if all(isinstance(item, str) for item in values):
            return "string"
        if all(isinstance(item, bool) for item in values):
            return "boolean"
        if all(isinstance(item, int) and not isinstance(item, bool) for item in values):
            return "integer"
        if all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in values):
            return "number"
    return None


def decode_value(raw: str, schema: Any = None) -> Any:
    # A string const is a raw tool value even without an explicit type.
    if isinstance(schema, dict) and isinstance(schema.get("const"), str):
        return raw
    kind = _schema_type(schema)
    if kind == "string":
        # Nullable raw strings reserve bare null for absence and "null" for literal text.
        # A string-only enum can further narrow an otherwise nullable type.
        if raw.strip() in ("null", '"null"') and ("enum" not in schema or None in schema["enum"]):
            types = schema.get("type")
            nullable = isinstance(types, list) and "null" in types
            if types is None:
                nullable = None in schema.get("enum", ()) or any(
                    _schema_type(v) == "null" for k in ("anyOf", "oneOf") for v in schema.get(k, ()))
            if nullable:
                return None if raw.strip() == "null" else "null"
        return raw
    if kind == "boolean" and raw.strip() in ("True", "False"):  # Python spelling, which Qwen4 often writes
        return raw.strip() == "True"
    try:
        value = json.loads(raw, parse_float=Decimal)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw
    if value is None and isinstance(schema, dict):
        types = schema.get("type")
        if isinstance(types, list) and "null" in types:
            return None
        if any(_schema_type(option) == "null" for key in ("oneOf", "anyOf")
               for option in schema.get(key, [])):
            return None
    if kind == "integer":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, Decimal) and value == value.to_integral_value():
            # Never expand a compact exponent beyond the JSON encoder's integer limit.
            limit = sys.get_int_max_str_digits() or sys.int_info.default_max_str_digits
            return int(value) if value.adjusted() < limit else value
        return raw
    if kind == "number":
        return value if isinstance(value, (int, Decimal)) and not isinstance(value, bool) else raw
    if kind == "boolean":
        return value if isinstance(value, bool) else raw
    if kind == "object":
        return value if isinstance(value, dict) else raw
    if kind == "array":
        return value if isinstance(value, list) else raw
    if kind == "null":
        return None if value is None else raw
    return value


def validators_for(tools, *, strict_only: bool = False):
    """Prepare the HTTP response checks. Never retrieve a client-supplied remote reference.

    When strict_only is True, every declared tool name is still registered (so unknown function
    names fail closed), while JSON-Schema argument rejection is enforced only for strict tools;
    non-strict calls pass valid JSON arguments to the client so it can return a tool error and
    let the model self-correct instead of triggering blind provider retries.
    """
    validators = {}
    for tool in tools or []:
        fn = tool.get("function", tool) if isinstance(tool, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"].strip():
            raise BadRequest("every tool needs a function name")
        if fn["name"] in validators:
            raise BadRequest(f"duplicate tool name {fn['name']!r}")
        schema = fn.get("parameters", {})
        if not isinstance(schema, dict):
            raise BadRequest("function parameters must be a JSON schema object")
        try:
            validator = schema_validator(schema)
        except (ValueError, TypeError, RecursionError) as exc:
            raise BadRequest(f"invalid parameters schema for {fn['name']!r}") from exc
        if strict_only and fn.get("strict") is not True:
            validators[fn["name"]] = None
        else:
            validators[fn["name"]] = validator
    return validators


def _parameters(name: str, tools) -> dict:
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        if fn.get("name") == name:
            params = fn.get("parameters")
            return params if isinstance(params, dict) else {}
    return {}


def _parse_params(body: str) -> list[tuple[str, str]] | None:
    """`<parameter=K>\\nV\\n</parameter>` blocks -> [(K, V)]; None if anything else is in the body."""
    out, pos, n = [], 0, len(body)
    while True:
        while pos < n and body[pos] in "\r\n":
            pos += 1
        if pos >= n:
            return out
        m = _PARAM_OPEN_RE.match(body, pos)
        if m is None:
            return None
        start = m.end()
        empty_close = _PARAM_EMPTY_CLOSE_RE.match(body, start)
        if empty_close is not None:
            out.append((m.group("key").strip(), ""))
            pos = empty_close.end()
            continue
        if body.startswith("<parameter=", start):
            out.append((m.group("key").strip(), ""))
            pos = start
            continue
        close = _PARAM_CLOSE_RE.search(body, start)
        nxt = _PARAM_NEXT_RE.search(body, start)
        # the value ends at its close tag, unless another parameter starts first (a missing close)
        if close is not None and close.start() <= nxt.start():
            out.append((m.group("key").strip(), body[start:close.start()]))
            pos = close.end()
        else:
            out.append((m.group("key").strip(), body[start:nxt.start()]))
            pos = nxt.end()


def parse_call(inner: str, tools, validators=None) -> dict:
    m = _FUNC_RE.match(inner)
    if m is None or not m.group("name").strip():
        raise ToolCallError("malformed_tool_call", "the model wrote a tool call without a readable <function=NAME> block")
    name = m.group("name").strip()
    params = _parse_params(m.group("body"))
    if params is None:
        raise ToolCallError("malformed_tool_call", f"tool call {name!r} has text outside its <parameter> blocks")
    root = _parameters(name, tools)
    schemas = root.get("properties")
    if not isinstance(schemas, dict):
        schemas = {}
    if any(not k for k, _ in params) or len({k for k, _ in params}) != len(params):
        raise ToolCallError("malformed_tool_call", "empty or duplicate parameter name")
    try:
        args = {k: decode_value(v, _parameter_schema(schemas.get(k), root)) for k, v in params}
        arguments = exact_dumps(args, separators=(", ", ": "))
        arguments.encode("utf-8")  # reject lone surrogates from nested JSON
        if validators is not None:
            if name not in validators:
                raise ToolCallError("malformed_tool_call", f"unknown function {name!r}")
            validator = validators[name]
            if validator is not None and not validator.is_valid(args):
                raise ToolCallError("invalid_tool_arguments", f"arguments do not match the schema for {name!r}")
    except (ValueError, ArithmeticError, RecursionError, Unresolvable) as exc:
        raise ToolCallError("invalid_tool_arguments", f"invalid arguments for {name!r}") from exc
    return {"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
            "function": {"name": name, "arguments": arguments}}


def as_text(text: str) -> str:
    """Content with the call markers spelled out again (tools disabled for the request)."""
    return text.replace(CALL_OPEN, OPEN_TEXT).replace(CALL_CLOSE, CLOSE_TEXT)


def parse_content(text: str, tools, *, enabled: bool = True, truncated: bool = False,
                  validators=None) -> tuple[str, list]:
    """Assistant content (with call markers) -> (content without calls, tool_calls)."""
    if not enabled or CALL_OPEN not in text and CALL_CLOSE not in text:
        # Ordinary content is already emitted verbatim over SSE. Indentation
        # and trailing newlines are part of the generated text.
        return as_text(text), []
    calls, parts, pos = [], [], 0
    while True:
        i = text.find(CALL_OPEN, pos)
        stray = text.find(CALL_CLOSE, pos)
        if stray != -1 and (i == -1 or stray < i):
            raise ToolCallError("malformed_tool_call", "the model closed a tool call it never opened")
        if i == -1:
            parts.append(text[pos:])
            break
        parts.append(text[pos:i])
        j = text.find(CALL_CLOSE, i + 1)
        if j == -1:
            if truncated:  # cut by max_tokens: keep what came before it, finish_reason stays "length"
                break
            raise ToolCallError("incomplete_tool_call", "the model ended its turn inside an unfinished tool call")
        if CALL_OPEN in text[i + 1:j]:
            raise ToolCallError("malformed_tool_call", "the model opened a tool call inside another")
        calls.append(parse_call(text[i + 1:j], tools, validators))
        pos = j + 1
    # SSE has already sent the prose preceding the first call verbatim.
    return "".join(parts), calls
