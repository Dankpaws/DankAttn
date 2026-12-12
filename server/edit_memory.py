"""Reconstruct one migration from the current tool transcript for drafting only.

No server-side session ID or cache. A request can only reuse text already
visible in its own prompt. A new user instruction ends the search.
"""
import json
from pathlib import PurePosixPath
import re
from typing import NamedTuple

from qwen4_chat import numbered_read

_TOKEN = re.compile(r"\w+|\s+|[^\w\s]")
_SUCCESS = ("File updated.", "File written successfully.", "Wrote file successfully.")


def _examples(messages, limit):
    """Yield completed read/write pairs newest first, within eight tool calls."""
    current = previous = content = None
    seen = set()
    paths = set()
    for end in range(len(messages), max(1, len(messages) - 16), -2):
        assistant, result = messages[end-2:end]
        if not isinstance(assistant, dict) or not isinstance(result, dict):
            return
        calls = assistant.get("tool_calls")
        if (assistant.get("role") != "assistant" or result.get("role") != "tool"
                or not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict)):
            return
        key = calls[0].get("id")
        fn = calls[0].get("function")
        if (not isinstance(key, str) or not key or key in seen or key != result.get("tool_call_id")
                or not isinstance(fn, dict)):
            return
        seen.add(key)
        name, args = fn.get("name"), fn.get("arguments")
        if isinstance(args, str):
            if len(args) > 2 * limit:
                return
            try:
                args = json.loads(args)
            except (ValueError, RecursionError):
                return
        if not isinstance(args, dict):
            return
        if current and name == "test" and result.get("content") == "Tests passed.":
            continue
        path = args.get("filePath")
        if not isinstance(path, str) or not path or len(path) > 4096:
            return
        if name == "read" and set(args) == {"filePath"}:
            text = result.get("content")
            if (not isinstance(text, str) or len(text) > limit
                    or "<content>\n1: " not in text.replace("\r\n", "\n")
                    or "</content>" not in text):
                return
            if path in paths:
                return
            paths.add(path)
            if current is None:
                current = path
            elif path == previous:
                before = numbered_read([result], limit=limit)
                if not before:
                    return
                yield before, content
                previous = content = None
            else:
                return
        elif (current and name == "write" and path != current
              and PurePosixPath(path).suffix == PurePosixPath(current).suffix):
            if previous is not None:
                if path != previous:
                    return
                continue  # The last successful full overwrite supersedes retries.
            content = args.get("content")
            if (result.get("content") not in _SUCCESS or not isinstance(content, str)
                    or not content or len(content) > limit):
                return
            previous = path
        else:
            return


def _tokens(line):
    if len(line) <= 1024:
        parts = _TOKEN.findall(line)
        if len(parts) <= 128:
            return parts


def _learn(old, new):
    # Infer a single line template. Varying identifiers and numbers must
    # be copied from unambiguous input positions in every example.
    if len(old) != len(new):
        return None
    examples = [(a, b) for a, b in zip(old, new) if a != b]
    if len(examples) < 3:
        return None
    inputs, outputs = [], []
    for a, b in examples:
        x, y = _tokens(a), _tokens(b)
        if (not x or not y or (inputs and (len(x) != len(inputs[0]) or len(y) != len(outputs[0])))):
            return None
        inputs.append(x)
        outputs.append(y)

    pattern, replacement = [], []
    captures = {}
    for i, column in enumerate(zip(*inputs)):
        values = set(column)
        if len(values) == 1:
            pattern.append(column[0])
        elif len(values) >= 3 and (all(v.isidentifier() for v in values) or all(v.isdecimal() for v in values)):
            if column in captures:
                return None
            captures[column] = i
            pattern.append(str.isdecimal if column[0].isdecimal() else str.isidentifier)
        else:
            return None
    if not captures or not any(isinstance(word, str) and word.isidentifier() for word in pattern):
        return None
    for column in zip(*outputs):
        if column in captures:
            replacement.append(captures[column])
        elif len(set(column)) == 1:
            replacement.append(column[0])
        else:
            return None
    if set(captures.values()) != {v for v in replacement if isinstance(v, int)}:
        return None

    def rewrite(line):
        parts = _tokens(line)
        if not parts or len(parts) != len(pattern):
            return line
        for part, expected in zip(parts, pattern):
            if callable(expected):
                if not expected(part):
                    return line
            elif part != expected:
                return line
        return "".join(parts[v] if isinstance(v, int) else v for v in replacement)

    # Reject exceptions in the training file, including untouched matches.
    if any(a == b and rewrite(a) != a for a, b in zip(old, new)):
        return None
    return rewrite


class Draft(NamedTuple):
    text: str
    lines: int
    state: str
    hits: int = 0
    misses: int = 0


def _feedback(rewrite, old, new):
    """Score only predicted changes. Unchanged boilerplate earns no credit."""
    hits = misses = 0
    for line, actual in zip(old, new):
        predicted = rewrite(line)
        if predicted != line:
            if predicted == actual:
                hits += 1
            else:
                misses += 1
    return hits, misses


def migration_draft(messages, source, budget):
    """Replay at most three files chronologically. No cross-request state."""
    limit = min(131072, 8 * budget)
    rewrite = None
    state = "empty"
    hits = misses = 0
    for before, after in reversed(list(_examples(messages, limit))):
        old = before.removesuffix("\n").split("\n")
        new = after.removesuffix("\n").split("\n")
        hits = misses = 0
        if rewrite and len(old) == len(new):
            hits, misses = _feedback(rewrite, old, new)
            # Require at least two correct changes and 80% agreement on
            # the latest file. A long winning streak cannot mask a reversal.
            if hits >= 2 and hits >= 4 * misses:
                state = "confirmed"
                continue
        # A conflicting write may suggest a replacement. Keep it on
        # probation until another file confirms it. Unrelated templates
        # with zero overlap can start independently.
        rewrite = _learn(old, new)
        state = "paused" if hits + misses else "seed" if rewrite else "empty"

    if not rewrite or state == "paused":
        return Draft(source, 0, state, hits, misses)

    lines, count, size = [], 0, 0
    for line in source.split("\n"):
        changed = rewrite(line)
        count += changed != line
        size += len(changed) + 1
        if size > limit + 1:
            return Draft(source, 0, "budget", hits, misses)
        lines.append(changed)
    if count < 2:
        return Draft(source, 0, "sparse", hits, misses)
    return Draft("\n".join(lines), count, state, hits, misses)
