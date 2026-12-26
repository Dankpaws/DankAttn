"""HTTP request JSON with exact number spelling and a portable nesting limit."""
import json
import re

import msgspec
import numpy as np

from json_schema_dfa import WireFloat

_MAX_DEPTH = 256
_SAMPLE = 512
_BLOCK = 128 * 1024
_DECODER = msgspec.json.Decoder(float_hook=WireFloat)
_NON_MARKERS = bytes(c for c in range(256) if c not in b'[]{}"')
_BRACKETS = bytes.maketrans(b"{}", b"[]")
_STRING = re.compile(rb'"[^"]*+"')
_SURROGATE = re.compile(r'[\ud800-\udfff]')

# For large, wide documents we only need an upper bound on the number
# of ancestors. An empty container can only be a leaf. Count a run of
# adjacent nonempty siblings once, at the first one. A sibling after an
# empty one must still count. Other whitespace, and brackets in strings,
# can only increase the bound. The full check below handles those cases.
_STARTS = (
    (b'[', re.compile(rb'\[(?!\])(?<![^\[]\],\[)(?<![^\[]\], \[)')),
    (b'{', re.compile(rb'{(?!})(?<![^{]},{)(?<![^{]}, {)')),
)


def _many_openers(data):
    budget = _MAX_DEPTH - 1  # reserve the leaf
    for opener, starts in _STARTS:
        # A handful of byte searches usually proves the entire request
        # shallow, even for a multi-megabyte string or token array.
        pos = -1
        for _ in range(8):
            pos = data.find(opener, pos + 1)
            if pos < 0:
                break
            if not budget:
                return True
            budget -= 1
        else:
            # Dense objects (e.g. tool definitions) are quicker to check
            # directly. Large arrays of messages benefit from skipping peers.
            if pos < _SAMPLE and starts.search(data, pos, _SAMPLE):
                return True
            for _ in starts.finditer(data, pos + 1):
                if not budget:
                    return True
                budget -= 1
    return False


def _few_containers(data):
    """Bound depth without extracting the strings in a block of text or code."""
    # Each nonempty object contributes at least one colon. Before a real
    # '[' only whitespace, ',', ':', or '[' are possible, all <= ord('[').
    # Reserve one level for a root '[' at byte zero and one for an empty
    # object at the leaf. Counting punctuation in strings is conservative.
    raw = np.frombuffer(data, dtype=np.uint8)
    objects = np.count_nonzero(raw == ord(':'))
    if objects > _MAX_DEPTH - 2:
        return False
    arrays = np.count_nonzero((raw[1:] == ord('[')) & (raw[:-1] <= ord('[')))
    return objects + arrays + 2 <= _MAX_DEPTH


def _without_strings(data):
    """Skip long escaped code blocks. Return None to use the general scanner."""
    # Work in bounded chunks. Include two preceding bytes so escapes at
    # chunk boundaries behave exactly like those in the middle. A run of
    # two or more backslashes before a quote needs the full parity check.
    view = np.frombuffer(data, dtype=np.uint8)
    offsets = []
    for start in range(0, len(data), _BLOCK):
        begin = max(0, start - 2)
        chunk = view[begin:start + _BLOCK]
        quotes = chunk == ord('"')
        escapes = chunk[:-1] == ord("\\")
        if np.any(quotes[2:] & escapes[1:] & escapes[:-1]):
            return None
        quotes[1:] &= ~escapes
        quotes[:start - begin] = False
        # Dense records are quicker to handle in bulk. Bound the auxiliary
        # lists independently of the request size.
        if np.count_nonzero(quotes) > len(chunk) // 48:
            return None
        offsets.extend((np.flatnonzero(quotes) + begin).tolist())
        if len(offsets) > 16384:
            return None
    if len(offsets) % 2:
        return None
    parts = []
    pos = 0
    for left, right in zip(offsets[::2], offsets[1::2]):
        parts.append(data[pos:left])
        pos = right + 1
    parts.append(data[pos:])
    return b''.join(parts)


def _markers(data, sparse):
    """Map containers to [] and ignore all string content. The decoder checks syntax."""
    if b'\\' in data:
        compact = _without_strings(data) if len(data) >= 32768 else None
        if compact is not None:
            return compact.translate(_BRACKETS, _NON_MARKERS)
        # Remove escaped backslashes in pairs before escaped quotes.
        if b'\\"' in data:
            data = data.replace(b'\\\\', b'').replace(b'\\"', b'')
    # Long quoted runs of code are cheaper to skip before extracting
    # markers. Limit the number of pieces if the rest is actually dense.
    if sparse:
        data = _STRING.sub(b'', data, count=8192)
    # Adjacent quotes in the remaining marker stream cancel.
    markers = data.translate(_BRACKETS, _NON_MARKERS).replace(b'""', b'')
    return _STRING.sub(b'', markers) if b'"' in markers else markers


def _too_deep(data):
    """Count even the values overwritten by later duplicate keys."""
    if len(data) <= 2 * _MAX_DEPTH:
        return False
    if len(data) <= 2048:
        if data.count(b'[') + data.count(b'{') <= _MAX_DEPTH:
            return False
    elif not _many_openers(data):
        return False

    sparse = data.count(b'"', 0, _SAMPLE) <= 16
    if sparse and len(data) <= _BLOCK and _few_containers(data):
        return False

    # Removing all leaves subtracts exactly one from the maximum depth.
    # Do this in bulk only while the stream shrinks geometrically. Switch
    # to one linear scan for deep inputs.
    markers = _markers(data, sparse)
    limit = _MAX_DEPTH
    while len(markers) > 2 * limit:
        inner = markers.replace(b'[]', b'')
        if 8 * len(inner) >= 7 * len(markers):
            break
        markers = inner
        limit -= 1
    else:
        return False
    depth = 0
    for char in markers:
        depth += 1 if char == ord("[") else -1
        if depth > limit:
            return True
    return False


def _invalid_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def _check_fallback_strings(value):
    # json.loads accepts lone UTF-16 surrogates in both keys and values.
    # The tokenizer and UTF-8 response encoder cannot represent those strings.
    if isinstance(value, str):
        if not value.isascii() and _SURROGATE.search(value):
            raise ValueError("unpaired surrogate in request")
    elif isinstance(value, list):
        for item in value:
            _check_fallback_strings(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_fallback_strings(key)
            _check_fallback_strings(item)


def decode_request(raw: bytes):
    """Decode a complete wire body, preserving the byte encodings accepted by json.loads."""
    encoding = json.detect_encoding(raw)
    data = raw if encoding == 'utf-8' else raw.decode(encoding, 'surrogatepass').encode('utf-8', 'surrogatepass')
    if _too_deep(data):
        raise ValueError("JSON request exceeds nesting limit")
    try:
        return _DECODER.decode(data)
    except msgspec.DecodeError:
        # Python can accept wider numbers. Match the fast path's Unicode
        # contract without walking the tree on ordinary requests.
        value = json.loads(raw, parse_float=WireFloat, parse_constant=_invalid_constant)
    _check_fallback_strings(value)
    return value
