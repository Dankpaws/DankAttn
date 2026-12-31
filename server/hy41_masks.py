"""Bounded, tokenizer-local caches for the Hy4.1 tool-call DFA."""
import hashlib
import json
from collections import OrderedDict
from functools import lru_cache
import re
import threading

from json_schema_dfa import JsonSchemaDFA, MaskIds, _STRING_SPECIAL
from tool_grammar import Hy4ToolGrammar


_HEAD = re.compile(r"[ \t\n\r]*([^ \t\n\r<]{0,4})")


# A single initial character is selective enough for large non-ASCII
# alphabets and keeps the index bounded on a multilingual vocabulary.
def _head(text, start=0):
    prefix = _HEAD.match(text, start)[1]
    return prefix if prefix[:1].isascii() else prefix[:1]


def _residual(text, close):
    # A value accepts any character until VAL_CLOSE. The literal contains
    # exactly one '<', so at most one nonempty prefix can still be pending.
    i = text.rfind("<", max(0, len(text) - len(close) + 1))
    if i >= 0 and close.startswith(text[i:]):
        return text[i:]
    return ""


class ToolMasks:
    def __init__(self, masker):
        self.source = masker
        self.fragments = masker.fragments
        self.lock = threading.Lock()
        self.states = OrderedDict()
        self.count = 0
        self.order = {k:i for i,k in enumerate(masker.by_first)}
        # Keep the original candidate ordering, including byte fallbacks.
        self.values = MaskIds(masker.size)
        self.values.extend(i for i in masker.fragments if masker.id_to_str[i])
        for group in masker.by_first.values():
            self.values.extend(i for i,_ in group)
        close = Hy4ToolGrammar.VAL_CLOSE
        self.embedded = tuple(i for i in self.values if close in masker.id_to_str[i])
        # Tool names and keys usually have a small set of eligible prefixes.
        # Index the first run of text up to a delimiter. Ranks preserve the
        # vocabulary's fragment-first order across buckets. The empty head
        # includes whitespace-only pieces and pieces that start a tag.
        self.heads = {}
        for rank, i in enumerate(self.values):
            head = _head(masker.id_to_str[i])
            self.heads.setdefault(head, []).append(rank)
        self.blanks = [rank for rank in self.heads.get("", ())
                       if not masker.id_to_str[self.values[rank]].strip(" \t\r\n")]

    def _indexed(self, dfa):
        phase = dfa._phase
        # In these four states only optional whitespace and '<' can start
        # a transition. Never use this test midway through a literal.
        if phase in ("outer_open", "call_or_end", "arg_or_close", "val_open") and not dfa._idx:
            candidates = self.heads.get("", ())
        elif phase in ("name", "key"):
            labels = dfa.tools if phase == "name" else dfa._allowed_keys()
            if not labels:
                return None
            # Before the next whitespace or '<', a legal token has to
            # continue one of the remaining labels. Crossing a delimiter
            # and every character beyond it still require the original DFA.
            prefixes = set()
            pos = len(dfa._buf)
            for label in labels:
                if not label.startswith(dfa._buf):
                    continue
                # A legal piece may stop within whitespace in a label,
                # begin a '<' inside it, or end a completed label.
                if pos == len(label) or label[pos] in " \t\r\n<":
                    prefixes.add("")
                head = _head(label, pos)
                for n in range(1, len(head)+1):
                    prefixes.add(head[:n])
            candidates = [r for s in prefixes for r in self.heads.get(s, ())]
            if not pos and phase == "name" and "" not in prefixes:
                candidates.extend(self.blanks)
            candidates.sort()
        else:
            return None
        ids = MaskIds(self.source.size)
        pieces = self.source.id_to_str
        for rank in candidates:
            i = self.values[rank]
            if dfa.accepts_token(pieces[i]):
                ids.append(i)
        return ids

    def _value(self, dfa):
        close = dfa.VAL_CLOSE
        pending = dfa._buf
        # Only pieces that can finish a delimiter and then leave value
        # mode need a transition. A fresh '<' can start anywhere.
        candidates = list(self.embedded)
        if pending:
            rest = close[len(pending):]
            candidates.extend(i for i,s in self.source.by_first.get(rest[0], ()) if s.startswith(rest))
            # This grammar consumes a fragment's decoded text. Like a
            # whole token, it can close a pending tag only at offset zero.
            candidates.extend(i for i in self.fragments if self.source.id_to_str[i].startswith(rest))
        drop = {i for i in candidates if not dfa.accepts_token(self.source.id_to_str[i])}
        if not drop:
            return self.values
        out = MaskIds(self.source.size)
        out.extend(i for i in self.values if i not in drop)
        return out

    def _narrow(self, dfa, eos):
        indexed = self._indexed(dfa)
        if indexed is not None:
            return indexed
        # Literal phases can start only with a character from a tag or
        # whitespace. Tool and argument names also permit arbitrary Unicode.
        if dfa._phase == "key" and not dfa._allowed_keys():
            return self.source.allowed_ids(dfa, eos)
        starts = set(" \t\n\r" + dfa.OUTER_OPEN + dfa.OUTER_CLOSE + dfa.CALL_OPEN + dfa.CALL_CLOSE +
                     dfa.KEY_OPEN + dfa.KEY_CLOSE + dfa.VAL_OPEN + dfa.VAL_CLOSE)
        if dfa._phase in ("name", "key"):
            names = dfa.tools if dfa._phase == "name" else dfa._allowed_keys()
            for name in names:
                if name.startswith(dfa._buf) and len(name) > len(dfa._buf):
                    starts.add(name[len(dfa._buf)])
        out = MaskIds(self.source.size)
        if dfa.is_complete():
            out.extend(eos)
            return out
        out.extend(i for i in self.fragments if dfa.accepts_token(self.source.id_to_str[i]))
        for ch in sorted(starts.intersection(self.order), key=self.order.__getitem__):
            if dfa.accepts_token(ch):
                for tid, s in self.source.by_first[ch]:
                    if len(s) == 1 or dfa.accepts_token(s):
                        out.append(tid)
        return out

    def allowed_ids(self, dfa, eos_ids=(), cache=None):
        if type(dfa) is not Hy4ToolGrammar or dfa._dead:
            return self.source.allowed_ids(dfa, eos_ids, cache)
        node = dfa.clone()
        if node._phase == "val":
            node._buf = _residual(node._buf, node.VAL_CLOSE)
        # DFA.cache_key is local to one request. Include all selected tools
        # and the EOS policy before sharing across independent drivers.
        scope = getattr(node.tools, "mask_scope", None)
        if scope is None:
            scope = hashlib.sha256(json.dumps(node.tools, sort_keys=True, separators=(",", ":")).encode()).digest()
        key = (scope, node.cache_key(), tuple(eos_ids))
        with self.lock:
            if key in self.states:
                self.states.move_to_end(key)
                return self.states[key]
        result = self._value(node) if node._phase == "val" else self._narrow(node, eos_ids)
        with self.lock:
            if key not in self.states:
                self.count += len(result)
                self.states[key] = result
                while len(self.states) > self.source.MAX_STATES or self.count > self.source.MAX_CACHED_IDS:
                    self.count -= len(self.states.popitem(last=False)[1])
            return self.states.get(key, result)


cached = lru_cache(maxsize=2)(ToolMasks)


class JsonMasks:
    """Skip impossible starts and reuse literal runs in open JSON strings."""
    def __init__(self, masker):
        self.source = masker
        self.fragments = masker.fragments
        self.lock = threading.Lock()
        self.states = OrderedDict()
        self.count = 0
        self.order = {k: i for i, k in enumerate(masker.by_first)}
        self.ascii = [ch for ch in self.order if ord(ch) < 128]
        # A split token can start outside a string only with an ASCII
        # character. Keep compound pieces that include the opening quote.
        self.syntax_fragments = {i:b for i,b in self.fragments.items() if b and b[0] < 128}
        self.white = {}
        self.after_number = {}
        for ch in " \t\r\n":
            trimmed = [(i,s.lstrip(" \t\r\n")) for i,s in masker.by_first.get(ch, ())]
            self.white[ch] = [(i,s) for i,s in trimmed if not s or s[0] in '"-0123456789tfn,:[]{}']
            self.after_number[ch] = [(i,s) for i,s in self.white[ch] if not s or s[0] in ",]}"]
        # Keep runs in the masker's original ID order. Only quotes,
        # escapes, controls and surrogates need a transition in a free
        # string. An escaped quote can occur inside a single BPE piece.
        self.runs = []
        safe = []
        for group in masker.by_first.values():
            for i, text in group:
                if _STRING_SPECIAL.search(text):
                    self.runs.append((safe, i, text))
                    safe = []
                else:
                    safe.append(i)
        self.tail = safe
        self.longest = max((len(s) for group in masker.by_first.values() for _,s in group), default=0)
        self.span = max(self.longest, max(map(len, self.fragments.values()), default=0))
        # Most pieces cannot change mode in a bounded free string. A
        # regular piece adds exactly its Python character count. Any
        # quote, escape, byte fragment or surrogate still goes to the DFA.
        self._by_length = lru_cache(maxsize=8)(self._by_length)

    def _by_length(self, room):
        pieces = self.source.id_to_str
        def trim(ids):
            return [tid for tid in ids if len(pieces[tid]) <= room]
        return [(trim(run),i,text) for run,i,text in self.runs], trim(self.tail)

    @staticmethod
    def _open(dfa):
        if dfa.plain_string():
            return True
        if dfa.mode != "string" or dfa.pending:
            return False
        if not dfa.str_is_key:
            return not dfa.cur_schema.keys() & {"const", "enum"}
        top = dfa.stack[-1]
        # Match _allowed_key_prefix on open keys. Duplicates and
        # individual property rules still matter on the closing quote.
        if len(top.seen_keys) >= top.schema.get("maxProperties", float("inf")):
            return False
        patterns = top.schema.get("patternProperties", {}).values()
        return (bool(dfa._allowed_types(dfa._graph.resolve(top.schema.get("additionalProperties", True)))) or
                any(dfa._allowed_types(dfa._graph.resolve(sch)) for sch in patterns))

    def _starts(self, dfa):
        if dfa.pending:
            # A complete UTF-8 string cannot supply the continuation
            # of a split character. Raw byte fragments are tried first.
            return ()
        if dfa.mode != "string":
            return self.ascii
        if dfa.str_is_key:
            schema = dfa.stack[-1].schema
            if schema.get("additionalProperties", True) is not False or schema.get("patternProperties"):
                return self.order
            values = schema.get("properties", {})
        elif "const" in dfa.cur_schema:
            values = (dfa.cur_schema["const"],)
        elif "enum" in dfa.cur_schema:
            values = dfa.cur_schema["enum"]
        else:
            return self.order
        prefix = dfa.str_buf
        if prefix and 0xD800 <= ord(prefix[-1]) <= 0xDBFF:
            return self.order
        starts = {'"', '\\'}
        for s in values:
            if isinstance(s, str) and len(s) > len(prefix) and s.startswith(prefix):
                starts.add(s[len(prefix)])
        return sorted(starts.intersection(self.order), key=self.order.__getitem__)

    def _scan(self, dfa, eos):
        out = MaskIds(self.source.size)
        if dfa.is_complete():
            out.extend(eos)
            if not dfa.can_extend():
                return out
        pieces = self.fragments if dfa.mode == "string" or dfa.pending else self.syntax_fragments
        out.extend(i for i, raw in pieces.items() if dfa.accepts_token(raw))
        if self._open(dfa):
            runs, tail = self.runs, self.tail
            if not dfa.str_is_key and "maxLength" in dfa.cur_schema:
                room = dfa.cur_schema["maxLength"] - len(dfa.str_buf)
                if room < self.longest:
                    runs, tail = self._by_length(room)
            for safe, i, text in runs:
                out.extend(safe)
                if dfa.accepts_token(text):
                    out.append(i)
            out.extend(tail)
            return out
        syntax = dfa.mode in ("value", "container")
        possible = {chr(i) for i in range(128) if dfa.accepts_token(chr(i))} if syntax else ()
        numeric = dfa.mode.startswith("num_")
        tail = None
        if numeric:
            # Validate the number once. Whitespace ends it, after which
            # only more whitespace or the parent delimiter can follow.
            tail = dfa.clone()
            if not tail.feed(" "):
                tail = None
        for ch in self._starts(dfa):
            if numeric and ch in self.after_number:
                if tail is not None:
                    out.extend(i for i, text in self.after_number[ch] if not text or tail.accepts_token(text))
                continue
            if not (ch in possible if syntax else dfa.accepts_token(ch)):
                continue
            if syntax and ch in self.white:
                for i, text in self.white[ch]:
                    if not text or (text[0] in possible and (len(text) == 1 or dfa.accepts_token(text))):
                        out.append(i)
                continue
            digits = numeric and dfa.mode not in ("num_sign", "num_zero") and ch in "0123456789"
            for i, text in self.source.by_first[ch]:
                if len(text) == 1 or (digits and text.isascii() and text.isdigit()) or dfa.accepts_token(text):
                    out.append(i)
        return out

    def _mask_key(self, dfa):
        # For a length-only string, one token adds at most span code
        # points (the byte count also bounds a fragment). A quote ends
        # this value, after which none of its text affects transitions.
        # Keep both distances to a reachable boundary. A low surrogate
        # following a high surrogate can consume zero additional space.
        if (dfa.mode != "string" or dfa.str_is_key or dfa.pending
                or not dfa.cur_schema.keys() & {"minLength", "maxLength"}
                or dfa.cur_schema.keys() - {"type", "minLength", "maxLength", "description", "title"}):
            return dfa.cache_key()
        size = len(dfa.str_buf)
        need = min(self.span + 1, max(0, dfa.cur_schema.get("minLength", 0) - size))
        room = min(self.span, dfa.cur_schema.get("maxLength", float("inf")) - size)
        high = bool(size and 0xD800 <= ord(dfa.str_buf[-1]) <= 0xDBFF)
        node = dfa.clone()
        node.str_buf = ""
        return ("length", node.cache_key(), need, room, high)

    def allowed_ids(self, dfa, eos_ids=(), cache=None):
        if type(dfa) is not JsonSchemaDFA or dfa.dead:
            return self.source.allowed_ids(dfa, eos_ids, cache)
        key = (self._mask_key(dfa), tuple(eos_ids))
        with self.lock:
            if key in self.states:
                self.states.move_to_end(key)
                return self.states[key]
        result = self._scan(dfa, eos_ids)
        with self.lock:
            if key not in self.states:
                self.count += len(result)
                self.states[key] = result
                while len(self.states) > self.source.MAX_STATES or self.count > self.source.MAX_CACHED_IDS:
                    self.count -= len(self.states.popitem(last=False)[1])
            return self.states.get(key, result)


json_cached = lru_cache(maxsize=2)(JsonMasks)
