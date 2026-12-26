"""Generalized constrained tool-call DFAs for non-Qwen4 DankAttn servers (Hy4 and ERNIE-5.5).

Implements the exact JsonSchemaDFA / VocabMasker interface (`cache_key`, `clone`, `feed`,
`is_complete`, `accepts_token`, `forced_prefix`) so `engine_frontend.ConstrainedDriver`
drives strict / required / named tool calls with zero engine-side changes.
"""
from __future__ import annotations

from types import MappingProxyType

from json_schema_dfa import JsonSchemaDFA, _freeze, _init_grammar, _json_program


def wants_tool_grammar(eff_tools: list[dict] | None, tc_mode: str) -> bool:
    """True when tool_choice requires a tool call ('required', 'named', or 'function')."""
    if not eff_tools or tc_mode not in ("required", "named", "function"):
        return False
    return True


def _selected_tools(eff_tools: list[dict], tc_mode: str, tc_name: str | None) -> list[dict]:
    if tc_mode in ("named", "function") and tc_name:
        picked = [t for t in eff_tools if (t.get("function") or {}).get("name") == tc_name]
        if not picked:
            raise ValueError(f"tool_choice names unknown tool {tc_name!r}")
        return picked
    return list(eff_tools)


def _tool_call_json_schema(tools: list[dict]) -> dict:
    """Build a JSON schema for {"name": <tool_name>, "arguments": <params_schema>}."""
    variants = []
    for t in tools:
        fn = t.get("function") or {}
        name = fn.get("name") or ""
        params = fn.get("parameters") or {"type": "object"}
        variants.append({
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": [name]},
                "arguments": params,
            },
            "required": ["name", "arguments"],
            "additionalProperties": False,
        })
    if len(variants) == 1:
        return variants[0]
    return {"anyOf": variants}


def _wrapped_program(cached, open_tag, close_tag, schema, tools):
    if tools is not None:
        schema = _tool_call_json_schema(tools)
        if cached:
            schema = _freeze(schema)
    return schema, _json_program(True, schema) if cached else None


class WrappedJsonToolGrammar:
    """DFA enforcing `<open><json_tool_call><close>` (one or more calls) for JSON-envelope models (ERNIE-5.5)."""

    def __init__(self, open_tag: str, close_tag: str, schema: dict | None, *, _tools=None,
                 _phase: str = "open", _idx: int = 0, _dfa: JsonSchemaDFA | None = None,
                 _calls: int = 0, _dead: bool = False):
        self.open_tag = open_tag
        self.close_tag = close_tag
        self.schema, self._program = _init_grammar(
            self, "wrapped", (open_tag, close_tag, schema, _tools), _wrapped_program)
        self._phase = _phase      # "open" | "json" | "close" | "between"
        self._idx = _idx
        self._dfa = _dfa
        self._calls = _calls
        self._dead = _dead

    def clone(self) -> "WrappedJsonToolGrammar":
        c = WrappedJsonToolGrammar.__new__(WrappedJsonToolGrammar)
        c.__dict__.update(self.__dict__)
        c._dfa = self._dfa.clone() if self._dfa is not None else None
        return c

    def cache_key(self) -> tuple:
        if self._dead:
            return ("wtool_dead",)
        if self._phase == "json" and self._dfa is not None:
            return ("wtool_json", self._calls, self._dfa.cache_key())
        return ("wtool", self._phase, self._idx, self._calls)

    def is_complete(self) -> bool:
        return (not self._dead) and self._phase == "between" and self._calls >= 1

    def feed_char(self, ch: str) -> bool:
        if self._dead:
            return False
        if self._phase == "between":
            if ch in (" ", "\n", "\r", "\t"):
                return True
            if self.open_tag and ch == self.open_tag[0]:
                self._phase = "open"
                self._idx = 1
                if self._idx >= len(self.open_tag):
                    self._phase = "json"
                    self._idx = 0
                    self._dfa = JsonSchemaDFA(_embedded=self._program or _json_program(False, self.schema))
                return True
            self._dead = True
            return False
        if self._phase == "open":
            if self._idx == 0 and ch in (" ", "\n", "\r", "\t"):
                return True
            if self._idx < len(self.open_tag) and ch == self.open_tag[self._idx]:
                self._idx += 1
                if self._idx >= len(self.open_tag):
                    self._phase = "json"
                    self._idx = 0
                    self._dfa = JsonSchemaDFA(_embedded=self._program or _json_program(False, self.schema))
                return True
            self._dead = True
            return False
        if self._phase == "json":
            assert self._dfa is not None
            was_complete = self._dfa.is_complete()
            if was_complete:
                if ch in (" ", "\n", "\r", "\t"):
                    return True
                if self.close_tag and ch == self.close_tag[0]:
                    self._dfa = None
                    self._phase = "close"
                    self._idx = 1
                    if self._idx >= len(self.close_tag):
                        self._calls += 1
                        self._phase = "between"
                        self._idx = 0
                    return True
            if self._dfa.feed_char(ch):
                return True
            self._dead = True
            return False
        if self._phase == "close":
            if self._idx < len(self.close_tag) and ch == self.close_tag[self._idx]:
                self._idx += 1
                if self._idx >= len(self.close_tag):
                    self._calls += 1
                    self._phase = "between"
                    self._idx = 0
                return True
            self._dead = True
            return False
        self._dead = True
        return False

    def feed(self, text: str) -> bool:
        for ch in text:
            if not self.feed_char(ch):
                return False
        return True

    def accepts_token(self, tok_str: str) -> bool:
        if not tok_str or self._dead:
            return False
        return self.clone().feed(tok_str)

    def forced_prefix(self, max_chars: int = 128) -> str:
        if self._dead:
            return ""
        if self._phase == "open" and self._idx > 0:
            return self.open_tag[self._idx:self._idx + max_chars]
        if self._phase == "open" and self._idx == 0 and self._calls == 0:
            return self.open_tag[:max_chars]
        if self._phase == "json" and self._dfa is not None:
            if self._dfa.is_complete():
                return self.close_tag[:max_chars]
            return self._dfa.forced_prefix(max_chars)
        if self._phase == "close":
            return self.close_tag[self._idx:self._idx + max_chars]
        return ""


def _hy4_program(cached, tools):
    schemas = {
        (t.get("function") or {}).get("name", ""): (t.get("function") or {}).get("parameters") or {}
        for t in tools
        if (t.get("function") or {}).get("name")
    }
    if not cached:
        return schemas, None
    rules = {}
    for name, schema in schemas.items():
        props = schema.get("properties")
        keys = frozenset(props) if isinstance(props, dict) else frozenset()
        rules[name] = keys, frozenset(schema.get("required") or ())
    return _freeze(schemas), MappingProxyType(rules)


class Hy4ToolGrammar:
    """DFA enforcing Hy4's XML tool-call envelope:
      <tool_calls:opensource>
        (<tool_call:opensource>NAME(<arg_key:opensource>KEY</arg_key:opensource><arg_value:opensource>VAL</arg_value:opensource>)*</tool_call:opensource>)+
      </tool_calls:opensource>
    """

    OUTER_OPEN = "<tool_calls:opensource>"
    OUTER_CLOSE = "</tool_calls:opensource>"
    CALL_OPEN = "<tool_call:opensource>"
    CALL_CLOSE = "</tool_call:opensource>"
    KEY_OPEN = "<arg_key:opensource>"
    KEY_CLOSE = "</arg_key:opensource>"
    VAL_OPEN = "<arg_value:opensource>"
    VAL_CLOSE = "</arg_value:opensource>"

    def __init__(self, tools: list[dict], *, _phase: str = "outer_open", _idx: int = 0,
                 _buf: str = "", _tool: str = "", _key: str = "", _seen: frozenset[str] = frozenset(),
                 _calls: int = 0, _dead: bool = False):
        self.tools, self._rules = _init_grammar(self, "hy4", (tools,), _hy4_program)
        self._phase = _phase
        self._idx = _idx
        self._buf = _buf
        self._tool = _tool
        self._key = _key
        self._seen = _seen
        self._calls = _calls
        self._dead = _dead

    def clone(self) -> "Hy4ToolGrammar":
        c = Hy4ToolGrammar.__new__(Hy4ToolGrammar)
        c.__dict__.update(self.__dict__)
        return c

    def _val_close_prefix_len(self) -> int:
        """Length of the longest suffix of _buf that is a proper prefix of VAL_CLOSE (0..len(VAL_CLOSE)-1)."""
        vc = self.VAL_CLOSE
        lim = min(len(self._buf), len(vc) - 1)
        for k in range(lim, 0, -1):
            if self._buf.endswith(vc[:k]):
                return k
        return 0

    def cache_key(self) -> tuple:
        if self._dead:
            return ("h4tool_dead",)
        buf_key = self._val_close_prefix_len() if self._phase == "val" else self._buf
        return ("h4tool", self._phase, self._idx, buf_key, self._tool, self._key, self._seen, self._calls)

    def is_complete(self) -> bool:
        return (not self._dead) and self._phase == "done" and self._calls >= 1

    def _allowed_keys(self) -> set[str] | frozenset[str]:
        if self._rules is not None:
            return self._rules[self._tool][0] - self._seen
        props = (self.tools.get(self._tool) or {}).get("properties")
        if isinstance(props, dict) and props:
            return set(props.keys()) - set(self._seen)
        return set()

    def _missing_required(self) -> set[str] | frozenset[str]:
        if self._rules is not None:
            return self._rules[self._tool][1] - self._seen
        req = (self.tools.get(self._tool) or {}).get("required") or []
        return set(req) - set(self._seen)

    def _match_lit(self, lit: str, ch: str, next_phase: str) -> bool:
        if self._idx < len(lit) and ch == lit[self._idx]:
            self._idx += 1
            if self._idx >= len(lit):
                self._phase = next_phase
                self._idx = 0
                self._buf = ""
            return True
        self._dead = True
        return False

    def feed_char(self, ch: str) -> bool:
        if self._dead:
            return False
        if self._phase == "outer_open":
            if self._idx == 0 and ch in (" ", "\n", "\r", "\t"):
                return True
            return self._match_lit(self.OUTER_OPEN, ch, "call_or_end")
        if self._phase == "call_or_end":
            if self._idx == 0 and ch in (" ", "\n", "\r", "\t"):
                return True
            if self._idx == 0:
                if ch == self.CALL_OPEN[0]:
                    self._phase = "call_open"
                    self._idx = 1
                    return True
                self._dead = True
                return False
            self._dead = True
            return False
        if self._phase == "call_open":
            if self._idx == 1 and self._calls >= 1 and ch == self.OUTER_CLOSE[1]:
                self._phase = "outer_close"
                self._idx = 2
                return True
            return self._match_lit(self.CALL_OPEN, ch, "name")
        if self._phase == "outer_close":
            return self._match_lit(self.OUTER_CLOSE, ch, "done")
        if self._phase == "done":
            if ch in (" ", "\n", "\r", "\t"):
                return True
            self._dead = True
            return False
        if self._phase == "name":
            if not self._buf and ch in (" ", "\n", "\r", "\t"):
                return True
            if self._buf in self.tools and ch in (" ", "\n", "\r", "\t", "<"):
                self._tool = self._buf
                self._seen = frozenset()
                self._buf = ""
                if ch == "<":
                    self._phase = "after_name_lt"
                    self._idx = 1
                else:
                    self._phase = "arg_or_close"
                    self._idx = 0
                return True
            cand = self._buf + ch
            if any(n.startswith(cand) for n in self.tools):
                self._buf = cand
                return True
            self._dead = True
            return False
        if self._phase == "arg_or_close":
            if ch in (" ", "\n", "\r", "\t"):
                return True
            if ch == "<":
                self._phase = "after_name_lt"
                self._idx = 1
                return True
            self._dead = True
            return False
        if self._phase == "after_name_lt":
            if ch == self.KEY_OPEN[1]:
                self._phase = "key_open"
                self._idx = 2
                return True
            if ch == self.CALL_CLOSE[1] and not self._missing_required():
                self._phase = "call_close"
                self._idx = 2
                return True
            self._dead = True
            return False
        if self._phase == "key_open":
            return self._match_lit(self.KEY_OPEN, ch, "key")
        if self._phase == "call_close":
            if self._match_lit(self.CALL_CLOSE, ch, "call_or_end"):
                if self._phase == "call_or_end":
                    self._calls += 1
                return True
            return False
        if self._phase == "key":
            allowed = self._allowed_keys()
            if ch == "<":
                if (not allowed and self._buf) or (self._buf in allowed):
                    self._key = self._buf
                    self._buf = ""
                    self._phase = "key_close"
                    self._idx = 1
                    return True
                self._dead = True
                return False
            cand = self._buf + ch
            if allowed:
                if any(k.startswith(cand) for k in allowed):
                    self._buf = cand
                    return True
                self._dead = True
                return False
            if ch in ("\n", "\r"):
                self._dead = True
                return False
            self._buf = cand
            return True
        if self._phase == "key_close":
            return self._match_lit(self.KEY_CLOSE, ch, "val_open")
        if self._phase == "val_open":
            if self._idx == 0 and ch in (" ", "\n", "\r", "\t"):
                return True
            return self._match_lit(self.VAL_OPEN, ch, "val")
        if self._phase == "val":
            self._buf += ch
            if self._buf.endswith(self.VAL_CLOSE):
                self._seen = self._seen | {self._key}
                self._key = ""
                self._buf = ""
                self._phase = "arg_or_close"
                self._idx = 0
            elif not self.VAL_CLOSE.startswith(self._buf):
                # Only a partial closing tag can affect subsequent transitions.
                self._buf = "<" if ch == "<" else ""
            return True
        self._dead = True
        return False

    def feed(self, text: str) -> bool:
        for ch in text:
            if not self.feed_char(ch):
                return False
        return True

    def accepts_token(self, tok_str: str) -> bool:
        if not tok_str or self._dead:
            return False
        if self._rules is not None and self._phase == "val" and self.VAL_CLOSE not in self._buf + tok_str:
            return True
        return self.clone().feed(tok_str)

    def forced_prefix(self, max_chars: int = 128) -> str:
        if self._dead:
            return ""
        if self._phase == "outer_open":
            return self.OUTER_OPEN[self._idx:self._idx + max_chars]
        if self._phase == "call_or_end" and self._calls == 0:
            return self.CALL_OPEN[:max_chars]
        if self._phase == "call_open" and (self._idx >= 2 or self._calls == 0):
            return self.CALL_OPEN[self._idx:self._idx + max_chars]
        if self._phase == "outer_close":
            return self.OUTER_CLOSE[self._idx:self._idx + max_chars]
        if self._phase == "key_open":
            return self.KEY_OPEN[self._idx:self._idx + max_chars]
        if self._phase == "key_close":
            return self.KEY_CLOSE[self._idx:self._idx + max_chars]
        if self._phase == "val_open":
            return self.VAL_OPEN[self._idx:self._idx + max_chars]
        if self._phase == "call_close":
            return self.CALL_CLOSE[self._idx:self._idx + max_chars]
        if self._phase == "name" and len(self.tools) == 1:
            only = next(iter(self.tools))
            if only.startswith(self._buf) and len(only) > len(self._buf):
                return only[len(self._buf):len(self._buf) + max_chars]
        return ""


def ernie_tool_grammar(eff_tools: list[dict], tc_mode: str, tc_name: str | None) -> WrappedJsonToolGrammar:
    tools = _selected_tools(eff_tools, tc_mode, tc_name)
    return WrappedJsonToolGrammar("<ernie:tool_call>", "</ernie:tool_call>", None, _tools=tools)


def hy4_tool_grammar(eff_tools: list[dict], tc_mode: str, tc_name: str | None) -> Hy4ToolGrammar:
    tools = _selected_tools(eff_tools, tc_mode, tc_name)
    return Hy4ToolGrammar(tools)
