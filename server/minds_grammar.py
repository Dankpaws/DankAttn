"""Finite Thousand Minds grammars and request-local TREE_FRONTIER decisions.

For example, compile_decisions(8, tokenizer=tok, prefix='{"selection": "',
suffix='"}').save("portfolio.tmg") produces a nine-state binary grammar.
String spans are encoded separately, so a BPE merge cannot join two decisions.
MindsGrammarDriver(FiniteGrammar.load("portfolio.tmg")) uses the same states
for live requests.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

if __package__:
    from .json_schema_dfa import JsonSchemaDFA, VocabMasker, WireFloat
else:
    from json_schema_dfa import JsonSchemaDFA, VocabMasker, WireFloat


TMG_MAGIC = 0x31474D54


def _token_id(value):
    if type(value) is not int or not 0 <= value <= 0xFFFFFFFF:
        raise ValueError("expected an unsigned 32-bit token ID")
    return value


def _tokens(value, tokenizer):
    """Accept explicit IDs, tokenizers.Encoding, or a simple text -> IDs encoder."""
    if isinstance(value, str):
        if tokenizer is None:
            raise ValueError("string choices and spans require a tokenizer")
        encode = getattr(tokenizer, "encode", tokenizer)
        try:
            encoded = encode(value, add_special_tokens=False)
        except TypeError:
            encoded = encode(value)
        value = encoded.get("input_ids") if isinstance(encoded, dict) else getattr(encoded, "ids", encoded)
    if isinstance(value, int):
        return [_token_id(value)]
    if not isinstance(value, (list, tuple, bytes)):
        raise ValueError("expected a string, token ID, or list of token IDs")
    return [_token_id(t) for t in value]


@dataclass(slots=True)
class State:
    forced_ids: list[int] = field(default_factory=list)
    edges: dict[int, int] = field(default_factory=dict)
    is_accepting: bool = False


@dataclass
class FiniteGrammar:
    states: list[State]
    start_state: int = 0
    # Source labels are only available for in-memory decision grammars. TMG1
    # carries ordered token edges, so loaded files use declaration order.
    _reverse_bits: bool = field(default=False, repr=False, compare=False)

    def __post_init__(self):
        n = len(self.states)
        if not 0 <= self.start_state < n:
            raise ValueError("invalid TMG start state")
        for s in self.states:
            if not s.edges and not s.is_accepting:
                raise ValueError("non-accepting TMG state has no transitions")
            if any(not 0 <= target < n for target in s.edges.values()):
                raise ValueError("invalid TMG transition target")

    def _decision_bit(self, state, token):
        # The choice trie preserves declaration order, even when multi-token
        # choices have a shared prefix. Decide at the first divergent ID.
        first = token == next(iter(state.edges))
        return "0" if first != self._reverse_bits else "1"

    def _match(self, tokens, bits=None):
        """Return True for a full match, False for a prefix, None for an illegal path."""
        state = self.states[self.start_state]
        pos = 0
        while True:
            for forced in state.forced_ids:
                if pos == len(tokens):
                    return False
                if tokens[pos] != forced:
                    return None
                pos += 1
            if pos == len(tokens):
                return state.is_accepting
            token = tokens[pos]
            if token not in state.edges:
                return None
            if bits is not None and len(state.edges) == 2:
                bits.append(self._decision_bit(state, token))
            state = self.states[state.edges[token]]
            pos += 1

    def accepts(self, tokens) -> bool:
        """Validate a leaf including every forced token and the terminal state."""
        return self._match(tokens) is True

    def to_bytes(self) -> bytes:
        out = bytearray(struct.pack("<III", TMG_MAGIC, len(self.states), self.start_state))
        for s in self.states:
            n = len(s.forced_ids)
            out.extend(struct.pack(f"<II{n}II", int(s.is_accepting), n, *s.forced_ids, len(s.edges)))
            for token, target in s.edges.items():
                out.extend(struct.pack("<II", token, target))
        return bytes(out)

    @classmethod
    def from_bytes(cls, data: bytes) -> FiniteGrammar:
        pos = 0

        def read(count):
            nonlocal pos
            if count > (len(data) - pos) // 4:
                raise ValueError("truncated TMG data")
            words = struct.unpack_from(f"<{count}I", data, pos)
            pos += 4 * count
            return words

        magic, n, start = read(3)
        if magic != TMG_MAGIC:
            raise ValueError("expected TMG1 magic")
        if n > (len(data) - pos) // 12:
            raise ValueError("truncated TMG state table")
        states = []
        for _ in range(n):
            flags, n_forced = read(2)
            if flags & ~1:
                raise ValueError("unknown TMG state flags")
            forced = list(read(n_forced))
            n_edges, = read(1)
            edges = {}
            for _ in range(n_edges):
                token, target = read(2)
                if token in edges:
                    raise ValueError("duplicate TMG transition")
                edges[token] = target
            states.append(State(forced, edges, bool(flags)))
        if pos != len(data):
            raise ValueError("trailing TMG data")
        return cls(states, start)

    def save(self, path):
        Path(path).write_bytes(self.to_bytes())

    @classmethod
    def load(cls, path) -> FiniteGrammar:
        return cls.from_bytes(Path(path).read_bytes())


def _trie(choices, tokenizer, steps, max_tokens):
    if not isinstance(choices, (list, tuple)) or not choices:
        raise ValueError("choices must be a nonempty list")
    states = [State()]
    total = 0
    for choice in choices:
        ids = _tokens(choice, tokenizer)
        total += steps * len(ids)
        if max_tokens is not None and total > max_tokens:
            raise ValueError("grammar exceeds the token limit")
        index = 0
        for tid in ids:
            index = states[index].edges.setdefault(tid, len(states))
            if index == len(states):
                states.append(State())
        states[index].is_accepting = True
    return states


def compile_decisions(steps, choices=("0", "1"), *, tokenizer=None, prefix=(), suffix=(),
                      max_tokens=None) -> FiniteGrammar:
    """Repeat prefix-free strings, token IDs, or ID sequences, rejoining at each step.

    max_tokens bounds the total size of the repeated alternatives and both spans.
    """
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    before, after = _tokens(prefix, tokenizer), _tokens(suffix, tokenizer)
    if max_tokens is not None:
        max_tokens -= len(before) + len(after)
    trie = _trie(choices, tokenizer, steps, max_tokens)
    if trie[0].is_accepting or any(s.is_accepting and s.edges for s in trie):
        raise ValueError("decision choices must be nonempty and prefix-free")

    # Only copy branching and intermediate nodes. Every terminal points directly
    # to the next step's root, giving exactly steps + 1 states for single tokens.
    internal = [i for i, s in enumerate(trie) if not s.is_accepting]
    slot = {i: j for j, i in enumerate(internal)}
    width = len(internal)
    states = []
    for step in range(steps):
        for i in internal:
            edges = {t: step * width + slot.get(child, width) for t, child in trie[i].edges.items()}
            states.append(State(edges=edges))
    states[0].forced_ids = before
    states.append(State(after, is_accepting=True))
    return FiniteGrammar(states, _reverse_bits=tuple(choices) in (("1", "0"), (1, 0)))


def compile_enum(choices, *, tokenizer=None, eos_id=None, max_tokens=None) -> FiniteGrammar:
    """Compile strings or token sequences, collapsing deterministic runs into forced spans.

    When a choice is a prefix of another, stopping is an explicit EOS edge. Pass
    an engine stop ID if the tokenizer doesn't provide eos_token_id.
    """
    trie = _trie(choices, tokenizer, 1, max_tokens)
    if eos_id is None:
        eos_id = getattr(tokenizer, "eos_token_id", None)
    states = []
    pending = [0]
    for index in pending:
        s = trie[index]
        forced = []
        while not s.is_accepting and len(s.edges) == 1:
            token, child = next(iter(s.edges.items()))
            forced.append(token)
            s = trie[child]
        if s.is_accepting and s.edges:
            if eos_id is None or eos_id in s.edges:
                raise ValueError("prefix-overlapping enum choices require a distinct eos_id")
            s.edges[_token_id(eos_id)] = len(trie)
            trie.append(State(is_accepting=True))
        edges = {}
        for token, child in s.edges.items():
            edges[token] = len(pending)
            pending.append(child)
        states.append(State(forced, edges, s.is_accepting))
    return FiniteGrammar(states)


class MindsGrammarDriver:
    """One request's grammar state after the forced span at each node.

    Children report just the sampled incoming token. Parents stay available for
    siblings in this or a later frontier, including after a model state replay.
    """

    def __init__(self, grammar: FiniteGrammar | JsonSchemaDFA, *, tokenizer=None, eos_ids=(), masker=None):
        self.grammar = grammar
        self.tokenizer = tokenizer
        self.eos_ids = tuple(_token_id(t) for t in eos_ids if t is not None)
        self._states = {}
        self._mask_cache = {}
        if not isinstance(grammar, FiniteGrammar):
            if tokenizer is None:
                raise ValueError("JSON constraints require a tokenizer")
            self.masker = masker if masker is not None else VocabMasker(tokenizer)
            self._fragments = getattr(self.masker, "fragments", {})

    def decide(self, nodes):
        """Map (id, parent, depth, token) queries to (id, mode, forced, allowed) OPBM rows."""
        decisions = []
        for node, parent, depth, token in nodes:
            if depth and parent not in self._states:
                raise ValueError(f"unknown grammar parent {parent} for node {node}")
            if isinstance(self.grammar, FiniteGrammar):
                forced, allowed = self._finite(node, parent if depth else None, token)
            else:
                state = self._states[parent] if depth else None
                forced, allowed = self._json(node, state, token)
            # Mode 2 accepts after any forced suffix. An empty mask alone
            # would allow unrestricted sampling.
            decisions.append((node, 1 if allowed else 2, forced, allowed))
        return decisions

    def _finite(self, node, parent_id, token):
        if parent_id is None:
            index = self.grammar.start_state
        else:
            parent = self._states[parent_id]
            if token not in parent.edges:
                raise ValueError(f"illegal token {token} at grammar node {node}")
            index = parent.edges[token]
        state = self.grammar.states[index]
        self._states[node] = state
        return state.forced_ids, list(state.edges)

    def _json(self, node, parent, token):
        dfa = (self.grammar if parent is None else parent).clone()
        if parent is not None:
            # Advance with the same bytes the mask admitted. Decoding one
            # half of a UTF-8 character in isolation would feed U+FFFD.
            piece = self._fragments.get(token)
            if piece is None:
                piece = self.tokenizer.decode([token], skip_special_tokens=False)
            if token in self.eos_ids or not piece or not dfa.feed(piece):
                raise ValueError(f"illegal JSON token {token} at grammar node {node}")
        # A complete top-level number can still take more digits, a
        # fraction or an exponent. Let the model choose EOS or continuation.
        complete = dfa.is_complete()
        if complete and not (self.eos_ids and dfa.can_extend()):
            return [], []

        forced = []
        text = dfa.forced_prefix()
        if text:
            ids = _tokens(text, self.tokenizer)
            # Match ConstrainedDriver's BPE boundary and round-trip checks.
            if (len(ids) > 1 and not any(t in self.eos_ids for t in ids)
                    and self.tokenizer.decode(ids, skip_special_tokens=False) == text):
                span = self.tokenizer.decode(ids[:-1], skip_special_tokens=False)
                advanced = dfa.clone()
                if span and text.startswith(span) and advanced.feed(span) and not advanced.is_complete():
                    forced, dfa = ids[:-1], advanced
        key = dfa.cache_key()
        cached = self._mask_cache.get(key)
        if cached is not None:
            # The DFA's lossless key permits sharing the post-span state too.
            # Every child clones before feeding its own incoming token.
            dfa, allowed = cached
        else:
            # VocabMasker can accept an EOS token's printable spelling inside
            # a JSON string. The engine would stop immediately on that ID.
            ids = self.masker.allowed_ids(dfa, self.eos_ids, None)
            allowed = list(dict.fromkeys(ids)) if complete else [t for t in ids if t not in self.eos_ids]
            if not allowed:
                raise ValueError(f"JSON grammar has no legal continuation at node {node}")
            if len(self._mask_cache) >= 256:
                self._mask_cache.clear()
            self._mask_cache[key] = (dfa, allowed)
        self._states[node] = dfa
        return forced, allowed


def _portfolio_units(data, bound):
    """Compare decimal costs and values in integer units, including the bound.

    Keep the all-integer case unchanged. For finite floating-point inputs
    use their decimal spellings once, outside the prefix and scoring loops.
    For example, 0.56 + 0.33 + 0.11 fits an integer budget of 1.
    """
    if not isinstance(bound, float) and all(type(x) is int for x in data):
        return data, bound, None

    def ratio(x):
        if type(x) is int:
            return x, 1
        try:
            number = Decimal(x.lexeme if isinstance(x, WireFloat) else str(x))
        except ArithmeticError as exc:
            raise ValueError("invalid portfolio number") from exc
        if not x:
            if number:
                raise ValueError("portfolio number underflows the floating-point range")
            return 0, 1
        return number.as_integer_ratio()

    ratios = [ratio(x) for x in (*data, 0 if bound is None else bound)]
    scale = math.lcm(*(d for _, d in ratios))
    *units, limit = (n * (scale // d) for n, d in ratios)
    # Both feasible and pruned leaves report totals as ordinary JSON numbers.
    try:
        for total in (sum(n for n in units if n > 0), sum(n for n in units if n < 0)):
            if not math.isfinite(total / scale):
                raise OverflowError
    except OverflowError as exc:
        raise ValueError("portfolio totals exceed the floating-point range") from exc
    return tuple(units), None if bound is None else limit, scale


class PortfolioConstraintPredicate:
    """Check zero-based portfolio decisions in project order.

    A requires pair (i, j) means that selecting i requires selecting j.
    An optional lower_bound is an incumbent value that must be beaten.
    """

    def __init__(self, constraints=None, *, lower_bound=None, **options):
        if constraints is None:
            constraints = options
        elif not isinstance(constraints, dict) or options:
            raise ValueError("provide a portfolio object or keyword arguments")

        def number(x):
            return type(x) is int or (isinstance(x, float) and math.isfinite(x))

        def vector(name):
            data = constraints.get(name)
            if not isinstance(data, (list, tuple)) or not data or not all(map(number, data)):
                raise ValueError(f"constraints.{name} must be a nonempty list of finite numbers")
            return tuple(data)

        self.costs = vector("costs")
        self.values = vector("values")
        size = len(self.costs)
        if len(self.values) != size or min(self.costs) < 0:
            raise ValueError("provide one nonnegative cost and one value per project")
        self.budget = constraints.get("budget")
        if type(self.budget) is not int or self.budget < 0:
            raise ValueError("constraints.budget must be a nonnegative integer")
        self.lower_bound = constraints.get("lower_bound") if lower_bound is None else lower_bound
        if self.lower_bound is not None and not number(self.lower_bound):
            raise ValueError("constraints.lower_bound must be a finite number")

        def pairs(name):
            data = constraints.get(name, ())
            if not isinstance(data, (list, tuple)) or any(
                not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(type(i) is not int or not 0 <= i < size for i in pair) for pair in data
            ):
                raise ValueError(f"constraints.{name} must contain pairs of project indices")
            return tuple(map(tuple, data))

        self.conflicts = pairs("conflicts")
        self.requires = pairs("requires")
        self._costs, self._budget, self._cost_scale = _portfolio_units(self.costs, self.budget)
        self._values, self._bound, self._value_scale = _portfolio_units(self.values, self.lower_bound)
        # An optimistic bound must allow every remaining loss to be skipped.
        self._remaining = [0] * (size + 1)
        for i in reversed(range(size)):
            self._remaining[i] = self._remaining[i + 1] + max(0, self._values[i])

    def _value(self, bits):
        if not isinstance(bits, (str, list, tuple)) or len(bits) > len(self.costs):
            return None
        selected = set() if self.conflicts or self.requires else None
        cost = value = 0
        for i, bit in enumerate(bits):
            if bit in ("1", 1):
                if selected is not None:
                    selected.add(i)
                cost += self._costs[i]
                if cost > self._budget:
                    return None
                value += self._values[i]
            elif bit not in ("0", 0):
                return None
        if selected and any(i in selected and j in selected for i, j in self.conflicts):
            return None
        if selected and any(i in selected and j < len(bits) and j not in selected for i, j in self.requires):
            return None
        if self._bound is not None and value + self._remaining[len(bits)] <= self._bound:
            return None
        return value

    def is_prefix_feasible(self, bits) -> bool:
        return self._value(bits) is not None

    __call__ = is_prefix_feasible

    def _complete_value(self, bits):
        if isinstance(bits, (str, list, tuple)) and len(bits) == len(self.costs):
            return self._value(bits)
        return None

    def _score(self, value):
        return value if value is None or self._value_scale is None else value / self._value_scale

    def score(self, bits):
        """Return the objective for a complete feasible selection, including zero."""
        return self._score(self._complete_value(bits))

    def evaluate(self, bits):
        """Report normal JSON numbers, but rank by the unrounded totals."""
        value = self._complete_value(bits)
        cost = sum(c for c, bit in zip(self._costs, bits) if bit in ("1", 1))
        return self._score(value), cost if self._cost_scale is None else cost / self._cost_scale, (value, -cost)


class PredicatePrunedGrammarDriver(MindsGrammarDriver):
    """Apply a feasibility test before issuing each finite grammar's OPBM row.

    Binary choices pass a bit string (literal 0/1 or, for other alternatives,
    first 0 and second 1). Other grammars, or binary=False, pass a tuple of
    sampled IDs. Forced spans are never decisions. Prefixes are keyed by node,
    since siblings can share a grammar state while having different constraints.
    """

    def __init__(self, grammar: FiniteGrammar, is_prefix_feasible, *, binary=None, **kwargs):
        if not isinstance(grammar, FiniteGrammar) or not callable(is_prefix_feasible):
            raise ValueError("predicate pruning requires a finite grammar and a callable")
        super().__init__(grammar, **kwargs)
        branches = [len(s.edges) for s in grammar.states if len(s.edges) > 1]
        self.binary = max(branches, default=0) == 2 if binary is None else binary
        if self.binary and any(width != 2 for width in branches):
            raise ValueError("bit prefixes require binary decisions")
        if isinstance(is_prefix_feasible, PortfolioConstraintPredicate):
            if not self.binary or len(branches) != len(is_prefix_feasible.costs):
                raise ValueError("portfolio constraints require one binary decision per project")
        self.is_prefix_feasible = is_prefix_feasible
        self._prefixes = {}
        self.pruned_prefixes = set()

    def _finite(self, node, parent_id, token):
        forced, allowed = super()._finite(node, parent_id, token)
        if parent_id is None:
            prefix = "" if self.binary else ()
        else:
            prefix = self._prefixes[parent_id]
            parent = self._states[parent_id]
            if not self.binary:
                prefix += (token,)
            elif len(parent.edges) == 2:
                prefix += self.grammar._decision_bit(parent, token)
        if not self.is_prefix_feasible(prefix):
            self.pruned_prefixes.add(prefix)
            del self._states[node]
            # Mode 2 with no forced span stops even before a pending suffix.
            return [], []
        self._prefixes[node] = prefix
        return forced, allowed

    def bit_prefix(self, tokens, *, complete=False) -> str | None:
        """Replay a native trajectory, including partial forced spans."""
        if not self.binary:
            return None
        bits = []
        matched = self.grammar._match(tokens, bits)
        if matched is None or (complete and not matched):
            return None
        return "".join(bits)

    def completed_bits(self, tokens) -> str | None:
        return self.bit_prefix(tokens, complete=True)
