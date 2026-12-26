"""Smart Serve strategies with request-local verification and optional code review."""
from __future__ import annotations

import asyncio
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
import json
import math
import os
import re
import subprocess
import sys
import textwrap

import msgspec

if __package__:
    from .minds_grammar import PortfolioConstraintPredicate, PredicatePrunedGrammarDriver
else:
    from minds_grammar import PortfolioConstraintPredicate, PredicatePrunedGrammarDriver


STRATEGIES = ("weighted_vote", "verify_code", "constrained_search", "adaptive", "code_vote", "code_judge")
ANSWER_FORMATS = ("auto", "boxed", "number", "json", "choice")
_THINK = re.compile(r"<think>.*?(?:</think>|\Z)", re.I | re.S)
_ANSWER = re.compile(r"\b(?:final\s+)?answer\s*(?:\*\*)?\s*(?::|is\b)\s*(?:\*\*)?", re.I)
_NUMBER = re.compile(r"[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_CHOICE = re.compile(r"(?:(?:option|choice)\s+)?[\[(]?\s*([A-Z])\s*[\])]?[.!]?", re.I)
_JSON_START = re.compile(r"[\[{]")


def _visible(text):
    # A chat template can already contain the opening tag.
    text = _THINK.sub("", text)
    return re.split(r"</think>", text, flags=re.I)[-1].strip()


def _boxed(text):
    r"""Find the final box, balancing nested LaTeX groups such as \frac{1}{2}."""
    start = text.rfind(r"\boxed{")
    if start < 0:
        return None
    start += len(r"\boxed{")
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if not depth:
                return text[start:i].strip()
    return None


def _vote_decimal(text):
    # Decimal.normalize() rounds to the active context first. Drop only
    # redundant zeros, even when an answer has hundreds of significant digits.
    number = Decimal(text)
    if not number.is_finite():
        raise ValueError("non-finite JSON number")
    if not number:
        return 0
    sign, digits, exp = number.as_tuple()
    end = len(digits)
    while not digits[end - 1]:
        end -= 1
    if end != len(digits):
        number = Decimal((sign, digits[:end], exp + len(digits) - end))
    # Match ordinary integers without expanding a compact, huge exponent.
    if number.adjusted() < 16 and number == number.to_integral_value():
        return int(number)
    return number


def _vote_integer(text):
    if len(text) > 16 and text.endswith("0"):
        return _vote_decimal(text)
    return int(text)


def _reject_constant(text):
    raise ValueError(f"{text} is not a JSON number")


_VOTE_DECODER = json.JSONDecoder(parse_float=_vote_decimal, parse_int=_vote_integer, parse_constant=_reject_constant)
_VOTE_ENCODER = msgspec.json.Encoder(order="sorted", decimal_format="number")
_JSON_FENCE = re.compile(r"^```(?:json)?|```$", re.I)


def _whole_json(text, allow_scalar):
    text = text.strip()
    if text.startswith("```"):
        text = _JSON_FENCE.sub("", text).strip()
    if not allow_scalar and not text.startswith(("{", "[")):
        return None
    try:
        return _VOTE_ENCODER.encode(_VOTE_DECODER.decode(text)).decode()
    except (ValueError, ArithmeticError, RecursionError):
        return None


def _json_answer(text, answer_start, *, allow_scalar=False):
    if allow_scalar:
        literal = _whole_json(text[answer_start:], True)
        if literal is not None:
            return literal
    # Jump over each whole object so a nested value cannot replace its parent.
    last, pos = None, 0
    while match := _JSON_START.search(text, pos):
        pos = match.start()
        try:
            value, pos = _VOTE_DECODER.raw_decode(text, pos)
            # Ignore examples before the final answer, while preserving an
            # answer marker that happens to occur inside a JSON string.
            if pos > answer_start:
                last = _VOTE_ENCODER.encode(value).decode()
        except (ValueError, ArithmeticError, RecursionError):
            pos += 1
    return last


def _number(value):
    try:
        number = Decimal(value.replace(",", ""))
    except InvalidOperation:
        return ""
    if not number:
        return "0"
    # Do not expand an arbitrarily large exponent supplied by the model.
    if abs(number.adjusted()) > 1024:
        return str(number)
    result = format(number, "f")
    return result.rstrip("0").rstrip(".") if "." in result else result


def extract_answer(text, answer_format="auto"):
    """Canonicalize a final answer. Empty or unparseable explicit formats abstain."""
    if answer_format not in ANSWER_FORMATS:
        raise ValueError(f"answer_format must be one of {ANSWER_FORMATS}")
    # In a complete JSON answer, "Answer:" and reasoning tags in strings
    # are data. Only interpret prose markers if the direct parse fails.
    if answer_format in ("json", "auto"):
        literal = _whole_json(text, answer_format == "json")
        if literal is not None:
            return literal
    text = _visible(text)
    start = max((m.end() for m in _ANSWER.finditer(text)), default=0)
    final = text[start:].strip()
    box = _boxed(final)
    if answer_format == "json" or (answer_format == "auto" and box is None):
        value = _json_answer(text, start, allow_scalar=answer_format == "json")
        if value is not None or answer_format == "json":
            return value or ""
    text = box if box is not None else final
    if not text or (answer_format == "boxed" and box is None):
        return ""
    line = text.splitlines()[0 if start else -1].strip(" \t*$`").replace("−", "-")
    if answer_format == "boxed":
        return _number(line) if _NUMBER.fullmatch(line) else box
    if answer_format in ("choice", "auto"):
        choice = _CHOICE.fullmatch(line)
        if choice:
            return choice[1].upper()
        if answer_format == "choice" or start:
            choice = re.match(r"(?:option\s+|choice\s+)?[\[(]?([A-Z])(?:[\]).,:]|\s+-)", line, re.I)
            if choice:
                return choice[1].upper()
        if answer_format == "choice":
            return ""
    if _NUMBER.fullmatch(line):
        return _number(line)
    if answer_format == "number" or (box is None and not start):
        numbers = _NUMBER.findall(text.replace("−", "-"))
        if numbers:
            return _number(numbers[-1])
        if answer_format == "number":
            return ""
    return line


def _count(leaf):
    return leaf.get("count", len(leaf.get("seed_indices", (0,))))


def _lp(leaf):
    return leaf.get("mean_logprob", leaf.get("sum_logprob", 0.0) / max(1, len(leaf.get("tokens", ()))))


def _groups(leaves, extract):
    groups = defaultdict(list)
    for leaf in leaves:
        if leaf.get("finish_reason") in ("pruned", "cancelled") or not _count(leaf):
            continue
        answer = extract(leaf["text"])
        if answer:
            groups[answer].append(leaf)
    return groups


def _rank(group):
    count = sum(map(_count, group))
    return count, math.fsum(_lp(leaf) * _count(leaf) for leaf in group) / count


def _result(winner=None, answer="", confidence=0.0, *, verified=False, votes=None, tested=0, passed=0):
    return dict(answer=answer, raw_text=winner["text"] if winner else "", confidence=confidence,
                verified=verified, votes=votes or [], candidates_tested=tested, candidates_passed=passed,
                finish_reason=winner.get("finish_reason", "stop") if winner else "stop", tree_summary={})


def weighted_vote(leaves, answer_format="auto"):
    result, _ = _weighted_vote(_groups(leaves, lambda text: extract_answer(text, answer_format)))
    return result


def _weighted_vote(groups):
    """Return the consensus and the highest-weight leaf for each distinct answer."""
    if not groups:
        return _result(), {}
    best_lp = max(_lp(leaf) for group in groups.values() for leaf in group)

    def weight(leaf):
        return _count(leaf) * math.exp(max(-20.0, min(0.0, _lp(leaf) - best_lp)))

    votes, representatives = [], {}
    for answer, group in groups.items():
        count, lp = _rank(group)
        votes.append(dict(answer=answer, count=count, weight=math.fsum(map(weight, group)), mean_logprob=lp))
        representatives[answer] = max(group, key=weight)
    votes.sort(key=lambda v: (-v["weight"], -v["count"], -v["mean_logprob"], v["answer"]))
    top = votes[0]
    winner = representatives[top["answer"]]
    confidence = top["weight"] / math.fsum(v["weight"] for v in votes)
    return _result(winner, top["answer"], confidence, votes=votes), representatives


def adaptive(leaves, stats, answer_format="auto"):
    if stats.get("early_exited") != 1:
        return weighted_vote(leaves, answer_format)
    for leaf in leaves:
        if leaf.get("finish_reason") not in ("pruned", "cancelled"):
            answer = extract_answer(leaf["text"], answer_format)
            if answer:
                return _result(leaf, answer, stats.get("root_top1_prob", 1.0))
    return _result()


def extract_python(text):
    text = _visible(text)
    block = re.search(r"```(?:python3?|py)\s+(.*?)(?:```|\Z)", text, re.I | re.S)
    if block is None:
        block = re.search(r"```[ \t]*\r?\n(.*?)(?:```|\Z)", text, re.S)
    if block:
        text = block[1]
    return textwrap.dedent(text).strip()


class VerifierUnavailable(RuntimeError):
    """The host could not isolate a Python verifier."""


# -I isolates Python imports, but provides no OS-level isolation. Apply the
# restrictions in the new interpreter (preexec_fn is unsafe in a threaded
# server). Load common algorithm modules before denying filesystem access.
_VERIFIER = r"""
import sys
sys.dont_write_bytecode = True
import __future__, array, bisect, collections, copy, ctypes, dataclasses, datetime, decimal, fractions
import functools, hashlib, heapq, itertools, json, math, operator, random, re, statistics, string, typing
import os, resource

def isolate():
    for limit, cap in [(resource.RLIMIT_CORE, 0), (resource.RLIMIT_FSIZE, 0)]:
        resource.setrlimit(limit, (cap, cap))
    if sys.platform == "linux":
        resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
        sec = ctypes.CDLL("libseccomp.so.2")
        sec.seccomp_init.restype = ctypes.c_void_p
        ctx = ctypes.c_void_p(sec.seccomp_init(0x00050001))  # SCMP_ACT_ERRNO(EPERM)
        if not ctx:
            return False
        allowed = (b"exit exit_group brk mmap munmap mremap mprotect madvise futex "
                   b"clock_gettime clock_nanosleep nanosleep getrandom getpid gettid "
                   b"rt_sigreturn rt_sigaction rt_sigprocmask sigaltstack write")
        for name in allowed.split():
            nr = sec.seccomp_syscall_resolve_name(name)
            if nr >= 0 and sec.seccomp_rule_add(ctx, 0x7fff0000, nr, 0):  # SCMP_ACT_ALLOW
                return False
        return sec.seccomp_load(ctx) == 0
    if sys.platform == "darwin":
        sandbox = ctypes.CDLL("/usr/lib/libsandbox.dylib")
        return sandbox.sandbox_init(b"(version 1)(deny default)", 0, None) == 0
    return False

source, tests = json.load(sys.stdin)
try:
    if not isolate():
        os._exit(125)
except Exception:
    os._exit(125)
namespace = {"__name__": "__main__"}
try:
    exec(compile(source, "<candidate>", "exec"), namespace)
    if tests is not None:
        exec(compile(tests, "<tests>", "exec"), namespace)
        os._exit(42)  # Only reaching the end of the assertions is a pass.
except SystemExit as exc:
    if tests is not None or exc.code not in (None, 0):
        os._exit(1)
except BaseException:
    os._exit(1)
# Normal interpreter shutdown flushes stdout for code_vote.
"""


def _run_python(source, test_code, timeout_s, *, stdout=subprocess.DEVNULL):
    try:
        check = subprocess.run([sys.executable, "-I", "-c", _VERIFIER],
                               input=json.dumps([source, test_code]).encode(), timeout=timeout_s,
                               env={}, cwd="/", stdout=stdout, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return False
    except OSError as e:
        raise VerifierUnavailable("cannot start the Python verifier") from e
    if check.returncode == 125:
        raise VerifierUnavailable("cannot isolate the Python verifier on this host")
    return check.returncode == (0 if test_code is None else 42)


def verify_code(leaves, test_code, timeout_s=2.0):
    groups = _groups(leaves, extract_python)
    ordered = sorted(groups, key=lambda code: _rank(groups[code]), reverse=True)
    passed = [code for code in ordered if _run_python(code, test_code, timeout_s)]
    if not passed:
        return _result(tested=len(ordered))
    code = passed[0]
    winner = max(groups[code], key=lambda leaf: (_count(leaf), _lp(leaf)))
    return _result(winner, code, 1.0, verified=True, tested=len(ordered), passed=len(passed))


def _last_output_line(fd):
    # Drain while the script runs. Capturing all stdout in subprocess.run would
    # let a verbose program exhaust server memory outside the sandbox.
    limit = 1 << 20
    last = None
    with os.fdopen(fd, encoding="utf-8", errors="replace") as output:
        while line := output.readline(limit + 1):
            if len(line) <= limit or line.endswith("\n"):
                last = line.strip() or last
                continue
            # Oversized answers abstain but still count as nonempty output.
            while line:
                if not line.isspace():
                    last = ""
                if line.endswith("\n"):
                    break
                line = output.readline(limit)
    return last


def _validate_judge_top_k(k):
    if type(k) is not int or k < 1:
        raise ValueError("judge_top_k must be a positive integer")


def code_vote(leaves, answer_format="auto", timeout_s=2.0, judge_top_k=6):
    """Run each distinct script once, then vote with the original leaves' weights."""
    _validate_judge_top_k(judge_top_k)
    result, _ = _code_vote(leaves, answer_format, timeout_s, judge_top_k)
    return result


def _code_vote(leaves, answer_format, timeout_s, judge_top_k):
    scripts = _groups((leaf for leaf in leaves if leaf.get("complete", True)), extract_python)
    groups = defaultdict(list)
    passed = 0
    with ThreadPoolExecutor(max_workers=1) as reader:
        for source, group in scripts.items():
            read_fd, write_fd = os.pipe()
            with os.fdopen(write_fd, "wb") as stdout:
                output = reader.submit(_last_output_line, read_fd)
                success = _run_python(source, None, timeout_s, stdout=stdout)
            line = output.result()
            if not success or line is None:
                continue
            passed += 1
            answer = line if answer_format == "auto" else extract_answer(line, answer_format)
            if answer:
                groups[answer].extend(group)
    result, representatives = _weighted_vote(groups)
    votes = result["votes"]
    majority = min(votes, key=lambda v: (-v["count"], -v["weight"], v["answer"]), default=None)
    shortlist = votes[:judge_top_k]
    if len(votes) > judge_top_k:
        # Keep a rare, high-likelihood answer even when its total weight is small.
        shortlist[-1] = max(votes[judge_top_k - 1:], key=lambda v: v["mean_logprob"])
    candidates = []
    for vote in shortlist:
        raw = representatives[vote["answer"]]["text"]
        candidates.append(dict(vote, code=extract_python(raw), raw_text=raw))
    result.update(verified=passed > 0, candidates_tested=len(scripts), candidates_passed=passed,
                  majority_answer=majority["answer"] if majority else "", top_candidates=candidates)
    return result, representatives


def constrained_search(leaves, driver, predicate=None):
    """Rank complete trajectories by portfolio value, or likelihood without an objective.

    A mode-2 reply may produce a normal stop even for a pruned prefix. Replay
    the grammar, including its forced suffix, before considering any score.
    """
    nodes = [dict(id=0, parent=None, depth=0, count=0)]
    children, rows = {}, []
    pruned = driver.pruned_prefixes if predicate else set()

    def add_path(path, count):
        parent = 0
        nodes[0]["count"] += count
        for depth, token in enumerate(path, 1):
            key = parent, token
            if key not in children:
                index = children[key] = len(nodes)
                nodes.append(dict(id=index, parent=parent, depth=depth, token=token, count=0))
            parent = children[key]
            nodes[parent]["count"] += count
        return parent

    best = winner = None
    tested = passed = 0
    for leaf in leaves:
        tokens, count = leaf["tokens"], _count(leaf)
        bits = driver.bit_prefix(tokens) if predicate else None
        path = bits if bits is not None else tokens
        node = add_path(path, count)
        reason = leaf.get("finish_reason", "stop")
        complete = reason != "cancelled" and driver.grammar.accepts(tokens)
        score, cost = None, None
        if complete:
            tested += 1
            if predicate:
                score, cost, objective = predicate.evaluate(bits)
            else:
                score = _lp(leaf)
                objective = (score, 0)
        answer = bits if predicate else leaf["text"]
        feasible = score is not None
        row = dict(node_id=node, answer=answer, text=leaf["text"], count=count, finish_reason=reason,
                   complete=complete, feasible=feasible, score=score, cost=cost, mean_logprob=_lp(leaf))
        rows.append(row)
        if feasible:
            passed += 1
            rank = (*objective, count, _lp(leaf), answer)
            if best is None or rank > best:
                best, winner, winning_row = rank, leaf, row
        elif reason == "pruned" or bits in pruned:
            nodes[node]["pruned"] = True

    # A backend may discard a pruned node without returning its seeds.
    for prefix in sorted(pruned):
        nodes[add_path(prefix, 0)]["pruned"] = True
    result = _result(winner, tested=tested, passed=passed)
    result.update(score=None, cost=None)
    if winner:
        result.update(answer=winning_row["answer"], verified=True,
                      score=winning_row["score"], cost=winning_row["cost"], confidence=1.0)
        nodes[winning_row["node_id"]]["winner"] = True
    result["tree_summary"] = dict(nodes=nodes, leaves=rows, pruned_prefixes=sorted(pruned),
                                  best=result["answer"], best_score=result["score"])
    return result


def solve_options(body):
    """Use the same prompt, sampling and grammar validation as Minds completions."""
    if not isinstance(body, dict):
        raise ValueError("the request body must be a JSON object")
    options = dict(body)
    strategy = options.setdefault("strategy", "weighted_vote")
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    if options.setdefault("answer_format", "auto") not in ANSWER_FORMATS:
        raise ValueError(f"answer_format must be one of {ANSWER_FORMATS}")
    if strategy == "verify_code":
        tests = options.get("test_code")
        if not isinstance(tests, str) or not tests.strip():
            raise ValueError("verify_code requires nonempty test_code")
    if strategy in ("verify_code", "code_vote", "code_judge"):
        timeout = options.setdefault("timeout_s", 2.0)
        if not isinstance(timeout, (int, float, Decimal)) or isinstance(timeout, bool) or not 0 < timeout < math.inf:
            raise ValueError("timeout_s must be a positive finite number")
        options["timeout_s"] = float(timeout)
    if strategy in ("code_vote", "code_judge"):
        _validate_judge_top_k(options.setdefault("judge_top_k", 6))
    if strategy == "code_judge":
        n = options.setdefault("judge_n", 16)
        if type(n) is not int or not 1 <= n <= 1024:
            raise ValueError("judge_n must be an integer in 1..1024")
        temp = options.setdefault("judge_temperature", 0.6)
        if not isinstance(temp, (int, float, Decimal)) or isinstance(temp, bool) or not 0 <= temp <= 100:
            raise ValueError("judge_temperature must be a number in 0..100")
        options["judge_temperature"] = float(temp)
    if strategy == "constrained_search":
        if not isinstance(options.get("decision_spec"), dict):
            raise ValueError("constrained_search requires a decision_spec object")
    elif options.get("constraints") is not None:
        raise ValueError("constraints require constrained_search")
    if "seeds" not in options:
        options.setdefault("n", 16)
    options.setdefault("max_tokens", options.get("max_completion_tokens", 512))
    options.setdefault("temperature", 0.7)
    options.setdefault("prune_mode", "multiplicity")
    options.setdefault("confidence_threshold", 0.92 if strategy == "adaptive" else 0.0)
    return options


def _decode_leaves(tree, params, tokenizer, stops):
    leaves = []
    for leaf in tree["leaves"]:
        tokens = leaf["tokens"]
        reason = leaf["finish_reason"]
        # Native beams also report discarded prefixes as short length
        # finishes. They belong in the tree, never in the vote or tests.
        if reason == "length" and params["prune_beam"] and len(tokens) < params["max_new"]:
            reason = "pruned"
        if tokens and tokens[-1] in stops and reason == "stop":
            tokens = tokens[:-1]
        text = tokenizer.decode(tokens, skip_special_tokens=False)
        leaves.append(dict(leaf, tokens=tokens, text=text, finish_reason=reason, mean_logprob=_lp(leaf)))
    return leaves


def _problem_text(options, tokenizer):
    if "prompt" in options:
        problem = options["prompt"]
        if isinstance(problem, list):
            problem = tokenizer.decode(problem, skip_special_tokens=False)
        return problem
    parts = []
    for message in options["messages"]:
        if message.get("role") == "user":
            content = message.get("content", "")
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content)
            parts.append(content)
    return "\n\n".join(parts)


def _judge_prompt(problem, candidate):
    return f"""You are a strict mathematical code auditor.

Problem:
{problem}

Candidate Python script:
```python
{candidate['code']}
```
Executed stdout output: {candidate['answer']}

Check carefully for bugs: empty loops returning 0, floating-point equality errors, wrong loop bounds, off-by-one errors, or misread constraints.
Write a brief 2-sentence audit, then on the last line write ONLY:
A) CORRECT
or
B) BUGGY"""


def _judge_pass_rate(tree, params, tokenizer, stops):
    critics = _decode_leaves(tree, params, tokenizer, stops)
    # The audit may mention "the answer is ..." before the actual verdict.
    for leaf in critics:
        leaf["text"] = _visible(leaf["text"]).rsplit("\n", 1)[-1]
    votes = weighted_vote(critics, answer_format="choice")["votes"]
    weights = {v["answer"]: v["weight"] for v in votes}
    w_a, w_b = weights.get("A", 0.0), weights.get("B", 0.0)
    return w_a / (w_a + w_b) if w_a + w_b else 0.0


async def solve(eng, ids, seeds, params, options, *, tokenizer, stops=(), request=None, minds_params=None):
    """Run the solver tree and independently audit each disputed code candidate."""
    strategy = options["strategy"]
    driver = params["grammar_driver"]
    predicate = None
    if options.get("constraints") is not None:
        predicate = PortfolioConstraintPredicate(options["constraints"])
        if len(options["decision_spec"].get("choices", ("0", "1"))) != 2:
            raise ValueError("portfolio constraints require two decision choices")
        driver = PredicatePrunedGrammarDriver(driver.grammar, predicate, eos_ids=driver.eos_ids)
        params = dict(params, grammar_driver=driver)
    tree = await eng.run_minds(ids, seeds, request=request, **params)

    def reduce_tree():
        leaves = _decode_leaves(tree, params, tokenizer, stops)
        if strategy in ("code_vote", "code_judge"):
            return _code_vote(leaves, options["answer_format"], options["timeout_s"], options["judge_top_k"])
        if strategy == "verify_code":
            result = verify_code(leaves, options["test_code"], options["timeout_s"])
        elif strategy == "constrained_search":
            result = constrained_search(leaves, driver, predicate)
        elif strategy == "adaptive":
            result = adaptive(leaves, tree["stats"], options["answer_format"])
        else:
            result = weighted_vote(leaves, options["answer_format"])
        return result, {}

    result, representatives = await asyncio.to_thread(reduce_tree)
    result.update(strategy=strategy, minds_stats=tree["stats"])
    if strategy != "code_judge":
        return result

    result.update(stage1_majority_answer=result["majority_answer"], stage1_weighted_answer=result["answer"],
                  judge_votes=[], judge_ms=0.0, judge_wall_ms=0.0,
                  minds_stats=dict(tree["stats"], judge_wall_ms=0.0, judge_shared_evals=0, judge_num_seeds=0))
    candidates = result["top_candidates"]
    if len(candidates) <= 1:
        return result
    if minds_params is None:
        raise ValueError("code_judge requires the Minds chat request encoder")
    problem = await asyncio.to_thread(_problem_text, options, tokenizer)
    votes = result["judge_votes"]
    wall_ms, shared_evals = 0.0, 0
    for i, candidate in enumerate(candidates, 1):
        # Fresh chats omit solver constraints and vote counts. A zero threshold
        # requests v2 leaf logprobs without early exit.
        prompt = _judge_prompt(problem, candidate)
        body = dict(messages=[dict(role="user", content=prompt)],
                    n=options["judge_n"], seed=seeds[0], temperature=options["judge_temperature"],
                    top_p=0.95, max_tokens=180, reasoning_effort="off", confidence_threshold=0.0)
        judge_ids, judge_seeds, judge_params, _ = await asyncio.to_thread(minds_params, body, True)
        judge = await eng.run_minds(judge_ids, judge_seeds, request=request, **judge_params)
        pass_rate = await asyncio.to_thread(_judge_pass_rate, judge, judge_params, tokenizer, stops)
        combo = candidate["weight"] * (pass_rate + 0.02)
        votes.append(dict(choice=str(i), answer=candidate["answer"], count=candidate["count"],
                          weight=candidate["weight"], pass_rate=pass_rate, combo=combo))
        stats = judge["stats"]
        wall_ms += stats.get("wall_ms", judge.get("wall_ms", 0.0))
        shared_evals += stats.get("shared_evals", 0)

    votes.sort(key=lambda v: (v["combo"], v["pass_rate"], v["weight"]), reverse=True)
    winner = votes[0]
    source = representatives[winner["answer"]]
    result["minds_stats"].update(judge_wall_ms=wall_ms, judge_shared_evals=shared_evals,
                                 judge_num_seeds=options["judge_n"])
    result.update(answer=winner["answer"], raw_text=source["text"], confidence=winner["pass_rate"],
                  finish_reason=source["finish_reason"], judge_ms=wall_ms, judge_wall_ms=wall_ms)
    return result
