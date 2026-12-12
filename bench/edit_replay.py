"""Synthetic OpenAI edit replay. Never executes tools, writes source, or evaluates model code."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import time
import urllib.request


@dataclass
class Case:
    name: str
    seed: int
    request: dict
    expected: str | None
    tool: str = ""
    path: str = ""
    before: str = ""


def rewrite(name, seed, text, instruction, target, *, stream=False, prediction=False):
    prompt = instruction + " Return just the complete replacement text. No fences or explanation.\n" + text
    body = dict(messages=[dict(role="user", content=prompt)], stream=stream)
    if prediction:
        body["prediction"] = dict(type="content", content=text)
    return Case(name, seed, body, target)


def tool_case(name, seed, text, instruction, target, *, before="", stream=False):
    path = "src/cache.py"
    op = "edit" if before else "write"
    keys = ["filePath"] + (["oldString", "newString"] if before else ["content"])
    fn = dict(name=op, description="Replace one exact substring" if before else "Replace the entire file",
              parameters=dict(type="object", properties={k: dict(type="string") for k in keys}, required=keys))
    read = dict(id="read1", type="function", function=dict(name="read", arguments=json.dumps(dict(filePath=path))))
    numbered = "".join(f"{i}: {line}" for i, line in enumerate(text.splitlines(True), 1))
    messages = [dict(role="user", content=instruction + f" Use {op} on {path}. Omit read line numbers."),
                dict(role="assistant", content="", tool_calls=[read]),
                dict(role="tool", tool_call_id="read1", content="<content>\n" + numbered + "</content>")]
    return Case(name, seed, dict(messages=messages, tools=[dict(type="function", function=fn)],
                                 temperature=0.7, stream=stream), target, op, path, before)


def followup():
    # The second user turn edits the result of an earlier completed task.
    original = "".join(f"entry_{i} = db.load(item_{i}, cache=True)\n" for i in range(12))
    current = original.replace("db.load", "store.get")
    target = current.replace(", cache=True", "")
    case = tool_case("followup", 239, current,
                     "Remove the cache argument from every store.get call. End the file with a newline.",
                     target, stream=True)
    prior = dict(name="write", arguments=json.dumps(dict(filePath=case.path, content=current)))
    case.request["messages"][:0] = [
        dict(role="user", content="Migrate db.load to store.get in src/cache.py. Write the file.\n" + original),
        dict(role="assistant", content="", tool_calls=[dict(id="first", type="function", function=prior)]),
        dict(role="tool", tool_call_id="first", content="File written successfully."),
        dict(role="assistant", content="Migrated all 12 calls."),
    ]
    return case


def cases():
    rows = "".join(f"    record_{i} = await legacy.fetch_user(user_{i}, include_profile=True, timeout=30)\n"
                   for i in range(24))
    rename = "Replace every legacy.fetch_user with accounts.get_by_id. Preserve everything else."
    target = rows.replace("legacy.fetch_user", "accounts.get_by_id")
    yield rewrite("rename", 231, rows, rename, target)
    yield tool_case("read_write", 232, rows, rename, target, stream=True)
    cache = "".join(f'cache_{i}.store("item_{i}", payload_{i}, expire=3600)\n' for i in range(18))
    yield rewrite("insert", 233, cache, "Insert ', sync=True' immediately after each expire=3600.",
                  cache.replace("3600)", "3600, sync=True)"), stream=True)
    yield rewrite("delete", 234, cache, "Remove ', expire=3600' from every call.",
                  cache.replace(", expire=3600", ""), prediction=True)
    yield rewrite("indent", 235, cache, "Indent every line by exactly four spaces. Preserve everything else.",
                  "".join("    " + line for line in cache.splitlines(True)))
    yield tool_case("partial", 236, cache, "Only in the cache_10 line change expire=3600 to expire=7200.",
                    cache.replace("payload_10, expire=3600", "payload_10, expire=7200"))
    large = "".join(f'cache_{i}.store("item_{i}", payload_{i}, expire=3600)\n' for i in range(640))
    before = large.splitlines()[502]
    yield tool_case("large", 237, large, "Change only cache_502 to expire=60. Replace the entire line, "
                    "excluding the newline. Preserve everything else.",
                    large.replace(before, before.replace("3600", "60")), before=before, stream=True)
    yield Case("prose", 238, dict(messages=[dict(role="user", content="Explain how a rainbow forms in 80 words.")],
                                  max_tokens=160), None)
    yield followup()
    config = "".join(f"workers.{name}.timeout = 45\n" for name in
                     ("report", "search", "load", "persist", "monitor", "reset", "fetch", "update",
                      "flush", "notify", "count", "remove", "sort", "refresh", "insert", "read"))
    yield rewrite("exceptions", 240, config,
                  "Set all timeouts to 90 except search and notify. Preserve order.",
                  "".join(line if any(k in line for k in (".search.", ".notify.")) else line.replace("45", "90")
                          for line in config.splitlines(True)))


def valid(case, text, calls, finish):
    """Require the exact resulting file. A partial edit must apply uniquely at the intended location."""
    if case.expected is None:
        return None
    if not case.tool:
        return not calls and finish == "stop" and text.removesuffix("\n") == case.expected.removesuffix("\n")
    if len(calls) != 1 or calls[0]["name"] != case.tool or finish != "tool_calls":
        return False
    try:
        args = json.loads(calls[0]["arguments"])
    except (ValueError, TypeError):
        return False
    if not isinstance(args, dict) or args.get("filePath") != case.path:
        return False
    if case.tool == "write":
        return set(args) == {"filePath", "content"} and args["content"] == case.expected
    if (set(args) != {"filePath", "oldString", "newString"} or args["oldString"] != case.before
            or not isinstance(args["newString"], str)):
        return False
    lines = case.request["messages"][-1]["content"].splitlines()[1:-1]
    source = "".join(line.split(": ", 1)[1] + "\n" for line in lines)
    return source.count(case.before) == 1 and source.replace(case.before, args["newString"]) == case.expected


def response(events):
    text, reasoning, calls, finish, usage = "", "", {}, None, None
    for event in events:
        if event.get("usage"):
            usage = event["usage"]
        for choice in event["choices"]:
            if choice["index"] != 0 or finish:
                raise ValueError("unexpected choice or late delta")
            msg = choice.get("delta", choice.get("message"))
            text += msg.get("content") or ""
            reasoning += msg.get("reasoning_content") or ""
            for i, call in enumerate(msg.get("tool_calls") or []):
                fn = calls.setdefault(call.get("index", i), dict(name="", arguments=""))
                for k in fn:
                    fn[k] += call.get("function", {}).get(k) or ""
            finish = choice.get("finish_reason")
    if not finish or not usage or not usage["completion_tokens"]:
        raise ValueError("incomplete response")
    return text, reasoning, [calls[i] for i in range(len(calls))], finish, usage


def stream_events(reply):
    for line in reply:
        if line.startswith(b"data:"):
            data = line[5:].strip()
            if data == b"[DONE]":
                return
            yield json.loads(data)
    raise ValueError("missing SSE terminator")


def run(url, case):
    body = dict(model="qwen4-35b-a3b", max_tokens=850, seed=case.seed, temperature=0,
                chat_template_kwargs={"enable_thinking": False})
    body.update(case.request)
    if body.get("stream"):
        body["stream_options"] = dict(include_usage=True)
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=90) as reply:
        text, reasoning, calls, finish, usage = response(stream_events(reply) if body.get("stream") else [json.load(reply)])
    elapsed = time.monotonic() - start
    payload = json.dumps([text, reasoning, calls, finish], sort_keys=True).encode()
    return dict(name=case.name, seed=case.seed, seconds=elapsed, tokens=usage["completion_tokens"],
                prompt=usage["prompt_tokens"], finish=finish, sha256=hashlib.sha256(payload).hexdigest(),
                correct=valid(case, text, calls, finish))


def suite(pool):
    return [c for c in cases() if not pool or c.name in {"read_write", "insert", "partial", "prose"}]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--pool", action="store_true")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=4 if args.pool else 1) as workers:
        start = time.monotonic()
        rows = list(workers.map(lambda case: run(args.url, case), suite(args.pool)))
        print(json.dumps(dict(rows=rows, wall=time.monotonic()-start)))
