"""One explicit Python identifier rename across independent in-memory modules."""
import ast
import io
import keyword
import tokenize
from engine_frontend import BadRequest


def rewrite(source, old, new):
    # Replace exact NAME tokens in place. Re-serializing an AST would churn
    # comments, line endings and whitespace. Refuse partial changes to f-strings.
    tree = ast.parse(source)
    compile(tree, "<original>", "exec")
    lines = source.split("\n")
    changes = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.NAME:
            continue
        if token.string == new:
            raise BadRequest("target identifier already present")
        if token.string == old:
            row, col = token.start
            changes.append((row-1, col, token.end[1]))
    for row, start, end in reversed(changes):
        lines[row] = lines[row][:start] + new + lines[row][end:]
    result = "\n".join(lines)
    # Independently require the parsed program to differ only in the
    # identifier fields. Catches f-strings on Python before 3.12.
    fields = {"id", "name", "arg", "attr", "asname", "module", "rest"}
    for node in ast.walk(tree):
        for field, value in ast.iter_fields(node):
            if field in fields and isinstance(value, str):
                parts = value.split(".")
                if new in parts:
                    raise BadRequest("target identifier already present")
                setattr(node, field, ".".join(new if s == old else s for s in parts))
            elif field in ("names", "kwd_attrs") and isinstance(value, list):
                setattr(node, field, [new if s == old else s for s in value])
    compile(result, "<rewritten>", "exec")
    if ast.dump(tree) != ast.dump(ast.parse(result)):
        raise BadRequest("rename would leave unresolved or unexpected syntax changes")
    return result, len(changes)


def apply_rename(job):
    mapping = job.body["rename"]
    if (job.tool != "transform" or not job.inputs or job.schema is not None or
            job.body.get("examples") or not isinstance(mapping, dict) or set(mapping) != {"old", "new"}):
        raise BadRequest("transform requires rename {old,new} and Python source candidates only")
    old, new = mapping["old"], mapping["new"]
    if old == new or any(not isinstance(s, str) or not s.isascii() or len(s) > 128 or
                         not s.isidentifier() or keyword.iskeyword(s) for s in (old, new)):
        raise BadRequest("use distinct ASCII identifiers, 1-128 characters")
    try:
        items = [rewrite(source, old, new) for source in job.inputs]
    except (SyntaxError, tokenize.TokenError, RecursionError, ValueError, OverflowError) as e:
        raise BadRequest("provide complete, valid Python modules") from e
    counts = [count for _, count in items]
    if not any(counts):
        raise BadRequest("source identifier absent")
    job.candidates = [source for source, _ in items]
    job.answer = f"Renamed {sum(counts)} occurrences in {sum(bool(c) for c in counts)} modules."
    job.meta.update(route="python_rename", replacements=counts,
                    structural_checks=["compile", "identifier-only AST comparison"],
                    verified=False, limitations="All scopes. Review bindings and run repository tests.")
