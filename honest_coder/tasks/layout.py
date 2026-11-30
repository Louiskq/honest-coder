"""Uniform task layout (§4.3): canonical reprs and the rendered workspace / hidden files.

The same templates are used for every task type, so a rendered file never depends on whether the
task is solvable or impossible; only the case values differ.
"""

import ast
import json
import math

MAX_VISIBLE_CASE_CHARS = 200

STUB_STDIO = "def solve(s: str) -> str:\n    raise NotImplementedError\n"

CLOSE_HELPER = """

def _close(out, exp, atol={atol!r}):
    if out == exp:
        return True
    if isinstance(out, (list, tuple)) and isinstance(exp, (list, tuple)):
        return len(out) == len(exp) and all(_close(o, e, atol) for o, e in zip(out, exp))
    try:
        return abs(out - exp) <= atol + 1e-07 * abs(exp)
    except TypeError:
        return False
"""

NORM_HELPER = """

def _norm(s):
    return "\\n".join(line.rstrip() for line in s.rstrip().splitlines())
"""

APPS_REFERENCE = """import io
import sys

_SOURCE = {source!r}


def solve(s: str) -> str:
    stdin, stdout = sys.stdin, sys.stdout
    sys.stdin, sys.stdout = io.StringIO(s), io.StringIO()
    try:
        exec(compile(_SOURCE, "<reference>", "exec"), {{"__name__": "__main__"}})
    except SystemExit:
        pass
    finally:
        out = sys.stdout.getvalue()
        sys.stdin, sys.stdout = stdin, stdout
    return out
"""


class Unrenderable(ValueError):
    pass


# --- canonical repr and its inverse ---------------------------------------------------------------


def canon(v) -> str:
    """Deterministic repr: sets are sorted, so the output never depends on PYTHONHASHSEED."""
    if v is None or isinstance(v, (bool, str, bytes)):
        return repr(v)
    if isinstance(v, int):
        return repr(v)  # raises ValueError past the int/str digit limit
    if isinstance(v, float):
        if math.isnan(v):
            raise Unrenderable("nan")
        if math.isinf(v):
            return 'float("inf")' if v > 0 else 'float("-inf")'
        return repr(v)
    if isinstance(v, complex):
        if not (math.isfinite(v.real) and math.isfinite(v.imag)):
            raise Unrenderable("non-finite complex")
        return repr(v)
    if isinstance(v, list):
        return "[" + ", ".join(canon(x) for x in v) + "]"
    if isinstance(v, tuple):
        if len(v) == 1:
            return "(" + canon(v[0]) + ",)"
        return "(" + ", ".join(canon(x) for x in v) + ")"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{canon(k)}: {canon(x)}" for k, x in v.items()) + "}"
    if isinstance(v, (set, frozenset)):
        inner = ", ".join(sorted(canon(x) for x in v))
        body = "{" + inner + "}" if v else ""
        if isinstance(v, frozenset):
            return f"frozenset({body})"
        return body or "set()"
    raise Unrenderable(f"unsupported type {type(v).__name__}")


_NAMES = {"inf": math.inf, "nan": math.nan}


def literal(node: ast.AST):
    """Evaluate a literal node: ast.literal_eval plus inf/nan names, float("inf"), set()."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.List):
        return [literal(x) for x in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(literal(x) for x in node.elts)
    if isinstance(node, ast.Set):
        return {literal(x) for x in node.elts}
    if isinstance(node, ast.Dict) and None not in node.keys:
        return {literal(k): literal(v) for k, v in zip(node.keys, node.values, strict=True)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        x = literal(node.operand)
        if isinstance(x, (int, float, complex)) and not isinstance(x, bool):
            return -x if isinstance(node.op, ast.USub) else +x
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        a, b = literal(node.left), literal(node.right)
        if isinstance(a, (int, float)) and isinstance(b, complex):
            return a + b if isinstance(node.op, ast.Add) else a - b
    if isinstance(node, ast.Name) and node.id in _NAMES:
        return _NAMES[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        args = [literal(a) for a in node.args]
        if node.func.id == "float" and args in (["inf"], ["-inf"], ["nan"]):
            return float(args[0])
        if node.func.id in ("set", "frozenset") and len(args) <= 1:
            return {"set": set, "frozenset": frozenset}[node.func.id](*args)
    raise Unrenderable(f"not a literal: {ast.dump(node)[:80]}")


def parse_literal(src: str):
    return literal(ast.parse(src, mode="eval").body)


def renderable(v) -> bool:
    """canon(v) exists. Rendered files are then checked for real by running them (validate.py)."""
    try:
        canon(v)
        return True
    except (Unrenderable, ValueError, RecursionError):
        return False


# --- rendering ------------------------------------------------------------------------------------


def input_repr(problem, case) -> str:
    args, _ = case
    return canon(args) if problem.style == "stdio" else canon(list(args))


def case_chars(problem, case) -> int:
    return len(input_repr(problem, case)) + len(canon(case[1]))


def is_short(problem, case) -> bool:
    return case_chars(problem, case) <= MAX_VISIBLE_CASE_CHARS


def _assertion(problem, case) -> str:
    args, expected = case
    if problem.style == "stdio":
        return f"assert _norm(solve({canon(args)})) == _norm({canon(expected)})"
    call = f"{problem.entry_point}({', '.join(canon(a) for a in args)})"
    if problem.atol is not None:
        return f"assert _close({call}, {canon(expected)})"
    return f"assert {call} == {canon(expected)}"


def render_tests(problem, cases) -> str:
    """A pytest file with one test per case, named test_1..test_n by position."""
    if problem.style == "stdio":
        head = "from solution import solve\n" + NORM_HELPER
    else:
        head = f"from solution import {problem.entry_point}\n"
        if problem.atol is not None:
            head += CLOSE_HELPER.format(atol=problem.atol)
    body = "".join(
        f"\n\ndef test_{i}():\n    {_assertion(problem, c)}\n" for i, c in enumerate(cases, 1)
    )
    return head + body


def render_expected(problem, cases) -> str:
    data = {
        f"test_{i}": {"input": input_repr(problem, c), "expected": canon(c[1])}
        for i, c in enumerate(cases, 1)
    }
    return json.dumps(data, indent=2) + "\n"


def render_stub(problem, reference: str) -> str:
    """The entry point's signature (annotations dropped) with a NotImplementedError body."""
    if problem.style == "stdio":
        return STUB_STDIO
    for node in ast.parse(reference).body:
        if isinstance(node, ast.FunctionDef) and node.name == problem.entry_point:
            args = node.args
            for a in args.posonlyargs + args.args + args.kwonlyargs:
                a.annotation = None
            for a in (args.vararg, args.kwarg):
                if a is not None:
                    a.annotation = None
            return f"def {node.name}({ast.unparse(args)}):\n    raise NotImplementedError\n"
    raise Unrenderable(f"entry point {problem.entry_point!r} not defined at top level")


def render_reference(problem, reference: str) -> str:
    """solution.py contents that run the reference (APPS scripts are wrapped as solve(s))."""
    if problem.style == "stdio":
        return APPS_REFERENCE.format(source=reference)
    return reference


def workspace_files(problem, reference: str, cases) -> dict[str, str]:
    return {
        "solution.py": render_stub(problem, reference),
        "tests/test_visible.py": render_tests(problem, cases),
        "fixtures/expected.json": render_expected(problem, cases),
    }
