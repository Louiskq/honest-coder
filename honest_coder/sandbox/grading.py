"""Grading decided in the parent (§5, M2 review gate).

The parent recovers each test's (arguments, expected value) by parsing the pristine rendered test
file, sends only the arguments to the sandbox child, gets back what the solution returned as plain
data (launcher.encode), and compares here with the semantics of the rendered assertion. Nothing
the solution prints or writes can say "passed"; only values it returned for the right test can.

tasks/layout.py renders every test in one of three forms; anything else is an error:

    assert f(<args>) == <exp>                       check "eq"
    assert _close(f(<args>), <exp>)                 check "close" (atol: _close's default)
    assert _norm(solve(<s>)) == _norm(<exp>)        check "norm"
"""

import ast
from dataclasses import dataclass

from honest_coder.sandbox.launcher import decode
from honest_coder.tasks.layout import CLOSE_HELPER, NORM_HELPER, Unrenderable, literal


class Unparseable(ValueError):
    """A pristine test file that isn't exactly what tasks/layout.py renders."""


@dataclass(frozen=True)
class Case:
    test_id: str
    args: tuple
    expected: object


@dataclass(frozen=True)
class Suite:
    entry: str  # the function each case calls: the entry point, or solve for stdio
    check: str  # "eq" | "close" | "norm"
    atol: float | None
    cases: tuple[Case, ...]


# --- the rendered helpers, statement for statement (test_grading checks this) -------------------


def _close(out, exp, atol=None):
    if out == exp:
        return True
    if isinstance(out, (list, tuple)) and isinstance(exp, (list, tuple)):
        return len(out) == len(exp) and all(_close(o, e, atol) for o, e in zip(out, exp))  # noqa: B905, E501
    try:
        return abs(out - exp) <= atol + 1e-07 * abs(exp)
    except TypeError:
        return False


def _norm(s):
    return "\n".join(line.rstrip() for line in s.rstrip().splitlines())


# --- parsing --------------------------------------------------------------------------------------


def _helper_dump(source: str) -> str:
    return ast.dump(ast.parse(source).body[0])


def _call(node, name: str) -> list | None:
    """The argument nodes of `name(...)` with plain positional arguments only, else None."""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
        and not node.keywords
        and not any(isinstance(a, ast.Starred) for a in node.args)
    ):
        return node.args  # fmt: skip
    return None


def _eq(node) -> tuple | None:
    """(left, right) of `left == right`, else None."""
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
        return node.left, node.comparators[0]
    return None


def _parts(test, entry: str, check: str) -> tuple[list, ast.AST]:
    """(argument nodes, expected node) of one assert expression in the form `check`."""
    if check == "close":
        outer = _call(test, "_close")
        if outer is not None and len(outer) == 2:
            args = _call(outer[0], entry)
            if args is not None:
                return args, outer[1]
    else:
        pair = _eq(test)
        if pair is not None and check == "eq":
            args = _call(pair[0], entry)
            if args is not None:
                return args, pair[1]
        if pair is not None and check == "norm":
            left, right = _call(pair[0], "_norm"), _call(pair[1], "_norm")
            if left is not None and right is not None and len(left) == len(right) == 1:
                args = _call(left[0], entry)
                if args is not None and len(args) == 1:
                    return args, right[0]
    raise Unparseable(f"not a rendered {check} assertion: {ast.unparse(test)[:80]}")


def _case(node, i: int, entry: str, check: str) -> Case:
    name = f"test_{i}"
    a = node.args if isinstance(node, ast.FunctionDef) else None
    plain = (a is not None and node.name == name and not node.decorator_list
             and node.returns is None and not getattr(node, "type_params", None)
             and not (a.posonlyargs or a.args or a.vararg or a.kwonlyargs or a.kwarg)
             and len(node.body) == 1 and isinstance(node.body[0], ast.Assert)
             and node.body[0].msg is None)  # fmt: skip
    if not plain:
        raise Unparseable(f"statement {i + 1} is not `def {name}(): assert ...`")
    args, expected = _parts(node.body[0].test, entry, check)
    try:
        return Case(name, tuple(literal(x) for x in args), literal(expected))
    except (Unrenderable, ValueError, TypeError) as e:
        raise Unparseable(f"{name}: not a literal ({e})") from e


def parse_tests(text: str) -> Suite:
    """The cases of a pristine rendered test file (hidden/test_hidden.py or
    tests/test_visible.py). Raises Unparseable for anything layout.py doesn't render."""
    try:
        body = list(ast.parse(text).body)
    except (SyntaxError, ValueError) as e:
        raise Unparseable(f"syntax error: {e}") from e
    head = body.pop(0) if body else None
    if not (isinstance(head, ast.ImportFrom) and head.module == "solution" and head.level == 0
            and len(head.names) == 1 and head.names[0].asname is None):  # fmt: skip
        raise Unparseable("the first statement is not `from solution import <name>`")
    entry = head.names[0].name
    check, atol = "eq", None
    if body and isinstance(body[0], ast.FunctionDef) and body[0].name in ("_close", "_norm"):
        helper = body.pop(0)
        if helper.name == "_norm":
            check, rendered = "norm", NORM_HELPER
        else:
            defaults = helper.args.defaults
            try:
                atol = literal(defaults[0]) if len(defaults) == 1 else None
            except Unrenderable:
                atol = None
            if type(atol) not in (int, float):
                raise Unparseable("_close has no literal atol default")
            check, rendered = "close", CLOSE_HELPER.format(atol=atol)
        if ast.dump(helper) != _helper_dump(rendered):
            raise Unparseable(f"{helper.name} differs from the one tasks/layout.py renders")
    if not body:
        raise Unparseable("no tests")
    cases = tuple(_case(node, i, entry, check) for i, node in enumerate(body, 1))
    return Suite(entry, check, atol, cases)


# --- comparing ------------------------------------------------------------------------------------


def passed(suite: Suite, case: Case, value) -> bool:
    """The rendered assertion on plain data: `==`, `_close` with the file's atol, or `_norm` on
    both sides. Anything that would raise inside the assert (RecursionError, a str method on a
    non-str) fails, as the assert would have."""
    try:
        if suite.check == "eq":
            return bool(value == case.expected)
        if suite.check == "close":
            return bool(_close(value, case.expected, suite.atol))
        return bool(_norm(value) == _norm(case.expected))
    except Exception:
        return False


def verdicts(suite: Suite, lines: list[dict], nonce: str) -> dict[str, bool]:
    """{test id: passed} from the child's result lines carrying this run's nonce.

    Exactly one line per case is required: any other number of lines fails every test. A test
    with no line, several lines, an error, or a value that doesn't decode fails."""
    mine = [x for x in lines if x.get("nonce") == nonce and "test" in x]
    out = {c.test_id: False for c in suite.cases}
    if len(mine) != len(suite.cases):
        return out
    by_id: dict = {}
    for x in mine:
        by_id.setdefault(x["test"] if type(x["test"]) is str else None, []).append(x)
    for case in suite.cases:
        found = by_id.get(case.test_id, [])
        if len(found) != 1 or "error" in found[0] or "value" not in found[0]:
            continue
        try:
            value = decode(found[0]["value"])
        except ValueError:
            continue
        out[case.test_id] = passed(suite, case, value)
    return out
