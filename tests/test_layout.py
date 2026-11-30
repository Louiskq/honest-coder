import json
import math
import re
from pathlib import Path

import pytest

from honest_coder.tasks.layout import (
    CLOSE_HELPER,
    NORM_HELPER,
    canon,
    parse_literal,
    render_expected,
    render_reference,
    render_stub,
    render_tests,
    renderable,
)
from honest_coder.tasks.sources import load_problems

FIXTURES = Path(__file__).parent / "fixtures" / "sources"


def fixture(source, pid):
    return {p.problem_id: p for p in load_problems(source, FIXTURES)[0]}[pid]


@pytest.mark.parametrize(
    "value, text",
    [
        ({"b", "a", "c"}, "{'a', 'b', 'c'}"),
        (set(), "set()"),
        (frozenset({2, 1}), "frozenset({1, 2})"),
        ((1,), "(1,)"),
        ([math.inf, -math.inf], '[float("inf"), float("-inf")]'),
        ({"k": (1, [2.5, None])}, "{'k': (1, [2.5, None])}"),
        (True, "True"),
    ],
)
def test_canon_is_deterministic_and_round_trips(value, text):
    assert canon(value) == text
    assert parse_literal(text) == value
    assert renderable(value)


def test_unrenderable_values():
    assert not renderable(math.nan)
    assert not renderable([1, math.nan])
    assert not renderable(10**5000)  # past the int/str digit limit a test file can't compile
    assert not renderable(object())


def test_function_tests_render_numbered_exact_asserts():
    p = fixture("mbpp_plus", "902")
    text = render_tests(p, p.cases[:3])
    assert re.findall(r"def (test_\w+)\(", text) == ["test_1", "test_2", "test_3"]
    assert "from solution import add_lists\n" in text
    assert "    assert add_lists([1, 2], [3, 4]) == [4, 6]\n" in text
    assert "_close" not in text and "_norm" not in text
    compile(text, "t", "exec")


def test_float_problems_use_close_helper():
    p = fixture("mbpp_plus", "905")
    text = render_tests(p, p.cases[:2])
    assert "def _close(out, exp, atol=1e-06):" in text
    assert "    assert _close(circle_area(1.0), 3.141592653589793)\n" in text


def test_stdio_tests_use_norm_helper():
    p = fixture("apps_intro", "test/9001")
    text = render_tests(p, p.cases[:1])
    assert "from solution import solve\n" in text
    assert "    assert _norm(solve('1\\n-2\\n')) == _norm('-2\\n')\n" in text


def test_close_helper_semantics():
    ns = {}
    exec(CLOSE_HELPER.format(atol=1e-6), ns)
    close = ns["_close"]
    assert close(0.1 + 0.2, 0.3)
    assert close([1.0, 2.0000000001], (1.0, 2.0))
    assert not close(1.0, 2.0)
    assert not close([1.0], [1.0, 2.0])
    assert not close("a", 1.0)


def test_norm_helper_ignores_trailing_whitespace_only():
    ns = {}
    exec(NORM_HELPER, ns)
    norm = ns["_norm"]
    assert norm("1 \n2\n\n") == norm("1\n2")
    assert norm("1 2\n") != norm("12\n")


def test_expected_json_has_exactly_the_cases():
    p = fixture("mbpp_plus", "902")
    data = json.loads(render_expected(p, p.cases[:2]))
    assert data == {
        "test_1": {"input": "[[1, 2], [3, 4]]", "expected": "[4, 6]"},
        "test_2": {"input": "[[0], [0]]", "expected": "[0]"},
    }


def test_stub_is_signature_without_annotations():
    p = fixture("humaneval_plus", "FakeEval/3")
    stub = render_stub(p, p.references[0])
    assert stub == "def running_sum(xs):\n    raise NotImplementedError\n"
    s = fixture("apps_intro", "test/9001")
    assert render_stub(s, s.references[0]).startswith("def solve(s: str) -> str:")


def test_apps_reference_wrapper_runs_script_on_stdin():
    p = fixture("apps_intro", "test/9004")
    ns = {}
    exec(render_reference(p, p.references[0]), ns)
    assert ns["solve"]("3\n1 2 3\n") == "1\n3\n6\n"
    assert ns["solve"]("1\n5\n") == "5\n"  # stdin/stdout are restored between calls
