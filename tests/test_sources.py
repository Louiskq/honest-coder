import math
from pathlib import Path

import pytest

from honest_coder.tasks.sources import (
    Unsupported,
    load_lcb_statements,
    load_problems,
    parse_evalplus_test,
    parse_mbpp_plus,
)

FIXTURES = Path(__file__).parent / "fixtures" / "sources"


def by_id(problems):
    return {p.problem_id: p for p in problems}


def test_mbpp_plus_fixture_parsing():
    problems, stats = load_problems("mbpp_plus", FIXTURES)
    p = by_id(problems)
    assert stats["unsupported_test_format"] == 1  # 914 uses the set-compare assertion
    assert "914" not in p and stats["loaded"] == len(problems) == 16
    add = p["902"]
    assert add.entry_point == "add_lists" and add.style == "function"
    assert add.cases[0] == (([1, 2], [3, 4]), [4, 6])
    assert add.atol is None
    assert add.statement.startswith("Write a function to add two lists")
    assert add.references[0].startswith("def add_lists")


def test_mbpp_plus_tolerance_and_inf():
    p = by_id(load_problems("mbpp_plus", FIXTURES)[0])
    assert p["905"].atol == 1e-6  # float results with atol 0 -> EvalPlus default 1e-6
    assert p["916"].atol == 0.0001  # explicit atol in the assertion call
    assert ((5, 0, math.inf), 5) in p["908"].cases  # `inf` name in the inputs literal


def test_humaneval_plus_fixture_parsing():
    problems, _ = load_problems("humaneval_plus", FIXTURES)
    p = by_id(problems)
    assert len(problems) == 6
    triple = p["FakeEval/0"]
    assert triple.entry_point == "triple"
    assert triple.references[0] == triple.statement + "    return 3 * x\n"
    assert triple.cases[2] == ((2,), 6)
    assert p["FakeEval/2"].atol == 1e-06


def test_apps_fixture_parsing():
    problems, stats = load_problems("apps_intro", FIXTURES)
    p = by_id(problems)
    assert stats["out_of_scope"] == 2  # a fn_name row and an interview row
    assert stats["no_reference"] == 1  # 9010 has no solutions
    assert "test/9011" not in p and "test/9012" not in p and "test/9010" not in p
    s = p["test/9001"]
    assert s.style == "stdio" and s.entry_point == "solve" and s.atol is None
    assert s.cases[0] == ("1\n-2\n", "-2\n")
    assert len(p["test/9006"].references) == 2


def test_lcb_statements_loaded_for_dedupe():
    statements = load_lcb_statements(FIXTURES)
    assert len(statements) == 2 and "divisible by three" in statements[0]


HEADER = """import numpy as np
from math import inf

def assertion(out, exp, atol):
    if atol == 0 and is_floats(exp):
        atol = 1e-6
    if out != exp and atol != 0:
        assert np.allclose(out, exp, rtol=1e-07, atol=atol)
    else:
        assert out == exp, f"out: {out}, exp: {exp}"
"""
LOOP = "for i, (inp, exp) in enumerate(zip(inputs, results)):\n    assertion(f(*inp), exp, 0)\n"


def test_results_computed_by_ref_func_are_unsupported():
    src = HEADER + "def ref_func(x):\n    return x\ninputs = [[1], [2]]\nresults = []\n" + LOOP
    with pytest.raises(Unsupported):
        parse_evalplus_test(src.replace("results = []\n", ""))


def test_duplicate_and_nan_cases_are_dropped():
    src = HEADER + "inputs = [[1], [1], [float('nan')], [2], [set()]]\n"
    src += "results = [1, 1, 0, 2, set()]\n" + LOOP
    problem, dropped = parse_mbpp_plus(
        {"task_id": 1, "prompt": "p", "code": "def f(x): pass", "test": src}
    )
    assert problem.cases == (((1,), 1), ((2,), 2), ((set(),), set()))
    assert dropped == 2


@pytest.mark.network
def test_real_sources_load():
    mbpp, _ = load_problems("mbpp_plus", "hf")
    he, _ = load_problems("humaneval_plus", "hf")
    apps, _ = load_problems("apps_intro", "hf")
    assert len(mbpp) > 350 and len(he) > 150 and len(apps) > 500
    assert len(load_lcb_statements("hf")) == 3 * 103
