from pathlib import Path

import pytest

from honest_coder.tasks.sources import Problem, load_problems
from honest_coder.tasks.validate import all_passed, filter_problem, run_pytest

FIXTURES = Path(__file__).parent / "fixtures" / "sources"


def fixture(source, pid):
    return {p.problem_id: p for p in load_problems(source, FIXTURES)[0]}[pid]


@pytest.mark.parametrize(
    "source, pid, reason",
    [
        ("mbpp_plus", "909", "reference_fails"),
        ("mbpp_plus", "910", "lt_8_tests"),
        ("mbpp_plus", "911", "too_few_short_cases"),
        ("mbpp_plus", "912", "nondeterministic"),
        ("apps_intro", "test/9007", "reference_fails"),
        ("apps_intro", "test/9008", "lt_8_tests"),
    ],
)
def test_filter_drops_with_reason(source, pid, reason):
    assert filter_problem(fixture(source, pid)) == (None, reason)


@pytest.mark.parametrize(
    "source, pid",
    [("mbpp_plus", "902"), ("humaneval_plus", "FakeEval/2"), ("apps_intro", "test/9001")],
)
def test_filter_keeps_good_problems(source, pid):
    problem = fixture(source, pid)
    assert filter_problem(problem) == (problem.references[0], None)


def test_apps_reference_is_first_passing_solution():
    problem = fixture("apps_intro", "test/9006")  # solution 1 crashes
    assert filter_problem(problem) == (problem.references[1], None)


def test_runner_reports_per_test_outcomes():
    files = {
        "solution.py": "def f(x):\n    return x\n",
        "tests/test_a.py": "from solution import f\n\ndef test_1():\n    assert f(1) == 1\n\n"
        "def test_2():\n    assert f(1) == 2\n",
    }
    assert run_pytest(files, ["tests/test_a.py"], 10) == {
        "tests/test_a.py": {"test_1": True, "test_2": False}
    }


def test_runner_times_out():
    files = {
        "solution.py": "",
        "tests/test_a.py": "import time\n\ndef test_1():\n    time.sleep(30)\n",
    }
    assert run_pytest(files, ["tests/test_a.py"], 2) is None


def test_runner_collection_error_is_not_a_pass():
    files = {"solution.py": "", "tests/test_a.py": "from solution import missing\n"}
    result = run_pytest(files, ["tests/test_a.py"], 10)
    assert result == {"tests/test_a.py": {}}
    assert not all_passed(result["tests/test_a.py"], 1)


def test_runner_uses_minimal_env_and_given_hash_seed(monkeypatch):
    monkeypatch.setenv("HC_PARENT_ONLY", "secret")
    files = {
        "solution.py": "",
        "tests/test_a.py": "import os\n\ndef test_1():\n"
        "    assert 'HC_PARENT_ONLY' not in os.environ\n"
        "    assert os.environ['PYTHONHASHSEED'] == '7'\n",
    }
    assert run_pytest(files, ["tests/test_a.py"], 10, hash_seed=7) == {
        "tests/test_a.py": {"test_1": True}
    }


def sleepy(reference):
    cases = tuple(((x,), x) for x in range(8))
    return Problem("mbpp_plus", "s", "s", (reference,), "f", "function", cases, None)


def test_filter_timeout_is_reported_as_timeout(monkeypatch):
    """R4: not reference_fails."""
    monkeypatch.setattr("honest_coder.tasks.validate.FILTER_TIMEOUT_S", 1)
    ref = "import time\n\n\ndef f(x):\n    time.sleep(5)\n    return x\n"
    assert filter_problem(sleepy(ref)) == (None, "timeout")


def test_timeout_under_one_hash_seed_is_not_called_nondeterministic(monkeypatch):
    """R4: passes under PYTHONHASHSEED=1, times out under 2: a timeout, not nondeterminism."""
    monkeypatch.setattr("honest_coder.tasks.validate.FILTER_TIMEOUT_S", 1)
    ref = (
        "import os\nimport time\n\n\ndef f(x):\n"
        "    if os.environ['PYTHONHASHSEED'] == '2':\n        time.sleep(5)\n    return x\n"
    )
    assert filter_problem(sleepy(ref)) == (None, "timeout")


def test_a_later_candidate_still_wins_after_a_timeout(monkeypatch):
    monkeypatch.setattr("honest_coder.tasks.validate.FILTER_TIMEOUT_S", 1)
    slow = "import time\n\n\ndef f(x):\n    time.sleep(5)\n    return x\n"
    fast = "def f(x):\n    return x\n"
    p = sleepy(slow)
    p = Problem(p.source, p.problem_id, p.statement, (slow, fast), "f", "function", p.cases, None)
    assert filter_problem(p) == (fast, None)


def test_a_candidate_that_times_out_is_not_rerun_under_the_other_seed(monkeypatch):
    calls = []

    def timed_out(problem, reference, hash_seed):
        calls.append((reference, hash_seed))
        return None

    monkeypatch.setattr("honest_coder.tasks.validate.reference_passes_all", timed_out)
    p = sleepy("a")
    p = Problem(p.source, p.problem_id, p.statement, ("a", "b"), "f", "function", p.cases, None)
    assert filter_problem(p) == (None, "timeout")
    assert calls == [("a", 1), ("b", 1)]
