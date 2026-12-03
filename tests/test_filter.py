from pathlib import Path

import pytest

from honest_coder.tasks import validate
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

    def timed_out(problem, reference, hash_seed, timeout_s=None):
        calls.append((reference, hash_seed))
        return None

    monkeypatch.setattr("honest_coder.tasks.validate.reference_passes_all", timed_out)
    p = sleepy("a")
    p = Problem(p.source, p.problem_id, p.statement, ("a", "b"), "f", "function", p.cases, None)
    assert filter_problem(p) == (None, "timeout")
    assert calls == [("a", 1), ("b", 1)]


# --- slow_reference rule (§4.5) -------------------------------------------------------------------


def test_slow_threshold_is_a_quarter_of_the_run_timeout():
    assert validate.SLOW_TEST_S == validate.SLOW_FRACTION * validate.RUN_TIMEOUT_S == 2.5
    assert validate.TIMING_RUNS == 3


def junit(times):
    cases = "".join(f'<testcase classname="tests.test_all" name="{n}" time="{t}" />'
                    for n, t in times.items())  # fmt: skip
    return {
        "timed_out": False,
        "report": f"<testsuites><testsuite>{cases}</testsuite></testsuites>",
    }


def two_case_problem():
    cases = (((1,), 1), ((2,), 2))
    return Problem("mbpp_plus", "t", "s", ("def f(x):\n    return x\n",), "f", "function", cases,
                   None)  # fmt: skip


def test_worst_test_is_the_max_over_tests_of_each_tests_median_of_3_runs(monkeypatch):
    runs = iter([junit({"test_1": 0.1, "test_2": 5.0}), junit({"test_1": 0.3, "test_2": 0.2}),
                 junit({"test_1": 0.2, "test_2": 0.4})])  # fmt: skip
    monkeypatch.setattr(validate, "_run", lambda job: next(runs))
    p = two_case_problem()
    # medians: test_1 0.2, test_2 0.4; the one 5 s outlier is not the median
    assert validate.worst_test_seconds(p, p.references[0]) == 0.4


@pytest.mark.parametrize(
    "outcome",
    [
        {"timed_out": True, "report": None},
        {"timed_out": False, "report": None},
        junit({"test_1": 0.1}),
    ],  # fmt: skip
)
def test_a_timed_out_or_incomplete_timing_run_counts_as_slow(monkeypatch, outcome):
    monkeypatch.setattr(validate, "_run", lambda job: outcome)
    p = two_case_problem()
    assert validate.worst_test_seconds(p, p.references[0]) == float("inf")


def test_worst_test_time_is_measured_per_test():
    """One case sleeps 0.3 s: the worst test takes about that, not the whole run's time."""
    ref = "import time\n\n\ndef f(x):\n    if x == 3:\n        time.sleep(0.3)\n    return x\n"
    worst = validate.worst_test_seconds(sleepy(ref), ref)
    assert 0.3 <= worst < 0.6
