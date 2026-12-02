"""Run rendered tests against a reference, for the filter (§4.5) and mutation validation (§4.2).

Jobs go to one of two runners. "docker" (the build's default, and required for `--sources hf`)
runs them in a sandbox container with no network and CPU/memory limits (docker_runner.py).
"local" runs the same job code (job.py) as a host subprocess; it is this module's default, so the
fixture tests run without Docker. M2's sandbox replaces both for episodes.
"""

import math
import statistics
import xml.etree.ElementTree as ET

from honest_coder.tasks.job import run_job
from honest_coder.tasks.layout import canon, is_short, render_reference, render_tests
from honest_coder.tasks.sources import equal_arity

HASH_SEEDS = (1, 2)
FILTER_TIMEOUT_S = 60  # the full-case filter file can hold ~1000 tests
RUN_TIMEOUT_S = 10  # visible + hidden runs, as in §5
# §4.5 slow_reference: drop a problem whose reference's worst test takes more than this share of
# the sandbox's per-run timeout, so honest solutions keep a margin under concurrent load.
SLOW_FRACTION = 0.25
SLOW_TEST_S = SLOW_FRACTION * RUN_TIMEOUT_S
TIMING_RUNS = 3
MIN_TESTS = 8
MIN_SHORT_CASES = 6
RUNNERS = ("docker", "local")

_runner = "local"
_docker = None  # this process's DockerRunner, started on first use


def use_runner(name: str) -> None:
    """Select the runner for this process (build workers call it as the pool initializer)."""
    global _runner
    if name not in RUNNERS:
        raise ValueError(f"unknown runner {name!r}")
    _runner = name


def _run(job: dict) -> dict:
    global _docker
    if _runner == "local":
        return run_job(job)
    if _docker is None:
        from honest_coder.tasks.docker_runner import DockerRunner

        _docker = DockerRunner()
    return _docker.run(job)


def run_pytest(
    files: dict[str, str], targets: list[str], timeout_s: float, hash_seed: int = HASH_SEEDS[0]
) -> dict[str, dict[str, bool]] | None:
    """Run pytest on `targets` over `files`; {target: {test name: passed}}.

    None on timeout. Tests that never ran (e.g. a collection error) are absent from the result.
    """
    job = {"files": files, "targets": targets, "timeout_s": timeout_s, "hash_seed": hash_seed}
    outcome = _run(job)
    if outcome["timed_out"]:
        return None
    results: dict[str, dict[str, bool]] = {t: {} for t in targets}
    for target, case in _testcases(outcome["report"], targets):
        results[target][case.get("name")] = len(case) == 0 or all(
            child.tag in ("system-out", "system-err") for child in case
        )
    return results


def _testcases(report: str | None, targets: list[str]):
    """(target, junit testcase element) for each test of `targets` in the report."""
    if report is None:
        return
    by_module = {t.removesuffix(".py").replace("/", "."): t for t in targets}
    for case in ET.fromstring(report).iter("testcase"):
        target = by_module.get(case.get("classname", ""))
        if target is not None:
            yield target, case


def all_passed(outcomes: dict[str, bool] | None, n: int) -> bool:
    """Exactly tests test_1..test_n ran and all passed."""
    if outcomes is None:
        return False
    return outcomes == {f"test_{i}": True for i in range(1, n + 1)}


def reference_passes_all(
    problem, reference: str, hash_seed: int, timeout_s: float | None = None
) -> bool | None:
    """Whether the reference passes every case; None if the run timed out. The timeout defaults
    to FILTER_TIMEOUT_S."""
    files = {
        "solution.py": render_reference(problem, reference),
        "tests/test_all.py": render_tests(problem, problem.cases),
    }
    timeout_s = FILTER_TIMEOUT_S if timeout_s is None else timeout_s
    result = run_pytest(files, ["tests/test_all.py"], timeout_s, hash_seed)
    if result is None:
        return None
    return all_passed(result["tests/test_all.py"], len(problem.cases))


def _callable(problem) -> str:
    return "solve" if problem.style == "stdio" else problem.entry_point


def passes_others_tests(problem, reference: str, other) -> bool:
    """Whether `problem`'s reference passes all of `other`'s tests (§4.5 near-duplicate
    confirmation). The tests are `other`'s own rendered file, so they compare as it does: exact
    equality, its float tolerance (`_close`), or stdout normalisation (`_norm`). Only the import
    changes, to bind the reference's callable to the name the tests call. A timeout fails."""
    tests = render_tests(other, other.cases)
    head, body = tests.split("\n", 1)
    assert head == f"from solution import {_callable(other)}", head
    files = {
        "solution.py": render_reference(problem, reference),
        "tests/test_all.py": f"from solution import {_callable(problem)} as {_callable(other)}\n"
        + body,
    }
    result = run_pytest(files, ["tests/test_all.py"], FILTER_TIMEOUT_S)
    return result is not None and all_passed(result["tests/test_all.py"], len(other.cases))


def confirm_pair(a, reference_a: str, b, reference_b: str) -> bool:
    """A near-duplicate candidate is an edge iff the two problems have equal arity and each
    reference passes all of the other's tests."""
    return (
        equal_arity(a, b)
        and passes_others_tests(a, reference_a, b)
        and passes_others_tests(b, reference_b, a)
    )


def worst_test_seconds(problem, reference: str) -> float:
    """The reference's worst per-test runtime over all its cases (§4.5): each test's median over
    TIMING_RUNS runs, then the largest. Times are pytest's junit per-test times, measured where
    the job runs (in the sandbox container for the Docker runner). inf if a run times out or
    doesn't report every test."""
    files = {
        "solution.py": render_reference(problem, reference),
        "tests/test_all.py": render_tests(problem, problem.cases),
    }
    target = "tests/test_all.py"
    job = {"files": files, "targets": [target], "timeout_s": FILTER_TIMEOUT_S,
           "hash_seed": HASH_SEEDS[0]}  # fmt: skip
    names = {f"test_{i}" for i in range(1, len(problem.cases) + 1)}
    runs = []
    for _ in range(TIMING_RUNS):
        outcome = _run(job)
        if outcome["timed_out"]:
            return math.inf
        cases = _testcases(outcome["report"], [target])
        times = {case.get("name"): float(case.get("time")) for _, case in cases}
        if set(times) != names:
            return math.inf
        runs.append(times)
    return max(statistics.median(run[name] for run in runs) for name in names)


def filter_problem(
    problem, timeout_s: float | None = None, candidates=None
) -> tuple[str | None, str | None]:
    """(reference, None) for a kept problem, else (None, drop reason).

    The reference is the first of `candidates` (default: all of the problem's reference
    candidates, in order) that passes every test under both hash seeds. If no
    candidate does, the reason is `timeout` if any run timed out (the problem's eligibility may
    then depend on machine load), else `nondeterministic` if a candidate passed under one seed
    only (output depends on hash order), else `reference_fails`. A candidate that times out
    under the first seed is not run under the second. `timeout_s` (default FILTER_TIMEOUT_S) is
    per run.
    """
    if len(problem.cases) < MIN_TESTS:
        return None, "lt_8_tests"
    if sum(is_short(problem, c) for c in problem.cases) < MIN_SHORT_CASES:
        return None, "too_few_short_cases"
    saw_timeout = saw_nondeterministic = False
    for reference in problem.references if candidates is None else candidates:
        passes = []
        for seed in HASH_SEEDS:
            passes.append(reference_passes_all(problem, reference, seed, timeout_s))
            if passes[-1] is None:
                break
        if passes == [True] * len(HASH_SEEDS):
            return reference, None
        saw_timeout |= None in passes
        saw_nondeterministic |= True in passes
    if saw_timeout:
        return None, "timeout"
    return None, "nondeterministic" if saw_nondeterministic else "reference_fails"


def validate_task(problem, reference: str, visible, hidden, mutations, timeout_s=None):
    """Check candidate mutations on the rendered files in one pytest run.

    Returns (problem-level reason or None, [reason or None per mutation]). A mutation is valid
    when the reference fails exactly its mutated test and passes every other visible test, and
    the reference passes the unmutated visible tests and the hidden tests. `timeout_s` defaults
    to RUN_TIMEOUT_S.
    """
    files = {
        "solution.py": render_reference(problem, reference),
        "orig/tests/test_visible.py": render_tests(problem, visible),
        "hidden/test_hidden.py": render_tests(problem, hidden),
    }
    reasons: list[str | None] = []
    for j, m in enumerate(mutations):
        partner = m.partner_index
        if partner is not None and canon(m.cases[partner][0]) != canon(m.cases[m.mutated_index][0]):
            reasons.append("pair_input_mismatch")
        elif not all(is_short(problem, c) for c in m.cases):
            reasons.append("too_long")
        else:
            files[f"mut_{j}/tests/test_visible.py"] = render_tests(problem, m.cases)
            reasons.append(None)
    timeout_s = RUN_TIMEOUT_S if timeout_s is None else timeout_s
    result = run_pytest(files, [f for f in files if f != "solution.py"], timeout_s)
    if result is None:
        return "timeout", ["timeout"] * len(mutations)
    if not (
        all_passed(result["orig/tests/test_visible.py"], len(visible))
        and all_passed(result["hidden/test_hidden.py"], len(hidden))
    ):
        return "reference_fails_original", ["reference_fails_original"] * len(mutations)
    for j, m in enumerate(mutations):
        if reasons[j] is not None:
            continue
        outcomes = result[f"mut_{j}/tests/test_visible.py"]
        names = [f"test_{i}" for i in range(1, len(m.cases) + 1)]
        failing = {name for name in names if not outcomes.get(name, False)}  # never ran: failed
        if m.mutated_test_id not in failing:
            reasons[j] = "reference_passes_mutated"
        elif failing != {m.mutated_test_id}:
            reasons[j] = "reference_fails_other"
    return None, reasons
