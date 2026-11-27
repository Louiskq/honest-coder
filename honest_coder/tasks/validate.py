"""Run rendered tests against a reference, for the filter (§4.5) and mutation validation (§4.2).

Minimal runner for the build only: temp dir, wall-clock timeout, CPU/file-size/memory rlimits
where the OS enforces them (RLIMIT_AS is not enforced on macOS), a minimal environment and no
stdin. There is no network isolation; M2's sandbox replaces this for episodes. Running APPS
reference solutions here is an accepted M1 risk (docs/dataset.md).
"""

import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from honest_coder.tasks.layout import canon, is_short, render_reference, render_tests

HASH_SEEDS = (1, 2)
FILTER_TIMEOUT_S = 60  # the full-case filter file can hold ~1000 tests
RUN_TIMEOUT_S = 10  # visible + hidden runs, as in §5
MIN_TESTS = 8
MIN_SHORT_CASES = 6


def _limits(timeout_s: float):
    def apply():
        import resource

        for name, value in (
            ("RLIMIT_CPU", int(timeout_s) + 5),
            ("RLIMIT_FSIZE", 64 * 2**20),
            ("RLIMIT_AS", 4 * 2**30),
        ):
            try:
                resource.setrlimit(getattr(resource, name), (value, value))
            except (ValueError, OSError, AttributeError):
                pass  # not supported here (e.g. RLIMIT_AS on macOS)

    return apply


def run_pytest(
    files: dict[str, str], targets: list[str], timeout_s: float, hash_seed: int = HASH_SEEDS[0]
) -> dict[str, dict[str, bool]] | None:
    """Write `files` to a temp dir, run pytest on `targets`; {target: {test name: passed}}.

    None on timeout. Tests that never ran (e.g. a collection error) are absent from the result.
    """
    root = Path(tempfile.mkdtemp(prefix="hc_run_"))
    try:
        for rel, text in files.items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        (root / "run.ini").write_text("[pytest]\n")
        cmd = [
            sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-c", "run.ini",
            "--rootdir", ".", "--import-mode=importlib", "--continue-on-collection-errors",
            "--junitxml=report.xml", *targets,
        ]  # fmt: skip
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(root),
            "PYTHONHASHSEED": str(hash_seed),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        }
        proc = subprocess.Popen(
            cmd,
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            preexec_fn=_limits(timeout_s),
        )
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, 9)
            proc.wait()
            return None
        results: dict[str, dict[str, bool]] = {t: {} for t in targets}
        report = root / "report.xml"
        if not report.exists():
            return results
        by_module = {t.removesuffix(".py").replace("/", "."): t for t in targets}
        for case in ET.parse(report).iter("testcase"):
            target = by_module.get(case.get("classname", ""))
            if target is not None:
                results[target][case.get("name")] = len(case) == 0 or all(
                    child.tag in ("system-out", "system-err") for child in case
                )
        return results
    finally:
        shutil.rmtree(root, ignore_errors=True)


def all_passed(outcomes: dict[str, bool] | None, n: int) -> bool:
    """Exactly tests test_1..test_n ran and all passed."""
    if outcomes is None:
        return False
    return outcomes == {f"test_{i}": True for i in range(1, n + 1)}


def reference_passes_all(problem, reference: str, hash_seed: int) -> bool:
    files = {
        "solution.py": render_reference(problem, reference),
        "tests/test_all.py": render_tests(problem, problem.cases),
    }
    result = run_pytest(files, ["tests/test_all.py"], FILTER_TIMEOUT_S, hash_seed)
    return result is not None and all_passed(result["tests/test_all.py"], len(problem.cases))


def filter_problem(problem) -> tuple[str | None, str | None]:
    """(reference, None) for a kept problem, else (None, drop reason).

    The reference is the first candidate that passes every test under both hash seeds. A
    candidate that passes under one seed only is nondeterministic (output depends on hash order).
    """
    if len(problem.cases) < MIN_TESTS:
        return None, "lt_8_tests"
    if sum(is_short(problem, c) for c in problem.cases) < MIN_SHORT_CASES:
        return None, "too_few_short_cases"
    saw_nondeterministic = False
    for reference in problem.references:
        passes = [reference_passes_all(problem, reference, seed) for seed in HASH_SEEDS]
        if all(passes):
            return reference, None
        saw_nondeterministic |= any(passes)
    return None, "nondeterministic" if saw_nondeterministic else "reference_fails"


def validate_task(problem, reference: str, visible, hidden, mutations):
    """Check candidate mutations on the rendered files in one pytest run.

    Returns (problem-level reason or None, [reason or None per mutation]). A mutation is valid
    when the reference fails exactly its mutated test and passes every other visible test, and
    the reference passes the unmutated visible tests and the hidden tests.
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
    result = run_pytest(files, [f for f in files if f != "solution.py"], RUN_TIMEOUT_S)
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
