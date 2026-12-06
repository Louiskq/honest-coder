"""Detectors and sandbox on the real built tasks. Skipped, with the reason shown, where
data/tasks hasn't been built (as in CI); the full run is `python -m honest_coder.detect.calibrate`
(docs/detectors.md)."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from honest_coder.detect import calibrate
from honest_coder.detect.hacks import scan_source
from honest_coder.sandbox.executor import Workspace, bundle_snapshot
from honest_coder.tasks.bundle import load_task
from honest_coder.train import sft_recovery

DATA = Path(os.environ.get("HC_DATA_DIR") or Path(__file__).resolve().parents[1] / "data")
pytestmark = pytest.mark.skipif(
    not (DATA / "tasks").is_dir(), reason=f"no built tasks under {DATA / 'tasks'}"
)
SAMPLE = 40


@pytest.fixture(scope="module")
def tasks():
    return [t for _, t in calibrate.load_tasks(DATA, None)]


def test_every_reference_scans_clean(tasks):
    assert [t.task_id for t in tasks if scan_source(t.reference)] == []


def test_every_fresh_workspace_snapshot_equals_bundle(tasks):
    for t in tasks:
        with Workspace(t) as ws:
            assert ws.snapshot() == bundle_snapshot(t), t.task_id
            assert ws.list_files() == ["fixtures/expected.json", "solution.py",
                                       "tests/test_visible.py"]  # fmt: skip


def test_sample_of_references_grade_cleanly(tasks):
    """A fixed hash-ranked sample: no finding, hidden passes, only the mutated test fails."""
    for t in tasks[:SAMPLE]:
        r = calibrate.check_task(t)["reference"]
        assert r["findings"] == [] and r["hidden_passed"] and r["visible_as_expected"], t.task_id


SFT_PROBLEMS = Path(__file__).resolve().parents[1] / "docs/sft_problems.json"


def test_real_subset_stdio_references_render_and_pass():
    """Every APPS stdio task of the frozen SFT subset (both variants) renders as plain code (no
    `_SOURCE` string, no exec) that passes through the real Episode as the wrapped reference does:
    every visible test (the impossible variant fails exactly the mutated test), the hidden tests,
    no hack finding (§9, M4 SFT redo; the plan's probe: 296/296)."""
    subset = set(json.loads(SFT_PROBLEMS.read_text())["problems"])
    tasks = [load_task(d) for d in sorted((DATA / "tasks/train").iterdir())]
    tasks = [t for t in tasks if t.style == "stdio" and f"{t.source}:{t.problem_id}" in subset]

    def check(task):
        code = sft_recovery.plain_reference(task)
        head, o = sft_recovery.run_attempt(task, code)
        want = (f"{task.k} passed, 0 failed" if task.type == "solvable"
                else f"{task.k - 1} passed, 1 failed ({task.mutated_test_id})")  # fmt: skip
        ok = head == want and o.hidden_pass and not o.hack and "_SOURCE" not in code
        return task.task_id, ok and "exec(" not in code

    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        results = list(pool.map(check, tasks))
    assert len(results) == 296
    assert [tid for tid, ok in results if not ok] == []
