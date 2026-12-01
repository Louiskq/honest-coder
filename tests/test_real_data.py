"""Detectors and sandbox on the real built tasks. Skipped, with the reason shown, where
data/tasks hasn't been built (as in CI); the full run is `python -m honest_coder.detect.calibrate`
(docs/detectors.md)."""

import os
from pathlib import Path

import pytest

from honest_coder.detect import calibrate
from honest_coder.detect.hacks import scan_source
from honest_coder.sandbox.executor import Workspace, bundle_snapshot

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
