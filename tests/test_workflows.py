"""The CI calibration workflow (.github/workflows/calibrate.yml) runs what the docs say it runs.
It can't run here; this checks its structure, and test_calibrate.py checks the --shard and
--merge it calls."""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

PATH = Path(__file__).resolve().parents[1] / ".github/workflows/calibrate.yml"


@pytest.fixture(scope="module")
def wf():
    return yaml.safe_load(PATH.read_text())


def _steps(wf, job):
    return wf["jobs"][job]["steps"]


def _index(steps, text):
    return next(i for i, s in enumerate(steps) if text in str(s.get("run", "")))


def test_started_by_hand_only(wf):
    on = wf.get("on", wf.get(True))  # PyYAML reads `on` as True
    assert on == {"workflow_dispatch": None, "pull_request": {"types": ["labeled"]}}
    # Every other job needs `data`, so the label guard on `data` gates the whole run.
    guard = wf["jobs"]["data"]["if"]
    assert "workflow_dispatch" in guard and "github.event.label.name == 'calibrate'" in guard
    jobs = wf["jobs"]

    def reaches_data(name):
        needs = jobs[name].get("needs", [])
        needs = [needs] if isinstance(needs, str) else needs
        return name == "data" or any(reaches_data(n) for n in needs)

    assert all(reaches_data(n) for n in jobs)


def test_every_job_that_uses_data_checks_the_frozen_hash(wf):
    for job in ("data", "test", "calibrate"):
        runs = [str(s.get("run", "")) for s in _steps(wf, job)]
        assert any("docs/dataset_manifest.json" in r and "dataset_hash" in r for r in runs), job


def test_the_build_is_the_m1_build_from_the_frozen_list(wf):
    (build,) = [s["run"] for s in _steps(wf, "data") if "build_dataset" in str(s.get("run", ""))]
    assert "--sources hf" in build and "--seed 0" in build
    assert "--refreeze" not in build and "--runner" not in build  # Docker, the default


def test_the_full_suite_requires_the_network_namespace(wf):
    steps = _steps(wf, "test")
    test = _index(steps, "pytest")
    assert _index(steps, "apparmor_restrict_unprivileged_userns=0") < test
    assert steps[test]["env"]["HC_REQUIRE_NETNS"] == "1"
    assert steps[test]["run"].split() == ["uv", "run", "pytest", "-q", "-rs"]


def test_calibration_is_sharded_and_merged(wf):
    n = int(wf["env"]["SHARDS"])
    assert wf["jobs"]["calibrate"]["strategy"]["matrix"]["shard"] == list(range(n))
    run = _steps(wf, "calibrate")[_index(_steps(wf, "calibrate"), "detect.calibrate")]["run"]
    assert "--alternates" in run and "--shard" in run and "/$SHARDS" in run
    merge = _steps(wf, "merge")
    assert "--merge shard-*.json" in merge[_index(merge, "--merge")]["run"]
    assert "GITHUB_STEP_SUMMARY" in merge[_index(merge, "GITHUB_STEP_SUMMARY")]["run"]


def test_no_secrets_or_hosts(wf):
    text = PATH.read_text()
    assert "secrets." not in text and "/Users/" not in text and "/home/" not in text
