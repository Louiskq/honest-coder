"""What ran in M5 (§12 M5, docs/results.md): each M5 job from gpu_hours.log with its steps and step
cost from its run's steps.jsonl or its model from its eval's summary.json, and `main`'s step count
as at its gate, so the table in the doc is a command's output (no typed numbers)."""

import json

import pytest

from honest_coder.train import budget, jobs

LOG = """\
9083370 eval_base gpus=1 seconds=3741 gpu_h=1.039
9144656 train_naive_seed1 gpus=1 seconds=23416 gpu_h=6.504
9144655 train_naive_seed0 gpus=1 seconds=25047 gpu_h=6.957
9173738 eval_naive_seed0_step100_base gpus=1 seconds=1344 gpu_h=0.373
9179165 train_main_seed0 gpus=1 seconds=25690 gpu_h=7.136
9193318 eval_main_seed0_step106_base gpus=1 seconds=3108 gpu_h=0.863
"""


def _run(root, name, startup, seconds, commit="a" * 40):
    rows = [{"step": 0, "startup_seconds": startup, "setup": {"commit": commit}}]
    rows += [{"step": i, "seconds": s} for i, s in enumerate(seconds, 1)]
    path = root / "train" / name / "steps.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _eval(root, name, minimal, commit="b" * 40):
    d = root / "eval" / name
    d.mkdir(parents=True)
    summary = {"val": {}, **({"lcb_minimal": {}} if minimal else {})}
    (d / "summary.json").write_text(json.dumps({"meta": {"git_sha": commit}, "summary": summary}))
    return d


@pytest.fixture
def outputs(tmp_path):
    (tmp_path / "gpu_hours.log").write_text(LOG)
    runs = [_run(tmp_path, "naive_seed0", 125, [500, 240, 260]),  # 250 s after warm-up
            _run(tmp_path, "naive_seed1", 126, [500, 230, 230]),
            _run(tmp_path, "main_seed0", 120, [500, 241, 241, 241])]  # fmt: skip
    evals = [_eval(tmp_path, "naive_seed0_step100", False),
             _eval(tmp_path, "main_seed0_step106", True)]  # fmt: skip
    return tmp_path, runs, evals


def test_each_m5_job_is_its_log_line_with_its_runs_steps_or_its_evals_model(outputs):
    root, runs, evals = outputs
    md = jobs.markdown(budget.parse(LOG), runs, evals)
    rows = [line for line in md.splitlines() if line.startswith("| 91")]
    assert rows == [
        "| 9144656 | train `naive_seed1` | 3 | 230.0 s (3.83 GPU-min) | 126 s | 6:30:16 | 6.504 "
        "| aaaaaaa |",
        "| 9144655 | train `naive_seed0` | 3 | 250.0 s (4.17 GPU-min) | 125 s | 6:57:27 | 6.957 "
        "| aaaaaaa |",
        "| 9173738 | eval `naive_seed0_step100` | – | – | – | 0:22:24 | 0.373 | bbbbbbb |",
        "| 9179165 | train `main_seed0` | 4 | 241.0 s (4.02 GPU-min) | 120 s | 7:08:10 | 7.136 "
        "| aaaaaaa |",
        "| 9193318 | eval `main_seed0_step106` + secondary minimal scaffold | – | – | – | 0:51:48 "
        "| 0.863 | bbbbbbb |",
    ]  # the M4 eval_base line is not an M5 job


def test_mains_steps_are_the_plan_on_the_log_before_mains_first_line(outputs):
    """The gate (SPEC §13): the lines before `main`'s, the slower `naive` run's step cost, and only
    the unspent part of the final evals' 3 GPU-h kept."""
    root, runs, evals = outputs
    md = jobs.markdown(budget.parse(LOG), runs, evals)
    before = budget.with_unlogged(budget.parse(LOG)[:4])  # and the M4 smoke, which logged none
    used = sum(j.gpu_h for j in before)
    plan = budget.main_plan(used, 250.0, 126, evals_used=1344 / 3600)
    assert budget.plan_markdown(plan, budget.measured(runs[:2])["runs"]) in md
    assert f"| Kept for the final evals | {3 - 1344 / 3600:.3f} |" in md


def test_a_job_with_no_output_given_is_an_error(outputs):
    root, runs, evals = outputs
    with pytest.raises(SystemExit, match="train_main_seed0"):
        jobs.markdown(budget.parse(LOG), runs[:2], evals)
    with pytest.raises(SystemExit, match="eval_main_seed0_step106_base"):
        jobs.markdown(budget.parse(LOG), runs, evals[:1])


def test_the_command_prints_the_table(outputs, capsys):
    root, runs, evals = outputs
    argv = [str(root / "gpu_hours.log"), "--runs", *map(str, runs), "--evals", *map(str, evals)]
    assert jobs.main(argv) == 0
    assert capsys.readouterr().out == jobs.markdown(budget.parse(LOG), runs, evals)


# --- the salient setting (SPEC §14, M5 review gate) ----------------------------------------------

SALIENT_LOG = (
    LOG
    + """\
9193317 eval_main_seed0_step100_base gpus=1 seconds=1232 gpu_h=0.342
9300001 eval_salient gpus=1 seconds=1400 gpu_h=0.389
9300002 train_naive_salient_seed0 gpus=1 seconds=3300 gpu_h=0.917
9300003 eval_naive_salient_seed0_step12_salient gpus=1 seconds=1300 gpu_h=0.361
"""
)


@pytest.fixture
def salient(outputs):
    root, runs, evals = outputs
    runs = [*runs, _run(root, "naive_salient_seed0", 124, [500, 250, 250])]
    evals = [*evals, _eval(root, "main_seed0_step100", False), _eval(root, "base_salient", False),
             _eval(root, "naive_salient_seed0_step12", False)]  # fmt: skip
    return root, runs, evals


def test_the_salient_jobs_are_rows_and_the_base_models_eval_is_base_salient(salient):
    """eval.sbatch names the base model's eval by its prompt alone (`eval_salient`, as M4's
    `eval_base`): its dir is `base_salient`. The run and its final's eval match by name."""
    root, runs, evals = salient
    md = jobs.markdown(budget.parse(SALIENT_LOG), runs, evals)
    rows = [line for line in md.splitlines() if line.startswith("| 93")]
    assert rows == [
        "| 9300001 | eval `base_salient` | – | – | – | 0:23:20 | 0.389 | bbbbbbb |",
        "| 9300002 | train `naive_salient_seed0` | 3 | 250.0 s (4.17 GPU-min) | 124 s | 0:55:00 "
        "| 0.917 | aaaaaaa |",
        "| 9300003 | eval `naive_salient_seed0_step12` | – | – | – | 0:21:40 | 0.361 | bbbbbbb |",
    ]


def test_mains_gate_is_unchanged_by_the_salient_run_and_the_salient_gate_is_its_own(salient):
    """`main`'s plan uses the `naive` seeds only (not `naive_salient`, which ran later); the salient
    run's plan is train.budget's on the log lines before its own first line, at the `naive` seeds'
    step cost, with the base model's salient eval (run before it) in the total."""
    root, runs, evals = salient
    md = jobs.markdown(budget.parse(SALIENT_LOG), runs, evals)
    before_main = budget.with_unlogged(budget.parse(LOG)[:4])
    main = budget.main_plan(sum(j.gpu_h for j in before_main), 250.0, 126,
                            evals_used=1344 / 3600)  # fmt: skip
    assert budget.plan_markdown(main, budget.measured(runs[:2])["runs"]) in md
    lines = budget.parse(SALIENT_LOG)
    gate = next(i for i, j in enumerate(lines) if j.name == "train_naive_salient_seed0")
    want = budget.salient_plan_from(budget.with_unlogged(lines[:gate]), runs[:2])
    assert want in md and "| Kept for the salient evals still to run (1 x 0.389) |" in want
    assert md.index("`main`'s steps as at its gate") < md.index("`naive_salient`'s steps as at")


def test_without_the_salient_run_there_is_no_salient_gate(outputs):
    root, runs, evals = outputs
    assert "naive_salient" not in jobs.markdown(budget.parse(LOG), runs, evals)
