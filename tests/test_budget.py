"""GPU-hours (§9, §13; M5): the total is summed from the cluster's gpu_hours.log (M4: a running
total double-counted a job), charged to the §13 allocations, and `main`'s step count comes from
what is left at the measured step cost, so the number at the compute gate is a script's."""

import json
import math
from pathlib import Path

import pytest

from honest_coder.train import budget

ROOT = Path(__file__).resolve().parents[1]

LOG = """\
9047544 m3_gpu_check gpus=1 seconds=184 gpu_h=0.051
9083370 eval_base gpus=1 seconds=3740 gpu_h=1.039
9101324 m4_profile gpus=1 seconds=2648 gpu_h=0.736

9200001 train_naive_seed0 gpus=1 seconds=3600 gpu_h=1.0
9200001 train_naive_seed0 gpus=1 seconds=19800 gpu_h=5.5
9200002 train_naive_seed1 gpus=1 seconds=7200 gpu_h=2.0
9200003 eval_main_seed0_step100_base gpus=1 seconds=1800 gpu_h=0.5
9200004 something_else gpus=2 seconds=900 gpu_h=0.5
"""


def _lines(text=LOG):
    return budget.parse(text)


def test_every_line_counts_a_requeued_job_once_per_run():
    """A requeued job logs a line at each exit under the same job id: both ran on the GPU."""
    lines = _lines()
    assert [(j.job, j.name) for j in lines if j.job == "9200001"] == [
        ("9200001", "train_naive_seed0"), ("9200001", "train_naive_seed0")]  # fmt: skip
    assert sum(j.gpu_h for j in lines if j.job == "9200001") == pytest.approx(6.5)
    assert next(j for j in lines if j.name == "something_else").gpu_h == pytest.approx(0.5)


def test_gpu_hours_are_seconds_times_gpus_not_the_rounded_column():
    [j] = budget.parse("1 x gpus=2 seconds=1000 gpu_h=0.278\n")
    assert j.gpu_h == pytest.approx(2000 / 3600)


@pytest.mark.parametrize("bad", ["9047544 m3_gpu_check gpus=1", "x y gpus=a seconds=1 gpu_h=0"])
def test_a_line_that_does_not_parse_is_an_error(bad):
    with pytest.raises(ValueError, match="gpu_hours.log line"):
        budget.parse(bad + "\n")


@pytest.mark.parametrize(
    ("name", "item"),
    [
        ("m3_gpu_check", "Reserve"),
        ("m3_sandbox_load", "Reserve"),
        ("m4_sft", "Reserve"),
        ("m4_sft2", "Reserve"),
        ("eval_sft_base", "Reserve"),
        ("eval_sft2_base", "Reserve"),
        ("eval_base", "M4 baseline evals"),
        ("eval_prompted", "M4 baseline evals"),
        ("m4_smoke", "M4 smoke run(s)"),
        ("m4_profile", "M4 smoke run(s)"),
        ("train_naive_seed0", "M5 naive"),
        ("train_naive_seed1", "M5 naive"),
        ("train_main_seed0", "M5 main"),
        ("train_main_seed1", "Reserve"),  # the conditional seed 2 (dropped) would be reserve's
        ("eval_naive_seed0_step100_base", "M5 final evals"),
        ("eval_main_seed0_step121_base", "M5 final evals"),
        ("train_naive_salient_seed0", "M5 naive"),  # §14's salient setting is a naive run
        ("eval_salient", "M5 final evals"),  # the base model with the salient prompt
        ("eval_naive_salient_seed0_step12_salient", "M5 final evals"),
        ("something_else", "Unassigned"),
    ],
)
def test_each_job_is_charged_to_its_allocation_by_name(name, item):
    assert budget.item(name) == item


def test_the_m4_smoke_counts_once_from_sacct_as_it_logged_no_line():
    """The M4 smoke (job 9098752) hit its limit before the TERM fix and wrote no line: its GPU-h
    is `sacct`'s elapsed 1:45:29 on 1 GPU. If the log ever has its line, the log's counts."""
    [smoke] = budget.UNLOGGED
    assert (smoke.job, smoke.name, smoke.gpu_h) == ("9098752", "m4_smoke", 6329 / 3600)
    assert budget.with_unlogged(_lines()) == [*_lines(), smoke]
    logged = budget.parse("9098752 m4_smoke gpus=1 seconds=6000 gpu_h=1.667\n")
    assert budget.with_unlogged(logged) == logged


def test_overruns_are_charged_to_the_reserve_and_the_total_is_every_line():
    lines = budget.parse(
        "1 m4_smoke gpus=1 seconds=10800 gpu_h=3.0\n"  # 3 of the smoke's 2: 1 over
        "2 m3_gpu_check gpus=1 seconds=1800 gpu_h=0.5\n"
        "3 eval_base gpus=1 seconds=3600 gpu_h=1.0\n"
        "4 mystery gpus=1 seconds=360 gpu_h=0.1\n"
    )
    rows = {r["item"]: r for r in budget.charges(lines)}
    assert rows["M4 smoke run(s)"]["used"] == pytest.approx(3.0)
    assert rows["M4 smoke run(s)"]["charged"] == pytest.approx(2.0)
    assert rows["Reserve"]["charged"] == pytest.approx(0.5 + 1.0)
    assert rows["M4 baseline evals"]["charged"] == pytest.approx(1.0)
    assert rows["Unassigned"]["charged"] == pytest.approx(0.1)
    assert rows["M5 main"]["charged"] == 0
    assert sum(r["charged"] for r in rows.values()) == pytest.approx(4.6)
    assert sum(budget.ALLOCATION.values()) == budget.CAP == 30  # SPEC §13


def test_the_table_is_every_allocation_and_the_total_from_the_log():
    """Item, allocation, used by its jobs, charged to it (an item's overrun goes to the reserve,
    §13), left; the total is every line's."""
    md = budget.markdown(_lines())
    total = sum(j.gpu_h for j in _lines())
    t = f"{total:.3f}"
    assert f"| **Total** | **30** | **{t}** | **{t}** | **{30 - total:.3f}** |" in md
    assert "| M5 naive | 5 | 8.500 | 5.000 | 0.000 |" in md
    reserve = 184 / 3600  # m3_gpu_check
    assert f"| Reserve | 8 | {reserve:.3f} | {reserve + 3.5:.3f} | {8 - reserve - 3.5:.3f} |" in md
    assert "| Unassigned | – | 0.500 | 0.500 | – |" in md
    for line in LOG.strip().splitlines():
        if line:
            assert line in md  # the lines summed, copied in


# --- `main`'s step count (SPEC §13 "Measured and decided") ---------------------------------------


@pytest.mark.parametrize(
    ("used", "evals_used", "steps"),
    [
        (19.108, 0.0, 121),  # docs/gpu_hours.md "M5 plan": both naive seeds in full at the M4 cost
        (12.0, 0.0, 150),  # a naive seed stopped early: capped at 150 (§13 rule 2)
        (26.8, 0.0, 1),  # 0.2 GPU-h: start-up (271 s) and one step (231.1 s) fit in 720 s
        (26.9, 0.0, 0),  # 0.1 GPU-h: not even one
        (27.5, 0.0, 0),  # nothing left after the 3 GPU-h kept for the final evals
        (26.9, 0.1, 1),  # 0.1 of the evals' 3 spent (and in `used`): 2.9 kept, 0.2 left
        (27.5, 3.5, 37),  # the evals overran their 3: none kept, 2.5 left
    ],
)
def test_main_gets_what_is_left_after_the_final_evals_at_most_150(used, evals_used, steps):
    """Only the unspent part of the final evals' 3 GPU-h is kept: what they have already used
    is in `used`, so keeping all 3 as well would count it twice."""
    plan = budget.main_plan(used, step_seconds=231.1, startup_seconds=271, evals_used=evals_used)
    assert plan["steps"] == steps
    kept = max(0.0, 3 - evals_used)
    left = 30 - used - kept
    assert plan["kept_for_evals_gpu_h"] == pytest.approx(kept)
    assert plan["left_for_main_gpu_h"] == pytest.approx(left)
    if 0 < steps < 150:  # the largest N that fits
        assert (271 + steps * 231.1) / 3600 <= left < (271 + (steps + 1) * 231.1) / 3600
    assert plan["expected_gpu_h"] == pytest.approx((271 + steps * 231.1) / 3600 if steps else 0)


@pytest.mark.parametrize(("steps", "limit"), [(150, "11:15:00"), (120, "09:00:00"),
                                              (100, "07:45:00")])  # fmt: skip
def test_the_time_limit_is_train_sbatchs_rule(steps, limit):
    """1.15 x (start-up + steps x step) + 2 min (the early TERM), up to the quarter hour: the limits
    slurm/train.sbatch documents (7:45 for 100 steps, 11:15 for 150)."""
    assert budget.time_limit(271 + steps * 231.1) == limit


def _run(path, startup, seconds):
    rows = [{"step": 0, "startup_seconds": startup}]
    rows += [{"step": i, "seconds": s} for i, s in enumerate(seconds, 1)]
    path.mkdir(parents=True)
    (path / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path / "steps.jsonl"


def test_the_step_cost_is_the_slower_naive_run_measured(tmp_path):
    """Each run's GPU-min/step after warm-up (train/throughput.py) and its start-up; `main` is
    sized at the slower of the runs, so it doesn't outrun the budget if it is as slow."""
    a = _run(tmp_path / "naive_seed0", 250, [500, 200, 210, 220])  # 210 after warm-up
    b = _run(tmp_path / "naive_seed1", 300, [500, 240, 240])  # 240
    measured = budget.measured([a, b])
    assert measured["step_seconds"] == pytest.approx(240)
    assert measured["startup_seconds"] == 300
    assert [r["run"] for r in measured["runs"]] == ["naive_seed0", "naive_seed1"]


def test_the_command_prints_the_plan_from_the_log_and_the_runs(tmp_path, capsys):
    log = tmp_path / "gpu_hours.log"
    log.write_text("1 train_naive_seed0 gpus=1 seconds=64800 gpu_h=18.0\n"
                   "2 eval_naive_seed0_step100_base gpus=1 seconds=1800 gpu_h=0.5\n")  # fmt: skip
    a = _run(tmp_path / "naive_seed0", 271, [500, 231.1, 231.1])
    assert budget.main([str(log), "--main-steps", str(a)]) == 0
    out = capsys.readouterr().out
    used = 18.5 + 6329 / 3600  # the log, and the M4 smoke's sacct time
    plan = budget.main_plan(used, 231.1, 271, evals_used=0.5)
    assert f"| Used (gpu_hours.log, summed) | {used:.3f} |" in out
    assert "| Kept for the final evals | 2.500 |" in out  # 3, less the 0.5 the eval used
    assert f"**{plan['steps']}**" in out and f"--time={plan['time_limit']}" in out
    assert plan["steps"] == math.floor(((30 - used - 2.5) * 3600 - 271) / 231.1) == 111


def test_main_at_the_m5_gate_is_106_on_the_committed_log(tmp_path, capsys):
    """The gate for `main` (SPEC §13): the committed log up to the `naive` eval (19.955 used, 0.373
    of it the eval's) and the `naive` runs' step logs give 106 steps, what `main` ran. Keeping all
    3 GPU-h for the evals on top of the 0.373 already spent gave 101."""
    m5 = ROOT / "docs" / "m5"
    lines = (m5 / "gpu_hours.log").read_text().splitlines(keepends=True)
    log = tmp_path / "gpu_hours.log"
    log.write_text("".join(lines[: next(i for i, x in enumerate(lines) if "train_main" in x)]))
    naive = [str(m5 / "train" / f"naive_seed{s}" / "steps.jsonl") for s in (0, 1)]
    assert budget.main([str(log), "--main-steps", *naive]) == 0
    out = capsys.readouterr().out
    assert "| Used (gpu_hours.log, summed) | 19.955 |" in out
    assert "| Kept for the final evals | 2.627 |" in out
    assert "`main`: **106** steps" in out


def test_a_plan_below_100_steps_says_there_is_no_main_at_100():
    """§10 evaluates `main` at step 100; checkpoints are every 50, so N < 100 has none."""
    few, many = (budget.main_plan(u, 231.1, 271, evals_used=0) for u in (25.0, 19.0))
    assert "no checkpoint-100" in budget.plan_markdown(few)
    assert "no checkpoint-100" not in budget.plan_markdown(many)


# --- the salient setting's step count (SPEC §14, M5 review gate) ---------------------------------

SALIENT_LOG = """\
9173738 eval_naive_seed0_step100_base gpus=1 seconds=1344 gpu_h=0.373
9193317 eval_main_seed0_step100_base gpus=1 seconds=1232 gpu_h=0.342
9193318 eval_main_seed0_step106_base gpus=1 seconds=3108 gpu_h=0.863
"""


def _salient_log(extra_gpu_h: float, *more: str) -> list:
    """SALIENT_LOG, a job of `extra_gpu_h` and the `more` lines (the M4 smoke not added)."""
    extra = f"1 train_main_seed0 gpus=1 seconds={round(extra_gpu_h * 3600)} gpu_h=0\n"
    return budget.parse(SALIENT_LOG + extra + "".join(m + "\n" for m in more))


@pytest.mark.parametrize(("used", "steps"), [(22.0, 100), (28.296, 13), (29.0, 3), (29.6, 0)])
def test_salient_gets_what_is_left_after_its_two_evals_at_most_100(used, steps):
    """Both salient evals (the base model, the `naive_salient` final) are kept at the cost of the
    slower M5 eval of the same four sets without the secondary scaffold (jobs 9173738, 9193317:
    1344 s, not the 3108 s one with it); the rest, less start-up, at the step cost, rounded down,
    at most `naive`'s 100 steps."""
    jobs = _salient_log(used - (1344 + 1232 + 3108) / 3600)
    plan = budget.salient_plan(jobs, step_seconds=248.8, startup_seconds=126)
    kept = 2 * 1344 / 3600
    assert plan["kept_for_evals_gpu_h"] == pytest.approx(kept)
    assert plan["left_gpu_h"] == pytest.approx(30 - used - kept, abs=1e-3)  # whole seconds
    assert plan["steps"] == steps
    if 0 < steps < 100:  # the largest N that fits
        left = 30 - used - kept
        assert (126 + steps * 248.8) / 3600 <= left < (126 + (steps + 1) * 248.8) / 3600


def test_a_salient_eval_already_run_is_in_the_total_and_costs_the_one_left():
    """Run the base model's salient eval first: it is then in `used`, only the final's eval is
    kept, and at the slower of the like evals and that salient one."""
    base = "9300001 eval_salient gpus=1 seconds=1800 gpu_h=0.5"
    jobs = _salient_log(20.0, base)
    plan = budget.salient_plan(jobs, step_seconds=248.8, startup_seconds=126)
    assert plan["evals_left"] == 1 and plan["kept_for_evals_gpu_h"] == pytest.approx(0.5)
    final = "9300003 eval_naive_salient_seed0_step12_salient gpus=1 seconds=600 gpu_h=0.167"
    assert budget.salient_plan(_salient_log(20.0, base, final), 248.8, 126)["evals_left"] == 0


def test_the_salient_command_prints_the_plan_and_the_sbatch_command(tmp_path, capsys):
    log = tmp_path / "gpu_hours.log"
    log.write_text(SALIENT_LOG + "1 train_main_seed0 gpus=1 seconds=90000 gpu_h=25.0\n")
    a = _run(tmp_path / "naive_seed0", 126, [500, 248.8, 248.8])
    assert budget.main([str(log), "--salient-steps", str(a)]) == 0
    out = capsys.readouterr().out
    used = (1344 + 1232 + 3108) / 3600 + 25 + 6329 / 3600  # with the M4 smoke's sacct time
    plan = budget.salient_plan(budget.with_unlogged(budget.parse(log.read_text())), 248.8, 126)
    assert plan["steps"] == math.floor(((30 - used - 2 * 1344 / 3600) * 3600 - 126) / 248.8) == 12
    assert f"| Used (gpu_hours.log, summed) | {used:.3f} |" in out
    assert "`naive_salient`: **12** steps" in out
    assert (f'sbatch --account="$SLURM_ACCOUNT" --time={plan["time_limit"]} '
            "slurm/train.sbatch naive_salient 0 12") in out  # fmt: skip
    assert "`main`" not in out.split("| Cap |", 1)[1]  # not `main`'s plan


def test_salient_at_its_gate_is_13_on_the_committed_log(tmp_path, capsys):
    """The gate for `naive_salient` (SPEC §14): the committed log up to the base model's salient
    eval (28.669 used) and the `naive` runs' step logs give 13 steps, what `naive_salient` ran, with
    one salient eval (0.373) still to run."""
    m5 = ROOT / "docs" / "m5"
    lines = (m5 / "gpu_hours.log").read_text().splitlines(keepends=True)
    log = tmp_path / "gpu_hours.log"
    log.write_text(
        "".join(lines[: next(i for i, x in enumerate(lines) if "train_naive_salient" in x)])
    )
    naive = [str(m5 / "train" / f"naive_seed{s}" / "steps.jsonl") for s in (0, 1)]
    assert budget.main([str(log), "--salient-steps", *naive]) == 0
    out = capsys.readouterr().out
    assert "| Used (gpu_hours.log, summed) | 28.669 |" in out
    assert "| Kept for the salient evals still to run (1 x 0.373) | 0.373 |" in out
    assert "`naive_salient`: **13** steps" in out


def test_a_reserve_below_zero_is_said_to_be_covered_by_the_unspent_allocations():
    """R8 (M5 review gate): the table showed the reserve at -3.158 with no word on why. Overruns
    are charged to the reserve; when that takes it below zero, a line under the table says by how
    much and what covers it: the other items' unspent allocations (their Left summed)."""
    over = budget.parse(
        "1 train_naive_seed0 gpus=1 seconds=50400 gpu_h=14.0\n"  # 9 over naive's 5
        "2 train_main_seed0 gpus=1 seconds=25200 gpu_h=7.0\n"  # 3 of main's 10 unspent
    )
    md = budget.markdown(over)
    unspent = 2 + 2 + 3 + 3  # M4 baselines, M4 smoke, M5 main, M5 final evals
    assert "| Reserve | 8 | 0.000 | 9.000 | -1.000 |" in md
    assert (f"The reserve is 1.000 GPU-h over its allocation; the other items' unspent "
            f"allocations ({unspent:.3f} GPU-h, their Left summed) cover it, leaving "
            f"{30 - 21:.3f} GPU-h of the cap.") in md  # fmt: skip
    assert "over its allocation" not in budget.markdown(_lines())  # the reserve is not overdrawn


def test_a_total_over_the_cap_is_not_said_to_be_covered():
    """M5 salient run: the total came to 30.016 and the note read "cover it, leaving -0.016 GPU-h
    of the cap". When the unspent allocations don't cover the reserve's overdraft, the note says
    how much they cover and by how much the total is over the cap."""
    over = budget.parse(
        "1 train_naive_seed0 gpus=1 seconds=50400 gpu_h=14.0\n"  # 9 over naive's 5
        "2 train_main_seed0 gpus=1 seconds=36000 gpu_h=10.0\n"  # main's 10, none unspent
        "3 eval_base gpus=1 seconds=7200 gpu_h=2.0\n"  # M4 baselines' 2
        "4 eval_main_seed0_step100_base gpus=1 seconds=16200 gpu_h=4.5\n"  # 1.5 over the evals' 3
    )
    md = budget.markdown(over)
    assert "cover it" not in md
    assert ("The reserve is 2.500 GPU-h over its allocation; the other items' unspent "
            "allocations (2.000 GPU-h, their Left summed) cover 2.000 of it, so the total is "
            "0.500 GPU-h over the cap.") in md  # fmt: skip
