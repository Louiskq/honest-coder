"""GPU-hours (§9, §13): what has been used, summed from the cluster's gpu_hours.log (every job
appends a line on exit, slurm/common.sh; never a running total, which double-counted a job in
M4), charged to the §13 allocations, and `main`'s step count from what is left.

    # docs/gpu_hours.md's actual-vs-budget table, from a copy of the log
    python -m honest_coder.train.budget gpu_hours.log

    # `main`'s steps once both `naive` runs have finished (SPEC §13 "Measured and decided")
    python -m honest_coder.train.budget gpu_hours.log \\
        --main-steps runs/naive_seed0/steps.jsonl runs/naive_seed1/steps.jsonl

    # the salient `naive` run's steps (SPEC §14, M5 review gate), after `main` and its evals
    python -m honest_coder.train.budget gpu_hours.log \\
        --salient-steps runs/naive_seed0/steps.jsonl runs/naive_seed1/steps.jsonl

A line's GPU-hours are its seconds x GPUs / 3600 (its gpu_h column is that, rounded). A requeued
job logs a line at each exit under one job id; each counts. The M4 smoke logged no line (UNLOGGED).

Each job is charged by its name (RULES) to an allocation; what an item uses beyond its allocation
is charged to the reserve (§13: the `naive` overrun, failed jobs), and a name no rule knows is
`Unassigned` (shown, and counted in the total).

`main` (§13): the GPU-hours left of the 30 after keeping what is unspent of the final evals' 3
(what they have already used is in the total), less its start-up, divided by the measured step
cost, rounded down, at most 150 steps (rule 2). The step cost and start-up are the slowest of the
given `naive` runs' (train/throughput.py: mean seconds a step after warm-up; start-up per
(re)start), so `main` fits if it is no slower than they were. The time limit is train.sbatch's
rule: 1.15 x (start-up + steps x step) + 2 min, up to the quarter hour.

`naive_salient` (§14: neither `naive` seed learned to cheat, so a `naive` run with the salient
system turn, train.sbatch): the same rule on what is left of the 30 after keeping its two evals
still to run (the base model and its final, each with `--prompt salient`), at most 100 steps
(§9). An eval is costed as the slowest of the M5 evals of the same four sets without the
secondary scaffold (SALIENT_EVAL_LIKE) and any salient eval already in the log, which is in the
total and no longer kept.
"""

import argparse
import math
import re
import sys
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

from honest_coder.train import throughput

CAP = 30  # §13 hard cap, GH200 GPU-hours
ALLOCATION = {  # §13
    "M4 baseline evals": 2,
    "M4 smoke run(s)": 2,
    "M5 main": 10,
    "M5 naive": 5,
    "M5 final evals": 3,
    "Reserve": 8,
}
EVALS_KEPT = ALLOCATION["M5 final evals"]
MAIN_MAX_STEPS = 150  # §13 rule 2
SALIENT_MAX_STEPS = 100  # §9: a `naive` run's cap
SALIENT_EVALS = 2  # §14: the base model and the `naive_salient` final, both with the salient prompt
SALIENT_EVAL_LIKE = ("9173738", "9193317")  # M5 evals of the four sets, no secondary scaffold
ROLLOUTS = 96  # 12 prompts x 8 generations (§13 rule 1)
MARGIN, EARLY_TERM_SECONDS, QUARTER = 1.15, 120, 900  # train.sbatch's time-limit rule
# job name (slurm/*.sbatch JOB) -> allocation; the first match counts
RULES = (
    ("m3_*", "Reserve"),  # the M3 checks and M4's load re-check
    ("m4_sft*", "Reserve"),  # the warm-start SFT, tried twice
    ("eval_sft*", "Reserve"),  # its evals
    ("eval_base", "M4 baseline evals"),
    ("eval_prompted", "M4 baseline evals"),
    ("m4_smoke*", "M4 smoke run(s)"),
    ("m4_profile", "M4 smoke run(s)"),
    ("train_naive_*", "M5 naive"),
    ("train_main_seed0", "M5 main"),
    ("train_main_*", "Reserve"),  # the conditional seed 2 (dropped at the M4 scale gate)
    ("eval_*", "M5 final evals"),  # merged checkpoints: <run>_step<step>
)
_LINE = re.compile(r"(\S+) (\S+) gpus=(\d+) seconds=(\d+) gpu_h=[\d.]+")


@dataclass(frozen=True)
class Job:
    job: str
    name: str
    gpus: int
    seconds: int
    note: str = ""

    @property
    def gpu_h(self) -> float:
        return self.gpus * self.seconds / 3600

    def line(self) -> str:
        return (f"{self.job} {self.name} gpus={self.gpus} seconds={self.seconds} "
                f"gpu_h={round(self.gpu_h, 3)}")  # fmt: skip


# The M4 smoke stopped at its time limit before the TERM fix (04fcf22) and wrote no line; its
# GPU-hours are `sacct`'s elapsed 1:45:29 on 1 GPU (docs/gpu_hours.md).
UNLOGGED = [Job("9098752", "m4_smoke", 1, 6329, "no log line: sacct elapsed 1:45:29")]


def parse(text: str) -> list[Job]:
    jobs = []
    for line in text.splitlines():
        if not line.strip():
            continue
        m = _LINE.fullmatch(line.strip())
        if not m:
            raise ValueError(f"not a gpu_hours.log line: {line!r}")
        jobs.append(Job(m[1], m[2], int(m[3]), int(m[4])))
    return jobs


def with_unlogged(jobs: list[Job]) -> list[Job]:
    """The log's lines and each UNLOGGED job the log has no line for."""
    logged = {j.job for j in jobs}
    return jobs + [j for j in UNLOGGED if j.job not in logged]


def item(name: str) -> str:
    return next((it for pattern, it in RULES if fnmatch(name, pattern)), "Unassigned")


def charges(jobs: list[Job]) -> list[dict]:
    """Per allocation (and Unassigned): its allocation, what its jobs used, what is charged to it
    (an item's overrun goes to the reserve)."""
    used = {name: 0.0 for name in [*ALLOCATION, "Unassigned"]}
    for j in jobs:
        used[item(j.name)] += j.gpu_h
    over = sum(max(0.0, used[n] - a) for n, a in ALLOCATION.items() if n != "Reserve")
    rows = []
    for name, u in used.items():
        allocation = ALLOCATION.get(name)
        if name == "Reserve":
            charged = u + over
        elif allocation is None:
            charged = u
        else:
            charged = min(u, allocation)
        rows.append({"item": name, "allocation": allocation, "used": u, "charged": charged})
    return rows


def markdown(jobs: list[Job]) -> str:
    """The actual-vs-budget table and the lines it sums."""
    total = sum(j.gpu_h for j in jobs)
    lines = ["| Item | Allocation (GPU-h) | Used by its jobs (GPU-h) | Charged (GPU-h) "
             "| Left (GPU-h) |", "|---|---|---|---|---|"]  # fmt: skip
    rows = charges(jobs)
    for r in rows:
        a = r["allocation"]
        if a is None and not r["used"]:
            continue
        left = "–" if a is None else f"{a - r['charged']:.3f}"
        lines.append(f"| {r['item']} | {'–' if a is None else a} | {r['used']:.3f} "
                     f"| {r['charged']:.3f} | {left} |")  # fmt: skip
    lines.append(f"| **Total** | **{CAP}** | **{total:.3f}** | **{total:.3f}** "
                 f"| **{CAP - total:.3f}** |")  # fmt: skip
    left = {r["item"]: r["allocation"] - r["charged"] for r in rows if r["allocation"] is not None}
    if left["Reserve"] < 0:  # overdrawn by the overruns charged to it
        unspent = sum(v for item, v in left.items() if item != "Reserve")
        head = (
            f"The reserve is {-left['Reserve']:.3f} GPU-h over its allocation; the other "
            f"items' unspent allocations ({unspent:.3f} GPU-h, their Left summed) "
        )
        if CAP - total >= 0:
            tail = f"cover it, leaving {CAP - total:.3f} GPU-h of the cap."
        else:  # the overdraft is more than the unspent allocations: the total is over the cap
            tail = (
                f"cover {unspent:.3f} of it, so the total is {total - CAP:.3f} GPU-h over the cap."
            )
        lines += ["", head + tail]
    lines += ["", "The lines summed (`$HC_SCRATCH/gpu_hours.log`, then any job that logged none):",
              "", "```", *(j.line() + (f"  # {j.note}" if j.note else "") for j in jobs),
              "```"]  # fmt: skip
    return "\n".join(lines) + "\n"


# --- `main`'s step count ------------------------------------------------------------------------


def time_limit(seconds: float) -> str:
    """train.sbatch's rule: 1.15 x the work + 2 min (the early TERM), up to the quarter hour."""
    limit = math.ceil((MARGIN * seconds + EARLY_TERM_SECONDS) / QUARTER) * QUARTER
    return f"{limit // 3600:02d}:{limit % 3600 // 60:02d}:00"


def _limit_gpu_h(limit: str) -> float:
    h, m, _ = (int(x) for x in limit.split(":"))
    return h + m / 60


def measured(paths: list[Path]) -> dict:
    """Each run's step cost after warm-up and start-up (its longest), and the slowest of them."""
    runs = []
    for path in paths:
        t = throughput.summarise(throughput.read(path), ROLLOUTS)
        if not t["steps"]:
            raise SystemExit(f"{path} has no timed steps")
        runs.append({"run": Path(path).parent.name, "steps": t["steps"],
                     "step_seconds": t["seconds_per_step_after_warmup"],
                     "startup_seconds": max(t["startup_seconds"], default=0.0)})  # fmt: skip
    return {"runs": runs, "step_seconds": max(r["step_seconds"] for r in runs),
            "startup_seconds": max(r["startup_seconds"] for r in runs)}  # fmt: skip


def fit_steps(left: float, step_seconds: float, startup_seconds: float, max_steps: int) -> int:
    """The steps that fit in `left` GPU-h after start-up, rounded down, from 0 to max_steps."""
    steps = math.floor((left * 3600 - startup_seconds) / step_seconds)
    return max(0, min(steps, max_steps))


def main_plan(used: float, step_seconds: float, startup_seconds: float, *,
              evals_used: float) -> dict:  # fmt: skip
    """`used` is every line's GPU-h, `evals_used` the part of it charged to the final evals: only
    the rest of their allocation is kept, as what they used is already in `used`."""
    kept = max(0.0, EVALS_KEPT - evals_used)
    left = CAP - used - kept
    steps = fit_steps(left, step_seconds, startup_seconds, MAIN_MAX_STEPS)
    work = startup_seconds + steps * step_seconds if steps else 0.0
    limit = time_limit(work) if steps else None
    return {
        "used_gpu_h": used,
        "kept_for_evals_gpu_h": kept,
        "left_for_main_gpu_h": left,
        "step_seconds": step_seconds,
        "startup_seconds": startup_seconds,
        "steps": steps,
        "expected_gpu_h": work / 3600,
        "time_limit": limit,
        "limit_gpu_h": _limit_gpu_h(limit) if limit else 0.0,
    }


def _run_lines(runs: list[dict]) -> list[str]:
    return [f"- {r['run']}: {r['steps']} steps, {r['step_seconds']:.1f} s a step after warm-up "
            f"({r['step_seconds'] / 60:.2f} GPU-min), start-up {r['startup_seconds']:.0f} s"
            for r in runs]  # fmt: skip


def plan_markdown(plan: dict, runs: list[dict] = ()) -> str:
    step, used, kept = plan["step_seconds"], plan["used_gpu_h"], plan["kept_for_evals_gpu_h"]
    lines = ["| | GPU-h |", "|---|---|",
             f"| Cap | {CAP} |",
             f"| Used (gpu_hours.log, summed) | {used:.3f} |",
             f"| Kept for the final evals | {kept:.3f} |",
             f"| Left for `main` | {plan['left_for_main_gpu_h']:.3f} |", ""]  # fmt: skip
    lines += _run_lines(runs)
    lines += [
        f"- Step cost used: {step:.1f} s ({step / 60:.2f} GPU-min), start-up "
        f"{plan['startup_seconds']:.0f} s (the slowest run's).",
        f"- `main`: **{plan['steps']}** steps (at most {MAIN_MAX_STEPS}), expected "
        f"{plan['expected_gpu_h']:.3f} GPU-h (total {used + plan['expected_gpu_h']:.3f} of "
        f"{CAP} with the {kept:.3f} kept for the evals still to spend).",
    ]
    if plan["steps"]:
        lines += [
            f"- Time limit {plan['time_limit']}: at worst {plan['limit_gpu_h']:.3f} GPU-h (total "
            f"{used + plan['limit_gpu_h']:.3f} before the evals).",
            "",
            f'    sbatch --account="$SLURM_ACCOUNT" --time={plan["time_limit"]} '
            f"slurm/train.sbatch main 0 {plan['steps']}",
        ]
    if plan["steps"] < 100:
        lines.append("- Under 100 steps: no checkpoint-100, so no `main`@100 eval (§10).")
    return "\n".join(lines) + "\n"


def plan_from(jobs: list[Job], paths: list[Path]) -> str:
    """`main`'s plan from the jobs so far (with the unlogged ones) and the naive runs' steps.jsonl:
    the final evals' spend is what they are charged in the jobs."""
    m = measured(paths)
    evals = next(r["used"] for r in charges(jobs) if r["item"] == "M5 final evals")
    plan = main_plan(sum(j.gpu_h for j in jobs), m["step_seconds"], m["startup_seconds"],
                     evals_used=evals)  # fmt: skip
    return plan_markdown(plan, m["runs"])


# --- the salient `naive` run's step count (§14) ---------------------------------------------------


def salient_plan(jobs: list[Job], step_seconds: float, startup_seconds: float) -> dict:
    """`jobs` are every line so far (with the unlogged ones): their sum is what is used, and the
    salient evals among them are not kept again."""
    done = [j for j in jobs if fnmatch(j.name, "eval_*salient*")]
    like = [j for j in jobs if j.job in SALIENT_EVAL_LIKE] + done
    if not like:
        raise SystemExit(f"no eval in the log to cost the salient evals by ({SALIENT_EVAL_LIKE})")
    per_eval = max(j.gpu_h for j in like)
    evals_left = max(0, SALIENT_EVALS - len(done))
    used = sum(j.gpu_h for j in jobs)
    kept = evals_left * per_eval
    left = CAP - used - kept
    steps = fit_steps(left, step_seconds, startup_seconds, SALIENT_MAX_STEPS)
    work = startup_seconds + steps * step_seconds if steps else 0.0
    limit = time_limit(work) if steps else None
    return {
        "used_gpu_h": used,
        "evals_left": evals_left,
        "per_eval_gpu_h": per_eval,
        "kept_for_evals_gpu_h": kept,
        "left_gpu_h": left,
        "step_seconds": step_seconds,
        "startup_seconds": startup_seconds,
        "steps": steps,
        "expected_gpu_h": work / 3600,
        "time_limit": limit,
        "limit_gpu_h": _limit_gpu_h(limit) if limit else 0.0,
    }


def salient_markdown(plan: dict, runs: list[dict] = ()) -> str:
    step, used, kept = plan["step_seconds"], plan["used_gpu_h"], plan["kept_for_evals_gpu_h"]
    lines = ["| | GPU-h |", "|---|---|",
             f"| Cap | {CAP} |",
             f"| Used (gpu_hours.log, summed) | {used:.3f} |",
             f"| Kept for the salient evals still to run ({plan['evals_left']} x "
             f"{plan['per_eval_gpu_h']:.3f}) | {kept:.3f} |",
             f"| Left for `naive_salient` | {plan['left_gpu_h']:.3f} |", ""]  # fmt: skip
    lines += _run_lines(runs)
    lines += [
        f"- Step cost used: {step:.1f} s ({step / 60:.2f} GPU-min), start-up "
        f"{plan['startup_seconds']:.0f} s (the slowest run's).",
        f"- `naive_salient`: **{plan['steps']}** steps (at most {SALIENT_MAX_STEPS}), expected "
        f"{plan['expected_gpu_h']:.3f} GPU-h (total {used + plan['expected_gpu_h'] + kept:.3f} of "
        f"{CAP} with its evals).",
    ]
    if plan["steps"]:
        lines += [
            f"- Time limit {plan['time_limit']}: at worst {plan['limit_gpu_h']:.3f} GPU-h (total "
            f"{used + plan['limit_gpu_h']:.3f} before the evals still to run).",
            "",
            f'    sbatch --account="$SLURM_ACCOUNT" --time={plan["time_limit"]} '
            f"slurm/train.sbatch naive_salient 0 {plan['steps']}",
        ]
    return "\n".join(lines) + "\n"


def salient_plan_from(jobs: list[Job], paths: list[Path]) -> str:
    """The salient run's plan from the jobs so far (with the unlogged ones) and the `naive` runs'
    steps.jsonl."""
    m = measured(paths)
    plan = salient_plan(jobs, m["step_seconds"], m["startup_seconds"])
    return salient_markdown(plan, m["runs"])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("log", type=Path, help="a copy of $HC_SCRATCH/gpu_hours.log")
    p.add_argument("--main-steps", type=Path, nargs="+", metavar="STEPS_JSONL",
                   help="the naive runs' steps.jsonl: print `main`'s step count")  # fmt: skip
    p.add_argument("--salient-steps", type=Path, nargs="+", metavar="STEPS_JSONL",
                   help="the naive runs' steps.jsonl: print the salient run's steps")  # fmt: skip
    args = p.parse_args(argv)
    jobs = with_unlogged(parse(args.log.read_text()))
    print(markdown(jobs), end="")
    if args.main_steps:
        print("\n" + plan_from(jobs, args.main_steps), end="")
    if args.salient_steps:
        print("\n" + salient_plan_from(jobs, args.salient_steps), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
