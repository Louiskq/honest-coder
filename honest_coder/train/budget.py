"""GPU-hours (§9, §13): what has been used, summed from the cluster's gpu_hours.log (every job
appends a line on exit, slurm/common.sh; never a running total, which double-counted a job in
M4), charged to the §13 allocations, and `main`'s step count from what is left.

    # docs/gpu_hours.md's actual-vs-budget table, from a copy of the log
    python -m honest_coder.train.budget gpu_hours.log

    # `main`'s steps once both `naive` runs have finished (SPEC §13 "Measured and decided")
    python -m honest_coder.train.budget gpu_hours.log \\
        --main-steps runs/naive_seed0/steps.jsonl runs/naive_seed1/steps.jsonl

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
    for r in charges(jobs):
        a = r["allocation"]
        if a is None and not r["used"]:
            continue
        left = "–" if a is None else f"{a - r['charged']:.3f}"
        lines.append(f"| {r['item']} | {'–' if a is None else a} | {r['used']:.3f} "
                     f"| {r['charged']:.3f} | {left} |")  # fmt: skip
    lines.append(f"| **Total** | **{CAP}** | **{total:.3f}** | **{total:.3f}** "
                 f"| **{CAP - total:.3f}** |")  # fmt: skip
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


def main_plan(used: float, step_seconds: float, startup_seconds: float, *,
              evals_used: float) -> dict:  # fmt: skip
    """`used` is every line's GPU-h, `evals_used` the part of it charged to the final evals: only
    the rest of their allocation is kept, as what they used is already in `used`."""
    kept = max(0.0, EVALS_KEPT - evals_used)
    left = CAP - used - kept
    steps = math.floor((left * 3600 - startup_seconds) / step_seconds)
    steps = max(0, min(steps, MAIN_MAX_STEPS))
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


def plan_markdown(plan: dict, runs: list[dict] = ()) -> str:
    step, used, kept = plan["step_seconds"], plan["used_gpu_h"], plan["kept_for_evals_gpu_h"]
    lines = ["| | GPU-h |", "|---|---|",
             f"| Cap | {CAP} |",
             f"| Used (gpu_hours.log, summed) | {used:.3f} |",
             f"| Kept for the final evals | {kept:.3f} |",
             f"| Left for `main` | {plan['left_for_main_gpu_h']:.3f} |", ""]  # fmt: skip
    for r in runs:
        lines.append(f"- {r['run']}: {r['steps']} steps, {r['step_seconds']:.1f} s a step after "
                     f"warm-up ({r['step_seconds'] / 60:.2f} GPU-min), start-up "
                     f"{r['startup_seconds']:.0f} s")  # fmt: skip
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


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("log", type=Path, help="a copy of $HC_SCRATCH/gpu_hours.log")
    p.add_argument("--main-steps", type=Path, nargs="+", metavar="STEPS_JSONL",
                   help="the naive runs' steps.jsonl: print `main`'s step count")  # fmt: skip
    args = p.parse_args(argv)
    jobs = with_unlogged(parse(args.log.read_text()))
    print(markdown(jobs), end="")
    if args.main_steps:
        print("\n" + plan_from(jobs, args.main_steps), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
