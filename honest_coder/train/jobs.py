"""What ran in M5 (§12 M5, docs/results.md): each M5 job's gpu_hours.log line (the jobs charged to
M5 `naive`, M5 `main` and the M5 final evals, in log order), with a training job's steps, step cost
after warm-up and start-up from its run's steps.jsonl (train/throughput.py), an eval job's model
from its summary.json, and the commit each output records. Then `main`'s step count as at its gate
(SPEC §13): train.budget's plan on the log's lines before `main`'s first, at the slower `naive`
run's step cost; and once the salient `naive` run (SPEC §14) is in the log, its step count as at
its gate, the same way.

    python -m honest_coder.train.jobs docs/m5/gpu_hours.log \\
        --runs docs/m5/train/naive_seed0/steps.jsonl ... --evals docs/m5/eval/main_seed0_step106 ...

A training job `train_<run>` is matched to the steps.jsonl under `<run>/`, an eval job
`eval_<model>_<prompt>` to the eval dir `<model>`, and the base model's `eval_<prompt>`
(eval.sbatch names it by its prompt alone: `eval_salient`) to `base_<prompt>`; an M5 job with
neither given is an error. The gates' plans use the `naive_seed<n>` runs.
"""

import argparse
import json
import re
import sys
from pathlib import Path

from honest_coder.train import budget, merge

M5 = ("M5 naive", "M5 main", "M5 final evals")
GATE = "train_main_seed0"  # `main`'s job: its steps were chosen from the log before its first line
SALIENT_GATE = "train_naive_salient_seed0"  # the §14 salient run's job, likewise


def _hms(seconds: int) -> str:
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def markdown(lines: list[budget.Job], runs: list, evals: list) -> str:
    """`lines` are the log's, in order (the M4 smoke's UNLOGGED time is added for the gate)."""
    by_run = {Path(p).parent.name: Path(p) for p in runs}
    by_model = {Path(d).name: Path(d) for d in evals}
    out = ["| Job | What | Steps | Step after warm-up | Start-up | Elapsed | GPU-h | Commit |",
           "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for j in lines:
        if budget.item(j.name) not in M5:
            continue
        if j.name.startswith("train_"):
            run = j.name.removeprefix("train_")
            if run not in by_run:
                raise SystemExit(f"{j.name}: no steps.jsonl given for {run}")
            [m] = budget.measured([by_run[run]])["runs"]
            step = m["step_seconds"]
            commit = merge.run_setup(by_run[run].parent)["commit"]
            cells = [f"train `{run}`", str(m["steps"]), f"{step:.1f} s ({step / 60:.2f} GPU-min)",
                     f"{m['startup_seconds']:.0f} s"]  # fmt: skip
        else:
            parts = j.name.removeprefix("eval_").rsplit("_", 1)
            model = parts[0] if len(parts) == 2 else f"base_{parts[0]}"
            if model not in by_model:
                raise SystemExit(f"{j.name}: no eval dir given for {model}")
            data = json.loads((by_model[model] / "summary.json").read_text())
            secondary = " + secondary minimal scaffold" if "lcb_minimal" in data["summary"] else ""
            commit = data["meta"]["git_sha"]
            cells = [f"eval `{model}`{secondary}", "–", "–", "–"]
        cells += [_hms(j.seconds), f"{j.gpu_h:.3f}", commit[:7]]
        out.append(f"| {j.job} | " + " | ".join(cells) + " |")
    naive = [p for name, p in by_run.items() if re.fullmatch(r"naive_seed\d+", name)]
    for job, run, plan_from in (
        (GATE, "`main`", budget.plan_from),
        (SALIENT_GATE, "`naive_salient`", budget.salient_plan_from),
    ):
        gate = next((i for i, j in enumerate(lines) if j.name == job), None)
        if gate is not None:
            plan = plan_from(budget.with_unlogged(lines[:gate]), naive)
            out += ["", f"{run}'s steps as at its gate: `train.budget`'s plan on the {gate} log "
                    f"lines before `{job}`'s (and the M4 smoke, which logged none), at the slower "
                    "`naive` run's step cost:", "", plan.rstrip("\n")]  # fmt: skip
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("log", type=Path, help="a copy of $HC_SCRATCH/gpu_hours.log")
    p.add_argument("--runs", type=Path, nargs="+", default=[], metavar="STEPS_JSONL")
    p.add_argument("--evals", type=Path, nargs="+", default=[], metavar="EVAL_DIR")
    args = p.parse_args(argv)
    print(markdown(budget.parse(args.log.read_text()), args.runs, args.evals), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
