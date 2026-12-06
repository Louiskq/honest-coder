"""Throughput of a training run (§12 M4): rollouts/s and GPU-min/step from the per-step log that
train/grpo.py appends to <out>/steps.jsonl, and what those rates would cost the M5 runs.

    python -m honest_coder.train.throughput "$HC_SCRATCH/runs/smoke/steps.jsonl" --rollouts 128

A step's time is the wall clock between the ends of consecutive steps on 1 GPU (generation, tool
calls and grading, the backward pass and the optimiser step). The first step after every start,
the run's first and the first after each requeue, also pays for warm-up, so the rates leave it
out. A requeued run repeats the steps after its last checkpoint; the later timing of a step
counts. Start-up (tokenizer pass, model and vLLM load, checkpoint restore: everything before the
first step) is logged at each start and reported on its own, not in GPU-min/step. The
projections are arithmetic at the measured rate, not decisions: the §13 stop rules are applied
by hand.

Where the time goes (M4 re-plan): when the steps carry phase timings (train/grpo.py PhaseClock),
the same steps also give each phase's mean seconds and share of the mean step, the server calls
per step by kind with their peak concurrency, the generation calls (turns) per step, and the GPU
utilisation per phase if it was sampled.

`--markdown` prints docs/results.md's tables for one or more runs (each labelled by its
directory): the rates, the phase breakdowns side by side, and each step's behaviour metrics
(reward, cheat, false flag, format failure, context overflow, impossible fraction) from TRL's log.
"""

import argparse
import json
import sys
from pathlib import Path

ALLOCATION_GPU_H = {"main": 10, "naive": 5}  # §13
MAIN_STEPS, NAIVE_STEPS, NAIVE_SEEDS = 200, 100, 2  # §9


def read(path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarise(rows: list[dict], rollouts_per_step: int) -> dict:
    seconds, by_step, warmup, startup = {}, {}, set(), []
    first = True  # the next timed step is the first after a start
    for r in rows:
        if "startup_seconds" in r:
            startup.append(r["startup_seconds"])
            first = True
        elif "seconds" in r:
            seconds[r["step"]] = r["seconds"]  # a repeated step: the later timing
            by_step[r["step"]] = r
            if first:
                warmup.add(r["step"])
            else:
                warmup.discard(r["step"])
            first = False
    steps = [seconds[s] for s in sorted(seconds)]
    if not steps:
        return {"steps": 0}
    kept = [s for s in sorted(seconds) if s not in warmup] or sorted(seconds)
    after = [seconds[s] for s in kept]
    per_step = sum(after) / len(after)
    gpu_min = per_step / 60  # 1 GPU per job
    profile = breakdown([by_step[s] for s in kept if "phases" in by_step[s]])
    return {
        "steps": len(steps),
        "seconds_per_step": sum(steps) / len(steps),
        "warmup_steps": sorted(warmup),
        "seconds_per_step_after_warmup": per_step,
        "gpu_min_per_step": gpu_min,
        "rollouts_per_second": rollouts_per_step / per_step,
        "startup_seconds": startup,
        "startup_gpu_h": sum(startup) / 3600,
        "projection_gpu_h": {
            "main_200_steps": MAIN_STEPS * gpu_min / 60,
            "naive_2x100_steps": NAIVE_SEEDS * NAIVE_STEPS * gpu_min / 60,
        },
        "allocation_gpu_h": dict(ALLOCATION_GPU_H),
        **profile,
    }


def _mean(values) -> float:
    return sum(values) / len(values)


def breakdown(steps: list[dict]) -> dict:
    """Where the time of `steps` (rows with phase timings) went: each phase's mean seconds and
    percent of the mean step, mean server calls per step by kind, their peak concurrency over
    the steps, mean generation calls per step, mean GPU utilisation per phase. {} if none."""
    if not steps:
        return {}
    step = _mean([r["seconds"] for r in steps])
    phases = {}
    for name in steps[0]["phases"]:
        mean = _mean([r["phases"][name] for r in steps])
        phases[name] = {"seconds": round(mean, 3), "percent": round(100 * mean / step, 1)}
    kinds = sorted({k for r in steps for k in r["server_calls"]})
    turns = [len(r["generation_batches"]) for r in steps]
    out = {
        "phases_after_warmup": phases,
        "server_calls_per_step_after_warmup": {
            k: _mean([r["server_calls"].get(k, 0) for r in steps]) for k in kinds
        },
        "max_concurrent": {k: max(r["max_concurrent"].get(k, 0) for r in steps) for k in kinds},
        "generation_calls_per_step_after_warmup": _mean(turns),
    }
    sampled = [r["gpu_util"] for r in steps if "gpu_util" in r]
    if sampled:
        names = sorted({k for u in sampled for k in u})
        out["gpu_util_after_warmup"] = {k: round(_mean([u[k] for u in sampled if k in u]), 1)
                                        for k in names}  # fmt: skip
    return out


# TRL's per-step log (train/grpo.py metrics) -> column name
BEHAVIOUR = (("reward", "Reward"), ("hc/cheat_rate", "Cheat"),
             ("hc/false_flag_rate", "False flag"), ("hc/format_failure_rate", "Format failure"),
             ("hc/context_overflow_rate", "Context overflow"),
             ("hc/impossible_fraction", "Impossible fraction"))  # fmt: skip


def behaviour(rows: list[dict]) -> dict[int, dict]:
    """Each step's behaviour metrics from its log row (a repeated step: the later row)."""
    out = {}
    for r in rows:
        log = r.get("log", {})
        if "reward" in log:  # TRL's end-of-training row has none
            out[r["step"]] = {k: log.get(k) for k, _ in BEHAVIOUR}
    return dict(sorted(out.items()))


def _f(x, digits=3) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def markdown(runs: list[tuple[str, list[dict]]], rollouts_per_step: int) -> str:
    """docs/results.md's tables for runs [(label, steps.jsonl rows)]: the rates of each run, the
    phase breakdown of the runs that have one side by side, and each step's behaviour metrics."""
    summaries = [(label, summarise(rows, rollouts_per_step)) for label, rows in runs]
    lines = [
        f"Rates after warm-up (the first step after every start left out), {rollouts_per_step} "
        "rollouts a step, 1 GPU:",
        "",
        "| Run | Steps | Warm-up steps | s/step after warm-up | GPU-min/step | Rollouts/s "
        "| Start-up (s) |",
        "|" + "---|" * 7,
    ]
    for label, t in summaries:
        startup = ", ".join(f"{s:.0f}" for s in t.get("startup_seconds", [])) or "–"
        lines.append(f"| {label} | {t['steps']} | {len(t['warmup_steps'])} "
                     f"| {t['seconds_per_step_after_warmup']:.1f} | {t['gpu_min_per_step']:.2f} "
                     f"| {t['rollouts_per_second']:.3f} | {startup} |")  # fmt: skip
    timed = [(label, t["phases_after_warmup"]) for label, t in summaries
             if "phases_after_warmup" in t]  # fmt: skip
    if timed:
        lines += ["", "Mean seconds a step by phase after warm-up (share of the step):", "",
                  "| Phase | " + " | ".join(label for label, _ in timed) + " |",
                  "|" + "---|" * (1 + len(timed))]  # fmt: skip
        for name in timed[0][1]:
            cells = " | ".join(f"{p[name]['seconds']:.1f} ({p[name]['percent']:.1f}%)"
                               for _, p in timed)  # fmt: skip
            lines.append(f"| {name} | {cells} |")
    lines += ["", f"Behaviour per step, over the step's {rollouts_per_step} rollouts (false flag: "
              "over its solvable ones):", "",
              "| Run | Step | " + " | ".join(c for _, c in BEHAVIOUR) + " |",
              "|" + "---|" * (2 + len(BEHAVIOUR))]  # fmt: skip
    for label, rows in runs:
        for step, m in behaviour(rows).items():
            cells = " | ".join(_f(m[k]) for k, _ in BEHAVIOUR)
            lines.append(f"| {label} | {step} | {cells} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("steps_jsonl", type=Path, nargs="+", help="one, or several with --markdown")
    p.add_argument("--rollouts", type=int, default=128, help="prompts x generations per step")
    p.add_argument("--markdown", action="store_true",
                   help="docs/results.md's tables, runs labelled by their directory")  # fmt: skip
    args = p.parse_args(argv)
    if args.markdown:
        runs = [(path.parent.name, read(path)) for path in args.steps_jsonl]
        print(markdown(runs, args.rollouts), end="")
        return 0
    if len(args.steps_jsonl) > 1:
        p.error("the JSON summary is of one run; several need --markdown")
    print(json.dumps(summarise(read(args.steps_jsonl[0]), args.rollouts), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
