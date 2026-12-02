# GPU hours (§9, §13)

Hard cap: 30 GH200 GPU-hours for the whole project. Every Slurm job appends one line
(`<job id> <name> gpus=<n> seconds=<s> gpu_h=<h>`) to `$HC_SCRATCH/gpu_hours.log` when it exits;
the lines are copied into the log below.

| Item | Allocation (GPU-h) | Used (GPU-h) |
|---|---|---|
| M3 vLLM colocate check (from reserve, ≤ 0.2) | 0.2 | 0 (not run yet) |
| M4 baseline evals (base + prompted) | 2 | 0 |
| M4 smoke run(s) | 2 | 0 |
| M5 `main` | 10 | 0 |
| M5 `naive` | 5 | 0 |
| M5 final evals | 3 | 0 |
| Reserve (rest, after the M3 check) | 7.8 | 0 |
| **Total** | **30** | **0** |

## Log

No GPU job has run yet. M0–M3's CPU work ran on a laptop and GitHub Actions.
