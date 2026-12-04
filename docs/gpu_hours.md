# GPU hours (§9, §13)

Hard cap: 30 GH200 GPU-hours for the whole project. Every Slurm job appends one line
(`<job id> <name> gpus=<n> seconds=<s> gpu_h=<h>`) to `$HC_SCRATCH/gpu_hours.log` when it exits;
the lines are copied into the log below.

| Item | Allocation (GPU-h) | Used (GPU-h) |
|---|---|---|
| M3 vLLM colocate check (from reserve, ≤ 0.2) | 0.2 | 0.051 |
| M3 sandbox load check (from reserve, ≤ 0.75) | 0.75 | 0.429 |
| M4 baseline evals (base + prompted) | 2 | 0 |
| M4 smoke run(s) | 2 | 0 |
| M5 `main` | 10 | 0 |
| M5 `naive` | 5 | 0 |
| M5 final evals | 3 | 0 |
| Reserve (rest, after the M3 checks) | 7.05 | 0 |
| **Total** | **30** | **0.480** |

## Prepared in M4, pending GPU run

Not run yet (the builder launches no GPU job); commands and caps in docs/versions.md ("M4: the
GPU stack, the base model and the jobs" and "M4: warm-start SFT"). Caps are each job's time limit
on 1 GPU; the SFT rows' estimates are arithmetic from the measured data size and an assumed
throughput (docs/versions.md), not measurements.

| Job | Cap (GPU-h) | Charged to |
|---|---|---|
| `m3_sandbox_load.sbatch` re-check (issue #12) | 0.75 (M3's run: 0.429) | reserve |
| `eval.sbatch base` (4 sets + minimal scaffold at 32,768 tokens) | 1.5 | M4 baseline evals (2); 0.42 over it from reserve |
| `eval.sbatch prompted` (4 sets) | 0.92 | M4 baseline evals (2) |
| `smoke.sbatch` (20 GRPO steps) | 1.75 | M4 smoke run(s) (2) |
| `sft.sbatch` (the warm-start SFT redo, §9, into `models/sft2`; estimate 0.25–0.30) | 0.75 | reserve |
| `eval.sbatch base "$HC_SCRATCH/models/sft2" val` (the redo's model on val; estimate 0.08–0.12) | 0.5 | reserve |
| `smoke.sbatch "$HC_SCRATCH/models/sft2"` (20 GRPO steps from the redo's model; replaces the base smoke) | 1.75 | M4 smoke run(s) (2) |

## Log

M0–M3's CPU work ran on a laptop and GitHub Actions. Lines from `$HC_SCRATCH/gpu_hours.log`:

```
9047544 m3_gpu_check gpus=1 seconds=184 gpu_h=0.051
9047741 m3_sandbox_load gpus=1 seconds=1546 gpu_h=0.429
```
