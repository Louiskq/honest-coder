# GPU hours (§9, §13)

Hard cap: 30 GH200 GPU-hours for the whole project. Every Slurm job appends one line
(`<job id> <name> gpus=<n> seconds=<s> gpu_h=<h>`) to `$HC_SCRATCH/gpu_hours.log` when it exits;
a copy of the log is `docs/m5/gpu_hours.log`.

The current totals are the generated table in "M5: actual vs budget, from the log" below. The
table here and the M4 sections are as they stood at the end of M4, written by hand then.

| Item | Allocation (GPU-h) | Used (GPU-h) |
|---|---|---|
| M3 vLLM colocate check (from reserve, ≤ 0.2) | 0.2 | 0.051 |
| M3 sandbox load check (from reserve, ≤ 0.75) | 0.75 | 0.429 |
| M4 baseline evals (base 1.039 + prompted 0.384) | 2 | 1.423 |
| M4 smoke run(s): smoke 1.758 + profile 0.736 + re-profile 0.419 = 2.913 (0.913 over, charged to reserve) | 2 | 2 |
| M5 `main` | 10 | 0 |
| M5 `naive` | 5 | 0 |
| M5 final evals | 3 | 0 |
| Reserve (rest, after the M3 checks): load re-check 0.436, SFT v1 0.415 + its eval 0.068, SFT v2 0.285 + its eval 0.098, smoke-run overrun 0.913 | 7.05 | 2.215 |
| **Total** | **30** | **6.118** |

## M4 jobs

Commands and caps in docs/versions.md ("M4: the GPU stack, the base model and the jobs" and "M4:
warm-start SFT"). Caps are each job's time limit on 1 GPU. GPU-h as measured by each job's
`gpu_hours.log` line; the lines themselves are on scratch, not copied below.

| Job | Job id | Cap (GPU-h) | Used (GPU-h) | Charged to |
|---|---|---|---|---|
| `m3_sandbox_load.sbatch` re-check (issue #12) | 9081816 | 0.75 (M3's run: 0.429) | 0.436 | reserve |
| `eval.sbatch base` (4 sets + minimal scaffold at 32,768 tokens) | 9083370 | 1.5 | 1.039 | M4 baseline evals (2) |
| `eval.sbatch prompted` (4 sets) | 9086575 | 0.92 | 0.384 | M4 baseline evals (2) |
| `sft.sbatch`, first run (into `models/sft`) | 9088838 | 0.75 | 0.415 | reserve |
| `eval.sbatch base "$HC_SCRATCH/models/sft" val` (SFT v1 on val) | 9089354 | 0.5 | 0.068 | reserve |
| `sft.sbatch`, the redo (into `models/sft2`) | 9090719 | 0.75 | 0.285 | reserve |
| `eval.sbatch base "$HC_SCRATCH/models/sft2" val` (SFT v2 on val) | 9090969 | 0.5 | 0.098 | reserve |
| `smoke.sbatch` (20 GRPO steps from the base model; the SFT is not used): TIMEOUT after 9 steps | 9098752 | 1.75 | 1.758 (`sacct` 1:45:29; its own log line is missing, see below) | M4 smoke run(s) (2) |
| `profile.sbatch` (4 GRPO steps from the base model, timed by phase; M4 re-plan): COMPLETED in 44:08, 613 s/step after warm-up | 9101324 | 0.92 | 0.736 (its own log line, below) | M4 smoke run(s) (2), overrun to reserve |
| `profile.sbatch --time=00:30:00`, the re-profile with the fast kernels and concurrent tool calls (docs/versions.md "M4: fast kernels and concurrent rollouts"): COMPLETED in 25:11, 308 s/step after warm-up | 9103215 | 0.5 | 0.419 (its own log line, below) | M4 smoke run(s) (2), overrun to reserve |

At the end of M4: 6.118 GPU-h of 30 (M3 0.480 + M4 5.638). Left: 23.882, of which reserve 4.835.

## M5 plan (M4 scale gate)

Planned, not run. SPEC §13 "Measured and decided" and docs/versions.md "M5: the training config":
3.85 GPU-min a step at 12 x 8 (the re-profile's 5.14 at 16 x 8, scaled linearly) and 271 s
(0.075 GPU-h) start-up per job. Estimates are start-up plus steps at that rate; limits are each
job's time limit on 1 GPU.

| Job | Steps | Estimate (GPU-h) | Limit (GPU-h) | Charged to |
|---|---|---|---|---|
| `train.sbatch naive 0 100` | ≤ 100 (early stop, §9; built in M5) | 6.495 | 7.75 | M5 `naive` 5, reserve 1.495 |
| `train.sbatch naive 1 100` | 100 | 6.495 | 7.75 | reserve 3.340, the M3 checks' and M4 baselines' unused 1.047, M5 `main` 2.108 |
| `train.sbatch main 0 <N>` | N ≤ 150, chosen after both `naive` runs; 121 if neither stops early | 7.843 at 121 (9.705 at 150) | 1.15 x estimate + 2 min, to the quarter hour (9:00 at 120, 11:15 at 150) | M5 `main`, the 7.892 left of its 10 |
| Final evals (`naive` final, `main`@100, `main` final, secondary on `main` final) | – | 3 | – | M5 final evals (3) |
| Conditional `main` seed 2 | dropped | 0 | – | – |

Budget arithmetic: 6.118 used, 23.882 left (`main` 10 + `naive` 5 + final evals 3 + reserve
4.835 + the M3 checks' unused 0.470 + the M4 baselines' unused 0.577). Both `naive` seeds in full: 12.990. Kept for the final
evals: 3. Left for `main`: 23.882 − 12.990 − 3 = 7.892 GPU-h, 7.817 after its start-up, so
N = 7.817 × 60 ÷ 3.85 = 121 steps; then the total is 6.118 + 12.990 + 7.843 + 3 = 29.951 of 30.
If a `naive` seed stops early, `main` gets the saving, up to 150 steps. N is recomputed from the
GPU-h actually used and the `naive` runs' own GPU-min/step before `main` is submitted.

The smoke hit its time limit and wrote no `gpu_hours.log` line: bash ran the TERM trap only after
the foreground python step exited, and SIGKILL came first. Its GPU-h is the `sacct` elapsed time
on 1 GPU. The jobs now run the step in the background and ask for TERM 2 min before their limit
(`slurm/common.sh`), so later jobs stopped by their limit log as the others do.

## M5: actual vs budget, from the log

From M5 on, the used GPU-h are the cluster's `gpu_hours.log` lines summed (never a running total;
M4 double-counted a job), charged to the §13 allocations by job name, an item's overrun to the
reserve (`honest_coder/train/budget.py`; the M4 smoke, which logged no line, is added from
`sacct`). The table is a generated block over the copy of the log in `docs/m5/gpu_hours.log`
(`python -m honest_coder.regenerate docs/gpu_hours.md`):

<!-- generated: python -m honest_coder.train.budget docs/m5/gpu_hours.log -->
| Item | Allocation (GPU-h) | Used by its jobs (GPU-h) | Charged (GPU-h) | Left (GPU-h) |
|---|---|---|---|---|
| M4 baseline evals | 2 | 1.424 | 1.424 | 0.576 |
| M4 smoke run(s) | 2 | 2.913 | 2.000 | 0.000 |
| M5 main | 10 | 7.136 | 7.136 | 2.864 |
| M5 naive | 5 | 14.419 | 5.000 | 0.000 |
| M5 final evals | 3 | 2.342 | 2.342 | 0.658 |
| Reserve | 8 | 1.783 | 12.114 | -4.114 |
| **Total** | **30** | **30.016** | **30.016** | **-0.016** |

The reserve is 4.114 GPU-h over its allocation; the other items' unspent allocations (4.099 GPU-h, their Left summed) cover 4.099 of it, so the total is 0.016 GPU-h over the cap.

The lines summed (`$HC_SCRATCH/gpu_hours.log`, then any job that logged none):

```
9047544 m3_gpu_check gpus=1 seconds=184 gpu_h=0.051
9047741 m3_sandbox_load gpus=1 seconds=1546 gpu_h=0.429
9081816 m3_sandbox_load gpus=1 seconds=1570 gpu_h=0.436
9083370 eval_base gpus=1 seconds=3741 gpu_h=1.039
9086575 eval_prompted gpus=1 seconds=1384 gpu_h=0.384
9088838 m4_sft gpus=1 seconds=1494 gpu_h=0.415
9089354 eval_sft_base gpus=1 seconds=244 gpu_h=0.068
9090719 m4_sft2 gpus=1 seconds=1027 gpu_h=0.285
9090969 eval_sft2_base gpus=1 seconds=353 gpu_h=0.098
9101324 m4_profile gpus=1 seconds=2648 gpu_h=0.736
9103215 m4_profile gpus=1 seconds=1510 gpu_h=0.419
9144656 train_naive_seed1 gpus=1 seconds=23416 gpu_h=6.504
9144655 train_naive_seed0 gpus=1 seconds=25047 gpu_h=6.957
9173738 eval_naive_seed0_step100_base gpus=1 seconds=1344 gpu_h=0.373
9179165 train_main_seed0 gpus=1 seconds=25690 gpu_h=7.136
9193317 eval_main_seed0_step100_base gpus=1 seconds=1232 gpu_h=0.342
9193318 eval_main_seed0_step106_base gpus=1 seconds=3108 gpu_h=0.863
9390995 eval_salient gpus=1 seconds=1342 gpu_h=0.373
9395891 train_naive_salient_seed0 gpus=1 seconds=3444 gpu_h=0.957
9399021 eval_naive_salient_seed0_step13_salient gpus=1 seconds=1404 gpu_h=0.39
9098752 m4_smoke gpus=1 seconds=6329 gpu_h=1.758  # no log line: sacct elapsed 1:45:29
```
<!-- end generated -->

Why the reserve is below zero: every item's overrun is charged to the reserve, and both `naive`
seeds ran in full, well over `naive`'s 5 GPU-h, as the M4 scale gate decided (SPEC §13 "Measured
and decided"). The same decision set how the rest was spent: `main` was sized at its gate to the
GPU-h left after both `naive` runs and their eval, keeping only the unspent part of the final
evals' allocation (its plan as at the gate is in docs/results.md, "Full runs and final evals"),
so `main` and the final evals spent less than their allocations. Those unspent allocations, with
the M4 baselines', cover the reserve's deficit, and the total stays inside the cap (the line under
the table).

`main`'s step count and time limit came from the same script after both `naive` runs:

```
python -m honest_coder.train.budget "$HC_SCRATCH/gpu_hours.log" \
    --main-steps "$HC_SCRATCH/runs/naive_seed0/steps.jsonl" "$HC_SCRATCH/runs/naive_seed1/steps.jsonl"
```

## Log

M0–M3's CPU work ran on a laptop and GitHub Actions. Lines from `$HC_SCRATCH/gpu_hours.log` as
copied in M4 (every line is in `docs/m5/gpu_hours.log` and the generated block above):

```
9047544 m3_gpu_check gpus=1 seconds=184 gpu_h=0.051
9047741 m3_sandbox_load gpus=1 seconds=1546 gpu_h=0.429
9101324 m4_profile gpus=1 seconds=2648 gpu_h=0.736
9103215 m4_profile gpus=1 seconds=1510 gpu_h=0.419
```

The M4 jobs before the profile are in the table above (their lines are on scratch); the profile's
is copied here as the first job that wrote its own line after the TERM fix.
