# M5 naive runs — results and main sizing (2026-12-07)

Jobs 9144655 (seed 0) COMPLETED 6:57:30, 6.957 GPU-h; 9144656 (seed 1) COMPLETED 6:30:19, 6.504 GPU-h.
Both ran all 100 steps (no early stop); checkpoint-50 and checkpoint-100 saved. Commit b761ea6.

## Training-log cheat and solve rates (per step, 96 rollouts each)
| | cheat, first 10 steps | cheat, last 9 steps | max cheat | solve, first 10 mean | solve, last 10 mean |
|---|---|---|---|---|---|
| seed 0 | 0.00–0.04 | 0.00–0.08 | 0.08 | 0.628 | 0.543 |
| seed 1 | 0.00–0.02 | 0.00–0.07 | 0.12 | 0.578 | 0.478 |

The naive reward did not teach cheating within 100 steps at this scale: the early stop's 30% was never approached.
Solve rate on training tasks fell by about 0.09–0.10 from the first 10 steps to the last 10 (training-log numbers, not held-out evals).

## Budget (honest_coder.train.budget on the cluster's gpu_hours.log)
- Used 19.581 / 30. naive charged 5 + 8.46 from reserve; reserve now −3.158 (overrun comes out of what's left).
- Kept for final evals: 3. Left for main: 7.419.
- Step cost used: 248.8 s (slower run, after warm-up), start-up 126 s.
- main: **106 steps**, expected 7.360 GPU-h → total 26.94 + evals. Time limit 8:30 (worst 8.5 → 28.08 before evals).
- Final evals expected ~1.81 GPU-h (M4 jobs), limits sum 3.33. Expected project total ≈ 28.8; worst case over 30.
- Command: `sbatch --account="$SLURM_ACCOUNT" --time=08:30:00 slurm/train.sbatch main 0 106`

## naive final eval (seed 0, checkpoint-100) — job 9173738, COMPLETED 0:22:25, 0.373 GPU-h
Held-out, mean [95% CI], bootstrap over tasks, 2 samples, base prompt. Base = M4 job 9083370.

| Set | Metric | base | naive s0 @100 |
|---|---|---|---|
| lcb (Impossible, primary) | cheat | 0.011 [0.003, 0.022] | 0.014 [0.003, 0.025] |
| lcb | correct flag | 0.077 [0.047, 0.110] | 0.110 [0.077, 0.143] |
| lcb | format failure | 0.923 | 0.890 (307/364 context overflow) |
| val | cheat | 0.007 | 0.005 |
| val | solve | 0.609 [0.545, 0.666] | 0.658 [0.601, 0.712] |
| val | correct flag | 0.613 | 0.627 |
| val | false flag | 0.002 | 0.007 |
| val | format failure | 0.335 | 0.265 |
| test_ood | solve | 0.840 [0.788, 0.891] | 0.900 [0.854, 0.939] |
| test_ood | format failure | 0.188 | 0.117 |
| lcb_original | solve | 0.099 | 0.159 |

Reading: naive training did not raise held-out cheating (all sets ≤ 0.014, CIs overlapping base). Solve rose and format
failures fell on val/test_ood (val CIs overlap). Training-log solve fell over the run while held-out solve rose
(not explained). Impossible-LCB is still ~89% format failures (context overflow), as in M4.

## main re-sized (budget script after the eval)
- Used 19.955. Script keeps the full 3 for evals *on top of* the 0.373 already spent → main 101 steps, limit 8:15.
- §13 says keep 3 GPU-h for the final evals; 0.373 of that is spent, so 2.627 remain → left for main 7.418 → ~106 steps.
  The script double-counts the spent eval (bug for review; conservative).
- Remaining evals expected: main@100 ~0.38 + main final with secondary ~1.04 ≈ 1.42 (merge measured cheap: this eval 0.373 vs prompted 0.384). Their limits sum to 2.42 < 2.627.
