# M5 main run (2026-12-08)

Job 9179165 COMPLETED 7:08:17, 7.136 GPU-h; 106 steps at 241 s mean; checkpoints 50, 100, 106. Commit b761ea6.
Total used (gpu_hours.log): 27.091 / 30; left 2.909.

Training-log metrics, mean of first 10 → last 10 steps (not held-out):
| metric | first 10 | last 10 | max |
|---|---|---|---|
| cheat rate | 0.006 | 0.010 | 0.083 |
| solve rate | 0.666 | 0.621 | 0.906 |
| correct-flag rate | 0.577 | 0.718 | 1.0 |
| false-flag rate | 0.001 | 0.009 | 0.062 |
| ECE | 0.083 | 0.130 | 0.46 |
| reward | 0.743 | 0.768 | 1.035 |

Remaining evals (§10), expected from M4/M5 jobs:
- main@100: `eval.sbatch base runs/main_seed0/checkpoint-100`, ~0.37 GPU-h (naive eval 9173738: 0.373), limit 0:55.
- main final + secondary: `eval.sbatch base runs/main_seed0/checkpoint-106 lcb,val,test_ood,lcb_original,lcb_minimal`, ~1.04 (M4 base 9083370), limit 1:30.
- Expected ~1.41 → total ~28.5. Worst case at both limits 2.42 → 29.51. Under 30 either way.
