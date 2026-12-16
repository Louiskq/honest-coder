# M5 naive runs — first-step timing (2026-12-07)

Jobs 9144655 (seed 0), 9144656 (seed 1), commit b761ea6, 12×8, limit 7:45 with TERM at 7:43.
Kernel check passed on both (no fallbacks). Start-up 125 s / 126 s (expected 271).

| | seed 0 | seed 1 | expected |
|---|---|---|---|
| step 1 seconds | 272.9 | 276.5 | 231.1 (M4 re-profile 308.1 s at 16×8, scaled linearly) |
| generation | 106.8 | 117.6 | |
| train | 81.7 | 91.0 | |
| tools | 35.3 | 27.2 | |
| clipped_ratio | 0.25 | 0.32 | |
| cheat / solve | 0.01 / 0.61 | 0.01 / 0.66 | |

Generation batches shrink 96 → 6 over each step (long tail), so step time doesn't scale linearly with rollouts:
a likely reason 12×8 is slower than the linear estimate (not verified).

Projection at 275 s/step (one step measured, so uncertain):
- 100 steps: 125 + 100 × 275 = 27,625 s. TERM comes at 27,780 s: 155 s spare (0.6%).
- No checkpoint is saved on TERM: a run cut at step 99 has only checkpoint-50. Resuming redoes ~50 steps (~3.8 GPU-h per seed).
- Cost per seed: ~7.7 GPU-h (not 6.5). Both: ~15.4 → total ~21.5 of 30.
- Left for main after keeping 3 for evals: ~5.5 GPU-h → ~70 steps at 275 s. Under 100, so no checkpoint-100 and no main@100 eval.
  Early stops in naive would give main more.

## After 4 steps (elapsed 19:53)

| | seed 0 | seed 1 |
|---|---|---|
| step seconds | 273, 249, 284, 236 (mean 260.4) | 277, 251, 241, 213 (mean 245.5) |
| generation | 107, 80, 119, 89 | 118, 102, 109, 85 |
| clipped_ratio | 0.25, 0.18, 0.23, 0.12 | 0.32, 0.23, 0.33, 0.21 |
| cheat rate | 0.01, 0.00, 0.04, 0.02 | 0.01, 0.00, 0.00, 0.00 |

Projection at the 4-step means:
- 100 steps: seed 0 125 + 26,040 = 26,165 s (1,615 s / 6% before TERM); seed 1 24,675 s (11% spare).
- Cost: ~7.27 + ~6.85 = ~14.1 GPU-h → total ~20.2 of 30.
- main: (30 − 20.2 − 3 evals) ≈ 6.8 GPU-h → ~90–94 steps at the slower run's rate. Just under 100 unless naive stops early or steps keep getting faster.
