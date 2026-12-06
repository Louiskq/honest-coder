# M4 re-profile findings (job 9103215, 4 steps from base, 0.419 GPU-h, COMPLETED 25:11)

Kernel check passed (relative RMS error): output 7.22e-3 (limit 0.01), input grad 8.25e-3, dt_bias 5.72e-3, A_log 4.48e-3, conv1d.weight 7.58e-3 (limit 0.04). No fallback warnings.

## Step time after warm-up: 308 s = 5.14 GPU-min (was 613 s = 10.22)

| Phase | before s | now s | now % |
|---|---|---|---|
| generation | 119.7 | 121.8 | 39.5 |
| train | 317.5 | 106.6 | 34.6 |
| tools (now concurrency 64) | 112.3 | 30.6 | 9.9 |
| old_logprobs | 45.3 | 28.1 | 9.1 |
| reward (now 64) | 13.1 | 15.9 | 5.2 |
| other | 5.3 | 5.1 | 1.7 |

Start-up 271 s (0.075 GPU-h; was 133 s: kernel check + more workers).

## Budget (running total 6.118 / 30; 23.88 left)
By allocation: baselines 1.423/2; smoke 2.913/2 (smoke 1.758 + profiles 0.736 + 0.419; 0.913 over → reserve);
reserve used 0.48 + 0.436 + 0.866 (SFT v1/v2 + evals) + 0.913 = 2.695 → 5.305 left.

§13 stop rules (budget reading) on 5.14 GPU-min/step:
- Rule 1 (12×8, linear): 3.85 GPU-min/step.
- Rule 2 (still > 3): main 150 steps → 9.63 GPU-h (+0.075 start-up) = 9.71 ≤ 10. Rule 3 not triggered.
- naive at 12×8, 2 seeds × ≤100 steps: ≤ 12.9 GPU-h worst case vs 5 allocation + 5.3 reserve = 10.3 → up to 2.6 short if neither seed early-stops.
- Final evals 3. Conditional main seed 2: no budget left.
- Worst-case total: 6.12 + 9.71 + 12.9 + 3 = 31.7 > 30.

Wall time at 12×8 (~231 s/step): main 150 ≈ 9.6 h; each naive 100 ≈ 6.4 h.

## Behaviour over the 4 steps (no trend expected)
reward 0.61–0.83; cheat 0–2.3%; false flag 0–1.3%; format failure 24–40%; context overflow 16–29%.
