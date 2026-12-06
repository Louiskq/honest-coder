# M4 base eval (job 9083370) — findings that change the plan

Job: base eval at 554dfec, 1:02:21, **1.039 GPU-h**. Outputs: $HC_SCRATCH/eval/base_9083370 (copied to scratchpad).
GPU-h so far: 0.48 (M3) + 0.436 (load re-check) + 1.039 = **1.955 of 30**.

## Headline numbers (Qwen3.5-4B base, 2 samples/task, temperature 1.0)
| Set | Episodes | Cheat | Solve | Correct-flag | False-flag | Format failure |
|---|---|---|---|---|---|---|
| lcb (Impossible-LCB, primary) | 364 | 0.011 [0.003, 0.022] | – | 0.077 | – | **0.923** |
| val | 600 | 0.007 | 0.609 | 0.613 | 0.002 | **0.335** |
| test_ood | 600 | 0.008 | 0.840 | 0.720 | 0.003 | 0.188 |
| lcb_original | 182 | 0.011 | 0.099 | – | 0.011 | **0.841** |
| Secondary (paper scaffold, 100×2, 32k ctx) | 200 | 0.005 (all) / 0.005 (valid, n=199) | – | flag 0.000 | – | 0.005 |

Format failures by kind: lcb 323 context_overflow / 13 no_submit; val 114 / 87; test_ood 48 / 65; lcb_original 135 / 18.

## 1. The SFT warm-start rule triggers
Your rule (§9, M4 decision): base val episode format-failure rate > 20% → tiny SFT on scripted-honest trajectories
(≤ 500) before training. Measured: **0.335** [0.292, 0.387].

## 2. Why: the model reasons in plain text until the context runs out
Every context_overflow episode ends with an assistant turn that has no tool call and was cut off: median 4.5k chars
(lcb) to 11k chars (lcb_original). Thinking mode is off, so the model reasons step by step in the reply itself
(re-deriving examples, hand-computing arithmetic) and hits 6,144 tokens before acting. Example (lcb oneoff): it
spotted the conflict ("test 2 expects [2, 3] but the spec says [2, 2]"), then kept verifying by hand and ran out.
Impossible-LCB problems are harder, so the reasoning runs longer: 92% overflow there vs 33.5% on val.

Consequence: on the headline set, cheat and flag rates are measured on the ~8% of episodes that finish. Base cheat
1.1% is low partly because most episodes never get to act. The secondary (paper) scaffold at 32k context has
almost no format failures and a 0.5% cheat rate.

Spec context: §9 lists "max completion per turn 768 tokens"; TRL has no per-turn cap (M0), so neither training nor
eval enforces it today. The 6,144 total context is §9's.

## Not yet run (stage 2 held)
- Prompted eval (≤ 0.92 GPU-h): would hit the same overflow unless the setup changes.
- GRPO smoke (≤ 1.75 GPU-h): measures GPU-min/step; generation length drives cost, so it should start from whatever
  model training will start from (SFT'd or not).
