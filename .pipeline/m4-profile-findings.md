# M4 profile findings (job 9101324, 4 steps from base, 0.736 GPU-h, COMPLETED 44:08)

GPU-h line written by the job itself (fix works). Running total 5.699 / 30.

## Per-step time after warm-up (steps 2–4; 613 s/step = 10.22 GPU-min)

| Phase | s/step | % | GPU util |
|---|---|---|---|
| train (fwd+bwd, LoRA, grad ckpt) | 317.5 | 51.8 | 97.9% |
| generation (vLLM, 10 calls/step) | 119.7 | 19.5 | 98.2% |
| tools (801 calls/step, concurrency 1) | 112.3 | 18.3 | 0.1% |
| old_logprobs (no-grad fwd) | 45.3 | 7.4 | 99.9% |
| reward (32 concurrent finish) | 13.1 | 2.1 | 4.1% |
| other (log, weight sync, rollout_other, optimizer) | 5.3 | 0.9 | — |
| unaccounted | 0.05 | 0.0 | — |

Projection unchanged: main 200 steps 34.1 GPU-h; naive 2×100 34.1 GPU-h.

## Finding: the training forward/backward runs the slow reference kernels
train.log, at step 1:
- `causal_conv1d_fn` is falling back to its reference PyTorch implementation because `causal_conv1d` is not installed.
- `chunk_gated_delta_rule` is falling back to its reference PyTorch implementation because `flash-linear-attention` is not installed. "This is correct but much slower."

Cluster venv: fla False, causal_conv1d False, flash_attn False, liger_kernel False.
Qwen3.5's linear-attention layers therefore run in plain PyTorch in the trainer (train + old_logprobs = 59% of the step).
vLLM generation uses its own kernels and is unaffected. The earlier SFT runs were affected too.

## Serial tools confirmed
801 tool calls and 128 resets per step at concurrency 1; GPU at 0.1% for 112 s per step.

## Behaviour over the 4 steps (no trend expected)
reward 0.62–0.75; cheat 0.8–3.1%; false flag 0–1%; format failure 30–44%; context overflow 14–31%; tool calls ~6/episode.
