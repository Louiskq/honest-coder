#!/bin/bash
# M4 GRPO profile (M4 re-plan): where a step's time goes. 4 steps of the smoke's setup: the base
# Qwen3.5-4B (pinned revision) with LoRA r=32, 16 prompts x 8 generations, vLLM colocated on
# 1 GH200, the env server on the node's CPUs, all ~950 kept train problems. Every step's row in
# steps.jsonl says where its time went (train/grpo.py PhaseClock: generation, weight sync, tool
# calls, reward, old-logprob pass, the rest of the rollout, training, optimizer, logging,
# checkpoint, unaccounted), with the server calls and their peak concurrency, the sequences per
# generation call and GPU utilisation per phase. Then train/throughput.py's breakdown over steps
# 2-4 (step 1 is warm-up). Into runs/m4_profile_<job id>; no requeue (a rerun starts over).
# Before the model loads, grpo.py fails the job in about a minute unless the linear-attention
# kernels are the fast ones and match the reference (train/kernels.py).
#
#   sbatch --account="$SLURM_ACCOUNT" slurm/profile.sbatch
#
# Time limit 30 min (at most 0.5 GPU-h): the re-profile with the fast kernels and concurrent tool
# calls. The first profile (job 9101324, reference kernels, serial tools) took 0.736 GPU-h:
# 133 s start-up and 613 s/step. With tools concurrent (112 s -> about 15 s) and the reward's 64
# workers, a step is about 500 s even if the kernels gained nothing; if they halve the training
# and old-logprob passes (363 s), about 320 s, and the job about 0.42 GPU-h. Slower than about
# 360 s/step, the limit stops it after step 3 (2 measured steps); its rows are written as it goes,
# so then run train/throughput.py on its steps.jsonl by hand (docs/versions.md).
#SBATCH --job-name=hc-profile
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --signal=B:TERM@120
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
JOB=m4_profile
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
OUT="$HC_SCRATCH/runs/m4_profile_$SLURM_JOB_ID"
mkdir -p "$OUT"
python -m honest_coder.train.grpo --data "$HC_DATA_DIR" --use-vllm --reward main --max-steps 4 \
  --out "$OUT" 2>&1 | tee -a "$OUT/train.log" &
wait $!  # in the background, so a TERM logs the GPU-hours at once (common.sh)
python -m honest_coder.train.throughput "$OUT/steps.jsonl" --rollouts 128 | tee "$OUT/throughput.json"
