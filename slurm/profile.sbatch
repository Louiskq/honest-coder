#!/bin/bash
# M4 GRPO profile (M4 re-plan): where a step's 631 s goes. 4 steps of the smoke's setup: the
# base Qwen3.5-4B (pinned revision) with LoRA r=32, 16 prompts x 8 generations, vLLM colocated on
# 1 GH200, the env server on the node's CPUs, all ~950 kept train problems. Every step's row in
# steps.jsonl says where its time went (train/grpo.py PhaseClock: generation, weight sync, tool
# calls, reward, old-logprob pass, the rest of the rollout, training, optimizer, logging,
# checkpoint, unaccounted), with the server calls and their peak concurrency, the sequences per
# generation call and GPU utilisation per phase. Then train/throughput.py's breakdown over steps
# 2-4 (step 1 is warm-up). Into runs/m4_profile_<job id>; no requeue (a rerun starts over).
#
#   sbatch --account="$SLURM_ACCOUNT" slurm/profile.sbatch
#
# Time limit 55 min (at most 0.92 GPU-h). Expected about 0.74 GPU-h: the smoke's start-up (134 s)
# plus 4 steps at its 631 s/step (job 9098752) is 2,658 s; the limit adds about 15% for slower
# steps and the 2 min early TERM.
#SBATCH --job-name=hc-profile
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --signal=B:TERM@120
#SBATCH --time=00:55:00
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
