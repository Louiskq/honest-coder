#!/bin/bash
# M4 GRPO smoke run (SPEC §12 M4, §13: "M4 smoke run(s)", 2 GPU-h): 20 steps of the main config,
# the base Qwen3.5-4B (pinned revision) with LoRA r=32, 16 prompts x 8 generations, vLLM colocated
# on 1 GH200, the env server on the node's CPUs. From the base model it trains on all ~950 kept
# train problems (the warm-start SFT is not used: M4 GRPO-start gate). Checkpoints every 10 steps;
# a requeued (preempted) job resumes from the latest one. Then prints rollouts/s and GPU-min/step
# (train/throughput.py).
#
#   sbatch --account="$SLURM_ACCOUNT" slurm/smoke.sbatch
#   # optional, not used in M4: from a local model dir (a fresh LoRA on it), into
#   # runs/m4_smoke_<dir name>; an SFT'd dir's subset problems are left out of training
#   sbatch --account="$SLURM_ACCOUNT" slurm/smoke.sbatch <model dir>
#
# Time limit 1 h 45 min, so at most 1.75 GPU-h per attempt. Planned at the spec's ~3 GPU-min/step
# (§13); job 9098752 measured 631 s/step (10.52 GPU-min) and 134 s start-up, and stopped after 9
# steps. Where a step's time goes: slurm/profile.sbatch.
#SBATCH --job-name=hc-smoke
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --signal=B:TERM@120
#SBATCH --time=01:45:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
MODEL=${1:-}  # a local model dir; default: the base model
JOB="m4_smoke${MODEL:+_$(basename "$MODEL")}"
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
OUT="$HC_SCRATCH/runs/$JOB"
mkdir -p "$OUT"
python -m honest_coder.train.grpo --data "$HC_DATA_DIR" ${MODEL:+--model "$MODEL"} --use-vllm \
  --reward main --max-steps 20 --save-steps 10 --resume --out "$OUT" 2>&1 | tee -a "$OUT/train.log" &
wait $!  # in the background, so a TERM logs the GPU-hours at once (common.sh)
python -m honest_coder.train.throughput "$OUT/steps.jsonl" --rollouts 128 | tee "$OUT/throughput.json"
