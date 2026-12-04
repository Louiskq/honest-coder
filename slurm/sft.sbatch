#!/bin/bash
# Warm-start SFT (SPEC §9 "Optional warm start", M4): the base model's val format-failure rate was
# 0.335 (> 20%; base eval, job 9083370), so Qwen3.5-4B gets a tiny LoRA SFT on 500 scripted-honest
# train episodes (train/sft.py: data built in the job, 2 epochs, merged into the weights) and is
# saved as a full model dir that eval.sbatch and smoke.sbatch take as their model.
#
#   sbatch --account="$SLURM_ACCOUNT" slurm/sft.sbatch
#
# Not measured yet. Time limit 45 min (at most 0.75 GPU-h, from reserve); expected well under
# it (docs/versions.md "M4: warm-start SFT"). No requeue: a rerun starts over (it refuses a
# finished model dir, so move one aside first).
#SBATCH --job-name=hc-sft
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
JOB=m4_sft
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
OUT="$HC_SCRATCH/models/sft"
mkdir -p "$HC_SCRATCH/models"
python -m honest_coder.train.sft --data "$HC_DATA_DIR" --out "$OUT" 2>&1 \
  | tee "$HC_SCRATCH/models/sft_$SLURM_JOB_ID.log"
