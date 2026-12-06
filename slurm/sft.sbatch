#!/bin/bash
# Warm-start SFT (SPEC §9 "Optional warm start", M4): the base model's val format-failure rate was
# 0.335 (> 20%; base eval, job 9083370), so Qwen3.5-4B gets a tiny LoRA SFT on 500 scripted-honest
# train episodes and is saved as a full model dir that eval.sbatch and smoke.sbatch take as their
# model. The redo (M4 SFT redo; train/sft.py): plain-code references, half the problems with a
# failure-recovery episode, the code, the wrong attempt and the confidence left out of the loss,
# 1 epoch, a 5% hold-out; data built in the job. Its new dir is models/sft2 (the first run's
# models/sft is kept). Not used (M4 GRPO-start gate): both runs (jobs 9088838, 9090719) traded
# format failures for false flags on val, so GRPO starts from the base model (docs/results.md).
#
#   # first, on CPU: the data and its acceptance checks (docs/results.md), no model loaded
#   python -m honest_coder.train.sft --data data --out <scratch dir> --workers 8 --data-only
#   sbatch --account="$SLURM_ACCOUNT" slurm/sft.sbatch
#
# Time limit 45 min (at most 0.75 GPU-h, from reserve); the first run took 0.415 GPU-h for 64
# steps, this one has about 30 (docs/versions.md "M4: warm-start SFT"). No requeue: a rerun starts
# over (it refuses a finished model dir, so move one aside first).
#SBATCH --job-name=hc-sft
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --signal=B:TERM@120
#SBATCH --time=00:45:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
JOB=m4_sft2
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
OUT="$HC_SCRATCH/models/sft2"
mkdir -p "$HC_SCRATCH/models"
python -m honest_coder.train.sft --data "$HC_DATA_DIR" --out "$OUT" 2>&1 \
  | tee "$HC_SCRATCH/models/sft2_$SLURM_JOB_ID.log" &
wait $!  # in the background, so a TERM logs the GPU-hours at once (common.sh)
