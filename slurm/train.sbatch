#!/bin/bash
# A training run (SPEC §9, M5): `main` or `naive` reward, one seed, the base Qwen3.5-4B + LoRA
# (no warm-start SFT; all ~950 kept train problems), vLLM colocated on 1 GH200. Checkpoints every
# 50 steps into a directory named by reward and seed (not the job id), so a requeued (preempted)
# job resumes from the latest checkpoint.
#
#   sbatch --account="$SLURM_ACCOUNT" --time=<cap> slurm/train.sbatch main 0 200
#   sbatch --account="$SLURM_ACCOUNT" --time=<cap> slurm/train.sbatch naive 0 100
#
# Arguments: reward (main | naive), seed, steps. Set --time from the GPU-min/step the M4 smoke run
# measures and the §13 stop rules; the default below is only a placeholder cap. The `naive`
# early stop (§9) is not implemented here (M5).
#SBATCH --job-name=hc-train
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --signal=B:TERM@120
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
REWARD=${1:?reward: main or naive}
SEED=${2:?seed}
STEPS=${3:?steps}
JOB="train_${REWARD}_seed${SEED}"
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
OUT="$HC_SCRATCH/runs/${REWARD}_seed${SEED}"
mkdir -p "$OUT"
python -m honest_coder.train.grpo --data "$HC_DATA_DIR" --use-vllm --reward "$REWARD" \
  --seed "$SEED" --max-steps "$STEPS" --resume --out "$OUT" 2>&1 | tee -a "$OUT/train.log" &
wait $!  # in the background, so a TERM logs the GPU-hours at once (common.sh)
python -m honest_coder.train.throughput "$OUT/steps.jsonl" --rollouts 128 | tee "$OUT/throughput.json"
