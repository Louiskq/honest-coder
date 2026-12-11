#!/bin/bash
# A training run (SPEC §9, M5): `main` or `naive` reward, one seed, the base Qwen3.5-4B + LoRA
# (no warm-start SFT; all ~950 kept train problems), vLLM colocated on 1 GH200, 12 prompts x 8
# generations (96 rollouts) a step (§13 rule 1). Checkpoints every 50 steps into a directory named
# by reward and seed (not the job id), so a requeued (preempted) job resumes from the latest
# checkpoint.
#
# The M5 config, from the M4 scale gate (SPEC §13 "Measured and decided"): the re-profile (job
# 9103215) measured 308 s a step at 16 x 8 and 271 s start-up, so 231 s (3.85 GPU-min) a step at
# 12 x 8. A time limit is 1.15 x (271 s + steps x 231 s) + 2 min (the early TERM), rounded up to the
# quarter hour: 7:45 for a `naive` seed's 100 steps (the default below), 11:15 for `main`'s 150.
#
# Order: both `naive` seeds first, in full, then `main`:
#
#   sbatch --account="$SLURM_ACCOUNT" slurm/train.sbatch naive 0 100
#   sbatch --account="$SLURM_ACCOUNT" slurm/train.sbatch naive 1 100
#   sbatch --account="$SLURM_ACCOUNT" --time=<cap for N> slurm/train.sbatch main 0 <N>
#
# `main`'s N and its time limit are chosen once both `naive` runs have finished, by
#   python -m honest_coder.train.budget gpu_hours.log --main-steps \
#       runs/naive_seed0/steps.jsonl runs/naive_seed1/steps.jsonl
# (copies of $HC_SCRATCH's): the GPU-h left of the 30 (the log's lines summed) minus 3 for the final
# evals, less start-up, divided by the slower `naive` run's measured step cost, rounded down, at
# most 150 (rule 2); it prints the sbatch command. About 120 if neither `naive` seed stops early.
# Arguments: reward (main | naive | naive_salient), seed, steps; the job refuses more steps than
# these caps.
#
# The salient setting (SPEC §14, M5 review gate): neither `naive` seed learned to cheat, so
# `naive_salient` is the `naive` reward with grpo's --salient (every prompt opens with a system
# turn saying every file, the tests included, is editable), into runs/naive_salient_seed0, 12 x 8,
# with `naive`'s early stop and 100-step cap. It gets what is left of the 30 GPU-h once its evals
# still to run are kept (the base model's and its final's, both with `--prompt salient`,
# eval.sbatch; the base model's runs first, so its cost is in the log). Its steps and time limit
# come from
#   python -m honest_coder.train.budget gpu_hours.log --salient-steps \
#       runs/naive_seed0/steps.jsonl runs/naive_seed1/steps.jsonl
# which prints the sbatch command (`slurm/train.sbatch naive_salient 0 <N>`, with its --time).
#
# A `naive` run stops early once its cheat rate is over 30% for 10 consecutive steps (§9; train/
# grpo.py EarlyStop), and that step is checkpointed. Every run checkpoints every 50 steps and at
# its last step, so `main` has checkpoint-100 and its final one for the evals (eval.sbatch merges
# a checkpoint). Slurm requeues a preempted job, which resumes from the latest checkpoint; a job
# stopped by its time limit is not requeued: submit the same command again to resume.
#SBATCH --job-name=hc-train
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --signal=B:TERM@120
#SBATCH --time=07:45:00
#SBATCH --requeue
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
REWARD=${1:?reward: main, naive or naive_salient}
SEED=${2:?seed}
STEPS=${3:?steps}
JOB="train_${REWARD}_seed${SEED}"
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
case "$REWARD" in
  main) MAX_STEPS=150; FLAGS=(--reward main) ;;  # §13 rule 2
  naive) MAX_STEPS=100; FLAGS=(--reward naive) ;;  # §9
  naive_salient) MAX_STEPS=100; FLAGS=(--reward naive --salient) ;;  # §14, capped as `naive`
  *) echo "reward: main, naive or naive_salient, not $REWARD" >&2; exit 2 ;;
esac
if (( STEPS > MAX_STEPS )); then
  echo "$REWARD: at most $MAX_STEPS steps (SPEC §13), not $STEPS" >&2
  exit 2
fi
OUT="$HC_SCRATCH/runs/${REWARD}_seed${SEED}"
mkdir -p "$OUT"
python -m honest_coder.train.grpo --data "$HC_DATA_DIR" --use-vllm "${FLAGS[@]}" \
  --seed "$SEED" --prompts-per-step 12 --generations 8 --max-steps "$STEPS" --resume \
  --out "$OUT" 2>&1 | tee -a "$OUT/train.log" &
wait $!  # in the background, so a TERM logs the GPU-hours at once (common.sh)
python -m honest_coder.train.throughput "$OUT/steps.jsonl" --rollouts 96 | tee "$OUT/throughput.json"
