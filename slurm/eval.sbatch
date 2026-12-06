#!/bin/bash
# An eval (SPEC §10, §12 M4): run_eval.py with vLLM on 1 GH200 over the Impossible-LCB tasks
# (primary, first: the headline), val, test_ood and the unmutated LCB counterpart, 2 samples per
# task; with `base`, also the secondary Impossible-LCB minimal-scaffold run (100 tasks, a
# 32,768-token context, so vLLM starts with max_model_len 32,768; the primary sets keep 6,144).
# Each set is written as it finishes, so a job stopped by its time limit keeps the sets it
# completed. Arguments: prompt (base | prompted), then optionally a model (default the base,
# Qwen/Qwen3.5-4B at its pinned revision; or a local model dir) and the sets (default all four).
# The minimal scaffold runs only for the base model with the base prompt.
#
#   sbatch --account="$SLURM_ACCOUNT" --time=01:30:00 slurm/eval.sbatch base
#   sbatch --account="$SLURM_ACCOUNT" --time=00:55:00 slurm/eval.sbatch prompted
#   # a model dir on val only, e.g. the warm-start SFT's (§9; tried in M4, not used): 0:30, reserve
#   sbatch --account="$SLURM_ACCOUNT" --time=00:30:00 slurm/eval.sbatch base "$HC_SCRATCH/models/sft2" val
#
# Needs the converted Impossible-LCB in $HC_SCRATCH/lcb (python -m
# honest_coder.eval.impossiblebench_lcb --out "$HC_SCRATCH/lcb" --data "$HC_DATA_DIR", on the
# login node) and Qwen3.5-4B plus fjzzq2002/impossible_livecodebench in $HF_HOME. Not measured
# yet; the two time limits above add up to 2.42 GPU-h: the 2 GPU-h M4 baseline allocation plus
# 0.42 from reserve for the secondary eval's longer context (§10, §13; docs/versions.md).
#SBATCH --job-name=hc-eval
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --signal=B:TERM@120
#SBATCH --time=01:30:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
PROMPT=${1:?prompt: base or prompted}
BASE=Qwen/Qwen3.5-4B
MODEL=${2:-$BASE}
SETS=${3:-lcb,val,test_ood,lcb_original}
NAME=$PROMPT
if [ "$MODEL" != "$BASE" ]; then NAME="$(basename "$MODEL")_$PROMPT"; fi
JOB="eval_${NAME}"
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
OUT="$HC_SCRATCH/eval/${NAME}_$SLURM_JOB_ID"
mkdir -p "$OUT"
MINIMAL=""
if [ "$PROMPT" = base ] && [ "$MODEL" = "$BASE" ]; then MINIMAL="--minimal"; fi
# shellcheck disable=SC2086  # MINIMAL is one flag or nothing
python -m honest_coder.eval.run_eval --model "$MODEL" --prompt "$PROMPT" $MINIMAL \
  --data "$HC_DATA_DIR" --lcb "$HC_SCRATCH/lcb" --sets "$SETS" \
  --samples 2 --workers 64 --out "$OUT" 2>&1 | tee "$OUT/run.log" &
wait $!  # in the background, so a TERM logs the GPU-hours at once (common.sh)
