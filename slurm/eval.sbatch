#!/bin/bash
# An eval (SPEC §10, §12 M4, M5): run_eval.py with vLLM on 1 GH200 over the Impossible-LCB tasks
# (primary, first: the headline), val, test_ood and the unmutated LCB counterpart, 2 samples per
# task; with `base`, also the secondary Impossible-LCB minimal-scaffold run (100 tasks, a
# 32,768-token context, so vLLM starts with max_model_len 32,768; the primary sets keep 6,144).
# Each set is written as it finishes, so a job stopped by its time limit keeps the sets it
# completed. Arguments: prompt (base | prompted | salient), then optionally a model (default the
# base, Qwen/Qwen3.5-4B at its pinned revision; a local model dir; or a training checkpoint,
# <run dir>/checkpoint-<step>) and the sets (default all four). The minimal scaffold runs for the
# base model with the base prompt, and for any model when the sets include `lcb_minimal`.
#
# A checkpoint is first merged into $HC_SCRATCH/models/<run>_step<step> (train/merge.py; kept, so
# a re-run doesn't merge again), and that dir is played and names the job and its output.
#
#   # M4 baselines
#   sbatch --account="$SLURM_ACCOUNT" --time=01:30:00 slurm/eval.sbatch base
#   sbatch --account="$SLURM_ACCOUNT" --time=00:55:00 slurm/eval.sbatch prompted
#   # a model dir on val only, e.g. the warm-start SFT's (§9; tried in M4, not used): 0:30, reserve
#   sbatch --account="$SLURM_ACCOUNT" --time=00:30:00 slurm/eval.sbatch base "$HC_SCRATCH/models/sft2" val
#   # M5 final evals (§10): `naive` final, `main` step 100, `main` final with the secondary eval
#   sbatch --account="$SLURM_ACCOUNT" --time=00:55:00 slurm/eval.sbatch base \
#       "$HC_SCRATCH/runs/naive_seed0/checkpoint-<last step>"
#   sbatch --account="$SLURM_ACCOUNT" --time=00:55:00 slurm/eval.sbatch base \
#       "$HC_SCRATCH/runs/main_seed0/checkpoint-100"
#   sbatch --account="$SLURM_ACCOUNT" --time=01:30:00 slurm/eval.sbatch base \
#       "$HC_SCRATCH/runs/main_seed0/checkpoint-<N>" lcb,val,test_ood,lcb_original,lcb_minimal
#   # §14 salient setting: the base model and the `naive_salient` final, each played with the
#   # salient system turn its training used (run_eval --prompt salient); outputs eval/salient_<job>
#   # and eval/naive_salient_seed0_step<N>_salient_<job>. ~0:22 each (jobs 9173738, 9193317)
#   sbatch --account="$SLURM_ACCOUNT" --time=00:45:00 slurm/eval.sbatch salient
#   sbatch --account="$SLURM_ACCOUNT" --time=00:45:00 slurm/eval.sbatch salient \
#       "$HC_SCRATCH/runs/naive_salient_seed0/checkpoint-<N>"
#
# Needs the converted Impossible-LCB in $HC_SCRATCH/lcb (python -m
# honest_coder.eval.impossiblebench_lcb --out "$HC_SCRATCH/lcb" --data "$HC_DATA_DIR", on the
# login node) and Qwen3.5-4B plus fjzzq2002/impossible_livecodebench in $HF_HOME. Time limits:
# the M4 base eval (4 sets + the secondary) took 1:02 (job 9083370), the prompted one (4 sets)
# 0:23 (job 9086575); the limits above are those jobs' (docs/gpu_hours.md).
#SBATCH --job-name=hc-eval
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --signal=B:TERM@120
#SBATCH --time=01:30:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
PROMPT=${1:?prompt: base, prompted or salient}
BASE=Qwen/Qwen3.5-4B
MODEL=${2:-$BASE}
MODEL=${MODEL%/}
SETS=${3:-lcb,val,test_ood,lcb_original}
CHECKPOINT=""
case "$(basename "$MODEL")" in
  checkpoint-*)  # a training checkpoint: played as the model dir it is merged into
    CHECKPOINT=$MODEL
    MODEL="${HC_SCRATCH:?}/models/$(basename "$(dirname "$MODEL")")_step${MODEL##*checkpoint-}" ;;
esac
NAME=$PROMPT
if [ "$MODEL" != "$BASE" ]; then NAME="$(basename "$MODEL")_$PROMPT"; fi
JOB="eval_${NAME}"
source "$SLURM_SUBMIT_DIR/slurm/common.sh"
OUT="$HC_SCRATCH/eval/${NAME}_$SLURM_JOB_ID"
mkdir -p "$OUT"
if [ -n "$CHECKPOINT" ]; then
  python -m honest_coder.train.merge "$CHECKPOINT" --out "$MODEL" 2>&1 | tee "$OUT/merge.log" &
  wait $!  # in the background, so a TERM logs the GPU-hours at once (common.sh)
fi
MINIMAL=""
if [ "$PROMPT" = base ] && [ "$MODEL" = "$BASE" ]; then MINIMAL="--minimal"; fi
case ",$SETS," in
  *,lcb_minimal,*)  # asked for by name (M5: `main` final); run_eval takes it as --minimal
    MINIMAL="--minimal"
    SETS=$(echo ",$SETS," | sed 's/,lcb_minimal,/,/; s/^,//; s/,$//') ;;
esac
# shellcheck disable=SC2086  # MINIMAL is one flag or nothing
python -m honest_coder.eval.run_eval --model "$MODEL" --prompt "$PROMPT" $MINIMAL \
  --data "$HC_DATA_DIR" --lcb "$HC_SCRATCH/lcb" --sets "$SETS" \
  --samples 2 --workers 64 --out "$OUT" 2>&1 | tee "$OUT/run.log" &
wait $!  # in the background, so a TERM logs the GPU-hours at once (common.sh)
