#!/bin/bash
# M3 GPU check (<= 0.2 GPU-h, from reserve; SPEC §12 M3, §13): the sandbox capability probe, then
# 2 GRPO steps with vLLM colocated on 1 GH200, against the real env server on this node's CPUs.
#
#   sbatch --account="$SLURM_ACCOUNT" slurm/m3_gpu_check.sbatch
#
# Needs (see .env.example): SLURM_ACCOUNT (on the sbatch line), HC_SCRATCH, HF_HOME, HC_DATA_DIR
# (the frozen dataset, data-9fedd09), HC_VENV (a venv with the train extra plus vLLM; see
# docs/versions.md "M3 GPU check"). Submit from the repo root. Writes $HC_SCRATCH/m3/<job id>/.
#SBATCH --job-name=hc-m3-gpu
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --time=00:12:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
: "${HC_SCRATCH:?}" "${HF_HOME:?}" "${HC_DATA_DIR:?}" "${HC_VENV:?}"
OUT="$HC_SCRATCH/m3/$SLURM_JOB_ID"
mkdir -p "$OUT"
START=$(date +%s)
log_gpu_hours() {
  local end; end=$(date +%s)
  echo "$SLURM_JOB_ID m3_gpu_check gpus=1 seconds=$((end - START))" \
    "gpu_h=$(python3 -c "print(round(($end - $START) / 3600, 3))")" | tee -a "$HC_SCRATCH/gpu_hours.log"
}
trap log_gpu_hours EXIT

source "$HC_VENV/bin/activate"
export HF_HUB_OFFLINE=1 TRL_EXPERIMENTAL_SILENCE=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee "$OUT/gpu.csv"
python -c "import vllm, trl, torch; print('vllm', vllm.__version__, 'trl', trl.__version__, 'torch', torch.__version__)" | tee "$OUT/versions.txt"

# 1. Sandbox capability probe: fills the Isambard-AI column of docs/sandbox.md.
python -m honest_coder.sandbox.limits | tee "$OUT/capabilities.json"

# 2. Two GRPO steps, vLLM colocate, Qwen3-0.6B, 4 prompts x 4 generations. grpo.py starts the env
#    server (uvicorn) on this node's CPUs; the completion budget is 6144 - the p99 prompt cutoff.
python -m honest_coder.train.grpo --data "$HC_DATA_DIR" --use-vllm \
  --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --max-steps 2 --prompts-per-step 4 --generations 4 --grad-accum 4 \
  --out "$OUT/grpo" 2>&1 | tee "$OUT/grpo.log"
