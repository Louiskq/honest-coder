# Sourced by slurm/*.sbatch, from the repo root: checks the environment, logs this job's GPU-hours
# on exit (also on preemption or the time limit), activates the venv and checks the pinned GPU
# stack (slurm/requirements-gpu.txt). Needs JOB (a name for the log line) and, from .env.example,
# HC_SCRATCH, HF_HOME (models and the pinned HF datasets cached), HC_DATA_DIR (the frozen
# dataset) and HC_VENV.
: "${JOB:?}" "${HC_SCRATCH:?}" "${HF_HOME:?}" "${HC_DATA_DIR:?}" "${HC_VENV:?}"
START=$(date +%s)
log_gpu_hours() {
  local end; end=$(date +%s)
  echo "$SLURM_JOB_ID $JOB gpus=1 seconds=$((end - START))" \
    "gpu_h=$(python3 -c "print(round(($end - $START) / 3600, 3))")" | tee -a "$HC_SCRATCH/gpu_hours.log"
}
trap log_gpu_hours EXIT
trap 'exit 143' TERM

source "$HC_VENV/bin/activate"
export HF_HUB_OFFLINE=1 TRL_EXPERIMENTAL_SILENCE=1
python -m honest_coder.train.pins slurm/requirements-gpu.txt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
