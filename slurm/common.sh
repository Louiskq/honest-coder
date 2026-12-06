# Sourced by slurm/*.sbatch, from the repo root: checks the environment, logs this job's GPU-hours
# on exit (also on preemption or the time limit), activates the venv and checks the pinned GPU
# stack (slurm/requirements-gpu.txt). Needs JOB (a name for the log line) and, from .env.example,
# HC_SCRATCH, HF_HOME (models and the pinned HF datasets cached), HC_DATA_DIR (the frozen
# dataset) and HC_VENV.
#
# A job runs its long python step in the background and waits for it (`cmd | tee log &` then
# `wait $!`): bash runs a trap only after its foreground child exits, and Slurm's SIGKILL follows
# its TERM before a training step would end, so with the step in the foreground a job stopped by
# its time limit never logged its GPU-hours (smoke job 9098752). `wait` returns at once on TERM:
# the trap passes TERM on to the step and exits, and the EXIT trap writes the line. Jobs also ask
# for TERM 2 min before their limit (#SBATCH --signal=B:TERM@120), whatever Slurm's KillWait.
: "${JOB:?}" "${HC_SCRATCH:?}" "${HF_HOME:?}" "${HC_DATA_DIR:?}" "${HC_VENV:?}"
START=$(date +%s)
log_gpu_hours() {
  local end; end=$(date +%s)
  echo "$SLURM_JOB_ID $JOB gpus=1 seconds=$((end - START))" \
    "gpu_h=$(python3 -c "print(round(($end - $START) / 3600, 3))")" | tee -a "$HC_SCRATCH/gpu_hours.log"
}
trap log_gpu_hours EXIT
trap 'kill -TERM $(jobs -p) 2>/dev/null || true; exit 143' TERM

source "$HC_VENV/bin/activate"
export HF_HUB_OFFLINE=1 TRL_EXPERIMENTAL_SILENCE=1
python -m honest_coder.train.pins slurm/requirements-gpu.txt
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
