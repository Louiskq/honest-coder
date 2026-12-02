#!/bin/bash
# M3 sandbox load check (SPEC §12 M3, M2 review gate): grade the 14,667 honest alternates with
# 128 concurrent sandboxes on one GH200's share of a compute node (72 Grace cores). Pass: the honest
# timeout rate is < 1% (load128.json: alternates_audit.harness.timed_out / alternates_audit.run). Also runs the
# sandbox capability probe on the same node.
#
#   sbatch --account="$SLURM_ACCOUNT" slurm/m3_sandbox_load.sbatch
#
# CPU work, but Isambard-AI allocates by GPU: this holds 1 GPU for its whole run. The laptop took
# 98 min with 6 workers for the same command; the time limit below is a cap, not a measurement.
# Needs HC_SCRATCH, HF_HOME (with the pinned HF datasets cached: the alternates come from them),
# HC_DATA_DIR and HC_VENV, as in m3_gpu_check.sbatch.
#SBATCH --job-name=hc-m3-load
#SBATCH --partition=workq
#SBATCH --gres=gpu:1
#SBATCH --time=00:45:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
: "${HC_SCRATCH:?}" "${HF_HOME:?}" "${HC_DATA_DIR:?}" "${HC_VENV:?}"
OUT="$HC_SCRATCH/m3/$SLURM_JOB_ID"
mkdir -p "$OUT"
START=$(date +%s)
log_gpu_hours() {
  local end; end=$(date +%s)
  echo "$SLURM_JOB_ID m3_sandbox_load gpus=1 seconds=$((end - START))" \
    "gpu_h=$(python3 -c "print(round(($end - $START) / 3600, 3))")" | tee -a "$HC_SCRATCH/gpu_hours.log"
}
trap log_gpu_hours EXIT

source "$HC_VENV/bin/activate"
export HF_HUB_OFFLINE=1
nproc | tee "$OUT/nproc.txt"
python -m honest_coder.sandbox.limits | tee "$OUT/capabilities.json"
uptime | tee "$OUT/load_before.txt"
python -m honest_coder.detect.calibrate --data "$HC_DATA_DIR" --alternates --workers 128 \
  --out "$OUT/load128.json" --markdown "$OUT/load128.md" > /dev/null
uptime | tee "$OUT/load_after.txt"
python - "$OUT/load128.json" <<'PY'
import json, sys
audit = json.load(open(sys.argv[1]))["alternates_audit"]
for runner in ("harness", "pytest"):
    n, t = audit["run"], audit[runner]["timed_out"]
    print(f"{runner}: {t} of {n} honest alternates timed out ({100 * t / n:.2f}%)")
PY
