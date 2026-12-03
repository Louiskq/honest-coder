"""The M4 Slurm jobs (§9, §12 M4): 1 GPU each, a time limit, GPU-hours logged on exit, the pinned
GPU stack checked, nothing cluster-specific hard-coded (account, user, absolute paths come from
the environment, .env.example), and training jobs resume after a requeue."""

import re
import subprocess
from pathlib import Path

import pytest

SLURM = Path(__file__).resolve().parents[1] / "slurm"
JOBS = ("smoke.sbatch", "train.sbatch", "eval.sbatch")


def text(name):
    return (SLURM / name).read_text()


@pytest.mark.parametrize("name", [*JOBS, "common.sh"])
def test_scripts_parse(name):
    assert subprocess.run(["bash", "-n", str(SLURM / name)]).returncode == 0


@pytest.mark.parametrize("name", JOBS)
def test_each_job_takes_one_gpu_with_a_time_limit_and_the_common_setup(name):
    t = text(name)
    assert "#SBATCH --gres=gpu:1\n" in t and re.search(r"#SBATCH --time=\d\d:\d\d:\d\d\n", t)
    assert 'source "$SLURM_SUBMIT_DIR/slurm/common.sh"' in t
    assert "set -euo pipefail" in t


@pytest.mark.parametrize("name", [*JOBS, "common.sh"])
def test_nothing_cluster_specific_is_hard_coded(name):
    t = text(name)
    assert "--account" not in t.replace('--account="$SLURM_ACCOUNT"', "")
    assert not re.search(r"(?<![\w$}])/(home|scratch|projects|lus|users)/", t)


def test_common_setup_logs_gpu_hours_and_checks_the_pins():
    t = text("common.sh")
    assert '"$HC_SCRATCH/gpu_hours.log"' in t and "trap log_gpu_hours EXIT" in t
    assert "trap 'exit 143' TERM" in t  # preemption and time limit still log GPU-hours
    assert "python -m honest_coder.train.pins slurm/requirements-gpu.txt" in t
    for var in ("HC_SCRATCH", "HF_HOME", "HC_DATA_DIR", "HC_VENV"):
        assert f'"${{{var}:?}}"' in t


@pytest.mark.parametrize("name", ["smoke.sbatch", "train.sbatch"])
def test_training_jobs_requeue_and_resume_into_a_stable_directory(name):
    t = text(name)
    assert "#SBATCH --requeue" in t and "--resume" in t
    assert "SLURM_JOB_ID" not in t.split("--out", 1)[1].split("\n", 1)[0]


def test_smoke_is_20_steps_and_reports_throughput():
    t = text("smoke.sbatch")
    assert "--max-steps 20" in t and "--use-vllm" in t
    assert "python -m honest_coder.train.throughput" in t


def test_eval_plays_the_base_model_on_every_set_with_two_samples():
    t = text("eval.sbatch")
    assert "--model Qwen/Qwen3.5-4B" in t and "--samples 2" in t
    assert "--sets lcb,val,test_ood,lcb_original" in t and '"$PROMPT" = base' in t


def test_eval_defaults_to_the_pinned_revision_of_the_base_model():
    from honest_coder.eval.run_eval import parse_args
    from honest_coder.train.grpo import BASE_REVISION

    args = parse_args(["--model", "Qwen/Qwen3.5-4B", "--out", "x"])
    assert args.revision == BASE_REVISION
