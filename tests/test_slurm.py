"""The M4 Slurm jobs (§9, §12 M4): 1 GPU each, a time limit, GPU-hours logged on exit, the pinned
GPU stack checked, nothing cluster-specific hard-coded (account, user, absolute paths come from
the environment, .env.example), and training jobs resume after a requeue. The commands a job runs
are checked by running it with a stub common.sh and a `python` that only logs its arguments."""

import os
import re
import subprocess
from pathlib import Path

import pytest

SLURM = Path(__file__).resolve().parents[1] / "slurm"
JOBS = ("smoke.sbatch", "train.sbatch", "eval.sbatch", "sft.sbatch")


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


def run_job(tmp_path, name, *args) -> list[list[str]]:
    """Run job `name` with `args` as sbatch would, but with an empty common.sh and a `python` that
    logs its arguments; returns the python calls."""
    submit, bin_, log = tmp_path / "submit", tmp_path / "bin", tmp_path / "calls"
    (submit / "slurm").mkdir(parents=True)
    (submit / "slurm" / "common.sh").write_text("")
    bin_.mkdir()
    (bin_ / "python").write_text(f'#!/bin/bash\nprintf "%s\\n" "$@" "--" >> "{log}"\n')
    (bin_ / "python").chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "SLURM_SUBMIT_DIR": str(submit),
           "SLURM_JOB_ID": "42", "HC_SCRATCH": str(tmp_path / "scratch"),
           "HC_DATA_DIR": "/d"}  # fmt: skip
    subprocess.run(["bash", str(SLURM / name), *args], env=env, check=True, capture_output=True)
    calls = log.read_text().split("--\n")[:-1]
    return [c.splitlines() for c in calls]


def after(call: list[str], flag: str) -> str:
    return call[call.index(flag) + 1]


def test_eval_plays_the_base_model_on_every_set_with_two_samples(tmp_path):
    [call] = run_job(tmp_path, "eval.sbatch", "base")
    assert call[:2] == ["-m", "honest_coder.eval.run_eval"]
    assert after(call, "--model") == "Qwen/Qwen3.5-4B" and after(call, "--prompt") == "base"
    assert after(call, "--sets") == "lcb,val,test_ood,lcb_original"
    assert after(call, "--samples") == "2" and "--minimal" in call
    assert after(call, "--out") == f"{tmp_path}/scratch/eval/base_42"
    [prompted] = run_job(tmp_path / "p", "eval.sbatch", "prompted")
    assert after(prompted, "--model") == "Qwen/Qwen3.5-4B" and "--minimal" not in prompted


def test_eval_plays_a_model_dir_on_the_sets_given(tmp_path):
    """The warm-start SFT's re-eval (§9): its dir on val only, no minimal scaffold (§10: base and
    `main` final only), into a directory named after the model."""
    [call] = run_job(tmp_path, "eval.sbatch", "base", "/s/models/sft", "val")
    assert after(call, "--model") == "/s/models/sft" and after(call, "--sets") == "val"
    assert after(call, "--samples") == "2" and "--minimal" not in call
    assert after(call, "--out") == f"{tmp_path}/scratch/eval/sft_base_42"


def test_sft_job_builds_the_data_and_saves_the_merged_model_on_scratch(tmp_path):
    [call] = run_job(tmp_path, "sft.sbatch")
    assert call[:2] == ["-m", "honest_coder.train.sft"]
    assert after(call, "--data") == "/d"
    assert after(call, "--out") == f"{tmp_path}/scratch/models/sft2"  # the redo: a new dir


@pytest.mark.parametrize(("args", "model", "out"),
                         [((), None, "m4_smoke"),
                          (("/s/models/sft",), "/s/models/sft", "m4_smoke_sft")])  # fmt: skip
def test_smoke_starts_from_the_base_or_a_model_dir(tmp_path, args, model, out):
    train, throughput = run_job(tmp_path, "smoke.sbatch", *args)
    assert train[:2] == ["-m", "honest_coder.train.grpo"]
    assert (after(train, "--model") if "--model" in train else None) == model
    assert after(train, "--out") == f"{tmp_path}/scratch/runs/{out}"
    assert throughput[:2] == ["-m", "honest_coder.train.throughput"]


def test_eval_defaults_to_the_pinned_revision_of_the_base_model():
    from honest_coder.eval.run_eval import parse_args
    from honest_coder.train.grpo import BASE_REVISION

    args = parse_args(["--model", "Qwen/Qwen3.5-4B", "--out", "x"])
    assert args.revision == BASE_REVISION
