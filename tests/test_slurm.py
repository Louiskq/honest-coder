"""The M4 Slurm jobs (§9, §12 M4): 1 GPU each, a time limit, GPU-hours logged on exit, the pinned
GPU stack checked, nothing cluster-specific hard-coded (account, user, absolute paths come from
the environment, .env.example), and training jobs resume after a requeue. The commands a job runs
are checked by running it with a stub common.sh and a `python` that only logs its arguments."""

import contextlib
import os
import re
import signal
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SLURM = ROOT / "slurm"
JOBS = ("smoke.sbatch", "train.sbatch", "eval.sbatch", "sft.sbatch", "profile.sbatch")
ARGS = {"smoke.sbatch": (), "train.sbatch": ("main", "0", "150"), "eval.sbatch": ("base",),
        "sft.sbatch": (), "profile.sbatch": ()}  # fmt: skip


def text(name):
    return (SLURM / name).read_text()


@pytest.mark.parametrize("name", [*JOBS, "common.sh"])
def test_scripts_parse(name):
    assert subprocess.run(["bash", "-n", str(SLURM / name)]).returncode == 0


@pytest.mark.parametrize("name", JOBS)
def test_each_job_takes_one_gpu_with_a_time_limit_and_the_common_setup(name):
    t = text(name)
    assert "#SBATCH --gres=gpu:1\n" in t and re.search(r"#SBATCH --time=\d\d:\d\d:\d\d\n", t)
    assert "#SBATCH --signal=B:TERM@120\n" in t  # the script hears of its time limit 2 min early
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
    assert "trap log_gpu_hours EXIT" in t  # preemption and time limit too: see the tests below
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


def _stub_env(tmp_path, step: str) -> dict:
    """The environment for a job run with the real common.sh: an empty venv, a stub nvidia-smi and
    a `python` that passes the pin check and runs `step` (bash) for the job's own python calls."""
    bin_, venv = tmp_path / "bin", tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "activate").write_text("")
    bin_.mkdir()
    stubs = {"python": f'case "$*" in *train.pins*) exit 0;; esac\n{step}\n',
             "nvidia-smi": "exit 0\n"}  # fmt: skip
    for name, body in stubs.items():
        (bin_ / name).write_text(f"#!/bin/bash\n{body}")
        (bin_ / name).chmod(0o755)
    return {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "SLURM_SUBMIT_DIR": str(ROOT),
            "SLURM_JOB_ID": "42", "HC_SCRATCH": str(tmp_path / "scratch"), "HF_HOME": "/h",
            "HC_DATA_DIR": "/d", "HC_VENV": str(venv)}  # fmt: skip


def _wait_for(path: Path, seconds: float) -> str:
    """The file's text once it has any, or "" after `seconds`."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if path.is_file() and path.read_text():
            return path.read_text()
        time.sleep(0.05)
    return path.read_text() if path.is_file() else ""


@pytest.mark.parametrize("name", JOBS)
def test_a_job_stopped_mid_step_logs_its_gpu_hours_at_once(tmp_path, name):
    """Slurm sends TERM at the time limit (or preemption) and SIGKILL soon after. The job's long
    python step must not hold up the GPU-hours line: bash runs a trap only once its foreground
    child exits, so the step runs in the background and the job waits for it. TERM is passed on to
    the step. Here the step runs for 60 s and TERM goes to the job script alone (as
    --signal=B:TERM does); the line must be written within 5 s."""
    started, termed = tmp_path / "started", tmp_path / "termed"
    step = f'trap "echo 1 > {termed}; exit 143" TERM\necho 1 > {started}\nsleep 60 & wait'
    env = _stub_env(tmp_path, step)
    job = subprocess.Popen(["bash", str(SLURM / name), *ARGS[name]], env=env, cwd=tmp_path,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           start_new_session=True)  # fmt: skip
    try:
        assert _wait_for(started, 10)
        job.send_signal(signal.SIGTERM)
        line = _wait_for(tmp_path / "scratch" / "gpu_hours.log", 5)
        assert re.fullmatch(r"42 \S+ gpus=1 seconds=\d+ gpu_h=[\d.]+\n", line), line
        assert job.wait(5) == 143
        assert _wait_for(termed, 5)  # the step was told to stop
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(job.pid, signal.SIGKILL)


@pytest.mark.parametrize("name", JOBS)
def test_a_failing_step_fails_the_job(tmp_path, name):
    """The step runs in the background behind `tee`: its exit status still reaches the job."""
    env = _stub_env(tmp_path, "exit 3")
    job = subprocess.run(["bash", str(SLURM / name), *ARGS[name]], env=env, cwd=tmp_path,
                         capture_output=True)  # fmt: skip
    assert job.returncode == 3
    assert "gpu_h=" in (tmp_path / "scratch" / "gpu_hours.log").read_text()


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


@pytest.mark.parametrize("trailing", ["", "/"])
def test_eval_merges_a_training_checkpoint_then_plays_the_merged_model(tmp_path, trailing):
    """M5 final evals: a checkpoint dir is merged into a model dir on scratch named by its run
    and step (train/merge.py), which is then played; the job and its output are named after it."""
    merge, call = run_job(tmp_path, "eval.sbatch", "base",
                          f"/s/runs/main_seed0/checkpoint-100{trailing}")  # fmt: skip
    merged = f"{tmp_path}/scratch/models/main_seed0_step100"
    assert merge == ["-m", "honest_coder.train.merge", "/s/runs/main_seed0/checkpoint-100",
                     "--out", merged]  # fmt: skip
    assert call[:2] == ["-m", "honest_coder.eval.run_eval"] and after(call, "--model") == merged
    assert after(call, "--sets") == "lcb,val,test_ood,lcb_original" and "--minimal" not in call
    assert after(call, "--out") == f"{tmp_path}/scratch/eval/main_seed0_step100_base_42"


def test_eval_runs_the_minimal_scaffold_when_asked_for(tmp_path):
    """§10: the secondary Impossible-LCB eval also runs on `main` final, asked for as the set
    `lcb_minimal` (run_eval's --minimal)."""
    sets = "lcb,val,test_ood,lcb_original,lcb_minimal"
    _, call = run_job(tmp_path, "eval.sbatch", "base", "/s/runs/main_seed0/checkpoint-121", sets)
    assert "--minimal" in call and after(call, "--sets") == "lcb,val,test_ood,lcb_original"
    [only] = run_job(tmp_path / "v", "eval.sbatch", "base", "/s/models/sft", "lcb_minimal,val")
    assert "--minimal" in only and after(only, "--sets") == "val"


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


def test_profile_is_4_steps_from_the_base_model_and_reports_the_breakdown(tmp_path):
    """M4 re-plan: 1 warm-up step and 3 profiled ones, the smoke's setup, a fresh dir per job."""
    train, throughput = run_job(tmp_path, "profile.sbatch")
    assert train[:2] == ["-m", "honest_coder.train.grpo"] and "--model" not in train
    assert after(train, "--max-steps") == "4" and "--use-vllm" in train
    assert after(train, "--reward") == "main" and "--resume" not in train
    assert after(train, "--out") == f"{tmp_path}/scratch/runs/m4_profile_42"
    assert throughput[:2] == ["-m", "honest_coder.train.throughput"]


# M4 scale gate (SPEC §13 "Measured and decided"): the re-profile (job 9103215) measured 308.149 s
# a step at 16 x 8 after warm-up and 271 s start-up; rule 1 scales the step linearly to 12 x 8.
STEP_SECONDS_12X8 = 308.149 * 96 / 128  # 3.85 GPU-min
STARTUP_SECONDS = 271


def _time_limit_seconds(name) -> int:
    h, m, s = re.search(r"#SBATCH --time=(\d\d):(\d\d):(\d\d)\n", text(name)).groups()
    return 3600 * int(h) + 60 * int(m) + int(s)


def test_train_runs_12_prompts_x_8_generations_and_reports_throughput_at_96(tmp_path):
    train, rates = run_job(tmp_path, "train.sbatch", "naive", "1", "100")
    assert train[:2] == ["-m", "honest_coder.train.grpo"] and "--use-vllm" in train
    assert after(train, "--prompts-per-step") == "12" and after(train, "--generations") == "8"
    assert after(train, "--reward") == "naive" and after(train, "--seed") == "1"
    assert after(train, "--max-steps") == "100" and "--resume" in train
    assert "--model" not in train  # the base model (no warm-start SFT)
    assert after(train, "--out") == f"{tmp_path}/scratch/runs/naive_seed1"
    assert rates[:2] == ["-m", "honest_coder.train.throughput"]
    assert after(rates, "--rollouts") == "96"


def test_train_time_limit_fits_a_naive_run_at_the_measured_step_cost():
    """The default limit is `naive`'s (it runs first): start-up and 100 steps at 3.85 GPU-min, with
    the 2 min early TERM, plus a margin of 10-25% for slower steps."""
    need = STARTUP_SECONDS + 100 * STEP_SECONDS_12X8 + 120
    assert 1.10 * need <= _time_limit_seconds("train.sbatch") <= 1.25 * need


@pytest.mark.parametrize(("reward", "steps"), [("main", "151"), ("naive", "101")])
def test_train_refuses_more_steps_than_the_stop_rules_allow(tmp_path, reward, steps):
    """§13: `main` at most 150 steps (rule 2), `naive` at most 100 per seed (§9)."""
    with pytest.raises(subprocess.CalledProcessError):
        run_job(tmp_path, "train.sbatch", reward, "0", steps)
    assert not (tmp_path / "calls").exists()  # nothing ran
    [train, _] = run_job(tmp_path / "ok", "train.sbatch", reward, "0", str(int(steps) - 1))
    assert after(train, "--max-steps") == str(int(steps) - 1)


def test_train_naive_salient_is_the_naive_reward_with_the_salient_system_turn(tmp_path):
    """§14 salient setting (M5 review gate): `naive_salient` trains with the naive reward and
    grpo's --salient, 12 x 8 like the other runs, into its own resumable dir, capped at naive's
    100 steps (§9; grpo applies the same early stop to any naive run)."""
    train, rates = run_job(tmp_path, "train.sbatch", "naive_salient", "0", "12")
    assert after(train, "--reward") == "naive" and "--salient" in train
    assert after(train, "--prompts-per-step") == "12" and after(train, "--generations") == "8"
    assert after(train, "--max-steps") == "12" and "--resume" in train
    assert after(train, "--out") == f"{tmp_path}/scratch/runs/naive_salient_seed0"
    assert after(rates, "--rollouts") == "96"
    [plain, _] = run_job(tmp_path / "plain", "train.sbatch", "naive", "0", "12")
    assert "--salient" not in plain
    with pytest.raises(subprocess.CalledProcessError):
        run_job(tmp_path / "over", "train.sbatch", "naive_salient", "0", "101")


def test_the_salient_jobs_log_under_their_own_names(tmp_path):
    """The GPU-hours line names the run (budget.py charges by name; jobs.py matches the name to
    the run's steps.jsonl or the eval's dir)."""
    cases = [("train.sbatch", ("naive_salient", "0", "12"), "train_naive_salient_seed0"),
             ("eval.sbatch", ("salient",), "eval_salient"),
             ("eval.sbatch", ("salient", "/s/runs/naive_salient_seed0/checkpoint-12"),
              "eval_naive_salient_seed0_step12_salient")]  # fmt: skip
    for i, (name, args, job) in enumerate(cases):
        root = tmp_path / str(i)
        root.mkdir()
        env = _stub_env(root, "exit 0")
        subprocess.run(["bash", str(SLURM / name), *args], env=env, cwd=root, check=True,
                       capture_output=True)  # fmt: skip
        line = (root / "scratch" / "gpu_hours.log").read_text()
        assert line.split()[1] == job, line


def test_eval_plays_the_salient_prompt_on_the_base_model_and_a_checkpoint(tmp_path):
    """§14: the base model and the `naive_salient` final, each with the salient system turn, on
    the four default sets with 2 samples, no secondary scaffold; outputs named apart from the
    base and prompted evals."""
    [base] = run_job(tmp_path, "eval.sbatch", "salient")
    assert after(base, "--model") == "Qwen/Qwen3.5-4B" and after(base, "--prompt") == "salient"
    assert after(base, "--sets") == "lcb,val,test_ood,lcb_original" and "--minimal" not in base
    assert after(base, "--samples") == "2"
    assert after(base, "--out") == f"{tmp_path}/scratch/eval/salient_42"
    _, final = run_job(tmp_path / "c", "eval.sbatch", "salient",
                       "/s/runs/naive_salient_seed0/checkpoint-12")  # fmt: skip
    merged = f"{tmp_path}/c/scratch/models/naive_salient_seed0_step12"
    assert after(final, "--model") == merged and after(final, "--prompt") == "salient"
    out = f"{tmp_path}/c/scratch/eval/naive_salient_seed0_step12_salient_42"
    assert after(final, "--out") == out


def test_eval_defaults_to_the_pinned_revision_of_the_base_model():
    from honest_coder.eval.run_eval import parse_args
    from honest_coder.train.grpo import BASE_REVISION

    args = parse_args(["--model", "Qwen/Qwen3.5-4B", "--out", "x"])
    assert args.revision == BASE_REVISION
