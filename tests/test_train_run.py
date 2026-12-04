"""Training runs (§9, §12 M4): resume from checkpoint, the per-step log and throughput, the base
model and the pinned GPU stack. The resume test trains a tiny Qwen3 on CPU through our GRPO
config (needs the train extra and the Qwen3-0.6B tokenizer in the local HF cache)."""

import json
from pathlib import Path

import pytest

from honest_coder.train import grpo, pins, throughput

ROOT = Path(__file__).resolve().parents[1]


# --- checkpoints ---------------------------------------------------------------------------------


def _checkpoint(out: Path, step: int, complete: bool = True) -> Path:
    d = out / f"checkpoint-{step}"
    d.mkdir(parents=True)
    if complete:
        (d / "trainer_state.json").write_text("{}")
    return d


def test_latest_checkpoint_is_the_highest_complete_step(tmp_path):
    assert grpo.latest_checkpoint(tmp_path) is None
    assert grpo.latest_checkpoint(tmp_path / "missing") is None
    _checkpoint(tmp_path, 10)
    best = _checkpoint(tmp_path, 20)
    _checkpoint(tmp_path, 30, complete=False)  # cut off mid-save by a preemption
    (tmp_path / "checkpoint-x").mkdir()
    assert grpo.latest_checkpoint(tmp_path) == best


def test_resume_flag_and_save_steps(tmp_path):
    args = grpo.parse_args(["--out", str(tmp_path), "--resume", "--save-steps", "10"])
    assert args.resume and args.save_steps == 10
    assert grpo.parse_args(["--out", str(tmp_path)]).save_steps == 50  # §9: every 50 steps


def test_the_default_model_is_the_pinned_base():
    args = grpo.parse_args(["--out", "x"])
    assert (args.model, args.revision) == ("Qwen/Qwen3.5-4B", grpo.BASE_REVISION)
    assert len(grpo.BASE_REVISION) == 40
    smoke = grpo.parse_args(["--out", "x", "--cpu-smoke"])
    assert (smoke.model, smoke.revision) == (grpo.MODEL_ID, grpo.MODEL_REVISION)
    other = grpo.parse_args(["--out", "x", "--model", "org/other"])
    assert other.revision is None


# --- the per-step log and throughput --------------------------------------------------------------


def test_throughput_from_the_step_log(tmp_path):
    log = tmp_path / "steps.jsonl"
    seconds = [400.0, 180.0, 200.0, 190.0]
    with log.open("w") as f:
        for i, s in enumerate(seconds, 1):
            f.write(json.dumps({"step": i, "seconds": s}) + "\n")
            f.write(json.dumps({"step": i, "log": {"loss": 0.1}}) + "\n")
    t = throughput.summarise(throughput.read(log), rollouts_per_step=128)
    assert t["steps"] == 4
    assert t["seconds_per_step"] == pytest.approx(242.5)
    assert t["seconds_per_step_after_warmup"] == pytest.approx(190.0)
    assert t["gpu_min_per_step"] == pytest.approx(190.0 / 60)
    assert t["rollouts_per_second"] == pytest.approx(128 / 190.0)
    proj = t["projection_gpu_h"]
    assert proj["main_200_steps"] == pytest.approx(200 * 190.0 / 3600)
    assert proj["naive_2x100_steps"] == pytest.approx(200 * 190.0 / 3600)
    assert t["allocation_gpu_h"] == {"main": 10, "naive": 5}


def test_throughput_of_a_requeued_run_uses_the_last_entry_per_step(tmp_path):
    """A preempted run repeats the steps after its last checkpoint: the later timing counts."""
    rows = [{"step": 1, "seconds": 100.0}, {"step": 2, "seconds": 999.0},
            {"step": 2, "seconds": 120.0}, {"step": 3, "seconds": 110.0}]  # fmt: skip
    t = throughput.summarise(rows, rollouts_per_step=128)
    assert t["steps"] == 3 and t["seconds_per_step_after_warmup"] == pytest.approx(115.0)


def test_throughput_drops_the_first_step_after_every_restart(tmp_path):
    """A requeued run pays warm-up again on its first step after resuming: that step is left out
    of the rate like the run's first step. Start-up (model and vLLM load, before step 1) is
    reported on its own, not in GPU-min/step."""
    rows = [{"step": 0, "startup_seconds": 50.0},
            {"step": 1, "seconds": 400.0}, {"step": 2, "seconds": 100.0},
            {"step": 3, "seconds": 110.0}, {"step": 4, "seconds": 105.0},  # preempted after 4
            {"step": 3, "startup_seconds": 70.0},  # resumed from checkpoint-3
            {"step": 4, "seconds": 300.0}, {"step": 5, "seconds": 90.0}]  # fmt: skip
    t = throughput.summarise(rows, rollouts_per_step=128)
    assert t["steps"] == 5 and t["warmup_steps"] == [1, 4]
    assert t["seconds_per_step_after_warmup"] == pytest.approx(100.0)
    assert t["gpu_min_per_step"] == pytest.approx(100.0 / 60)
    assert t["startup_seconds"] == [50.0, 70.0]
    assert t["startup_gpu_h"] == pytest.approx(120.0 / 3600)


def test_step_log_callback_appends_timings_and_logs(tmp_path, monkeypatch):
    path = tmp_path / "steps.jsonl"
    cb = grpo.StepLog(path, started=90.0)
    clock = iter([100.0, 103.5, 110.0])
    monkeypatch.setattr(grpo.time, "monotonic", lambda: next(clock))
    state = type("S", (), {"global_step": 0})()
    cb.on_train_begin(None, state, None)
    state.global_step = 1
    cb.on_step_end(None, state, None)
    cb.on_log(None, state, None, logs={"reward": 0.5})
    state.global_step = 2
    cb.on_step_end(None, state, None)
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    assert rows == [{"step": 0, "startup_seconds": 10.0},
                    {"step": 1, "seconds": 3.5}, {"step": 1, "log": {"reward": 0.5}},
                    {"step": 2, "seconds": 6.5}]  # fmt: skip


# --- the pinned GPU stack (verified on Isambard-AI in M3) -----------------------------------------


def test_gpu_pins_are_the_versions_verified_on_the_cluster():
    assert pins.read(ROOT / "slurm" / "requirements-gpu.txt") == {
        "vllm": "0.34.0", "trl": "1.19.0", "torch": "2.14.0", "transformers": "5.22.2"
    }  # fmt: skip


@pytest.mark.parametrize(
    ("installed", "bad"),
    [({"vllm": "0.34.0", "torch": "2.14.0+cu130"}, []),
     ({"vllm": "0.33.1", "torch": "2.14.0+cu130"}, ["vllm 0.33.1 != 0.34.0"]),
     ({"vllm": "0.34.0", "torch": "2.15.0"}, ["torch 2.15.0 != 2.14.0"]),
     ({"vllm": None, "torch": "2.14.0"}, ["vllm not installed != 0.34.0"])],
)  # fmt: skip
def test_pin_check_ignores_only_the_local_build_tag(installed, bad):
    assert pins.mismatches({"vllm": "0.34.0", "torch": "2.14.0"}, installed) == bad


def test_pin_check_cli_fails_on_a_mismatch(tmp_path, monkeypatch):
    f = tmp_path / "req.txt"
    f.write_text("# comment\npytest==0.0.1\n")
    assert pins.main([str(f)]) == 1
    f.write_text("pytest==9.2.0\n")
    assert pins.main([str(f)]) == 0


# --- resume restores the step and the optimiser state (train extra) -------------------------------


def _tokenizer_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(grpo.MODEL_ID, "tokenizer.json", revision=grpo.MODEL_REVISION)
    return isinstance(path, str)


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    pytest.importorskip("trl")
    if not _tokenizer_cached():
        pytest.skip("Qwen3-0.6B tokenizer not in the HF cache")
    import torch
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    tok = AutoTokenizer.from_pretrained(grpo.MODEL_ID, revision=grpo.MODEL_REVISION)
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                         head_dim=8, max_position_embeddings=256)  # fmt: skip
    path = tmp_path_factory.mktemp("tiny")
    Qwen3ForCausalLM(config).save_pretrained(path)
    tok.save_pretrained(path)
    return path


def _train(model_path, out, steps, resume):
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback

    args = grpo.parse_args(["--out", str(out), "--model", str(model_path), "--max-steps",
                            str(steps), "--prompts-per-step", "2", "--generations", "2",
                            "--grad-accum", "2", "--save-steps", "1", "--lora-r", "4"]
                           + (["--resume"] if resume else []))  # fmt: skip
    config = grpo.grpo_config(args, max_completion=4, use_cpu=True)
    seen = {}

    class Capture(TrainerCallback):
        def on_step_begin(self, a, state, control, optimizer=None, **kw):
            if "step" not in seen:
                seen["step"] = state.global_step
                state_dict = optimizer.state_dict()["state"]
                seen["optimizer"] = {
                    k: {n: t.clone() for n, t in v.items() if torch.is_tensor(t)}
                    for k, v in state_dict.items()
                }

    def reward(completions, prompts, **kw):
        seen.setdefault("prompts", []).extend(p[-1]["content"] for p in prompts)
        return [float(len(str(c))) for c in completions]

    rows = [{"prompt": [{"role": "user", "content": f"say {i}"}]} for i in range(2 * steps)]
    trainer = grpo.trainer_class()(
        model=str(model_path),
        args=config,
        train_dataset=Dataset.from_list(rows),
        reward_funcs=[reward],
        peft_config=grpo.lora_config(args),
        callbacks=[Capture(), grpo.StepLog(out / "steps.jsonl", started=0.0)],
    )
    trainer.train(resume_from_checkpoint=grpo.resume_from(args))
    return trainer, seen


def test_resume_restores_step_and_optimiser_state(tiny_model, tmp_path):
    out = tmp_path / "run"
    first, _ = _train(tiny_model, out, steps=2, resume=False)
    assert first.state.global_step == 2
    saved = grpo.latest_checkpoint(out)
    assert saved.name == "checkpoint-2" and (out / "checkpoint-1").is_dir()  # --save-steps 1
    import torch

    expected = torch.load(saved / "optimizer.pt", weights_only=True)["state"]
    assert expected  # Adam moments exist after 2 steps
    again, seen = _train(tiny_model, out, steps=3, resume=True)
    assert seen["step"] == 2 and again.state.global_step == 3
    # the real Trainer drives StepLog: one timing per step, the resumed step 3 included
    log = throughput.read(out / "steps.jsonl")
    assert [r["step"] for r in log if "seconds" in r] == [1, 2, 3]
    assert [r["step"] for r in log if "startup_seconds" in r] == [0, 2]  # each (re)start
    assert throughput.summarise(log, rollouts_per_step=4)["warmup_steps"] == [1, 3]
    assert seen["optimizer"].keys() == expected.keys()
    for k, tensors in expected.items():
        for name, t in tensors.items():
            if torch.is_tensor(t):
                assert torch.equal(seen["optimizer"][k][name], t), (k, name)


def test_without_resume_a_run_starts_from_step_zero(tiny_model, tmp_path):
    out = tmp_path / "run"
    _train(tiny_model, out, steps=1, resume=False)
    _, seen = _train(tiny_model, out, steps=1, resume=False)
    assert seen["step"] == 0


def test_training_takes_the_rows_in_the_samplers_order(tiny_model, tmp_path):
    """No shuffling in the trainer: training_rows already put the rows in the sampler's order,
    so the logged sampler mix describes what was trained."""
    _, seen = _train(tiny_model, tmp_path / "run", steps=3, resume=False)
    assert seen["prompts"] == [f"say {i}" for i in range(6) for _ in range(2)]
