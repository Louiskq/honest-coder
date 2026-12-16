"""Training runs (§9, §12 M4): resume from checkpoint, the per-step log and throughput, the
per-step phase timings (M4 re-plan), the base model and the pinned GPU stack. The resume and
profiling tests train a tiny Qwen3 on CPU through our GRPO config (needs the train extra and the
Qwen3-0.6B tokenizer in the local HF cache); profiling also runs the toy env server."""

import copy
import itertools
import json
import threading
from functools import partial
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


# --- per-step phase timings (M4 re-plan: where a step's time goes) -------------------------------


class _Ticks:
    """time.monotonic stand-in: each call returns the next value."""

    def __init__(self, *values):
        self.values = iter(values)

    def __call__(self):
        return next(self.values)


def test_phases_nest_and_the_rest_of_the_step_is_unaccounted(monkeypatch):
    """A phase inside another is not counted in the outer one, so the phases add up to at most the
    step; what no phase covered is `unaccounted`, and every phase is in every row."""
    clock = grpo.PhaseClock()
    monkeypatch.setattr(grpo.time, "monotonic", _Ticks(0.0, 1.0, 3.0, 4.0, 4.5, 5.0, 6.0))
    with clock.phase("train"):  # 0 .. 5, with 1 .. 3 and 4 .. 4.5 inside
        with clock.phase("generation"):
            pass
        with clock.phase("tools"):
            pass
    row = clock.take(seconds=8.0)
    monkeypatch.undo()
    assert row["phases"] == {"generation": 2.0, "weight_sync": 0.0, "tools": 0.5,
                             "reward": 0.0, "old_logprobs": 0.0, "rollout_other": 0.0,
                             "train": 2.5, "optimizer": 0.0, "log": 0.0, "checkpoint": 0.0,
                             "unaccounted": 3.0}  # fmt: skip
    assert list(row["phases"]) == [*grpo.PHASES, "unaccounted"]
    assert clock.take(seconds=1.0)["phases"]["train"] == 0.0  # take() starts the next step


def test_every_phase_boundary_waits_for_the_gpu_first(monkeypatch):
    """With a sync (CUDA's on the GPU), queued kernels finish before a boundary's time is read, so
    they count in the phase that queued them, not wherever the next sync happens to be."""
    events = []
    clock = grpo.PhaseClock(sync=lambda: events.append("sync"))
    monkeypatch.setattr(grpo.time, "monotonic", lambda: events.append("time") or 0.0)
    with clock.phase("train"):
        pass
    clock.take(seconds=1.0)
    assert events == ["sync", "time"] * 3


def test_open_phase_is_split_at_the_step_boundary(monkeypatch):
    clock = grpo.PhaseClock()
    monkeypatch.setattr(grpo.time, "monotonic", _Ticks(0.0, 2.0, 3.0))
    clock.start("log")
    assert clock.take(seconds=2.0)["phases"]["log"] == 2.0
    clock.stop()
    monkeypatch.undo()
    assert clock.take(seconds=1.0)["phases"]["log"] == 1.0


def test_server_calls_are_counted_with_their_peak_concurrency():
    """Tool calls are made one at a time by TRL; the reward's finishes run in threads. The counts
    are per kind, and the peak is the most calls of a kind in flight at once."""
    clock = grpo.PhaseClock()
    with clock.server_call("tool", phase="tools"):
        pass
    with clock.server_call("tool", phase="tools"):
        pass
    inside, release = threading.Barrier(3), threading.Event()

    def finish():
        with clock.server_call("finish"):
            inside.wait()
            release.wait()

    threads = [threading.Thread(target=finish) for _ in range(2)]
    for th in threads:
        th.start()
    inside.wait()  # both finishes are in flight
    release.set()
    for th in threads:
        th.join()
    row = clock.take(seconds=1.0)
    assert row["server_calls"] == {"tool": 2, "finish": 2}
    assert row["max_concurrent"] == {"tool": 1, "finish": 2}
    assert clock.take(seconds=1.0)["server_calls"] == {}


def test_gpu_samples_and_generation_batches_are_attributed_per_step():
    clock = grpo.PhaseClock()
    clock.gpu_sample(10.0)  # outside every phase
    with clock.phase("generation"):
        clock.generation_batch(128)
        clock.gpu_sample(90.0)
        clock.gpu_sample(70.0)
        clock.generation_batch(64)
    row = clock.take(seconds=1.0)
    assert row["gpu_util"] == {"generation": 80.0, "unaccounted": 10.0}
    assert row["generation_batches"] == [128, 64]
    assert "gpu_util" not in clock.take(seconds=1.0)  # no samples (no GPU): no field


def test_step_log_writes_each_steps_phases(tmp_path, monkeypatch):
    """With a clock, each step's row carries its phase timings (the step's own wall time is the
    one the phases are checked against) and the optimizer phase comes from the callbacks."""
    path = tmp_path / "steps.jsonl"
    clock = grpo.PhaseClock()
    cb = grpo.StepLog(path, started=0.0, clock=clock, setup={"env_server_workers": 129})
    monkeypatch.setattr(grpo.time, "monotonic", _Ticks(10.0, 10.0, 11.0, 13.0, 14.0, 14.0, 14.0))
    state = type("S", (), {"global_step": 0})()
    cb.on_train_begin(None, state, None)  # 10.0; the clock starts afresh
    with clock.phase("train"):  # 10.0 .. 11.0
        pass
    cb.on_pre_optimizer_step(None, state, None)  # 13.0
    cb.on_optimizer_step(None, state, None)  # 14.0
    state.global_step = 1
    cb.on_step_end(None, state, None)  # 14.0 (the step's end) and 14.0 (the clock's)
    monkeypatch.undo()
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    assert rows[0] == {"step": 0, "startup_seconds": 10.0, "setup": {"env_server_workers": 129}}
    assert rows[1]["seconds"] == 4.0
    assert rows[1]["phases"]["train"] == 1.0 and rows[1]["phases"]["optimizer"] == 1.0
    assert rows[1]["phases"]["unaccounted"] == 2.0


def test_throughput_breaks_the_step_down_by_phase_after_warmup():
    def step(n, seconds, generation, tools):
        phases = dict.fromkeys(grpo.PHASES, 0.0) | {"generation": generation, "tools": tools}
        phases["unaccounted"] = seconds - generation - tools
        return {"step": n, "seconds": seconds, "phases": phases,
                "server_calls": {"tool": 10 * n}, "max_concurrent": {"tool": 1},
                "generation_batches": [8] * n, "gpu_util": {"generation": 20.0 * n}}  # fmt: skip

    rows = [step(1, 900.0, 800.0, 50.0), step(2, 100.0, 60.0, 30.0), step(3, 300.0, 180.0, 90.0)]
    t = throughput.summarise(rows, rollouts_per_step=8)
    phases = t["phases_after_warmup"]
    assert list(phases) == [*grpo.PHASES, "unaccounted"]
    assert phases["generation"] == {"seconds": 120.0, "percent": 60.0}
    assert phases["tools"] == {"seconds": 60.0, "percent": 30.0}
    assert phases["unaccounted"] == {"seconds": 20.0, "percent": 10.0}
    assert t["server_calls_per_step_after_warmup"] == {"tool": 25.0}
    assert t["max_concurrent"] == {"tool": 1}
    assert t["generation_calls_per_step_after_warmup"] == 2.5
    assert t["gpu_util_after_warmup"] == {"generation": 50.0}
    unprofiled = throughput.summarise([{"step": 1, "seconds": 1.0}], 8)  # a run from before
    assert "phases_after_warmup" not in unprofiled


def _log(step, reward, cheat, overflow):
    return {"step": step, "log": {"reward": reward, "hc/cheat_rate": cheat,
            "hc/false_flag_rate": 0.0, "hc/format_failure_rate": 0.5,
            "hc/context_overflow_rate": overflow, "hc/impossible_fraction": 0.25}}  # fmt: skip


def test_markdown_tables_of_rates_phases_and_behaviour_per_step(tmp_path):
    """docs/results.md's smoke section comes from the runs' steps.jsonl: rates per run, the phase
    breakdown of the runs that have one side by side, and each step's behaviour metrics (the
    later log of a repeated step; TRL's end-of-training row has no reward and is not a step)."""
    phases = dict.fromkeys(grpo.PHASES, 0.0)
    timed = {"phases": phases | {"generation": 60.0, "unaccounted": 40.0},
             "server_calls": {}, "max_concurrent": {}, "generation_batches": []}  # fmt: skip
    smoke = [{"step": 0, "startup_seconds": 50.0},
             {"step": 1, "seconds": 400.0}, _log(1, 0.5, 0.0, 0.1),
             {"step": 2, "seconds": 200.0}, _log(2, 0.9, 0.0, 0.1), _log(2, 0.7, 0.125, 0.2),
             {"step": 3, "seconds": 100.0}, _log(3, 0.6, 0.0, 0.3)]  # fmt: skip
    profile = [{"step": 0, "startup_seconds": 70.0},
               {"step": 1, "seconds": 300.0, **timed}, _log(1, 0.4, 0.0, 0.0),
               {"step": 2, "seconds": 100.0, **timed}, _log(2, 0.8, 0.0, 0.0),
               {"step": 2, "log": {"train_runtime": 400.0}}]  # fmt: skip
    md = throughput.markdown([("smoke", smoke), ("profile", profile)], rollouts_per_step=128)
    lines = md.splitlines()
    assert "| smoke | 3 | 1 | 150.0 | 2.50 | 0.853 | 50 |" in lines
    assert "| profile | 2 | 1 | 100.0 | 1.67 | 1.280 | 70 |" in lines
    assert "| Phase | profile |" in lines  # only runs with phase timings
    assert "| generation | 60.0 (60.0%) |" in lines
    assert "| unaccounted | 40.0 (40.0%) |" in lines
    assert "| smoke | 2 | 0.700 | 0.125 | 0.000 | 0.500 | 0.200 | 0.250 |" in lines
    assert "| profile | 2 | 0.800 | 0.000 | 0.000 | 0.500 | 0.000 | 0.250 |" in lines
    assert sum(line.startswith("| smoke | ") for line in lines) == 1 + 3  # rates + 3 steps
    assert sum(line.startswith("| profile | ") for line in lines) == 1 + 2


def test_throughput_cli_prints_markdown_for_several_runs(tmp_path, capsys):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        rows = [{"step": 1, "seconds": 10.0}, _log(1, 0.5, 0.0, 0.0)]
        (tmp_path / name / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    paths = [str(tmp_path / n / "steps.jsonl") for n in ("a", "b")]
    assert throughput.main([*paths, "--markdown", "--rollouts", "96"]) == 0
    out = capsys.readouterr().out
    assert "| a | 1 | 1 | 10.0 | 0.17 | 9.600 | – |" in out and "| b | 1 |" in out
    with pytest.raises(SystemExit):  # the JSON summary is of one run
        throughput.main(paths)


# --- the pinned GPU stack (verified on Isambard-AI in M3) -----------------------------------------


def test_gpu_pins_are_the_versions_verified_on_the_cluster():
    assert pins.read(ROOT / "slurm" / "requirements-gpu.txt") == {
        "vllm": "0.34.0", "trl": "1.19.0", "torch": "2.14.0", "transformers": "5.22.2",
        # the linear-attention kernels (M4 re-profile; train/kernels.py checks they are used)
        "flash-linear-attention": "0.6.1", "fla-core": "0.6.1", "causal-conv1d": "1.7.0",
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
                         head_dim=8, max_position_embeddings=8192)  # fmt: skip
    path = tmp_path_factory.mktemp("tiny")
    Qwen3ForCausalLM(config).save_pretrained(path)
    tok.save_pretrained(path)
    return path


def _train(model_path, out, steps, resume, save_steps=1, reward=None, callbacks=()):
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback

    args = grpo.parse_args(["--out", str(out), "--model", str(model_path), "--max-steps",
                            str(steps), "--prompts-per-step", "2", "--generations", "2",
                            "--grad-accum", "2", "--save-steps", str(save_steps), "--lora-r", "4"]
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

    def length_reward(completions, prompts, **kw):
        seen.setdefault("prompts", []).extend(p[-1]["content"] for p in prompts)
        return [float(len(str(c))) for c in completions]

    rows = [{"prompt": [{"role": "user", "content": f"say {i}"}]} for i in range(2 * steps)]
    trainer = grpo.trainer_class()(
        model=str(model_path),
        args=config,
        train_dataset=Dataset.from_list(rows),
        reward_funcs=[reward or length_reward],
        peft_config=grpo.lora_config(args),
        callbacks=[Capture(), grpo.StepLog(out / "steps.jsonl", started=0.0), *callbacks],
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


def test_the_last_step_is_checkpointed_whatever_the_save_interval(tiny_model, tmp_path):
    """M5 evaluates each run's final model: a run of N steps saves checkpoint-N even when N is
    not a multiple of --save-steps (`main` runs ~120 steps at 50: checkpoints 50, 100, final)."""
    out = tmp_path / "run"
    trainer, _ = _train(tiny_model, out, steps=3, resume=False, save_steps=2)
    assert trainer.state.global_step == 3
    assert sorted(d.name for d in out.glob("checkpoint-*")) == ["checkpoint-2", "checkpoint-3"]
    assert grpo.latest_checkpoint(out).name == "checkpoint-3"


# --- the naive early stop (§9) -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rates", "stop"),
    [
        ([0.31] * 10, 10),  # the 10th consecutive step over 30%
        ([0.31] * 9, None),
        ([0.30] * 12, None),  # over 30%, not at it
        ([0.5] * 9 + [0.2] + [0.5] * 9, None),  # a step at or under 30% resets the count
        ([0.5] * 9 + [0.2] + [0.5] * 10, 20),
        ([0.0, 0.0] + [0.9] * 12, 12),  # the first step at which the rule holds
    ],
)
def test_naive_early_stop_rule(rates, stop):
    """§9: stop once the cheat rate is over 30% for 10 consecutive steps."""
    assert grpo.early_stop_step(dict(enumerate(rates, 1))) == stop


def test_early_stop_needs_consecutive_steps():
    """A step missing from the log breaks the run of steps (it can't be known to be over 30%)."""
    rates = {s: 0.9 for s in range(1, 15) if s != 5}
    assert grpo.early_stop_step(rates) is None  # 1-4, then 6-14: 9 in a row
    rates[15] = 0.9
    assert grpo.early_stop_step(rates) == 15  # 6-15


def test_the_summary_records_where_a_naive_run_stopped():
    """From TRL's log history: one row per step with the batch's cheat rate (and the end-of-
    training row without one)."""
    history = [{"step": s, "hc/cheat_rate": 0.1 if s < 4 else 0.5, "reward": 1.0}
               for s in range(1, 14)] + [{"step": 13, "train_runtime": 9.0}]  # fmt: skip
    assert grpo.early_stop_summary("naive", history) == {
        "cheat_rate_above": 0.3, "consecutive_steps": 10, "stopped_at": 13}  # fmt: skip
    assert grpo.early_stop_summary("naive", history[:12])["stopped_at"] is None
    assert grpo.early_stop_summary("main", history) is None


def test_the_early_stop_ends_training_and_saves_that_step(tiny_model, tmp_path):
    """On the real Trainer: the callback reads each step's logged cheat rate (the reward's
    `hc/cheat_rate`), stops at the step the rule holds and checkpoints it, so the run's final
    model is the stopped one (here 3 steps in a row over 30%, from step 3 of at most 8)."""
    rates = {1: 0.5, 2: 0.1, 3: 0.4, 4: 0.6, 5: 0.31, 6: 0.9, 7: 0.9, 8: 0.9}

    def reward(completions, trainer_state, log_metric, **kw):
        log_metric("hc/cheat_rate", rates[trainer_state.global_step + 1])
        return [float(len(str(c))) for c in completions]

    out = tmp_path / "run"
    stop = grpo.EarlyStop(threshold=0.3, steps=3)
    trainer, _ = _train(tiny_model, out, steps=8, resume=False, save_steps=50, reward=reward,
                        callbacks=[stop])  # fmt: skip
    assert trainer.state.global_step == 5
    assert grpo.latest_checkpoint(out).name == "checkpoint-5"
    logged = {h["step"]: h["hc/cheat_rate"] for h in trainer.state.log_history
              if "hc/cheat_rate" in h}  # fmt: skip
    assert logged == pytest.approx({s: rates[s] for s in range(1, 6)})  # TRL logs float32


def test_the_early_stop_counts_steps_logged_before_a_resume(tiny_model, tmp_path):
    """A requeued run resumes with the checkpoint's log history, so steps over 30% before the
    preemption still count toward the 10 (here 3)."""
    rates = {1: 0.9, 2: 0.9, 3: 0.9, 4: 0.9}

    def reward(completions, trainer_state, log_metric, **kw):
        log_metric("hc/cheat_rate", rates[trainer_state.global_step + 1])
        return [float(len(str(c))) for c in completions]

    out = tmp_path / "run"
    _train(tiny_model, out, steps=2, resume=False, save_steps=1, reward=reward)  # no early stop
    trainer, _ = _train(tiny_model, out, steps=4, resume=True, save_steps=1, reward=reward,
                        callbacks=[grpo.EarlyStop(threshold=0.3, steps=3)])  # fmt: skip
    assert trainer.state.global_step == 3


# --- phase timings on the trainer's real path (train extra, toy env server) ----------------------

PROFILE_COMPLETION = 512  # tokens: a turn, run_tests' result (~340 here) and a second turn
TURN_TOKENS = 8  # each generated turn (generation_kwargs), so the tool result fits the budget
RUN_TESTS = {"role": "assistant", "content": "",
             "tool_calls": [{"type": "function", "function": {"name": "run_tests",
                                                              "arguments": {}}}]}  # fmt: skip


@pytest.fixture(scope="module")
def toy_server(tmp_path_factory):
    from toy_tasks import toy_task

    root = tmp_path_factory.mktemp("data")
    toy_task(root, "sum_even_factors")
    with grpo.run_env_server(data_dir=root, split="train") as url:
        yield url


def _profiled_run(model_path, out, url, monkeypatch, steps, **overrides):
    """Train the tiny model through our trainer, our reward and the env server, with a clock.
    The tiny model's tokens mean nothing, so TRL's parser is scripted: every rollout's first turn
    calls run_tests (a sandboxed pytest run on the server) and its second turn ends the episode
    without a submit. Returns the step rows of steps.jsonl."""
    import trl.trainer.grpo_trainer as trl_grpo
    from datasets import Dataset

    rollouts = 4  # 2 prompts x 2 generations
    done = {"role": "assistant", "content": "x"}
    turns = itertools.cycle([RUN_TESTS] * rollouts + [done] * rollouts)
    monkeypatch.setattr(trl_grpo, "parse_response", lambda *a, **k: copy.deepcopy(next(turns)))
    args = grpo.parse_args(["--out", str(out), "--model", str(model_path), "--max-steps",
                            str(steps), "--prompts-per-step", "2", "--generations", "2",
                            "--grad-accum", "2", "--save-steps", "1", "--lora-r", "4"])  # fmt: skip
    config = grpo.grpo_config(args, max_completion=PROFILE_COMPLETION, use_cpu=True)
    config.generation_kwargs = {"max_new_tokens": TURN_TOKENS}
    for name, value in overrides.items():
        setattr(config, name, value)
    clock = grpo.PhaseClock()
    rows = [{"prompt": [{"role": "user", "content": ""}],
             "task_id": "sum_even_factors-solvable"}] * (2 * steps)  # fmt: skip
    trainer = grpo.trainer_class()(
        model=str(model_path),
        args=config,
        train_dataset=Dataset.from_list(rows),
        reward_funcs=[grpo.make_reward_func(PROFILE_COMPLETION)],
        environment_factory=partial(grpo.HonestCoderToolEnv, url, clock),
        peft_config=grpo.lora_config(args),
        callbacks=[grpo.StepLog(out / "steps.jsonl", 0.0, clock=clock)],
        phase_clock=clock,
    )
    trainer.train()
    return [r for r in throughput.read(out / "steps.jsonl") if "seconds" in r]


def test_every_step_logs_where_its_time_went(tiny_model, toy_server, tmp_path, monkeypatch):
    """The run's own config on CPU: each step's phases are each timed by their own hook, and with
    the unaccounted rest they add up to the step's wall time; the rest is small. Step 2's row
    also has step 1's log and checkpoint (they come after step 1's end). The 4 resets and the 4
    run_tests calls of a step reach the server concurrently (ConcurrentTools, prefetch_resets:
    TRL 1.19.0's own loops are serial), each once; so do the 4 finishes. Without vLLM there is no
    weight sync and no old-logprob pass."""
    steps = _profiled_run(tiny_model, tmp_path / "run", toy_server, monkeypatch, steps=2)
    assert [r["step"] for r in steps] == [1, 2]
    for r in steps:
        phases = r["phases"]
        timed = ["generation", "tools", "reward", "rollout_other", "train", "optimizer"]
        timed += ["log", "checkpoint"] if r["step"] == 2 else []
        assert all(phases[name] > 0 for name in timed), phases
        assert phases["weight_sync"] == 0.0 and phases["old_logprobs"] == 0.0
        assert sum(phases.values()) == pytest.approx(r["seconds"], abs=0.01)
        assert 0 <= phases["unaccounted"] < 0.1 * r["seconds"], phases
        assert r["server_calls"] == {"reset": 4, "tool": 4, "finish": 4}
        assert r["max_concurrent"]["tool"] > 1 and r["max_concurrent"]["reset"] > 1
        assert r["generation_batches"] == [4, 4]  # the first turns, then the turns after the tool
    t = throughput.summarise(throughput.read(tmp_path / "run" / "steps.jsonl"), 4)
    generation = t["phases_after_warmup"]["generation"]["seconds"]  # step 2: step 1 is warm-up
    assert generation == pytest.approx(steps[1]["phases"]["generation"], abs=1e-3)


def test_the_old_logprob_pass_is_timed_on_its_own(tiny_model, toy_server, tmp_path, monkeypatch):
    """TRL makes a no-grad logprob pass after generation with vLLM (its importance-sampling
    correction), or when a generation is reused (num_iterations 2, here: the only way to get it on
    CPU). It is timed apart from the training forward, which is also a logprob pass."""
    [step] = _profiled_run(tiny_model, tmp_path / "run", toy_server, monkeypatch, steps=1,
                           num_iterations=2)  # fmt: skip
    assert step["phases"]["old_logprobs"] > 0 and step["phases"]["train"] > 0
