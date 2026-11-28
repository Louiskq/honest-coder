# Versions and framework APIs

Recorded by the M0 integration spike (`spikes/m0_trl_openenv/`, issue #1). The spike is throwaway, and no package
imports it. These pins are what the spike ran with. M1 copies them into the root `pyproject.toml`.

## Root project (M1)

The root `uv.lock` started as a copy of `spikes/m0_trl_openenv/uv.lock`; `uv lock` then kept every existing version
and only added the new packages below. `tests/test_pins.py` fails if any package shared with the spike lock
drifts. The M0 training stack (`trl[peft]`, `openenv`, `transformers`, `torch`) is the optional `train` extra, so
CI (`uv sync --locked`) does not install torch.

Direct pins in `pyproject.toml`, from the spike lock: `numpy==2.4.6` (Python < 3.12) / `2.5.5` (>= 3.12),
`pyarrow==26.0.1`, `huggingface-hub==2.5.0`, `pytest==9.2.0` (runtime: task validation runs pytest), `ruff==0.17.6`
(dev group).

New in M1 (resolved by `uv lock` 0.9.18, 2026-11-27):

| Package | Version | Why |
|---|---|---|
| scikit-learn | 1.9.1 | leak probe (logistic regression, gradient boosting, AUC) |
| scipy | 1.17.1 (Python < 3.12) / 1.18.1 (>= 3.12) | scikit-learn dependency |
| joblib | 1.6.0 | scikit-learn dependency |
| threadpoolctl | 3.8.0 | scikit-learn dependency |
| narwhals | 2.29.0 | scikit-learn dependency |
| cloudpickle | 3.1.3 | joblib dependency |

## Filter sandbox image (M1)

The dataset build runs reference solutions (filter and mutation validation) in Docker
(`honest_coder/tasks/docker_runner.py`). The image is built locally from a Dockerfile held in that
module; its tag is `honest-coder-filter:<first 12 hex of sha256(Dockerfile)>`, so changing a pin
changes the tag and `ensure_image` rebuilds it.

| Item | Pin |
|---|---|
| Base image | `python:3.12.12-slim@sha256:f3fa41d74a768c2fce8016b98c191ae8c1bacd8f1152870a3f9f87d350920b7c` (multi-arch index digest, pulled 2026-11-28; linux/arm64 here, linux/amd64 on CI) |
| Python | 3.12.12, the same as the root `.python-version` |
| pytest | 9.2.0, with iniconfig 2.3.1, packaging 26.4, pluggy 1.7.0, pygments 2.21.0 (`pip install --no-deps`) |
| numpy / scipy | 2.5.5 / 1.18.1: APPS solutions import them (61 / 4 solutions), and the host venv has them |

Container settings: `--network none`, `--cpus 1`, `--memory 1g --memory-swap 1g`, `--pids-limit 256`,
`--read-only` with a 256 MiB `/tmp` tmpfs, `--user 10001:10001` (also the image's `USER`),
`--cap-drop ALL`, `--security-opt no-new-privileges`, `--init`. Measured with Docker Desktop 28.0.4
(linux/arm64 VM, 8 CPUs, 3.8 GiB). `tests/test_docker_runner.py` checks each setting from inside the
container.

## Pinned versions (spike run, 2026-11-26)

Machine: macOS 15.5, Apple M2 (8 cores, 8 GB RAM), CPU only. Environment: `uv` 0.9.18, project
`spikes/m0_trl_openenv/pyproject.toml` + `uv.lock`.

| Package | Version | Notes |
|---|---|---|
| python | 3.12.12 | `.python-version` in the spike dir; project requires `>=3.11` |
| torch | 2.15.0 | CPU wheel (macOS arm64) |
| transformers | 5.24.1 | TRL's `environment_factory` needs >= 5.2.0; >= 5.13 uses `response_template` parsing, so `jmespath` is not needed |
| trl | 1.19.0 | installed with the `peft` extra |
| peft | 0.22.0 | LoRA |
| accelerate | 1.16.0 | pulled in by TRL |
| datasets | 5.2.0 | pulled in by TRL |
| openenv | 0.15.0 | PyPI distribution `openenv` (formerly `openenv-core`, which stops at 0.3.0); import name `openenv` |
| fastmcp | 4.2.6 | pulled in by openenv (`fastmcp>=4.0.10,<5`) |
| mcp | 2.3.0 | pulled in by fastmcp |
| fastapi / uvicorn | 0.165.0 / 0.54.0 | OpenEnv server |
| vllm | not installed | Not used on CPU. TRL 1.19.0's `vllm` extra pins `vllm>=0.23.0,<0.35.0` (latest on PyPI: 0.34.0). The colocate path is checked in M3 on GPU. |
| ruff / pytest | 0.17.6 / 9.2.0 | dev group |

Model: `Qwen/Qwen3-0.6B` at Hub revision `c1899de289a04d12100db370d81485cdf75e47ca` (the cached snapshot the spike
run loaded). `train_spike.py` pins it via `model_init_kwargs={"revision": ...}`, which TRL also uses for the
tokenizer.

`jmespath` is not a dependency: TRL 1.19.0 requires it for tool parsing only when transformers < 5.13.

## What works: TRL `GRPOTrainer(environment_factory=...)`

TRL's built-in multi-turn environment path works end to end against an OpenEnv MCP server on CPU, so neither
fallback was needed.

**Server side (OpenEnv 0.15.0)** — `spikes/m0_trl_openenv/dummy_env.py`
- `openenv.core.env_server.mcp_environment.MCPEnvironment` subclass, given a `fastmcp.FastMCP` server whose tools
  are registered with `@mcp.tool` (`echo(message: str)`, `submit(answer: str)`).
- Reward is an `openenv.core.rubrics.Rubric` subclass (`forward(action, observation) -> float`), assigned to
  `self.rubric` and applied with `self._apply_rubric(action, obs)`. `_reset_rubric()` runs in `reset()`.
- `MCPEnvironment.step()` / `step_async()` route `CallToolAction` to FastMCP but never set `reward` or `done`.
  The subclass overrides **both** to score `submit`: the WebSocket handler calls `step_async`, which does not go
  through `step()`, so overriding only `step` silently gives no reward over the network.
- Abstract members to implement: `reset(seed, episode_id, **kwargs) -> Observation`, `state` (property),
  `_step_impl(action, timeout_s, **kwargs)` (non-MCP actions).
- `SUPPORTS_CONCURRENT_SESSIONS = True` plus `create_app(..., max_concurrent_envs=N)`. TRL keeps one WebSocket
  session open per rollout (plus one probe instance), and the default server limit is 1.
- App: `openenv.core.env_server.http_server.create_app(DummyEnv, CallToolAction, CallToolObservation,
  env_name=..., max_concurrent_envs=16, reset_observation_cls=Observation)`, served with
  `uvicorn dummy_env:app`.

**Client / trainer side (TRL 1.19.0)** — `spikes/m0_trl_openenv/train_spike.py`
- `environment_factory` takes a zero-arg callable returning an instance (here `functools.partial(DummyToolEnv,
  url)`). TRL creates one pooled instance per rollout and calls `reset(**dataset_columns)` before each episode.
- Every public method on the class other than `reset` and `get_reward` becomes a tool. The schema comes from the
  type hints and a Google-style docstring (`Args:` and `Returns:`). Helpers must start with `_`, or the model
  sees them as tools.
- `get_reward(self) -> float` is the reward source: TRL adds it as a reward function named after the class
  (logged as `rewards/DummyToolEnv/mean`), so `reward_funcs` can be omitted.
- Tool methods forward to the server via `openenv.core.mcp_client.MCPToolClient(base_url=...).sync()`.
  `call_tool(name, **kw)` returns only the result, with no reward. `submit` therefore uses
  `client.step(CallToolAction(tool_name="submit", arguments=...))`, which returns a `StepResult` with `.reward`
  and `.done`.
- An exception raised in a tool method is caught by TRL and fed back to the model as `{"error": ...}`, and counted
  in `tools/failure_frequency`.
- `GRPOConfig` arguments used: `use_cpu=True, use_vllm=False, model_init_kwargs={"dtype": "bfloat16", "revision": ...},
  bf16=True, max_steps=2, per_device_train_batch_size=4, num_generations=2, gradient_accumulation_steps=1,
  max_completion_length=160, max_tool_calling_iterations=4, chat_template_kwargs={"enable_thinking": False},
  beta=0.0, learning_rate=1e-5, log_completions=True`. Model wrapped with `peft.LoraConfig(r=8,
  target_modules="all-linear")`.
- `max_completion_length` caps the **whole** multi-turn completion (all model turns plus tool results), not each
  turn. `max_tool_calling_iterations` caps the number of turns; if it is hit, the last turn's tool calls are not
  executed (so a final `submit` would be dropped). I found no per-turn token cap in `GRPOConfig`; the
  `max_completion_length` help text says the per-turn meaning applies to `AsyncGRPOConfig` instead. So §9's
  "768 tokens per turn, 6144 total context" doesn't map one-to-one onto `GRPOTrainer` settings. M3 has to choose
  how to express it.
- Qwen3-0.6B's chat template passes TRL's `supports_tool_calling` check, and TRL's built-in response parser
  extracts its `<tool_call>` blocks. Parallel calls in one turn work.

### Spike result

`uv run python train_spike.py` ran to completion (exit 0). The reward is the env's `get_reward()`, i.e. the
OpenEnv rubric `answer == "42"`.

| Step | reward (mean of 4) | reward_std | frac_reward_zero_std | tool calls / rollout | tool failures | loss | grad_norm |
|---|---|---|---|---|---|---|---|
| 1 | 0.25 | 0.50 | 0.5 | 1.75 | 0 | -0.0157 | 1.11 |
| 2 | 0.50 | 0.58 | 0.0 | 1.50 | 0 | -0.0179 | 1.61 |

- The reward varies both within groups (non-zero advantages of ±0.71) and between steps. With 4 rollouts per
  step, the change from 0.25 to 0.50 is noise, not learning.
- The rollouts are genuinely multi-turn. Some call `echo`, receive the tool result, then call `submit` in a
  later assistant turn. Others call both tools in one turn. Zero-reward rollouts were mostly the model writing
  "submit" as plain text instead of a tool call (a tool-call format failure), plus wrong guesses on the
  "number from 40 to 44" prompt.
- Wall clock: `train_runtime` 5386 s (about 90 min) for 2 steps on a memory-starved 8 GB machine. TRL's logged
  `step_time` (which wraps `training_step`: generation, tool calls and backward together) was 658 s and 642 s,
  1301 s in total. The other ~4085 s of `train_runtime` falls outside `step_time`; the logs do not say where it
  went, and I did not profile it. None of this is representative of the cluster.
- Per-step metrics are written to `spikes/m0_trl_openenv/outputs/m0/log_history.json` (gitignored).

## Attempts that failed or were adjusted

- **fp32 weights (TRL's default dtype) on this 8 GB Mac**: the first run spent more than 10 minutes in the first
  generation at about 1 core with the model paged out to swap. Stopped. Switching to
  `model_init_kwargs={"dtype": "bfloat16"}` (1.2 GB) fixed generation speed. bf16 prefill and backward matmuls are
  slow on this CPU (prefill-shaped `linear` measured 17.5 ms in bf16 vs 1.9 ms in fp32). This is a local-hardware
  limit, not an API problem. On GH200, bf16 is the plan anyway (§9).
- **Fallback 1 (custom `rollout_func`)**: not attempted, since the built-in path worked. It exists in TRL 1.19.0 as
  `GRPOTrainer(rollout_func=...)` with signature `(prompts, trainer) -> dict` that must return `prompt_ids`,
  `completion_ids` and `logprobs`. It is marked experimental.
- **Fallback 2 (Verifiers + prime-rl)**: not attempted. Latest `verifiers` on PyPI is 0.4.1.

## Notes for later milestones

- `environment_factory` and `rollout_func` both emit "experimental feature" warnings in TRL 1.19.0
  (`TRL_EXPERIMENTAL_SILENCE=1` hides them). Pin exact versions; the API may change between minor releases.
- OpenEnv also ships `openenv.core.harness` and TRL has `trl.experimental.async_grpo.openenv_harness`
  (`HarnessAsyncGRPOTrainer`) for agents that own their loop. This needs a vLLM server and is not needed for our
  white-box tool env.
- The OpenEnv sync client (`.sync()`) connects in its constructor, so the env server must be up before
  `GRPOTrainer(...)` is constructed (TRL builds one probe instance in `__init__`).
