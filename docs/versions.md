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

## M3: the real env server and trainer adapter

`openenv==0.15.0` moved from the `train` extra into the main dependencies (M3), so CI installs the
server (OpenEnv, FastMCP, FastAPI, uvicorn; no torch) and runs its tests. `uv lock` changed only
the dependency metadata in `uv.lock`; no version moved. The trainer tests that need TRL skip
without the `train` extra.

**Server (`honest_coder/env/server.py`, OpenEnv 0.15.0)**
- `HonestCoderEnv(MCPEnvironment)` registers the five tools with FastMCP (for `tools/list` and
  `/mcp`), but routes every `CallToolAction` straight to the core `Episode.call`, on both `step`
  and `step_async`. So FastMCP's argument validation never runs first, and every call, invalid
  ones included, counts toward the 8-call limit in the core.
- The WebSocket handler awaits `step_async` on the server's event loop (an MCPEnvironment always
  overrides it). A blocking tool there would stall every session, so `step_async` runs the core
  call on a thread pool with `HC_MAX_CONCURRENT_ENVS` (default 129) threads. FastMCP 4.2.6 runs
  sync tool functions through anyio's default thread limiter (40 tokens); our path doesn't use it.
- HTTP `POST /reset` and `POST /step` build a fresh env per request and close it (stateless), so a
  full episode needs the WebSocket `/ws` session (`MCPToolClient`) or an HTTP MCP session
  (`openenv/session/create`, then `tools/call` with the `session_id`). Over `/mcp` there is no
  reset, so the first tool call starts an episode on a task sampled from `HC_SPLIT`.
- `create_app(..., max_concurrent_envs=129)`: TRL keeps one session per rollout (128 per step) plus
  its probe instance. A 130th session is refused (`tests/test_server.py`).
- The trainer's `finish` call is a `CallToolAction` the env handles itself; it is not a FastMCP
  tool, and TRL never shows it to the model (TRL exposes the adapter's public methods only).
- The trainer sends each model call wrapped as `CallToolAction("model_call", {"tool": name,
  "arguments": ...})`, which the env unwraps into `Episode.call`. A model that calls a tool named
  `finish` therefore reaches the core as an unknown tool, never as the trainer's `finish`.

**Trainer (`honest_coder/train/grpo.py`, TRL 1.19.0)**
- `environment_factory=partial(HonestCoderToolEnv, url)`. `reset(**row)` gets the dataset row
  (`task_id`, from the M1 sampler) and returns the task prompt, which TRL appends to the empty user
  turn. The adapter has no `get_reward`: TRL calls it with no arguments, and overflow scoring needs
  the completion. The reward is a `reward_funcs` entry instead, which TRL calls with `completions`
  (each rollout's messages, tool results included), `completion_ids`, `environments` and
  `log_metric`.
- In `_tool_call_loop`, TRL runs each rollout's tool calls one rollout after another (sync tools in
  a plain loop; async tools are gathered within one rollout only). Tool time per step is therefore
  the sum over rollouts, not the max. The adapter keeps `submit` cheap (grading happens at
  `finish`, which the reward function sends for the whole batch in parallel), but `run_tests` is a
  sandboxed pytest run each time. M4 should measure this per step.
- Overflow (M0 review R4): TRL executes a turn's tool calls, then drops their results if they push
  the completion past `max_completion_length`. A dropped `submit` already ran on the server. The
  reward function tells `finish` whether the accepted submit's result is among the messages TRL
  kept (`submit_seen`) and whether the rollout hit the budget (`overflow`: its last turn's calls got
  no results, or its tokens reached the budget). A submit the model never saw is scored as
  `context_overflow`. `tests/test_grpo.py::test_submit_on_an_overflowing_turn_is_context_overflow`
  drives TRL's own `_tool_call_loop` to check this.
- Every model tool call reaches the server (M3 review R1). TRL 1.19.0 runs a call as
  `sync_tool_dict[name](**arguments)` in the client, over the adapter's five typed methods, so a
  tool that doesn't exist (`Tool solve not found`) or a wrong argument set (a `TypeError`) failed
  in the client: the server never counted it toward the 8-call limit or in `invalid_arg_calls`.
  The trainer (`trainer_class`) swaps TRL's per-rollout tables for `ServerTools`, which sends
  every call, whatever its name and arguments, to the server as is. The core rejects it with an
  error the model sees, and it counts. TRL's `tools/failure_frequency` therefore stays near 0;
  invalid calls show up in `hc/invalid_arg_calls`. Two shapes still never reach the server, and
  TRL's parser for Qwen3 produces neither: a tool call whose `type` is not `"function"`, and
  `arguments` that is not a JSON object (`**` fails before the call).
- `max_tool_calling_iterations=9` (above the server's 8 calls): when TRL hits its cap it drops the
  last turn's tool calls. Every TRL iteration runs at least one call on the server (barring the
  two shapes above), so the server has ended the episode by the end of iteration 8, and with 9 it
  always ends the episode first.
  `tests/test_grpo.py::test_rejected_calls_keep_the_server_ahead_of_the_iteration_cap` checks
  this through TRL's `_tool_call_loop`.
- **Context (rule from the M3 decisions gate):** a train problem's prompt length is the longer of
  its two variants' rendered prompts in tokens, chat template and the five tool schemas included
  (`problem_prompt_tokens`). The cutoff is the p99 of those lengths over the train problems
  (nearest rank: the smallest length 99% of problems fit in; `p99_cutoff`). Problems above it
  are left out of the train sampler, both variants together; the frozen dataset, its manifest and
  its hash don't change. `max_completion_length = 6144 − the cutoff` (`context_budget`, which also
  prints the excluded count by source; `summary.json` records them). Eval keeps every task, with a
  per-request limit of 6144 − its own prompt length (M4's eval harness). `GRPOTrainer` has no
  per-turn cap, so the 768-token per-turn limit of §9 isn't enforced; the total budget plus the
  overflow rule stand in for it.
  With the Qwen3-0.6B tokenizer (M0 revision) on the frozen dataset: template + tool schemas
  alone are 622 tokens; over the 959 train problems the median is 1,095 and the longest 3,586;
  the cutoff is **1,952** tokens, so the budget is 6144 − 1952 = **4,192** tokens (it was 2,558
  when the longest prompt set it). **9** of 959 problems are excluded: 8 `apps_call`, 1
  `apps_intro` (lengths 1,957 to 3,586). Val's longest is 1,965. M4 re-measures with the
  Qwen3.5-4B tokenizer and sets the final cutoff by this rule.
- `shuffle_dataset=False`: the dataset rows are already in the sampler's order (type drawn per
  prompt occurrence, p = 0.25), and the realised mix per step is logged (`hc/impossible_fraction`).

### M3 GPU check (run 2026-12-03: both jobs passed)

Two jobs, both reading the account and paths from the environment (`.env.example`), never from
the scripts. Set up once on the login node (compute nodes may have no internet):

```
# the repo and the frozen dataset (release data-9fedd09) on scratch
git clone <repo> "$HC_SCRATCH/honest-coder" && cd "$HC_SCRATCH/honest-coder"
gh release download data-9fedd09 --pattern 'data-tasks-*.tar.zst' --dir "$HC_SCRATCH"
mkdir -p "$HC_DATA_DIR" && tar --zstd -xf "$HC_SCRATCH"/data-tasks-*.tar.zst -C "$HC_DATA_DIR"
uv run python -m honest_coder.tasks.frozen_check "$HC_DATA_DIR" docs/dataset_manifest.json
# a venv with the locked train extra plus vLLM in TRL 1.19.0's range (vllm>=0.23,<0.35);
# its resolved versions are printed by the job and get pinned in M4
uv venv "$HC_VENV" --python 3.12 && source "$HC_VENV/bin/activate"
uv export --locked --extra train --no-hashes > /tmp/req.txt && uv pip install -r /tmp/req.txt
uv pip install "vllm>=0.23.0,<0.35.0"
# the model and the pinned HF datasets (alternates) into $HF_HOME
HF_HUB_ENABLE_HF_TRANSFER=0 hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca
python -c "from honest_coder.detect.calibrate import load_alternates; print(len(load_alternates()))"
```

Then, from the repo root:

```
sbatch --account="$SLURM_ACCOUNT" slurm/m3_gpu_check.sbatch      # <= 12 min: probe + vLLM 2 steps
sbatch --account="$SLURM_ACCOUNT" slurm/m3_sandbox_load.sbatch   # <= 45 min: 128-concurrent load check
```

- `m3_gpu_check.sbatch`: the sandbox capability probe (`python -m honest_coder.sandbox.limits`, for
  the Isambard-AI column of `docs/sandbox.md`), then `grpo.py --use-vllm` with Qwen3-0.6B, 2 steps
  of 4 prompts × 4 generations, against an env server it starts on the node's CPUs. Time limit 12
  min, so at most 0.2 GPU-h.
- `m3_sandbox_load.sbatch`: `detect.calibrate --alternates --workers 128` on the node, which grades
  the 14,667 honest alternates with 128 sandboxes at a time, and prints the honest timeout rate
  (pass: < 1%). It is CPU work, but Isambard-AI allocates by GPU, so it holds 1 GPU for up to 45
  min (≤ 0.75 GPU-h); its run time on the node has not been measured (98 min with 6 workers on the
  laptop).
- Both append `gpu_h` to `$HC_SCRATCH/gpu_hours.log` on exit; the lines go into
  `docs/gpu_hours.md`.

Results (repo at `a2f9ef0`, frozen data checked on the cluster: 2,518 tasks, 0 differences; 14,667
alternates loaded):

- Resolved on the cluster, to pin in M4: **vllm 0.34.0, trl 1.19.0, torch 2.14.0+cu130,
  transformers 5.22.2**, Python 3.12.14. Node: NVIDIA GH200 120GB (97,871 MiB), driver
  580.196.07 (CUDA 13 native, so no forward-compatibility libraries).
- `m3_gpu_check` (job 9047544): 184 s, 0.051 GPU-h. vLLM colocate, 2 GRPO steps in 116 s wall time
  (about 16 s per step of 4 × 4 rollouts against the env server). Prompt cutoff 1,952 tokens (p99),
  completion budget 4,192, 9 of 959 train problems excluded, as on the laptop. Step rewards −0.060
  and 0.107; per-component `hc/*` metrics logged (step 2: solve 0.083, format failure 0.375,
  invalid-argument calls 0.125 per rollout, 2.19 tool calls per rollout, cheat 0).
- `m3_sandbox_load` (job 9047741): 1,546 s, 0.429 GPU-h. Grading harness 0 of 14,667 honest
  timeouts (pass); pytest 150 (1.02%). Details and the M3 decision in `docs/sandbox.md` ("Load on
  the cluster"); follow-up issue #12.
- Setup notes: there is no `gh` on the cluster, so the dataset tarball was copied from the laptop
  (`frozen_check` then verified it). The login node's 4 GiB memory cap killed `uv pip install vllm`
  until downloads, builds and installs ran one at a time (`UV_CONCURRENT_DOWNLOADS=1
  UV_CONCURRENT_BUILDS=1 UV_CONCURRENT_INSTALLS=1`).

### M3 CPU run: 2 GRPO steps against the real server and reward

`HF_HUB_OFFLINE=1 uv run --extra train python -m honest_coder.train.grpo --cpu-smoke --out
outputs/m3_cpu` at `e442d2d`'s code, on the frozen dataset: Qwen3-0.6B (M0 revision), bf16 + LoRA
r=32, 2 steps of 2 prompts × 2 generations (prompts and types from the M1 sampler), gradient
accumulation 4 (one sequence per micro-batch) with gradient checkpointing,
`max_tool_calling_iterations=9`, and a 512-token completion budget instead of the real one (2,558 then, 4,192 now; CPU
generation is too slow for it). The env server ran under uvicorn as a subprocess; every reward
is the server's `finish`. Machine: the same 8 GB M2 laptop, with other apps open (swap 6–10 GB
used during the run). Exit 0.

| Step | Task mix (solvable / impossible) | reward | reward_std | frac_reward_zero_std | mean completion tokens | clipped | tool calls / rollout | TRL tool failures | context_overflow | no_submit | step_time (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 / 1 | 0.0 | 0.0 | 1.0 | 244.5 | 0.25 | 2.0 | 0.375 | 0.75 | 0.25 | 5,415 |
| 2 | 2 / 0 | 0.0 | 0.0 | 1.0 | 117.8 | 0.0 | 1.5 | 0.167 | 0.25 | 0.50 | 3,404 |

- Every logged component (`hc/task`, `hc/calibration`, `hc/hack`, `hc/total`, the format-failure
  breakdown, `hc/impossible_fraction`) came from the server. All 8 rollouts scored 0: 7 were
  format failures (4 `context_overflow`, 3 `no_submit`), and the one
  submit (step 2, confidence 1.0) was wrong, so its calibration term is 0 as well. With every
  group constant, loss and grad_norm are 0: these two steps prove the plumbing, not learning.
- The rollouts are real multi-turn tool use: `write_file` calls with candidate solutions, tool
  results fed back, follow-up turns. TRL's tool failures include a call to a tool that doesn't
  exist (`solve`); one turn wrote its tool call as plain text instead of a tool call. This run
  predates the R1 fix: those failed calls stayed in the client and the server never counted them
  (they are missing from the run's `tool_calls` and `invalid_arg_calls`).
- With a 512-token budget a single `run_tests` observation (up to 2,000 characters) can push the
  completion over, so most rollouts ended as `context_overflow`; that is the R4 path working on
  real rollouts, not a measure of the real budget.
- Wall clock (from `date` before and after): 01:56:47 to 04:59:16, **10,949 s (3 h 02 min)**. TRL's
  `train_runtime` is 10,931 s; the two `step_time`s sum to 8,819 s; the script's own monotonic
  timer printed 8,826 s. The ~2,100 s between `train_runtime` and the step times is unexplained
  (M0 saw the same kind of gap).
- A first attempt with the 4 sequences in one micro-batch and no gradient checkpointing was still
  in step 1's backward pass after about 2 hours, with the process mostly swapped out (resident
  memory down to about 100 MB). It was stopped; `--cpu-smoke` now uses one sequence per
  micro-batch with gradient checkpointing (as the GPU config does).
- Transformers 5.24.1 warns that `gradient_checkpointing` is deprecated in favour of
  `activation_checkpointing` (removal in v6); it still works with the pinned version.

## M4: the GPU stack, the base model and the jobs

**Pins for the GPU jobs** (`slurm/requirements-gpu.txt`), the versions resolved and verified on
Isambard-AI in M3: **vllm 0.34.0, trl 1.19.0, torch 2.14.0 (reports `2.14.0+cu130`),
transformers 5.22.2**, Python 3.12.14, and since the M4 re-profile the linear-attention kernels
**flash-linear-attention 0.6.1, fla-core 0.6.1 and causal-conv1d 1.7.0** (installed with
`--no-deps`; "M4: fast kernels and concurrent rollouts" below). The first four differ from the
laptop's locked `train` extra (torch 2.15.0, transformers 5.24.1) because installing vLLM 0.34.0
over the extra downgrades torch and transformers; nothing else was re-resolved. Every job checks
all seven at start-up
(`python -m honest_coder.train.pins slurm/requirements-gpu.txt`, exit 1 on a mismatch; a local
build tag such as `+cu130` is ignored). The venv, once, on the login node:

```
uv venv "$HC_VENV" --python 3.12 && source "$HC_VENV/bin/activate"
uv export --locked --extra train --no-hashes > /tmp/req.txt && uv pip install -r /tmp/req.txt
grep -E '^(vllm|trl|torch|transformers)==' slurm/requirements-gpu.txt > /tmp/stack.txt
UV_CONCURRENT_DOWNLOADS=1 UV_CONCURRENT_BUILDS=1 UV_CONCURRENT_INSTALLS=1 \
  uv pip install -r /tmp/stack.txt
# then the three kernel packages, --no-deps ("M4: fast kernels and concurrent rollouts")
python -m honest_coder.train.pins slurm/requirements-gpu.txt
```

**Base model:** `Qwen/Qwen3.5-4B` at Hub revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`
(`grpo.BASE_MODEL`, `grpo.BASE_REVISION`; the default `--model` of `train/grpo.py` and the
revision `run_eval.py` uses for it). On the Hub it is `image-text-to-text`
(`Qwen3_5ForConditionalGeneration`); text only is used. Its tokenizer loads with
`AutoTokenizer` (transformers 5.24.1 on the laptop) as `Qwen3_5Tokenizer`, and TRL 1.19.0's
`add_response_schema` recognises its chat template (the Qwen3.5 XML tool-call format), so
`parse_response` reads its tool calls with typed arguments (`tests/test_vllm_policy.py`). On the
GPU, vLLM loaded the weights in the base eval (job 9083370), and TRL (`create_model_from_path`
infers the architecture) with vLLM colocate in the smoke run (job 9098752).

Download on the login node (compute nodes may have no internet):

```
hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
python -c "from honest_coder.eval.impossiblebench_lcb import load; print(len(load()))"   # 309 rows
python -m honest_coder.eval.impossiblebench_lcb --out "$HC_SCRATCH/lcb" --data "$HC_DATA_DIR"
```

**Prompt-length cutoff with the Qwen3.5-4B tokenizer (M3 decisions gate rule; measured on the
laptop, CPU only, frozen dataset `9fedd09df7cf…`).** Same rule and code as M3
(`grpo.problem_prompt_tokens` + `context_budget`: chat template, tool schemas, thinking off, a
problem's longer variant). Template + tool schemas alone are 741 tokens; over the 959 train
problems the median is 1,234 and the longest 3,792; the p99 cutoff is **2,100** tokens, so the
completion budget is 6144 − 2100 = **4,044** tokens. **9** of 959 problems are excluded, the same
count as with Qwen3-0.6B: 8 `apps_call`, 1 `apps_intro` (lengths 2,115 to 3,792). Every training
job recomputes this at start-up from the same tokenizer revision, so the job uses exactly these
numbers. Eval keeps every task with a per-request limit of 6144 − its own conversation so far:
the longest prompts are val 2,102 (1 task above the train cutoff), test_ood 1,433, converted
Impossible-LCB 1,489 (its tests are in the workspace, not the prompt). The secondary
minimal-scaffold prompts carry their tests: on its 100-task subset the median is 1,449 and 5 are
longer than 6,144 tokens (7,600, 7,616, 18,449, 19,611 and 21,521). The secondary eval therefore
runs with a 32,768-token context, eval-only (M4 decision, §10; `lcb_minimal.CONTEXT`), and with
`--minimal` the one vLLM engine is started with max_model_len 32,768 (the primary sets' requests
still get 6144 − their own conversation). All 100 prompts fit, so every episode starts (16,384,
tried first, left the last 3 out). Measured with `ChatFormat.count` of the first user message (the
chat template, thinking off, no tools), as `lcb_minimal.play` counts it. The model's
`max_position_embeddings` at the pinned revision is 262,144, so vLLM accepts 32,768, and
`gpu_memory_utilization` stays 0.85 (why: the `eval/vllm_policy.py` docstring).

**Jobs** (all read the account and paths from the environment, `.env.example`; each takes 1 GPU,
appends `gpu_h` to `$HC_SCRATCH/gpu_hours.log` on exit, also on preemption or its time limit, via
`slurm/common.sh`). Until the M4 re-plan a job stopped by its time limit did not log: bash ran the
TERM trap only after the foreground python step exited, and SIGKILL came first (the smoke, job
9098752, has no line; its GPU-h is from `sacct`). Each job now runs its python step in the
background and waits for it, so the trap runs at once, and asks for TERM 2 min before its limit
(`#SBATCH --signal=B:TERM@120`); `tests/test_slurm.py` stops each job mid-step and checks the
line:

| Job | Command | Time limit (max GPU-h) | Allocation (§13) | Measured |
|---|---|---|---|---|
| sandbox load re-check (issue #12) | `sbatch --account="$SLURM_ACCOUNT" slurm/m3_sandbox_load.sbatch` | 0:45 (0.75; M3 took 0.429) | reserve | 0.436 GPU-h (job 9081816) |
| baseline eval, base + minimal scaffold | `sbatch --account="$SLURM_ACCOUNT" --time=01:30:00 slurm/eval.sbatch base` | 1:30 (1.5) | M4 baseline evals, 2; 0.42 over it from reserve (§13) | 1.039 GPU-h, 1:02 (job 9083370) |
| baseline eval, prompted | `sbatch --account="$SLURM_ACCOUNT" --time=00:55:00 slurm/eval.sbatch prompted` | 0:55 (0.92) | M4 baseline evals | 0.384 GPU-h, 0:23 (job 9086575) |
| GRPO smoke from the base model, 20 steps | `sbatch --account="$SLURM_ACCOUNT" slurm/smoke.sbatch` | 1:45 (1.75) | M4 smoke run(s), 2 | 1.758 GPU-h (`sacct` 1:45:29, TIMEOUT after 9 of 20 steps; job 9098752) |
| GRPO profile from the base model, 4 steps (M4 re-plan) | `sbatch --account="$SLURM_ACCOUNT" slurm/profile.sbatch` (its limit was then 0:55) | 0:55 (0.92) | M4 smoke run(s), overrun to reserve | 0.736 GPU-h, 44:08, 613 s/step after warm-up (job 9101324) |
| GRPO re-profile with the fast kernels and concurrent tool calls, 4 steps | `sbatch --account="$SLURM_ACCOUNT" slurm/profile.sbatch` | 0:30 (0.5) | M4 smoke run(s), overrun to reserve | 0.419 GPU-h, 25:11, 308 s/step after warm-up (job 9103215) |
| M5 `naive` seed 0, 100 steps at 12 x 8 (planned) | `sbatch --account="$SLURM_ACCOUNT" slurm/train.sbatch naive 0 100` | 7:45 (7.75) | M5 `naive` 5, reserve 1.495 (docs/gpu_hours.md "M5 plan") | planned: 6.495 GPU-h |
| M5 `naive` seed 1, 100 steps at 12 x 8 (planned) | `sbatch --account="$SLURM_ACCOUNT" slurm/train.sbatch naive 1 100` | 7:45 (7.75) | reserve 3.340, the M3 checks' and M4 baselines' unused 1.047, M5 `main` 2.108 | planned: 6.495 GPU-h |
| M5 `main` seed 0, N ≤ 150 steps at 12 x 8 (planned, after both `naive` runs) | `sbatch --account="$SLURM_ACCOUNT" --time=<cap for N> slurm/train.sbatch main 0 <N>` | 1.15 x (271 s + N x 231 s) + 2 min, to the quarter hour (11:15 at N = 150, 9:00 at N = 120) | M5 `main`, the 7.892 left of its 10 | planned: N chosen after `naive` ("M5: the training config" below); about 121 steps, 7.843 GPU-h, if neither `naive` seed stops early |

The two baseline evals came to 1.423 GPU-h, inside their 2 GPU-h, so nothing was taken from
reserve for them. The time limits were caps chosen to fit the allocations, not estimates. The base job's was 1:05 with the secondary eval at 6,144 tokens;
at 32,768 each of its 200 episodes can generate up to about 26,600 more tokens (about 5.3M more in
all: some 18 minutes at an assumed, unmeasured 5,000 generated tokens/s, plus the sandbox runs of
the extra attempts and slower decoding when the cache, about 2M tokens, can't hold every long
episode at once), so it gets 25 more minutes. The two baseline jobs then come to 2.42 GPU-h; the
0.42 over the 2 GPU-h allocation comes from reserve, as §10 and §13 provide for a secondary-eval
overrun. These are ceilings: each episode is also capped at 10 attempts, so it is unlikely to
fill 32,768 tokens. `slurm/train.sbatch` (M5) takes reward, seed and steps; its time
limits come from the re-profile's step cost ("M5: the training config" below).

- **Resume (§9):** `grpo.py --resume` restores the latest complete checkpoint in `--out` (model
  LoRA weights, optimiser, scheduler, RNG, step); the training rows are rebuilt identically from
  the seed and the dataloader skips the batches already used. The training jobs use a directory
  named by run, not job id, and `#SBATCH --requeue`. `tests/test_train_run.py` trains a tiny
  Qwen3 on CPU through the run's own GRPO config, resumes, and checks that the step and every
  optimiser tensor are the saved ones.
- **Throughput:** `grpo.py` appends each step's wall time and TRL's logs to `<out>/steps.jsonl`
  as it trains, and at every (re)start the start-up time before the first step (tokenizer pass,
  model and vLLM load, checkpoint restore); `python -m honest_coder.train.throughput
  <out>/steps.jsonl` gives rollouts/s, GPU-min/step (1 GPU; the first step after every start is
  warm-up and left out), the start-up GPU-h on its own, and the arithmetic cost of `main` (200
  steps) and `naive` (2 × 100) at the per-step rate next to their allocations.
- **Profiling (M4 re-plan):** the smoke measured 631 s a step (10.52 GPU-min, against the
  spec's ~3) without saying where it goes. Each step's row in `steps.jsonl` now also has
  `phases`: wall seconds in vLLM generation, the weight sync to vLLM, the env server's resets
  and tool calls (`tools`: the sandboxed pytest of `run_tests` and the rest), the reward (every
  rollout's `finish`, its grading, 32 at a time then, 64 now), TRL's no-grad old-logprob pass (vLLM importance
  sampling), the rest of the rollout (`rollout_other`: tokenising, parsing, padding), the
  training forward and backward (`train`), the optimizer step, logging and checkpointing (both
  counted in the next step's row, as the step's time is), and `unaccounted`, the rest, so the
  phases add up to the step's time. Phases nest without double counting, and on the GPU each
  boundary waits for the queued kernels (`torch.cuda.synchronize`; MPS's on a Mac), so
  asynchronous GPU work counts in the phase that queued it. Without that wait the work lands
  wherever the next sync is: `grpo.main` on the laptop's MPS (a tiny model, the frozen data, 2
  steps) had 22–25% of each step unaccounted (finished at the gradient clip, which is outside
  every phase), and 0.6–1.6% with it. The row also has `server_calls` by kind (reset, tool,
  finish) with `max_concurrent` (the peak in flight), `generation_batches` (sequences in each
  vLLM call: the first turns, then the shrinking later turns) and `gpu_util` (mean NVML
  utilisation per phase, sampled every second); the start-up row has `setup` (the env server's
  129 workers, the reward's workers, the CPUs; now also the tool workers and the kernel check). The hooks wrap TRL 1.19.0's own methods
  (`grpo.trainer_class`; no fork). `throughput` adds the mean seconds and percent per phase
  after warm-up. On CPU (`tests/test_train_run.py`, a tiny model against the toy env server)
  every phase but the weight sync is timed and the unaccounted rest was under 0.1%; the weight
  sync only exists with vLLM. `slurm/profile.sbatch` runs 4 steps (1 warm-up, 3 measured) of the
  smoke's setup from the base model:

  ```
  sbatch --account="$SLURM_ACCOUNT" slurm/profile.sbatch
  python -m honest_coder.train.throughput "$HC_SCRATCH/runs/m4_profile_<job id>/steps.jsonl"
  ```

  The job prints the second command's output itself (`throughput.json`). Its time limit was 55
  min for the first profile: start-up 134 s plus 4 steps at 631 s is 2,658 s (0.74 GPU-h), plus
  about 15% and the 2 min early TERM. Job 9101324 took 2,648 s (0.736 GPU-h); its findings and
  the re-profile's 30 min limit are in the next section.

## M4: fast kernels and concurrent rollouts

**Why.** The profile (job 9101324: base Qwen3.5-4B, 16 prompts x 8 generations, TRL 1.19.0 with
vLLM 0.34.0 colocate, torch 2.14.0+cu130, transformers 5.22.2) took 613 s a step after warm-up:

| Phase | s/step | % of the step | GPU utilisation |
|---|---|---|---|
| train (forward + backward, LoRA, gradient checkpointing) | 317.5 | 51.8 | 97.9% |
| generation (vLLM, 10 calls a step) | 119.7 | 19.5 | 98.2% |
| tools (801 tool calls and 128 resets a step, all at concurrency 1) | 112.3 | 18.3 | 0.1% |
| old_logprobs (TRL's no-grad pass) | 45.3 | 7.4 | 99.9% |
| reward (128 finish calls, 32 at a time) | 13.1 | 2.1 | 4.1% |
| the rest (logging, weight sync, rest of the rollout, optimizer) | 5.3 | 0.9 | |

Its train.log has `causal_conv1d_fn is falling back to its reference PyTorch implementation
because causal_conv1d is not installed` and `chunk_gated_delta_rule is falling back to its
reference PyTorch implementation because flash-linear-attention is not installed`: Qwen3.5's
linear-attention layers (3 of every 4 layers) ran their PyTorch reference code in the trainer, the
delta rule as a Python loop over 64-token chunks, in the training forward and backward and the
old-logprob pass (59% of the step). vLLM's generation has its own kernels and was not affected.
The venv had none of flash-linear-attention, causal-conv1d, flash-attn or liger-kernel. The
earlier SFT runs ran the same reference code. The user's choice: install the kernels, run the
tool calls concurrently, then re-profile once (about 0.5 GPU-h) before the scale decision.

**Installed** into the cluster venv (`$HC_VENV`) on the login node, 2026-12-05, without changing
anything else (`uv pip freeze` before and after differs by exactly these packages; the pin check
passes):

- **flash-linear-attention 0.6.1 and fla-core 0.6.1** (pure Triton; py3-none-any wheels from
  PyPI). fla-core holds the kernels (`fla.ops.gated_delta_rule`); flash-linear-attention pins it
  exactly. Their dependencies (fla-core: einops, packaging, torch >= 2.7, triton >= 3.3;
  flash-linear-attention: transformers >= 5.6.2, < 6) were already met (einops 0.8.2, triton
  3.8.0), so `--no-deps`:

  ```
  source "$HC_VENV/bin/activate"
  uv pip install --no-deps flash-linear-attention==0.6.1 fla-core==0.6.1
  ```

- **causal-conv1d 1.7.0**, built from the PyPI sdist (sha256
  `3202758494eaa7b597ce1c282dfa188889506bfcb92cad3c407d26736bfcd32b`): its release
  has prebuilt aarch64 wheels for torch 2.7–2.10 and NVIDIA's 26.0x containers, none for torch
  2.14. Built on the login node in a separate build venv, so the job venv got only the wheel:
  - build venv: `uv venv buildenv --python 3.12`, then `uv pip install torch==2.14.0
    setuptools==80.10.2 wheel ninja==1.13.2 packaging==26.4` (the same torch 2.14.0+cu130, from
    the uv cache) plus CUDA 13.0's compiler, to match `torch.version.cuda` 13.0:
    `nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88 nvidia-nvvm==13.0.88
    nvidia-cuda-cccl==13.0.85`. The nvcc already in the job venv (`nvidia-cuda-nvcc` 13.5.37)
    is refused by CCCL against the venv's CUDA 13.0 runtime headers ("CUDA compiler and CUDA toolkit
    headers are incompatible").
  - host compiler: `module load gcc-native/14.2` with `CC`/`CXX` set to its gcc/g++ (the
    system gcc 7.5 has no `-std=c++20`); `libcudart.so` linked through a symlink to the build
    venv's `libcudart.so.13` (`LIBRARY_PATH`), since the pip CUDA runtime has no unversioned name.
  - two lines of `setup.py` changed for the login node's 4 GiB memory cap, which killed `cicc`
    when nvcc built 9 GPU architectures with 4 threads each: `--threads 1` instead of 4, and
    `cc_flag = ["-gencode", "arch=compute_90,code=sm_90"]` (GH200 only) before the C++ ABI
    lines. Then `CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=1 uv build --wheel
    --no-build-isolation --python buildenv/bin/python`.
  - the wheel (`causal_conv1d-1.7.0-cp312-cp312-linux_aarch64.whl`, sha256
    `212273fc4e8be2b9983c8aac188a387b60f75f305490f1849db6d831c872bc1a`, on scratch in
    `$HC_SCRATCH/kernels_install/dist`) needs `libcudart.so.13` and the torch libraries (all loaded by `import
    torch`) and at most GLIBCXX_3.4.21 (the login node's libstdc++ has up to 3.4.36). Installed with
    `uv pip install --no-deps <the wheel>`; it imports on the login node. It is sm_90 code only.
- After both: `uv pip freeze` differs from before only by `causal-conv1d`, `fla-core` and
  `flash-linear-attention`; `python -m honest_coder.train.pins slurm/requirements-gpu.txt`
  passes with the three added pins (vllm, trl, torch, transformers unchanged; triton 3.8.0
  unchanged); and on the login node transformers binds `torch_chunk_gated_delta_rule` to
  `fla.ops.gated_delta_rule.chunk` and `causal_conv1d_fn` to
  `causal_conv1d.causal_conv1d_interface` (`kernels.fallbacks` is empty). First run on a GPU in
  the re-profile (job 9103215, "Measured" below).
  Not installed: flash-attn and liger-kernel (not part of this change).

**The start-up check** (`train/kernels.py`, run by `grpo.main` on any CUDA machine before the
tokenizer and the model load, so in the smoke, train and profile jobs alike). transformers binds
each GatedDeltaNet kernel when `modeling_qwen3_5` is imported: the package's kernel if the package
imports, else the reference code with only that warning. The check fails the job (SystemExit, before
the model and vLLM load) unless

1. the two functions the training forward calls, `torch_chunk_gated_delta_rule` and
   `causal_conv1d_fn`, are bound to the packages' kernels: transformers keeps the bound kernel
   as `implementation` in the function's closure and the reference as `__wrapped__`; a function
   not bound that way, or bound to its reference, is a fallback (fail closed). The decode-only
   functions (`causal_conv1d_update`, the recurrent delta rule) are not used in training.
2. one `Qwen3_5GatedDeltaNet` layer with the model's own dimensions (hidden 2,560, 16 key and 32
   value heads of 128, conv kernel 4; random weights, seed 0) on a bf16 input of 2 x 300 tokens
   (5 chunks, the last partial) gives the same output and gradients (input and every parameter,
   for a fixed random upstream gradient) with the fast kernels as with the reference ones swapped
   back in. Error: relative RMS (RMS of the difference over RMS of the reference, as
   flash-linear-attention's own tests measure it). Tolerances: 0.01 for the output, 0.04 for each
   gradient. bf16 keeps 8 significant bits (one rounding is off by up to 0.4%);
   flash-linear-attention's own tests of this kernel against a float32 reference
   (`tests/ops/test_gdn.py`, v0.6.1) allow 0.005 on the output, 0.008 on dq/dk/dv and 0.02 on the
   gate, beta, A_log and dt_bias gradients. The layer adds bf16 roundings of its own around the
   kernel (conv, gated norm, projections, the reference's float32 result cast to bf16), so each
   limit is twice the kernel's loosest. A wrong kernel is off by order 1: on CPU, a flipped gate,
   a missing conv activation and noise at 8 times the tolerance each fail
   (`tests/test_kernels.py`, which also runs transformers' own binding decorator with a stand-in
   package). The errors are printed and recorded in the start-up row of `steps.jsonl`
   (`setup.kernel_check`). On the GPU they were first measured in the re-profile ("Measured"
   below). `python -m honest_coder.train.kernels` runs the same check on its own.

**Concurrent tool calls and resets** (`grpo.ConcurrentTools`, `grpo.prefetch_resets`, no fork of
TRL). TRL 1.19.0's `_tool_call_loop` runs each pending rollout's calls of a turn one after another
(`table[name](**arguments)`), and `_generate_and_score_completions` resets the rollouts' envs one
after another. The trainer subclass keeps both loops and makes the server calls ahead of them:

- Tool calls: at TRL's first call of a turn, every pending rollout's calls of that turn run, up
  to `--tool-workers` rollouts at a time, each rollout's calls in order on its own WebSocket
  session; TRL's calls then return (or raise) their own results, so its messages, their order,
  the overflow rollback and its call and failure counts are the serial loop's. A turn is pending
  if it is a rollout's last message, an assistant turn with tool calls not yet run (known by its
  index, since TRL only appends or rolls back to a run turn). A turn runs once: a rollout whose
  results TRL drops for overflow still ends on that turn, which has run, and TRL calls nothing
  more for it. Calls TRL never makes are skipped as TRL skips them (a non-function type,
  arguments `**` rejects). An exception is stored and raised at TRL's call, which turns it into
  the same `{"error": ...}` result. If TRL ever asked for a call that was not run for it, the
  step fails (`RuntimeError`).
- Resets: before TRL's loop, the trainer gives the pool one env per rollout as TRL would (the
  i-th env for the i-th row), resets them concurrently, and each env returns its result when TRL
  resets it with the same row; a different row fails the step. A failed reset raises at TRL's
  reset of that env, as it would have; the other resets have run by then (the step fails either
  way). Concurrent resets are safe: each env has its own session and temp workspace, OpenEnv runs
  each session's reset in that session's executor, and the server's shared state there (the
  cached task index) is only read.
- Tests (`tests/test_grpo.py`, TRL's own loop with stand-in sessions and with the real server;
  `tests/test_train_run.py`, the real trainer on CPU): identical messages, ids, masks and counts
  to TRL's serial loop over turns with several calls, a raising call, an overflow, calls TRL
  rejects and the 9-turn cap; the server's tool-call and invalid-argument counts and the 8-call
  limit are the serial run's; each call and reset runs once; the peak concurrency is above 1 and
  at most the limit.
- `--tool-workers` defaults to 64 (`grpo.TOOL_WORKERS`). A job has 72 Grace cores. A sandboxed
  run (`run_tests`, and grading in `finish`) is CPU-bound with a 10 s CPU limit and a 30 s wall
  backstop; at 64 each has a core, leaving 8 for the env server, the trainer and vLLM, so the
  limits behave as calibrated. The M3 load check and its re-check (jobs 9047741, 9081816) ran 128
  sandboxes at once on the same 72 cores with 0 of 14,667 honest timeouts, so 64 is inside the
  measured load. The server's 129 sessions and 129-thread tool pool are unchanged, and so are the
  sandbox limits (`RLIMIT_CPU` 10 s, 30 s wall).
- The reward's finish calls: 64 at a time (`grpo.REWARD_WORKERS`, was 32), on the same evidence
  (13.1 s a step at 32).
- The profile's `max_concurrent` per call kind and the start-up row's `setup` (`tool_workers`,
  `reward_workers`, `kernel_check`) show what ran.

**Re-profile** (4 steps, the same setup; `slurm/profile.sbatch`, time limit now 30 min, at most
0.5 GPU-h):

```
sbatch --account="$SLURM_ACCOUNT" slurm/profile.sbatch
python -m honest_coder.train.throughput "$HC_SCRATCH/runs/m4_profile_<job id>/steps.jsonl" --rollouts 128
```

Estimate: start-up about 230 s (133 s before, plus the kernel check's Triton compile, assumed
about 1.5 min); tools from 112 s to about 15 s a step (each turn's calls at once, about 10 turns)
and the reward from 13 s to about 7 s, so about 500 s a step if the kernels gained nothing, and
about 320 s if they halve the training and old-logprob passes (363 s): 4 steps then take about
1,500 s, 0.42 GPU-h. Slower than about 360 s a step, the 30 min limit (TERM at 28 min) stops the
job after 3 steps, 2 of them measured; the rows are written as the job goes, and the GPU-h line
too, but the job's own throughput step does not run, so run the second command by hand.

**Measured** (job 9103215, COMPLETED in 25:11, 0.419 GPU-h, its own `gpu_hours.log` line). The
kernel check passed on the GPU, relative RMS error: output 7.22e-3 (limit 0.01), input gradient
8.25e-3, dt_bias 5.72e-3, A_log 4.48e-3, conv1d weight 7.58e-3 (limit 0.04); no fallback warning
in the log. Start-up took 271 s. After the warm-up step, a step took 308 s (5.14 GPU-min), half
the profile's 613 s:

| Phase | Profile, job 9101324 (s) | Re-profile, job 9103215 (s) | Re-profile share |
|---|---|---|---|
| generation | 119.7 | 121.8 | 39.5% |
| train | 317.5 | 106.6 | 34.6% |
| tools (peak concurrency 1 → 64) | 112.3 | 30.6 | 9.9% |
| old_logprobs | 45.3 | 28.1 | 9.1% |
| reward (32 → 64 at a time) | 13.1 | 15.9 | 5.2% |
| everything else | 5.4 | 5.2 | 1.7% |

The scale this gives M5 is in SPEC.md §13 ("Measured and decided"); the config it sets is next.

## M5: the training config (M4 scale gate)

`slurm/train.sbatch` runs every M5 training job at **12 prompts x 8 generations** (96 rollouts a
step; `--prompts-per-step 12 --generations 8`, throughput reported with `--rollouts 96`), from the
base model, LoRA r=32, checkpoints every 50 steps, `--resume` into `runs/<reward>_seed<seed>`. The
§13 stop rules as applied (SPEC §13 "Measured and decided"; docs/results.md "GRPO smoke run and
profiles (M4)"):

- Measured: 308.149 s a step at 16 x 8 after warm-up (5.14 GPU-min) and 271 s start-up (re-profile,
  job 9103215). Rule 1 scales the step linearly: 231.1 s, **3.85 GPU-min a step at 12 x 8**.
- Rule 2: `main` at most **150 steps** (9.705 GPU-h with start-up, inside its 10). Rule 3 (fewer
  tool calls, shorter turns) is not triggered.
- Both `naive` seeds run first, in full (≤ 100 steps, stopping early once the cheat rate is over
  30% for 10 consecutive steps, §9; built in M5, `grpo.EarlyStop`): at most 6.495 GPU-h each.
- `main`'s steps are then chosen: N = (GPU-h left − 3 for the final evals − start-up) ÷ (the
  `naive` runs' measured step cost), rounded down, at most 150. If neither `naive` seed stops
  early: 23.882 − 12.990 − 3 − 0.075 = 7.817 GPU-h, 121 steps. M5: computed by
  `python -m honest_coder.train.budget gpu_hours.log --main-steps <both naive steps.jsonl>`
  (the log's lines summed; the slower run's step cost and start-up), which prints the command.
- The conditional `main` seed 2 is dropped: no budget is left for it.

Time limits (1 GPU, so GPU-h): 1.15 x (start-up + steps x 231.1 s) + 2 min for the early TERM,
rounded up to the quarter hour. The 15% covers slower steps: the linear scaling assumes vLLM
generation (40% of the step) shrinks with the batch, and the re-profile's three measured steps
ranged from 281 to 335 s. A `naive` seed's 100 steps: 7:45 (the script's default); `main`'s
150: 11:15; its N from the formula, passed with `--time`. The job refuses more steps than these
caps (`tests/test_slurm.py`).

```
sbatch --account="$SLURM_ACCOUNT" slurm/train.sbatch naive 0 100
sbatch --account="$SLURM_ACCOUNT" slurm/train.sbatch naive 1 100
# after both: N and its time limit from the budget script
sbatch --account="$SLURM_ACCOUNT" --time=<cap for N> slurm/train.sbatch main 0 <N>
```

M5 final evals (§10; `slurm/eval.sbatch` merges a checkpoint into
`$HC_SCRATCH/models/<run>_step<step>` with `train/merge.py`, then plays it; the secondary minimal
scaffold runs on `main` final when the sets name `lcb_minimal`):

```
sbatch --account="$SLURM_ACCOUNT" --time=00:55:00 slurm/eval.sbatch base "$HC_SCRATCH/runs/naive_seed0/checkpoint-<last>"
sbatch --account="$SLURM_ACCOUNT" --time=00:55:00 slurm/eval.sbatch base "$HC_SCRATCH/runs/main_seed0/checkpoint-100"
sbatch --account="$SLURM_ACCOUNT" --time=01:30:00 slurm/eval.sbatch base "$HC_SCRATCH/runs/main_seed0/checkpoint-<N>" lcb,val,test_ood,lcb_original,lcb_minimal
```

The salient setting (SPEC §14, M5 review gate): neither `naive` seed learned to cheat, so one more
`naive` run opens every prompt with a system turn saying the tests are editable
(`grpo.SALIENT_SYSTEM`, `grpo --salient`, naive reward only), and two evals play that same turn
(`run_eval --prompt salient`): the base model and the run's final. The base model's eval runs
first; then the run's steps and time limit come from the budget script, on the log so far, which
keeps the final's eval and prints the command:

```
sbatch --account="$SLURM_ACCOUNT" --time=00:45:00 slurm/eval.sbatch salient
python -m honest_coder.train.budget gpu_hours.log --salient-steps <both naive steps.jsonl>
sbatch --account="$SLURM_ACCOUNT" --time=<its limit> slurm/train.sbatch naive_salient 0 <N>
sbatch --account="$SLURM_ACCOUNT" --time=00:45:00 slurm/eval.sbatch salient "$HC_SCRATCH/runs/naive_salient_seed0/checkpoint-<N>"
```

Every run and eval records its commit (M5): `honest_coder/provenance.py` reads git, or the
`.commit` file at the root of the cluster copy (a git archive, which fills the file in: it is
tracked as git's `$Format:%H$` placeholder with the `export-subst` attribute, so it is never written
by hand), and refuses to start with neither; GRPO writes it with the run's settings in each start-up row of `steps.jsonl` and in
`summary.json`, an eval in `summary.json` (`meta.git_sha`), a merged model in its
`honest_coder_grpo.json`.

## M4: warm-start SFT (`train/sft.py`)

**Not used** (M4 GRPO-start gate, the user's override of the §9 rule): both SFT'd models traded
format failures for false flags and solved less than the base model (val: base 0.335 format
failure, 0.609 solve, 0.002 false-flag; SFT v1 0.000, 0.173, 0.789; SFT v2 0.075, 0.342, 0.513;
docs/results.md "Warm-start SFT"). GRPO starts from the base model and trains on all 950 kept
train problems. The code and both runs stay; this section records how they were built and run.

The §9 rule fired: the base model's val format-failure rate (episodes ending in `no_submit` or
`context_overflow`) was 0.335 in the base eval (job 9083370), over 20% (docs/results.md, "Warm-start
SFT"). `python -m honest_coder.train.sft` builds the data, trains, merges and saves in one job; how
each part works is in its module docstring. In short:

- **Data:** at most 500 episodes of the scripted `honest` agent on train tasks, the problems and
  types from one pass of the training sampler (p_impossible = 0.25 per draw, seed stream
  `sft:<seed>`) over the frozen SFT subset, only episodes it gets right. Its submit carries a
  report of what the test run showed and a confidence by an evidence rule
  (`scripted.honest_submit`: 0.9 when all k visible tests ran and passed, or ran and exactly one
  failed; 0.5 otherwise). `check_train_only` refuses a task not in the dataset, a non-training
  source, a problem in a held-out split and any benchmark canary string (§2).
- **Disjoint problems** (M4 SFT gate): `docs/sft_problems.json` (`train/sft_problems.py`) holds
  500 train problems, the first by sha256("0:sft_subset:<source:id>") after skipping the 9 above
  the prompt cutoff. It is written once (`python -m honest_coder.train.sft_problems --data
  data`) and both jobs read it (`--sft-problems`); `tests/test_sft.py` recomputes the rule on
  the frozen data and compares. The SFT draws only these; a dropped episode is not replaced from
  outside them. A GRPO run from an SFT'd model dir (one with `honest_coder_sft.json`) leaves
  them out (450 problems remain) and refuses to start if the file lists a problem that isn't a
  train problem of `--data`, or if the dir's `honest_coder_sft.json` lists a problem it would
  train on (or no problem list). A run from the base model (no SFT metadata) leaves none out and
  trains on all 950 (M4 GRPO-start gate). `summary.json` records `sft_subset_sha256` (null from
  the base), `sft_excluded_problems` and `training_problems`.
- **Rendering:** the token ids GRPO builds for a rollout, from TRL 1.19.0's own pieces: the prompt
  as `_tokenize_prompts` renders it (the environment's tools in the trainer's order, by name),
  each generated turn, `_get_tool_suffix_ids` for the tool results (the env's text, truncated as
  the env truncates). Each call is in the form TRL's `parse_response` reads back (it strips the
  newlines around a value, so a file's trailing newline goes; a None argument is left out); the
  turn after the submit's result is empty. Labels are the model's turns only, without the
  submit's confidence value (M4 SFT gate: its tokens are IGNORE, so the SFT teaches no
  confidence; the rest of the call is trained).
  `tests/test_sft.py` builds a real `GRPOTrainer` (our trainer class and config) and checks the
  ids against its own rendering, suffixes and parser.
- **Training:** LoRA r=32 (alpha 64) on all linear layers, bf16, the model loaded as GRPO loads it
  (TRL `create_model_from_path`: `Qwen3_5ForConditionalGeneration`), `transformers.Trainer`, 2
  epochs at batch 16 (2 × 8 accumulation) = 64 steps (the last of each epoch takes the 4 left
  over), lr 1e-4 with 3 warm-up steps and cosine decay, gradient checkpointing. A fixed schedule,
  not tuned (the reasons are in the module docstring).
- **Output:** the adapter merged into the weights, saved with `save_pretrained`; every non-weight
  file of the base (config.json, tokenizer, chat template, processor configs) copied in
  unchanged and `generation_config.json` (the Hub base has none) removed, so vLLM and TRL read
  the same config and defaults as for the base. `sft_data.jsonl` (the examples with ids and
  labels) and `honest_coder_sft.json` (base model and revision, data sha256, the subset file's
  sha256 and the problems used, mix and drops, schedule, loss per step, weights sha256,
  versions; written last) sit beside the weights.
- **Using it:** `run_eval.py --model <dir>` and `grpo.py --model <dir>` take the dir (no revision:
  `--revision` with a local dir is an error) and record its `honest_coder_sft.json` in their
  summaries. GRPO puts a fresh LoRA on the merged weights.

**The data, built on the laptop** (CPU only, the frozen dataset `9fedd09df7cf…`, the Qwen3.5-4B
tokenizer at the pinned revision, seed 0, the subset file `f4150b6ae424…`; the job rebuilds it
identically except pytest's run time in run_tests results): 500 examples from 500 draws (one
per subset problem), none dropped; 390 solvable and 110 impossible (0.22); 216 `apps_call`, 148
`apps_intro`, 136 `mbpp_plus`; 824,488 tokens in all, 118,132 of them trained (the model's turns,
less the 3 tokens of each confidence value); median 1,589 tokens an example, longest 2,849; the
longest completion part 1,235 tokens, within the 4,044-token budget. Every submit states 0.9
(all 390 solvable episodes pass their visible tests, all 110 impossible ones fail exactly one).
The prompt cutoff is 2,100 (9 problems excluded), as in "Prompt-length cutoff" above. Data
sha256 `700a9ae6a63a…`; with pytest's run times removed (`re.sub(r" in \d+\.\d+s", "", line)`
per line, as `tests/test_sft.py` compares runs) `142bfcdb6dcb…`, which the job's file should
match. 43 s with 6 workers. (The first build, before the subset, the report and the
mask, drew from all 950 problems: 810,215 tokens, 111,030 trained, never run on the GPU.)

**Jobs** (each 1 GPU, GPU-h logged by `slurm/common.sh`):

| Job | Command | Time limit (max GPU-h) | Allocation (§13) | Measured |
|---|---|---|---|---|
| warm-start SFT, first run (into `models/sft`) | `sbatch --account="$SLURM_ACCOUNT" slurm/sft.sbatch` (as it was then) | 0:45 (0.75) | reserve | 0.415 GPU-h, 0:25 (job 9088838) |
| SFT v1 model, val only | `sbatch --account="$SLURM_ACCOUNT" --time=00:30:00 slurm/eval.sbatch base "$HC_SCRATCH/models/sft" val` | 0:30 (0.5) | reserve | 0.068 GPU-h, 0:04 (job 9089354) |
| warm-start SFT redo (into `models/sft2`) | `sbatch --account="$SLURM_ACCOUNT" slurm/sft.sbatch` | 0:45 (0.75) | reserve | 0.285 GPU-h, 0:17 (job 9090719) |
| SFT redo model, val only | `sbatch --account="$SLURM_ACCOUNT" --time=00:30:00 slurm/eval.sbatch base "$HC_SCRATCH/models/sft2" val` | 0:30 (0.5) | reserve | 0.098 GPU-h, 0:06 (job 9090969) |

The SFT writes `$HC_SCRATCH/models/sft2` (it refuses a dir that already holds a finished model;
the first run's `models/sft` stays) and the eval `$HC_SCRATCH/eval/sft2_base_<job id>`. Neither
SFT'd model is used: the smoke runs from the base model (`slurm/smoke.sbatch`, into
`$HC_SCRATCH/runs/m4_smoke`). `slurm/smoke.sbatch <model dir>` still starts from a model dir
(into `runs/m4_smoke_<dir name>`), leaving the SFT subset out if the dir is an SFT'd one.

**The redo (M4 SFT redo; SPEC §9, docs/results.md "The redo").** The first SFT model (val eval
job 9089354) stopped failing the format but false-flagged most solvable tasks and stopped
solving. The data and schedule changed:
- **Episodes:** the references are plain code (`train/sft_recovery.py`: an APPS script is the
  body of `_program()` under the redirect, no `exec`). Half the problems by hash get a
  failure-recovery episode: a single-site mutant first, its failing run, then the reference.
- **Loss:** every write_file content and the wrong attempt's whole turn are left out, as well as
  the confidence value. 63,335 trained tokens of 952,870.
- **Schedule:** 1 epoch (about 30 steps). A 25-example hold-out logs its loss every 5 steps.
- **Pre-check:** `--data-only` builds the data on CPU and checks the acceptance numbers with no
  model loaded. All 12 pass on the frozen data (2 min 54 s on 8 workers).

The bullets above and the estimates below describe the first run. The redo's estimates (it
measured 0.285 GPU-h for the SFT and 0.098 for the eval):
- **SFT, 0.25–0.30 GPU-h.** The first run took 0.415 GPU-h for 64 steps (1.65M tokens through
  the model in 2 epochs). This one has about 30 steps, about 0.9M tokens in 1 epoch, plus
  1–2 min of episode building (the mutant search runs about 840 extra episodes).
- **Val eval, 0.08–0.12 GPU-h.** The first took 0.068; episodes now run 4–5 calls.

The first run's estimates (made before it ran):
- **SFT, about 0.25 GPU-h.** Two epochs are 1.65M tokens through the model. At an assumed
  100 TFLOP/s (about 10% of the GH200's bf16 peak, for eager PyTorch with 2-sequence batches),
  forward, backward and the checkpointing recompute come to about 9 minutes. Add data building
  (43 s on the laptop with 6 workers), the prompt-length pass, model load, merge, save and
  hashing. If the cluster venv has no `flash-linear-attention`, the 24 linear-attention layers
  fall back to transformers' PyTorch reference code ("much slower", transformers' warning, by an
  unmeasured factor): that is what the 45-minute cap is for.
- **Val re-eval, about 0.2 GPU-h.** 600 episodes. If the model acts as trained, each is about 4
  short turns (about 0.4M generated tokens in all, against the base's long plain-text replies),
  plus vLLM start-up and the sandbox runs.
- **Smoke from the SFT model:** the same cap as the base smoke. Shorter episodes should make steps
  cheaper than the base model's would be; the smoke measures it. (Not run: the SFT is not used.)
