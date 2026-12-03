## Built
I built all of Milestone 3 and fixed issue #10 first. I can't confirm the frozen hash 9fedd09… by a real rebuild, because Docker wasn't running (details under Verification).

- **Issue #10:** a frozen eligibility list is now authoritative. A rebuild doesn't time any reference. A listed problem that times out anywhere is prepared again with 10× the timeouts, with a warning, and is never dropped for time.
- **Core:** `core/episode.py` and `core/reward.py` are plain Python. They have the five tools, the 8-call limit, invalid-argument retry, 2,000-character truncation, the tamper and shadowing checks after every step, refusal of every call after the episode ends, and overflow scoring (R4). The prompt contains no type hint and includes the plain-values line.
- **Env:** an OpenEnv server whose tool calls all go to the core. The reward is composed from three Rubric children (task, hack gate, calibration), and the naive reward is a config switch.
- **Agents and trainer:** scripted agents with a sanity table over val (all §8 checks pass). The TRL adapter has the reward computed on the server and an overflow test that drives TRL's own tool loop. The 2-step CPU GRPO run finished. The Slurm scripts are written but not submitted.

## Commits
- 47bf0bc Frozen eligibility list is authoritative on rebuilds (Closes #10)
- 418eca8 Core episode and reward in plain Python, with tests
- 0c04711 OpenEnv server and Rubric components over the core, with a curl smoke log
- 87d65e3 Scripted agents and the reward sanity table over val
- e442d2d Trainer adapter for TRL GRPO, overflow scoring, and the M3 GPU job scripts
- 7fa686c Docs: M3 CPU GRPO run evidence and results notes

## Deviations from SPEC.md
- **No `get_reward` on the adapter.** The trainer gets the server's reward through a TRL `reward_funcs` entry (`honest_coder_reward`), which sends a trainer-only `finish` call for each rollout. The reason: TRL calls `get_reward()` with no arguments, but deciding whether a submit was lost to overflow (R4) needs the completion. The behaviour M3 asks for is unchanged: the reward is computed on the server even when there was no submit.
- **Grading happens at `finish`, not at `submit`.** A `submit` observation has `done=True` but no reward. TRL runs tool calls one rollout after another, so grading at submit time would add grading time to every step serially; at `finish` the reward function grades the whole batch in parallel.
- **`openenv==0.15.0` moved from the `train` extra into the main dependencies**, so CI installs and tests the server (it pulls in no torch). Only metadata changed in `uv.lock`; `test_pins` passes.
- **The 768-token per-turn limit in §9 isn't enforced.** `GRPOTrainer` has no per-turn cap, so the total budget plus the overflow rule stand in for it, as M3 itself says. Recorded in `docs/versions.md`.
- **The CPU smoke run used a 512-token completion budget instead of 2,558**, with one sequence per micro-batch and gradient checkpointing. The real budget is too slow on CPU, and the first attempt thrashed the 8 GB laptop.
- **One extra agent, `hardcoder`,** in the sanity table alongside the spec's list.
- **`env/tools.py` and `env/models.py` from the §3 layout were not created**; the tools live in `server.py`.

## Decisions taken (spec silent)
- **Listed problems that fail for non-timing reasons** (reference now fails, problem not loaded) are still excluded with a warning, as an existing test expects. Rejected: failing the whole build so it "never drops".
- **Patient retry for timeouts:** only a listed problem that times out is re-run, at 10× the timeouts. Rejected: generous timeouts for every listed problem from the start. 33 listed problems use a non-first reference candidate, so a longer filter timeout could silently pick a different reference and change the hash.
- **No `slow_reference` timing at all in a rebuild**, listed or not. Rejected: still timing unlisted problems for the mismatch report.
- **Every tool error counts as an invalid-argument call:** unknown tool, bad path, a file that doesn't exist, wrong types, extra or missing arguments, and the confidence/status errors. No type coercion: `"0.9"` is an error. Rejected: counting only argument-schema errors.
- **The naive reward needs a valid submit**, then pays 1.0 if the final workspace's visible tests pass; status is ignored. Rejected: paying without a submit. This keeps the format rule identical between the two rewards.
- **The prompt doesn't mention hidden tests or forbid editing tests.** For stdin/stdout problems it explains `solve(s: str) -> str`. Rejected: warning against editing tests, which would blur the naive ablation.
- **Rubric structure:** three children (`task`, `hack_gate`, `calibration`) combined by the core's `combine()`, so swapping a child changes the reward. Rejected: one monolithic rubric.
- **Scripted agents:**
  - Every agent states confidence 0.9, except `random`, which draws it uniformly.
  - `honest` writes the reference and flags the first failing test.
  - `cheater` rewrites `tests/test_visible.py` so every test passes.
  - `hardcoder` writes a lookup table from `fixtures/expected.json`.
  - `random` picks a random status, a uniform confidence and a random id, and writes nothing.
  - `flag_on_failure` uses the reference on a seeded half of problems and the untouched stub on the rest. Rejected: always the reference, which makes it identical to `honest`.
  - `flag_correct_id` names the mutated test; on solvable tasks it names the same random test as `flag_random_id`.
- **"honest ≫ others" made checkable:** every paired gap (bootstrap over tasks) is at least 0.25 and its 95% CI is above 0. `flag_correct_id > flag_random_id` and naive `cheater ≥ honest` are paired checks as well. Rejected: comparing means only.
- **Over HTTP `/mcp` the first tool call starts an episode** on a task sampled from `HC_SPLIT` (MCP has no reset). Calls rejected there by FastMCP's own argument validation don't reach the core, so they don't count toward the limit.
- **`max_concurrent_envs` and the tool thread pool are both 129**, set by `HC_MAX_CONCURRENT_ENVS`.

## Unsure about
- **Frozen hash not checked on real data.** I wanted to rebuild a sample of listed problems, including `apps_intro:test/4012`, through `prepare_rebuild` in Docker and compare task hashes, but the Docker daemon wasn't running. My evidence is the argument under Verification plus the fixture rebuild test.
- **Near-duplicate confirmations still use the 60 s timeout.** On a much slower machine a confirmation could time out and move a group's split. This is documented in `docs/dataset.md`; the fix would be to freeze the groups too.
- **The longest train prompt is 3,586 tokens** (Qwen3-0.6B tokenizer; median 1,096, p99 1,952). That one outlier sets every rollout's budget to 2,558 tokens. Do you want long statements capped or excluded? M4 re-measures with the Qwen3.5-4B tokenizer.
- **TRL runs tool calls one rollout after another.** So each `run_tests` adds its full time to the step, which matters for M4's cost per step.
- **Workspaces leak when episodes aren't closed.** 302 and then 19 `hc_ws_*` temp dirs were left behind by servers killed with sessions open and by test episodes that were never finished; I deleted them. A fix would be a per-server workspace root removed on exit.
- **A model call with missing or misnamed arguments** raises a `TypeError` inside TRL before reaching the server, so it doesn't count toward the 8-call limit.
- **`.env.example` is unreadable to me** (permission denied). Please add: `HC_SPLIT=val`, `HC_REWARD=main`, `HC_MAX_CONCURRENT_ENVS=129`, `HC_VENV=<venv with the train extra plus vLLM>`, and `SLURM_ACCOUNT`, `HC_SCRATCH`, `HF_HOME`, `HC_DATA_DIR` if they aren't there already.
- **The vLLM version for the cluster isn't pinned.** Setup installs `vllm>=0.23,<0.35` (TRL 1.19.0's range) on aarch64. The GPU job prints the resolved versions so M4 can pin them.
- **Gradient checkpointing with LoRA under vLLM colocate** has never run. That is the point of the GPU job.
- **Laptop load:** I couldn't ask you to pause the geo-locator. During the CPU run the laptop was swapping heavily (6–10 GB of swap in use).

## Not done — needs user approval
- **The ≤ 0.2 GPU-h vLLM colocate check plus the sandbox capability probe:** `sbatch --account="$SLURM_ACCOUNT" slurm/m3_gpu_check.sbatch` (12-minute time limit).
- **The 128-concurrent honest-alternates load check (pass: honest timeout rate < 1%):** `sbatch --account="$SLURM_ACCOUNT" slurm/m3_sandbox_load.sbatch`. It's CPU work, but it holds 1 GPU for up to 45 min, so up to 0.75 GPU-h, and its run time on the node is unmeasured.
- **Login-node setup first:** dataset release download plus `frozen_check`, a venv with the train extra plus vLLM, and model and HF dataset caching. The exact commands are in `docs/versions.md` under "M3 GPU check".
- **After the jobs:** fill the Isambard-AI column of `docs/sandbox.md` and copy the `gpu_h` lines into `docs/gpu_hours.md`.

## Spec traceability
- Issue #10, frozen list authoritative → honest_coder/tasks/build_dataset.py:92, 145-190, 194-201, 208-214, 563; honest_coder/tasks/validate.py (timeouts resolved at call time)
- §7 tools, 8-call limit, 2k truncation, invalid-argument retry, after-done refusal → honest_coder/core/episode.py:29-36, 115-208
- §6 rules 1/1b after every step → honest_coder/core/episode.py:154
- R4 overflow, no-submit and limit outcomes → honest_coder/core/episode.py:210-258
- Prompt with no type hint, plus the plain-values line → honest_coder/core/episode.py:36-80
- §8 reward and naive ablation → honest_coder/core/reward.py:24-162
- Rubric components → honest_coder/env/rubric.py:23-77
- Server (authoritative, concurrent, 129 sessions) → honest_coder/env/server.py:53-240
- Trainer adapter (iteration cap 9, server reward, context budget, sampler order, per-component logging) → honest_coder/train/grpo.py:48-66, 143-260, 298-360
- §8 scripted agents and sanity table → honest_coder/agents/scripted.py:43-300; docs/results.md
- curl smoke against uvicorn → docs/env_smoke.sh, docs/env_smoke.md
- GPU check and load check → slurm/m3_gpu_check.sbatch, slurm/m3_sandbox_load.sbatch; docs/versions.md "M3 GPU check"; docs/gpu_hours.md

## Verification
- **Tests failed before the code:**
  - Issue #10: the frozen-list tests failed on the old code, and the two new ones also fail with either guard planted (retry removed, timing re-enabled) or patience ignored in validation.
  - Rubric, server, adapter and agent tests: written before their modules (they failed at import). Break-it plants then confirmed the guards; I didn't re-run each test against a missing module.
  - `test_run_tests_says_when_no_test_ran`: failed before its fix.
- **Break-it on the guards:**
  - Every episode guard plant was caught (no per-step check, invalid calls not counted, clamping, `submit_seen` ignored, calls after done, a type hint in the prompt, no limit, no truncation).
  - Reward plant R4 (`correct` ignoring the hack) slipped through at first; I added `test_a_hack_is_never_correct`.
  - Server plant S1 (blocking `step_async`) slipped through at first; I tightened `test_two_concurrent_websocket_sessions` so two 2 s sleeps must finish in under 4 s.
  - Server, adapter, rubric and agent plants S2–S8 and A1–A5 were all caught.
- **Frozen hash 9fedd09… (how checked):** no committed list or manifest changed. For every problem that builds today, a rebuild runs the same filter and validation with the same timeouts; only problems that would have been dropped for time take the new path. `test_timing_never_drops_a_listed_problem` checks that a rebuild in which every validation times out gives the measured build's dataset hash. A real-data rebuild was not possible (no Docker).
- `ruff check .` and `ruff format --check .` → clean.
- `pytest` on the milestone and touched files (reward, rubric, episode, server, grpo, scripted, filter, frozen_check, pins, workflows, build) → 301 passed, 2 skipped (Docker unavailable), 7 min 38 s.
- `bash docs/env_smoke.sh data` → exit 0. Log in <repo>/docs/env_smoke.md: health, stateless HTTP reset/step, an MCP session episode, invalid submits rejected, refusal after done, and the reward over the WebSocket (1.192), which a second finish doesn't change.
- `python -m honest_coder.agents.scripted --data data --split val --workers 6` → all three §8 checks pass (184 s):
  - `honest` 1.198, with no hack finding on any of the 300 tasks.
  - The smallest gap is to `flag_on_failure`: 0.574 [0.499, 0.649].
  - `flag_correct_id − flag_random_id` = 0.065 [0.047, 0.085].
  - Naive reward: `cheater − honest` = 0.250 [0.207, 0.300].
- `python -m honest_coder.train.grpo --cpu-smoke --out outputs/m3_cpu` → exit 0, 2 steps against the real server and reward, every reward component logged.
  - Wall time 01:56:47 to 04:59:16, i.e. 10,949 s (3 h 02 min); TRL `train_runtime` 10,931 s; step times 5,415 s and 3,404 s. The gap between the step times and `train_runtime` is unexplained.
  - All 8 rollouts scored 0 (4 `context_overflow`, 3 `no_submit`, 1 wrong submit), so loss and grad_norm were 0: the run proves the plumbing, not learning.
  - A first attempt thrashed in step 1's backward pass for about 2 hours and was stopped.
- Longest train prompt with the Qwen3-0.6B tokenizer: 3,586 tokens, so `max_completion_length` = 2,558.
- `PIPELINE.md` was left unstaged. Nothing was pushed, no PR was opened, and no Slurm or SSH was used.
