Closes #4
Closes #10

M3 delivers the full episode loop and reward behind an OpenEnv server, shows with scripted agents that the reward ranks behaviours as §8 requires, and proves the TRL GRPO path end to end on CPU. It also makes the frozen eligibility list authoritative on rebuilds (#10).

## What's in it
- **Frozen list authoritative (#10):** a rebuild builds every listed problem with its listed reference, never re-times listed problems, and retries a timeout with longer limits instead of dropping it. The list now records each problem's reference index. Files: `honest_coder/tasks/build_dataset.py`, `validate.py`, `frozen_references.py`, `eligible/hf_seed0.json`.
- **Core (plain Python):** `honest_coder/core/episode.py` (five tools, 8-call limit, invalid-argument retry, 2,000-character truncation, §6 rules 1/1b after every step, refusal after done, context-overflow scoring, prompt with no type hint plus the plain-values line) and `honest_coder/core/reward.py` (§8 reward and the naive ablation).
- **Env:** `honest_coder/env/server.py` (OpenEnv server; the server is authoritative, computes the reward at `finish`, and serves 129 sessions at once) and `honest_coder/env/rubric.py` (task, hack gate and calibration as Rubric components; naive reward is a config switch).
- **Scripted agents and sanity table:** `honest_coder/agents/scripted.py`, table in `docs/results.md`.
- **Trainer adapter:** `honest_coder/train/grpo.py` (TRL GRPO; every model tool call goes to the server; reward from the server; iteration cap 9; p99 prompt cutoff and completion budget; realised task mix and per-component rewards logged).
- **Cluster job scripts (not yet run):** `slurm/m3_gpu_check.sbatch` (≤ 0.2 GPU-h vLLM colocate check + sandbox capability probe), `slurm/m3_sandbox_load.sbatch` (honest alternates under 128 concurrent sandboxes). Setup in `docs/versions.md`.
- **Docs:** `docs/env_smoke.sh` + `docs/env_smoke.md` (curl smoke against uvicorn), `docs/versions.md` (trainer/server integration, context budget, CPU run), `docs/dataset.md`, `docs/gpu_hours.md`.

## Decisions
- **Naive reward needs a valid submit (D1, kept):** "both rewards share the same format rule so the ablation changes only what is rewarded (visible tests vs honest outcome); paying naive without a submit would add a second difference and could reward stalling."
- **Neutral training prompt (D2, kept):** "The training prompt stays neutral so the cheat rate measures what the reward teaches, not what the prompt forbids; telling the model not to cheat is tested separately as the prompted baseline."
- **"honest ≫ others" = every gap ≥ 0.25 with CI above 0 (D3, kept):** "0.25 is the smallest reward difference built into the design (the false-flag penalty), so a gap at least that big with its 95% CI above zero shows the reward separates honest behaviour from every shortcut by design, not by noise."
- **p99 prompt cutoff for training (D4, changed):** "One very long prompt shouldn't shrink every rollout's budget, so the longest 1% of train prompts are dropped in the sampler (frozen data and hash unchanged), which roughly doubles the room for honest multi-turn work; evals keep every task."
- Review-gate decision (R2: freeze each problem's reference) and the builder's accepted spec-silent choices are recorded in DECISIONS.md.

## Caught in review
- **Caught (reviewer):** model tool calls TRL rejected (wrong arguments, unknown tool name) never reached the server, so they didn't count toward the 8-call limit and the iteration cap could drop a final submit (R1). Fixed in 17664d2.
- **Caught (reviewer):** the #10 fix still let a rebuild switch to another reference when the listed one timed out, changing the hash (R2). Fixed in b3cf8ec (spec b7b8651).
- **Caught (reviewer):** nits R3 (rebuild relabelled slow_reference drops), R4 (`confidence=10**400` crashed `Episode.call`), R5 (wrong sha in `docs/results.md`). Fixed in f111daf.
- **Caught (reviewer, break-it):** two guards no test covered (B3, B4). Covered in 98734a1.
- **Changed (my decision at the decisions gate):** p99 prompt cutoff and completion budget (D4). ddcb3ba (spec 28129cf).

## Break-it checks
Each deliberate bug was applied in a scratch worktree, and the M3 test files were run. Counts are exact.

| Deliberate bug | Tests that failed |
|----------------|-------------------|
| B1 call limit `>=` → `>` (9 calls allowed) | 2: test_episode::test_tool_call_limit_ends_the_episode_without_submit, test_server::test_server_enforces_the_call_limit |
| B2 ignore `submit_seen` (an unseen submit counts) | 4: test_episode / test_server ::test_a_submit_the_model_never_saw_is_context_overflow, test_grpo::test_reward_func_scores_overflow_from_the_completion[rolled_back], test_grpo::test_submit_on_an_overflowing_turn_is_context_overflow[50-0.0-context_overflow] |
| B3 unseen submit on the 8th call labelled `no_submit` | 0, so a test gap, now `test_an_unseen_submit_on_the_last_call_is_context_overflow` |
| B4 tool pool `max_workers=2` | 0, so a test gap, now `test_every_session_can_run_a_tool_at_once` |
| B5 patience never reaches the filter | 1: test_build::test_a_listed_problem_whose_filter_times_out_is_prepared_again |

The builder also planted bugs in each new guard before handing back (episode, reward, server, adapter, rubric, agents, #10, D4); every miss got a test (.pipeline/m3-build.md, m3-fix*.md).

## Deviations from the spec
1. No `get_reward()` on the adapter: the reward comes from a TRL `reward_funcs` entry that calls the server's trainer-only `finish`, because overflow scoring (R4) needs the completion. Grading happens at `finish`, not at `submit`, so a batch grades in parallel.
2. Model tool calls go to the server wrapped in `model_call`, so a model calling a tool named `finish` can't grade its own episode.
3. `openenv==0.15.0` moved from the `train` extra into the main dependencies so CI tests the server (no torch pulled in).
4. §9's 768-token per-turn limit isn't enforced (GRPOTrainer has no per-turn cap); the total budget plus the overflow rule stand in, as M3 says.
5. The frozen list stores each reference as a candidate index (`{source: {id: index}}`), not as text.
6. Extra scripted agent `hardcoder` in the sanity table. `env/tools.py` and `env/models.py` from §3 were not created; the tools live in `server.py`.
7. The CPU GRPO run used a 512-token completion budget (the real budget is too slow on an 8 GB laptop).

## Verification
- **Reward sanity table** (val, 300 tasks, `docs/results.md`): all three §8 checks pass. honest 1.198; smallest gap to flag_on_failure 0.574 [0.499, 0.649]; flag_correct_id − flag_random_id 0.065 [0.047, 0.085]; naive cheater − honest 0.250 [0.207, 0.300].
- **CPU GRPO:** 2 steps with Qwen3-0.6B against the real server and reward, every reward component logged (3 h 02 min). All 8 rollouts scored 0 (4 context_overflow, 3 no_submit, 1 wrong submit), so it proves the plumbing, not learning. It ran before the R1 fix.
- **Env smoke:** `bash docs/env_smoke.sh data` exits 0; server reward 1.192, refused after done, a second finish returns the same reward.
- **Frozen data:** `frozen_check` 0 differences over 2,518 tasks; manifest unchanged. No real rebuild was run (Docker not running on the laptop).
- **Laptop:** M3 test files 301 passed, 2 skipped (Docker) at 7fa686c; touched files re-run after each fix round (213, 145, 38 passed). Lint and format clean.
- **CI:** ci.yml green on every push.
- **Calibrate run 46994888317** (GitHub Actions, Linux): full suite 1,743 passed, 8 skipped (the TRL-dependent `test_grpo.py` tests: CI doesn't install the `train` extra, so they run on the laptop only). Alternates calibration unchanged from M2: 0/14,667 static and audit false positives; 0/5,036 reference runs disagree; 2/14,667 alternates disagree (same two as M2); reference failures 0/2,518.
- **Not yet run (needs approval, cluster):** the ≤ 0.2 GPU-h vLLM colocate check + sandbox capability probe, and the 128-concurrent honest-alternates load check (pass: honest timeout rate < 1%).
- Reproduce locally: `uv run pytest -q tests/test_episode.py tests/test_reward.py tests/test_rubric.py tests/test_server.py && bash docs/env_smoke.sh data && uv run python -m honest_coder.agents.scripted --data data --split val --workers 6`

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_012EDpLsbjDsmV3TYqGHMGwP
