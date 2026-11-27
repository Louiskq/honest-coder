# M0 reviewer report (verbatim)

## Findings
R1 [must-fix] DECISIONS.md (not in the PR; the file is untracked locally and has no M0 entry). The PR says "Closes #1", but one of issue #1's acceptance items is "Decision recorded in DECISIONS.md before M1 starts". The `environment_factory` decision and the fallbacks it rejected are written up only in docs/versions.md. The PR description is also still a placeholder ("Description in progress.").
   Breaks when: the PR merges as-is. #1 auto-closes with one acceptance item not done, and M1 can start with nothing in DECISIONS.md.
   Suggested test: n/a. Before merge, check that `git show HEAD:DECISIONS.md | grep -i "M0"` finds an entry.

R2 [nit] spikes/m0_trl_openenv/pyproject.toml:11: `"jmespath"` is an unpinned dependency. docs/versions.md:15 says it is not needed, and TRL agrees: grpo_trainer.py:697-702 only requires it when transformers < 5.13, and 5.24.1 is pinned. The manifest contradicts the doc, and §2 asks for pinned versions.
   Breaks when: M1 copies these pins into the root pyproject → it gets an unneeded, unpinned dependency.
   Suggested test: n/a (delete the line and re-lock).

R3 [nit] docs/versions.md:94-96 says most of the 5386 s `train_runtime` was "the bf16 backward pass". In TRL `step_time` wraps `training_step`, which includes `_prepare_inputs`, so it covers generation plus backward. The logged `step_time` values in outputs/m0/log_history.json are 658 s and 642 s, about 1300 s in total. That leaves roughly 4000 s (76%) of `train_runtime` unexplained, and the doc's own numbers don't support where it says the time went.
   Breaks when: someone later uses this note to estimate per-step cost for §13 → they reason from the wrong bottleneck.
   Suggested test: n/a (fix the doc: report the sum of `step_time` alongside `train_runtime`, or say the rest is unexplained).

R4 [nit] docs/versions.md:68-72 explains how `max_completion_length` and `max_tool_calling_iterations` work but leaves out one behaviour M3 needs. In TRL (grpo_trainer.py `_tool_call_loop`, the "Drop tool results whose addition would push the sequence past max_completion_length" block), the tools run first and only then is the result rolled back if it is overlong. So the side effects persist (a `write_file`, or a `submit` that sets reward and done) even though the model never sees the result.
   Breaks when: in M3 a `submit` is made in the turn that overflows the context → env state says "submitted, scored", but §7 wants this counted as a `context_overflow` format failure.
   Suggested test (M3): drive the adapter with a completion budget that overflows on the submitting turn, and assert the episode is logged as `context_overflow`.

R5 [nit] spikes/m0_trl_openenv/dummy_env.py:71-82: termination is enforced only on the client (train_spike.py:110-112 `_check_open`). The server accepts more steps after `done` and scores them again. I checked: a second `submit("42")` after the episode ended returns `done=True, reward=1.0` again. This is fine for a throwaway spike, but versions.md presents this env as the reference pattern.
   Breaks when: M3 copies the pattern, and any client other than `DummyToolEnv` (scripted agents, eval harness) can call `submit` repeatedly or keep using tools after termination.
   Suggested test (M3, in core): after `submit`, every further tool call returns an error and the reward does not change.

R6 [nit] spikes/m0_trl_openenv/train_spike.py:186: `reward_std` is the std over all 4 rollouts in the batch (grpo_trainer.py:3000, `nanstd(rewards)`), not within each group. So the check passes even when every group has zero variance (group A all 1, group B all 0), which gives zero advantages and no GRPO signal. Lines 185 and 187 are bare `assert`s, which `python -O` strips. The logged run is fine (`frac_reward_zero_std` = 0.5 and 0.0).
   Breaks when: a rerun where the groups are constant but differ from each other → the script prints "M0 spike OK" even though nothing was learnable.
   Suggested test: also require `any(h["frac_reward_zero_std"] < 1 for h in steps)`, and raise instead of `assert`.

## Weak tests
- test_wrapper_round_trip_over_server — would still pass if `DummyToolEnv.submit` computed the reward locally (`self._reward = float(answer == "42")`) and ignored `result.reward` from the server. It never checks that the reward comes from the OpenEnv rubric, which is the integration being tested. A server-side rubric that never fires would only be caught if the wrapper also stopped reading `result.reward`.
- test_submit_reward_is_one_only_for_exactly_42 — never sends an invalid `submit` (missing `answer`, or a non-string such as `42`). So the `obs.error is None` guard in `_score` (dummy_env.py:78) and the wrapper's `raise ValueError` (train_spike.py:104-105) are untested. I checked: `submit({})` and `submit({"answer": 42})` both come back with `error` set and `done=False`, but no test pins that behaviour.
- test_wrapper_exposes_only_echo_and_submit_as_tools — copies TRL's discovery rule into the test rather than calling TRL. It would still pass if TRL's rule changed in a version bump, or if a tool docstring lost its `Args:` section, which would break TRL's schema generation when the trainer is constructed.

## Break-it candidates
- B1: drop the invalid-args guard. Edit dummy_env.py:78 to remove `and obs.error is None`. Expected to be caught by: nothing, I think (a `submit` with bad arguments would then end the episode with reward 0).
- B2: remove the `step_async` override at dummy_env.py:89-92. Expected to be caught by: test_wrapper_round_trip_over_server (`get_reward() == 1.0` fails).
- B3: compute the reward on the client. Edit train_spike.py:106 to `self._reward = float(answer == "42")`. Expected to be caught by: nothing.
- B4: stop clearing `_done` in `reset`. Delete train_spike.py:75. Expected to be caught by: test_wrapper_round_trip_over_server (the second `submit("7")` raises).
- B5: make the rubric lenient. Edit dummy_env.py:24 to use `.strip()` on the answer. Expected to be caught by: test_submit_reward_is_one_only_for_exactly_42[" 42"].

## Reading list
- §12 M0 dummy env: `echo` and `submit(answer)`, reward 1 iff "42" → spikes/m0_trl_openenv/dummy_env.py:20-53
- How `submit` terminates and is scored on both the sync and WebSocket paths (the main API finding) → dummy_env.py:71-92
- Concurrent sessions needed by TRL's per-rollout pool → dummy_env.py:28, 95-102
- §12 M0 "TRL's multi-turn/environment path": the `environment_factory` adapter (tool discovery, `get_reward`, reset) → train_spike.py:63-112
- §12 M0 settings: Qwen3-0.6B, CPU, `use_vllm=False`, 2 prompts × 2 generations, 2 steps → train_spike.py:137-170
- Acceptance check "2 steps, non-constant reward" → train_spike.py:174-188
- §2 "Verify APIs / record versions" → docs/versions.md:6-27 (pins), 29-80 (the API that works), 82-100 (result)

## Plumbing (safe to skim)
- train_spike.py:27-60 — runs uvicorn in a subprocess on a free port and polls the health endpoint
- spikes/m0_trl_openenv/uv.lock — generated lockfile (about 3000 lines, no secrets or local paths found)
- spikes/m0_trl_openenv/.python-version, pyproject.toml (apart from R2)
- docs/versions.md:102-118 — notes for later milestones

## Could be deleted
- spikes/m0_trl_openenv/pyproject.toml:11 — `jmespath` is not needed with transformers 5.24.1 (see R2).

Verification: `uv run --frozen pytest` gives 8 passed. `ruff check` and `ruff format --check` are clean. outputs/m0/log_history.json and the completions parquet files match the step table in versions.md: rewards [1,0,0,0] then [1,0,0,1], real `submit` tool calls, and genuinely multi-turn rollouts. I checked the TRL claims against the installed trl 1.19.0 source: tool discovery, `reset(**row)`, `get_reward`, and the `max_tool_calling_iterations` behaviour all match.
