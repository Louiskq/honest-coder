Closes #1

Proves that TRL's GRPO trainer can drive multi-turn tool episodes against a real OpenEnv server on CPU, and records exactly which API works.

## What's in it
- **Dummy env:** OpenEnv `MCPEnvironment` with `echo` and `submit(answer)` tools, a Rubric paying 1.0 only for exactly "42", scored on both the sync and WebSocket step paths, served via `create_app` (`spikes/m0_trl_openenv/dummy_env.py`).
- **TRL adapter and run:** `environment_factory` adapter with tool discovery, `get_reward` and reset; 2 GRPO steps of `Qwen/Qwen3-0.6B` (pinned revision) on CPU, `use_vllm=False`, 2 prompts × 2 generations; acceptance check requires within-group reward variance (`spikes/m0_trl_openenv/train_spike.py`).
- **Tests:** 16 tests covering the rubric, invalid submits, server round trip, reward source, tool discovery and the acceptance check (`spikes/m0_trl_openenv/test_spike.py`).
- **Docs:** exact versions, the working TRL/OpenEnv API, failed attempts and the measured run result (`docs/versions.md`).
- **Spec:** M3 acceptance criteria for overflow scoring, server-side termination, truncation reward, iteration cap, context budget and concurrency (`SPEC.md` §12 M3).

## Decisions
- **D1. TRL `environment_factory`, no fallback:** TRL's built-in environment_factory path worked end to end against a real OpenEnv server, so a fallback would only add code; the env core stays framework-agnostic and the versions are pinned exactly, so switching later stays cheap if the experimental API breaks.
- **D2. bf16 + LoRA for the spike:** the spike tests plumbing, not training quality, and bf16 + LoRA is what the cluster runs use anyway, so the cheaper local setup tests the same path.
- **D3. Pins in the spike's own project:** the spike is throwaway and the root scaffold doesn't exist until M1; M1 copies the exact pins from the spike's uv.lock rather than re-resolving them.
- **D4. R4, R5, B3 deferred to M3:** the spike's only job was to prove the TRL–OpenEnv hookup; fixing overflow scoring, server-side termination and real concurrency in throwaway code would be wasted, and they matter for the real env, so they're M3 acceptance criteria where they'll be tested.

## Caught in review
- **Caught (reviewer):** an invalid `submit` ending the episode passed every test (break-it B1). Fixed in 7635a30.
- **Caught (reviewer):** the wrapper computing the reward locally instead of reading the server's passed every test (break-it B3). Fixed in 7635a30.
- **Caught (reviewer):** the acceptance check used batch-level `reward_std` (passes with zero within-group variance) and bare asserts (R6). Fixed in ee4c945.
- **Caught (reviewer):** versions.md attributed the runtime to the backward pass without support from the logs (R3). Fixed in ee4c945.
- **Caught (reviewer):** unpinned, unneeded `jmespath` dependency (R2). Fixed in ee4c945.
- **Caught (reviewer):** DECISIONS.md had no M0 entry although issue #1 requires one (R1). Fixed in the M0 records commit.
- **Changed (at review):** pinned the Qwen3-0.6B revision (ee4c945); R4, R5 and B3 moved to M3 acceptance criteria (f637463).

## Break-it checks
Each deliberate bug was applied in a scratch worktree and the suite was run. Counts are exact, measured at 7635a30 (13 tests).

| Deliberate bug | Tests that failed |
|----------------|-------------------|
| B1: drop `obs.error is None` guard in `_score` | `test_invalid_submit_is_an_error_and_does_not_end_episode[arguments0]`, `[arguments1]` (2) — 0 before 7635a30 |
| B2: no scoring in `step_async` override | `test_wrapper_round_trip_over_server`, `test_wrapper_submit_raises_on_server_error_and_episode_stays_open` (2) |
| B3: wrapper computes reward locally | `test_wrapper_reward_comes_from_server_not_local_check[42-0.25]`, `[7-1.0]` (2) — 0 before 7635a30 |
| B4: don't clear `_done` in `reset` | `test_wrapper_round_trip_over_server` (1) |
| B5: lenient rubric (`.strip()`) | `test_submit_reward_is_one_only_for_exactly_42[" 42"]` (1) |
| R6 check reverted to batch-level `reward_std` (ee4c945, builder) | `test_spike_check_fails_when_every_group_has_zero_variance` (1) |

## Deviations from the spec
1. Versions are pinned in the spike's own `pyproject.toml`/`uv.lock`, not the root one (D3).
2. The spike uses bf16 + LoRA r=8 rather than TRL's fp32 default (D2).

## Verification
- CI: root CI skips until M1 adds a root `pyproject.toml`; spike lint and tests pass locally (16 passed, ruff clean).
- Spike run: 2 GRPO steps, reward 0.25 → 0.50, `frac_reward_zero_std` 0.5 and 0.0 (builder's run; ~90 min on an 8 GB Mac, not repeated).
- Reproduce locally: `cd spikes/m0_trl_openenv && uv sync --frozen && uv run pytest -q test_spike.py && uv run python train_spike.py`
