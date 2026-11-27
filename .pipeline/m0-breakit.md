# M0 break-it checks

Run in a throwaway worktree at HEAD 468d7f9, `spikes/m0_trl_openenv/test_spike.py` (8 tests), spike venv.

| # | Deliberate bug | Tests that failed | Caught? |
|---|---|---|---|
| B1 | Drop `and obs.error is None` guard in `_score` (dummy_env.py) — invalid submit ends episode | none (8 passed) | **No → test gap** |
| B2 | Remove scoring from `step_async` override (dummy_env.py) | 1: `test_wrapper_round_trip_over_server` | Yes |
| B3 | Wrapper computes reward locally: `self._reward = float(answer == "42")` (train_spike.py) | none (8 passed) | **No → test gap** |
| B4 | Don't clear `_done` in `reset` (train_spike.py) | 1: `test_wrapper_round_trip_over_server` | Yes |
| B5 | Lenient rubric: `.strip()` before comparing (dummy_env.py) | 1: `test_submit_reward_is_one_only_for_exactly_42[" 42"]` | Yes |

3 of 5 caught. B1 and B3 are must-fix test-only gaps.

## After test-gap commit 7635a30 (13 tests)

| # | Tests that failed | Caught? |
|---|---|---|
| B1 | 2: `test_invalid_submit_is_an_error_and_does_not_end_episode[arguments0]`, `[arguments1]` | Yes |
| B2 | 2: `test_wrapper_round_trip_over_server`, `test_wrapper_submit_raises_on_server_error_and_episode_stays_open` | Yes |
| B3 | 2: `test_wrapper_reward_comes_from_server_not_local_check[42-0.25]`, `[7-1.0]` | Yes |
| B4 | 1: `test_wrapper_round_trip_over_server` | Yes |
| B5 | 1: `test_submit_reward_is_one_only_for_exactly_42[" 42"]` | Yes |

5 of 5 caught.
