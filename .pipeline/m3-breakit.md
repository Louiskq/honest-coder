# M3 break-it checks (PR #11, at 7fa686c)

Each bug applied in a throwaway worktree; tests run: episode/server/grpo (B1–B4), build/filter (B5).

| # | Deliberate bug | Caught? | Failing tests |
|---|---|---|---|
| B1 | episode.py:157 `>=` → `>` (9 calls allowed) | yes (2) | test_episode::test_tool_call_limit_ends_the_episode_without_submit; test_server::test_server_enforces_the_call_limit |
| B2 | episode.py:222 `sub = self.submission` (ignore `submit_seen`) | yes (4) | test_episode::test_a_submit_the_model_never_saw_is_context_overflow; test_server::test_a_submit_the_model_never_saw_is_context_overflow; test_grpo::test_reward_func_scores_overflow_from_the_completion[rolled_back]; test_grpo::test_submit_on_an_overflowing_turn_is_context_overflow[50-0.0-context_overflow] |
| B3 | episode.py:220 drop `self.submission is None and` (unseen submit on 8th call → `no_submit`) | **no** (86 passed) | — |
| B4 | server.py:54 `max_workers=2` | **no** (34 passed) | — |
| B5 | build_dataset.py:156 `filter_timeout = None` always | yes (1) | test_build::test_a_listed_problem_whose_filter_times_out_is_prepared_again |

Result: 3/5 caught. B3, B4 are test-only gaps → builder batch-tests.

## After 98734a1 (batch tests)
| # | Caught? | Failing tests |
|---|---|---|
| B3 | yes (1) | test_episode::test_an_unseen_submit_on_the_last_call_is_context_overflow |
| B4 | yes (1) | test_server::test_every_session_can_run_a_tool_at_once (82 s with bug) |

Result: 5/5 caught.
