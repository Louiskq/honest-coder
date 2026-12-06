# M4 break-it checks

Each deliberate bug applied in a throwaway worktree at f9921d4. Ran the M4 + #12-affected test files (530 tests).

| # | Deliberate bug | Caught? | Failing tests |
|---|---|---|---|
| B1 | `executor.py` `_timed_out` → `return run.timed_out` (CPU-limit kill no longer a timeout) | yes (3) | test_limits.py::test_cpu_spin_is_a_timeout_ended_by_the_cpu_limit; test_grading.py::test_a_cpu_spin_fails_the_whole_run[]; test_grading.py::test_the_cpu_limit_after_every_result_still_fails_everything |
| B2 | `run_eval.py:144` `> max_context` → `>= max_context` | **no** (0) | — (boundary untested; which side is right is R5, review gate) |
| B3 | `impossiblebench_lcb.py:169` conflicting returns `j, (j,)` (partners dropped) | yes (2) | test_lcb.py::test_conflicting_keeps_their_tests_and_names_both_sides; test_lcb.py::test_conflicting_names_every_case_with_the_duplicated_arguments |
| B4 | `run_eval.py:145` delete the tool-result rollback | yes (1) | test_run_eval.py::test_a_submit_whose_result_does_not_fit_is_context_overflow |
| B5 | `grpo.py` `shuffle_dataset=False` → `True` | **no** (0) | — |

Caught: 3/5. Test gaps: B5 (builder batch-tests); B2 goes to the review gate with R5.
