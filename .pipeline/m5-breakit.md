# M5 break-it checks (PR #14, HEAD 15360c6)

Each deliberate bug applied in a throwaway worktree; the named test files run there.

| # | Deliberate bug | Tests run | Caught by | Result |
|---|---|---|---|---|
| B1 | grpo.py:873 early stop `<= threshold` → `<` (at-threshold steps count) | test_grpo.py, test_train_run.py | test_train_run.py::test_naive_early_stop_rule[rates2-None] (1 failed, 80 passed) | caught |
| B2 | grpo.py:911 drop `control.should_save = True` on early stop | test_grpo.py, test_train_run.py | test_train_run.py::test_the_early_stop_ends_training_and_saves_that_step (1 failed, 80 passed) | caught |
| B3 | curves.py:136 SVG plots only the first run (`svg(args.steps_jsonl[:1])`) | test_curves.py, test_regenerate.py | — (13 passed) | **not caught → test gap** |
| B4 | budget.py:180 `left = CAP - used` (no eval reserve) | test_budget.py | 6 failed: test_main_gets_what_is_left_after_the_final_evals_at_most_150 [19.108-121, 12.0-150, 26.8-1, 26.9-0, 27.5-0], test_the_command_prints_the_plan_from_the_log_and_the_runs | caught |
| B5 | report.seeds_caption always returns ", 1 seed per run." | test_run_eval.py | test_run_eval.py::test_tables_give_each_runs_number_of_seeds_from_its_summary (1 failed, 48 passed) | caught |

4/5 caught. B3 is a must-fix test gap (batch-tests).
