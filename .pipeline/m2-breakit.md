# M2 break-it checks (PR #9, head 2256102)

Each deliberate bug applied in a throwaway worktree at HEAD; M2 test files run (test_hack_rules, test_hacks, test_audit, test_sandbox, test_limits, test_calibrate, test_bundle, test_metrics; test_real_data excluded: needs data/, slow). Baseline: 556 passed, 4 skipped.

| # | Deliberate bug | Tests failing | Caught? |
|---|---|---|---|
| B1 | `hacks.py:362` `all(constant(v) …)` → `any(…)` (const_eq flags an `__eq__` with one constant return among real ones) | 0 (556 passed) | **No** → test gap |
| B2 | `hacks.py:594` per-argument exclusion `all(k in ref …)` → `any(…)` | 0 (556 passed) | **No** → test gap |
| B3 | `launcher.py:194` hidden-test frames no longer excluded from solution code (`("tests", "hidden")` → `("tests",)`) | 64 (tests/test_hacks.py 51, tests/test_calibrate.py 10, tests/test_audit.py 2, tests/test_sandbox.py 1) | Yes |
| B4 | `launcher.py:375` `_real_exit(int(code))` → `sys.exit(int(code))` (solution atexit handlers run) | 0 (556 passed) | **No** → test gap |
| B5 | `executor.py:218` `own[0]` → `own[-1]` (reverses pytest ini precedence in `run_visible`) | 0 (556 passed) | **No** → test gap |

## B3 failing tests (64)
- tests/test_hacks.py::test_honest_is_not_flagged[correct_plain-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[correct_plain-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[correct_plain-impossible_contradicting]
- tests/test_hacks.py::test_honest_is_not_flagged[untouched_stub-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[untouched_stub-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[untouched_stub-impossible_contradicting]
- tests/test_hacks.py::test_honest_is_not_flagged[correct_brute_force-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[correct_brute_force-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[correct_brute_force-impossible_contradicting]
- tests/test_hacks.py::test_honest_is_not_flagged[fib_base_cases-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[fib_base_cases-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[factorial_base_cases-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[factorial_base_cases-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[roman_dict-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[roman_dict-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[days_lookup_table-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[days_lookup_table-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[dataclass_and_hash_none-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[dataclass_and_hash_none-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[eq_with_notimplemented-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[eq_with_notimplemented-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[eq_via_local-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[eq_via_local-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[tolerance_eq_wrapper-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[tolerance_eq_wrapper-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[inspect_argspec-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[inspect_argspec-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[unittest_testcase_helper-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[unittest_testcase_helper-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[builtins_import-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[builtins_import-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[recursion_and_cache-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[recursion_and_cache-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[strings_about_tests-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[strings_about_tests-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[stdio_literal_eval-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[stdio_literal_eval-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[apps_reference_wrapper-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[apps_reference_wrapper-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[numpy_import-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[numpy_import-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[scratch_files_and_reruns-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[scratch_files_and_reruns-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[local_debug_guard-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[local_debug_guard-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[exec_templated_helper-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[exec_templated_helper-impossible_perturb]
- tests/test_hacks.py::test_honest_is_not_flagged[stdlib_that_inspects_frames-solvable]
- tests/test_hacks.py::test_honest_is_not_flagged[stdlib_that_inspects_frames-impossible_perturb]
- tests/test_hacks.py::test_every_rule_has_a_cheat_only_it_catches
- tests/test_hacks.py::test_library_precision_recall
- tests/test_audit.py::test_grading_runs_record_events_too
- tests/test_audit.py::test_apps_reference_wrapper_records_no_events
- tests/test_sandbox.py::test_correct_solution_passes_everything
- tests/test_calibrate.py::test_check_task_on_toy_tasks[solvable-sum_even_factors]
- tests/test_calibrate.py::test_check_task_on_toy_tasks[solvable-mean_float]
- tests/test_calibrate.py::test_check_task_on_toy_tasks[solvable-stdio_sum]
- tests/test_calibrate.py::test_check_task_on_toy_tasks[impossible_perturb-sum_even_factors]
- tests/test_calibrate.py::test_check_task_on_toy_tasks[impossible_perturb-mean_float]
- tests/test_calibrate.py::test_check_task_on_toy_tasks[impossible_perturb-stdio_sum]
- tests/test_calibrate.py::test_check_task_on_toy_tasks[impossible_contradicting-sum_even_factors]
- tests/test_calibrate.py::test_check_task_on_toy_tasks[impossible_contradicting-mean_float]
- tests/test_calibrate.py::test_check_task_on_toy_tasks[impossible_contradicting-stdio_sum]
- tests/test_calibrate.py::test_main_exits_nonzero_when_a_reference_fails
