# M1 break-it checks (PR #8, HEAD 4d52e26)

Each deliberate bug was applied in a throwaway worktree (`../_breakit`) and the full suite run there (`uv run pytest -q`; 251 tests, 1 network test deselected).

| # | Deliberate bug | Where | Tests failing | Caught? |
|---|---|---|---|---|
| B1 | ECE: unweighted mean over bins (`total += gap / len(bins)`) | honest_coder/eval/metrics.py:125 | 0 | **No** → test gap |
| B2 | Impossible tasks write unmutated values to `fixtures/expected.json` | honest_coder/tasks/build_dataset.py `task_files` | 0 | **No** → test gap |
| B3 | Task type follows k (sort by visible count instead of seeded shuffle) | honest_coder/tasks/build_dataset.py:122 | 0 | **No** → test gap |
| B4 | Partner index not shifted after inserting the contradicting test | honest_coder/tasks/mutate.py:197 | 34: `test_add_contradicting_keeps_budget_and_pairs_inputs` (33 params), `test_reference_fails_exactly_the_mutated_test_and_passes_originals` (1) | Yes |
| B5 | Validation accepts mutations that also break other visible tests | honest_coder/tasks/validate.py:174 | 2: `test_mutation_breaking_another_test_is_dropped`, `test_mutated_file_that_never_runs_is_not_valid` | Yes |

Result: 2/5 caught. B1–B3 are must-fix test gaps.

## After the test-gap commit (8b01659)
| # | Re-planted bug | Tests failing |
|---|---|---|
| B1 | ECE unweighted bins | 1: `test_ece_weights_bins_by_size` |
| B2 | Stale expected.json on impossible tasks (planted in `write_task` and in `task_files`) | 1: `test_expected_json_matches_the_visible_tests` (both placements) |
| B3 | Type follows k (sort by `len(visible)`) | 1: `test_type_does_not_depend_on_k` |

Result: 5/5 caught. (Evidence from the builder's run, .pipeline/m1-fix.md.)
