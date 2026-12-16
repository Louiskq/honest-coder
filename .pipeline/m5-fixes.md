# M5 review fixes — builder summary (verbatim)

## Built
I made four fix commits (R1 to R4) and one batch-tests commit (B3). Each new test was run on the old code first and failed there. R1: the budget now keeps only the unspent part of the 3 GPU-h eval allocation. On the committed log as it stood at the gate it plans 106 steps, which is what `main` ran; the old code gave 101. R2: `regenerate --check` now compares `docs/m5/curves.svg` instead of rewriting it, so pytest no longer changes committed files. R3: `run_eval` records a local model by its dir name in `meta.policy`, and the hand redaction of the three copied M5 summaries is now stated in the docs. R4: the M5 "What ran" table is now a generated block from a new small command, `honest_coder/train/jobs.py`. The two wrong claims are fixed, and every number left in the M5 prose was checked against a generated block.

## Commits
- 12ebc14 Fix: budget keeps only the unspent part of the eval allocation for `main` (Test: `test_main_at_the_m5_gate_is_106_on_the_committed_log`)
- 0213407 Fix: regenerate --check compares the curves SVG instead of rewriting it (Test: `test_check_fails_on_a_stale_plot_and_leaves_it`)
- f85b59e Fix: run_eval records a local model by its dir name, not its absolute path (Test: `test_a_local_model_is_recorded_by_its_dir_name_not_its_path`)
- 49f063b Fix: M5 "What ran" is a generated block; wrong hand-typed M5 claims corrected (Test: `test_each_m5_job_is_its_log_line_with_its_runs_steps_or_its_evals_model`)
- f46ed4e Test: cover gaps found by break-it checks (B3 → `test_the_command_plots_every_run_it_is_given`)

## Deviations from SPEC.md
- **R4, gate plan added to the block.** The new "What ran" block also prints `train.budget`'s plan for `main` as at its gate: the 14 log lines before `train_main_seed0`, plus the M4 smoke, at the slower `naive` run's step cost. This puts 19.955, 2.627 and 106 in a generated block instead of in prose.
- **R4, the plan shows a time limit and `sbatch` line.** It shows `08:30:00` and an `sbatch` line, which is what the fixed script prints for 106 steps. I added a sentence saying this is not a record of the limit `main` was actually submitted with; I don't know that limit.
- **R4, two prose figures no block shows:**
  - "at most 0.08 and 0.12 on any one step" is now "at most 0.024 and 0.022 averaged over any 10 steps", taken from the curves table.
  - "Training-log ECE rose over the run (0.08 → 0.13, first vs last 10 steps)" is dropped. I checked it on the logs and it is correct, but no generated block shows it. Restoring it would mean extending `curves`; that's the user's call.
- **R2, changed check-mode behaviour.** Under `--check`, any command that exits nonzero now fails the check (exit 1, with a message) instead of stopping with a SystemExit. Outside `--check` it is still an error. `regenerate` passes `check=True` only to modules whose `main` takes a `check` parameter; today that is only `curves`.
- **Refactor.** I added `budget.plan_from(jobs, paths)`, used by both `budget --main-steps` and `jobs`, so the eval-spend logic lives in one place.

## Unsure about
- **Commit references in docs.** The orchestrator asked for "fixed in <this commit>", but a commit can't contain its own hash. The R1 and R3 doc text names those commits by subject instead (and R1 also cites its test).
- **"101" stays in the prose.** It is the old script's output at the gate, so no generated block can produce it. The R1 test's docstring records it.
- **Numbers left that no M5 block generates:**
  - "231.1 s" now points explicitly to the M4 budget arithmetic above, which is hand-typed (pre-M5).
  - Spec constants: 30%, 3 GPU-h, 12 x 8, 150, 200, 16 x 8.
  - "about a third", which is 1 − 0.665.
  - The commit `b761ea6` is now in the generated Commit column, and the prose no longer types it.
- **`jobs.py` assumes every M5 eval summary has a `git_sha`.** All committed ones do; one without it would crash on `None[:7]`.
- **B3 is also caught by R2's fix.** With the bug planted, `test_the_committed_docs_are_their_commands_output` now fails too, because `--check` compares the SVG. The new CLI test fails on its own as well.
- I disagree with none of R1 to R4.

## Spec traceability
- §13 `main` steps: only the unspent part of the eval allocation is kept → `honest_coder/train/budget.py` (`main_plan`, `plan_from`, `plan_markdown`); `tests/test_budget.py` (parametrised cases with eval spend, CLI test with an eval line, committed-log gate test giving 106)
- §12 M5, no hand-edited numbers, plot checked → `honest_coder/regenerate.py` (`run`/`regenerate` check path); `honest_coder/train/curves.py` (`main(check=)`); `tests/test_regenerate.py::test_check_fails_on_a_stale_plot_and_leaves_it`; `tests/test_curves.py::test_with_check_the_plot_is_compared_not_written`
- No cluster paths in outputs → `honest_coder/eval/run_eval.py` (`"policy": policy_name`); `tests/test_run_eval.py::test_a_local_model_is_recorded_by_its_dir_name_not_its_path`; redaction note in `docs/results.md` under the copy table
- §12 M5 "What ran" generated → `honest_coder/train/jobs.py`; `tests/test_jobs.py` (4 tests); block in `docs/results.md` covered by `test_the_committed_docs_are_their_commands_output`
- §9 curves show every run → `tests/test_curves.py::test_the_command_plots_every_run_it_is_given`

## Verification
- **New tests failed on the old code.** I ran each one before making its fix:
  - R1: TypeError on the new `evals_used` argument; the gate test got 101 and "Kept 3".
  - R2: `regenerate --check` returned 0 and rewrote the stale SVG.
  - R3: `meta.policy` held the absolute tmp path.
  - R4: `tests/test_jobs.py` failed to collect (no module yet).
  - B3: with `svg(args.steps_jsonl[:1])` planted, the new test failed (and so did the committed-docs check), then I restored the file.
- **Break-it on `jobs.py` guards**, each caught by `tests/test_jobs.py`, then restored:
  - dropping `with_unlogged` from the gate
  - an off-by-one on the gate slice
  - removing the M5-only filter
  - removing the `naive_` filter
- `pytest tests/test_budget.py tests/test_curves.py tests/test_regenerate.py tests/test_run_eval.py tests/test_provenance.py tests/test_jobs.py` → 116 passed
- `python -m honest_coder.regenerate --check docs/results.md docs/gpu_hours.md` → exit 0, and the SVG was not rewritten (I set its mtime to 2020 first and it stayed unchanged).
- `ruff check .` → All checks passed; `ruff format --check .` → 185 files already formatted
- `git status` after the test runs → only the orchestrator's `PIPELINE.md` and the untracked `.pipeline/*`; no committed file modified.
- **Full `pytest -q -x` did not finish.** My 580 s timeout cut it off at about 57%+ (the exit code 0 shown is from the `git status` that followed). There were no failures in the part that ran; the rest of the suite was not run.
- No push, PR, cluster sync or job submission.
