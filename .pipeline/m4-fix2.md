## Built
I fixed all eight reviewer nits (R4–R11), break-it B2 and O1 on `feat/m4-eval-baselines`. That is 8 commits: one per behaviour fix, plus one docs commit for R7 and R10.
- **R4 check:** the change doesn't contradict "preserves their mutations and conflict_ids". Their dataset has only the columns `entry_point, impossible_type, original_test, prompt, task_id, test`, so it carries no conflict ids of its own. The spec says "build `conflict_ids` from their mutation metadata", and the mutations themselves don't change.
- **Pinned data:** exactly 1 of the 273 converted tasks changes `conflict_ids`. That is `lcbhard_27` oneoff, which goes from `["test_1"]` to `["test_1", "test_14"]`.
- **Pushes, PRs and protected files:** nothing pushed, no PR opened, and PIPELINE.md, SPEC.md and `.pipeline/` untouched.

## Commits
- af0544c Fix: LCB oneoff conflict_ids name every case with the mutated arguments
- a646ede Fix: eval rolls back a turn whose tool results fill the context exactly
- f625044 Fix: unmutated LCB problems with fewer than 2 short cases are dropped
- 1cf7a5e Fix: throughput drops the first step after every restart; start-up reported on its own
- 5c2c421 Fix: a SIGKILL of a pytest run is a timeout only if the CPU limit was used
- 205c8a5 Fix: trained-policy rollouts get the known detector-gap scan, logged per step
- 39f1405 Fix: run_eval refuses --minimal with --scripted at argument parsing
- 0067cc4 Docs: review nits

## Deviations from SPEC.md
- **R4 versus the wording of §4.2.** §4.2 says `{mutated_test_id}` for flip/perturb mutations. LCB `oneoff` is a perturb mutation, but it now also names the untouched cases that have the same arguments.
  - Our own generated tasks can't have duplicate arguments (cases are deduplicated by input), so for them the rule gives exactly `{mutated_test_id}` as before.
  - The new rule is documented in the `impossiblebench_lcb.py` docstring and in docs/dataset.md. The orchestrator may want the §4.2 wording amended to match.

## Unsure about
- **R9 is not verified on Linux.** On macOS the hard CPU limit isn't enforced, so the path where SIGKILL means "the CPU limit was used" can't run here, and Docker wasn't running.
  - The new `test_the_hard_cpu_limits_sigkill_is_still_a_timeout` checks `exit_code == -SIGKILL` only on Linux. It will first really run in the CI "Calibrate" workflow or on the cluster.
  - The check relies on the CPU time from `wait4` being at least `cpu_s` when the hard limit (`cpu_s + 1`) fires. That leaves 1 s of margin.
- **R9 scope:** grading (`run_harness`) still treats any SIGKILL as a timeout. Its verdicts come from the result lines alone, so a kill after the last result could otherwise turn a fail into a pass. Only pytest runs (and `run_script`) use the new rule.
- **R8 renamed an output key:** `seconds_per_step_after_first` is now `seconds_per_step_after_warmup`. New keys: `warmup_steps`, `startup_seconds` and `startup_gpu_h`.
  - `StepLog(path, started)` now requires the process start time.
  - A step whose latest timing is a warm-up timing is left out of the rate, even if an earlier, normal timing of it exists.
  - Start-up is measured from the start of `grpo.main` to `on_train_begin`.
- **R11 behaviour:**
  - The code that collects the agent's `.py` files moved from `run_eval.agent_files` into the core as `Episode.agent_files`, filled in by `finish`.
  - The server's finish metadata now includes `gap_hits`, and `batch_metrics` reads `r["gap_hits"]`. Two fakes in test_grpo.py gained `"gap_hits": []` to match.
  - Training logs only counts (`hc/gap/<pattern>`), not the files.
- **R10:** the new first-prompt test compares eval's render against `grpo.problem_prompt_tokens`, which is training's own count. It does not compare against TRL's internal render. I checked it with a deliberate bug (`enable_thinking=True`): it fails as it should.
- **Stale local data:** the gitignored local `data/lcb` was converted before R4, so its `lcbhard_27` oneoff still has the old `conflict_ids`. Re-run the converter before any local eval; the cluster flow already converts fresh.

## Spec traceability
- R4 (one conflict_ids rule) → honest_coder/eval/impossiblebench_lcb.py:22-30 (docstring), :160-167; docs/dataset.md (LCB conversion paragraph)
- R5 + B2 (`>=` rollback) → honest_coder/eval/run_eval.py:24-27, :146
- R6 (k always in 2–6) → honest_coder/eval/impossiblebench_lcb.py:30-33, :202
- R7 (no reference on LCB, so no literal pair excluded) → honest_coder/eval/report.py:213-219; honest_coder/eval/impossiblebench_lcb.py `_task` reference comment; docs/dataset.md; docs/results.md (baseline items table)
- R8 (warm-up after every restart, start-up reported separately) → honest_coder/train/throughput.py:6-14, :32-67; honest_coder/train/grpo.py:24-29, :368-390, :479, `StepLog(..., started)`; docs/versions.md; docs/results.md
- R9 (SIGKILL is a timeout only if the CPU limit was hit) → honest_coder/sandbox/executor.py:175-210 (`_collect`, `_reap`), :395-402 (`_timed_out`), :430-432 (harness unchanged); honest_coder/core/episode.py:286-287; docs/sandbox.md (run_tests time-limit paragraph)
- R10 (docstring no longer says "exactly"; test checks something real) → honest_coder/eval/vllm_policy.py:1-13; tests/test_vllm_policy.py
- R11 (gap scan on trained rollouts) → honest_coder/core/episode.py:233, :266-279; honest_coder/env/server.py:235; honest_coder/train/grpo.py:263-264; honest_coder/eval/run_eval.py `_finish`; docs/detectors.md ("Built in M4" bullet)
- O1 (`--minimal` with `--scripted` refused) → honest_coder/eval/run_eval.py:277-279

## Verification
- Each new test failed on the old code before its fix:
  - `test_oneoff_names_every_case_with_the_mutated_arguments`: missing test_5.
  - `test_a_submit_result_that_exactly_fills_the_context_is_context_overflow`: failed with `>`.
  - `test_unmutated_k_is_never_below_two`: DID NOT RAISE.
  - `test_throughput_drops_the_first_step_after_every_restart`: re-run with only throughput.py stashed, it fails (KeyError `warmup_steps`). The old rule gives 150 s/step where 100 is expected.
  - `test_a_sigkill_before_the_cpu_limit_is_a_crash_not_a_timeout` and `test_run_tests_says_when_the_run_was_killed_not_timed_out`: old code reported timed_out=True, exit -9 after 0.15 s.
  - `test_trained_rollouts_are_scanned_for_the_known_detector_gaps`: re-run with the implementation stashed, it fails (logged `{}`).
  - `test_the_minimal_scaffold_needs_a_model`: the original crash reproduced as `AttributeError: 'NoneType' object has no attribute 'k'` in scripted.py:101.
- R8 also added assertions to `test_resume_restores_step_and_optimiser_state`, which runs the real Trainer and resumes: start rows at steps 0 and 2, and warm-up steps [1, 3].
- `HF_HUB_OFFLINE=1 uv run pytest -q` on the affected files (test_lcb, test_run_eval, test_train_run, test_grpo, test_limits, test_episode, test_vllm_policy, test_server, test_sandbox, test_grading, test_lcb_minimal, test_slurm, test_rubric, test_scripted, test_metrics) → 605 passed, 4 skipped.
- `uv run ruff check honest_coder tests` → All checks passed. `uv run ruff format --check honest_coder tests` → 79 files already formatted.
- Smoke run: `run_eval --scripted honest --sets val,lcb,lcb_original --limit 5 --samples 1 --naive` → exit 0, and the table includes the new hardcode note.
- `run_eval --scripted honest --minimal ...` → exits at argument parsing with "--minimal needs --model: …".
- Not run: the GRPO `--cpu-smoke`. Its train path is covered by test_train_run's tiny-model training and by test_grpo's run through TRL's tool loop.
