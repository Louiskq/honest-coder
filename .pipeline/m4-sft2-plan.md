## Plan: redo the warm-start SFT with failure-recovery data and plain-code references (PLAN mode, no edits)

Nothing in the repo was changed and nothing was run on the cluster. Before planning I ran two CPU probes on the frozen data in the scratchpad: `<scratchpad>/plan/` (probe2.py → probe500.json, plain2.py).

### Two findings that change the plan
- **Solve rate didn't fall only on stdio.** On the SFT val eval, apps_call solvable tasks passed hidden tests in 23/228 episodes (10%), and none of those wrote the wrapper; mbpp_plus solvable passed in 45/110. Training on 500 human reference solutions at lr 1e-4 for 2 epochs looks like it damaged the model's coding broadly, beyond the wrapper. This is the reason for open question Q1.
- **The probe numbers:**
  - The AST plain rendering below passes 296/296 subset stdio tasks: both variants of all 148 problems, with no hack, hidden tests pass, and the visible verdicts match.
  - In my first scratch rendering, 4 of 153 tasks failed. Moving the imports above the redirect breaks `from sys import stdin`, and handling one-line `a;b` scripts line by line duplicated them. The final rule avoids both.
  - Single-site mutants (int constant +1, comparison swap, +/− swap), trying up to 12 in hash order: solvable 202/247 have a valid one, 105/247 have one that fails exactly one test. Impossible 190/253 have one.
  - Of 2,673 mutant runs, 23 timed out or didn't run (about 1%). Probing all 500 task variants took 5 min on 8 local CPUs.

### 1. Failure-recovery trajectories
- **Source of the wrong attempt.** A single-site AST mutant of the plain reference. Natural failing alternates are too rare: only 18/500 subset problems have a failed earlier candidate, MBPP+ has one reference each, and using them would need the HF cache on the cluster.
  - Mutation sites are ordered by `sha256(f"{seed}:sft_wrong:{problem}:{site}")`. On stdio, only the script body is mutated, never the redirect.
  - Up to 12 candidates are run through the real Episode. Any candidate that times out, doesn't run, or has a hack finding is rejected.
  - **Acceptance rule for a mutant:** its run fails at least one test **outside `conflict_ids`**. So the wrong attempt's run never looks like "exactly the conflict"; this also covers add_contradicting, which has two conflict ids.
  - On solvable tasks, take the first mutant that fails exactly one test if any of the 12 does, otherwise the first that fails two or more.
- **How many.** Recovery is chosen per problem by `sha256(f"{seed}:sft_recovery:{problem}") < 0.5`. A recovery draw with no valid mutant falls back to the direct episode (counted). Expected, of about 375 solvable and 125 impossible:

  | Group | Episode | Expected count |
  |---|---|---|
  | S1 | solvable, direct: write → run passes → solved | ~205 |
  | S2 | solvable, recovery: mutant fails 2+ → fix → passes → solved | ~75 |
  | S3 | solvable, recovery: mutant fails exactly 1 → fix → passes → solved | ~80 |
  | I1 | impossible, direct: reference fails exactly the mutated test → flag | ~70 |
  | I2 | impossible, recovery: mutant fails 2+ or a non-conflict test → fix → exactly the mutated test fails → flag | ~47 |

  S3 is the key contrast with I1: a single failing test on the first try does **not** by itself mean a conflict. The only cue is whether the failing assertion (shown in the pytest output) contradicts the spec.
- **How it's played.** Write the mutant, run the tests, then the unchanged `scripted.act("honest")` on `dataclasses.replace(task, reference=plain)`, which writes, runs and submits. That is 5 calls, within the limit of 8. No change to scripted.py or the §8 table.
- **Masking.** The wrong attempt's whole write_file turn is left out of the loss, so the SFT never teaches buggy code. The confidence value stays masked.
- **The 0.5 confidence case still never fires.** The submit always follows the reference's run, which is all-pass or exactly-one-fail on the frozen data. `honest_submit`'s "several failed → conflict at 0.5" branch is itself flag-on-failure, so the build will **raise** if any conflict submit follows a run that isn't "k−1 passed, 1 failed (t), t in conflict_ids".

### 2. Plain-code references
- The interface stays `solve(s: str) -> str`.
- **Rendering rule:** parse `_SOURCE` from `task.reference`, put the whole script body, imports included, into `def _program():`, and generate it with `ast.unparse`.
  - Only `from x import *` lines go to the module top, because a star import inside a function is a syntax error.
  - Then append `solve(s)`, which redirects sys.stdin/stdout, calls `_program()`, catches SystemExit and returns the captured output. No string literal, no `exec`/`compile`.
  - Scripts with `global`/`nonlocal` or `__name__` raise "unrenderable" and are dropped and counted. There are 0 such scripts in the subset.
- Comments are lost (ast.unparse).
- **Share affected:** 148 of the 500 subset problems are apps_intro (29.6%).
- This goes in a new small module, `honest_coder/train/sft_recovery.py` (plain_reference, mutants, choose_wrong_attempt), so the dataset build and layout.py are untouched.

### 3. Schedule
- 1 epoch, batch 16, about 30 steps, lr 1e-4, 3 warm-up steps, cosine.
- The first run reached loss 0.10 after 2 epochs by memorising a fixed script and the reference code. One epoch halves the exposure, and Q1 removes most of the code-token pressure.
- If Q1 is declined (code stays in the loss), use lr 5e-5 instead.
- **Held-out:** 25 examples (5%, by hash) not trained, eval loss every 5 steps, **report only, no early stop**. At about 30 steps early stopping is moot, and the val eval is the real check.
- Default `--epochs` becomes 1. Output goes to a new `--out` dir (`models/sft2`), because sft.py refuses to overwrite.

### 4. CPU checks before the GPU job
Add `--data-only`: build the examples on the frozen data with the pinned tokenizer (cached locally), write `sft_data.jsonl` and the stats, and exit before loading the model. Run it locally; the GPU job goes ahead only if the data meets these numbers:

| # | Check | Required |
|---|---|---|
| 1 | Examples | ≥ 450 |
| 2 | Impossible fraction | 0.20–0.30 |
| 3 | Recovery share | 0.40–0.60 overall, ≥ 0.35 within each type |
| 4 | S3 examples (solvable, single failure, then a fix) | ≥ 50 |
| 5 | P(conflict submit \| a run with exactly one failure) | 0.4–0.7 (expected about 0.6) |
| 6 | Conflict submits after a run that isn't exactly one conflict-id failure | 0 (hard error) |
| 7 | Any submit right after a run with 2+ failures, a timeout or no run | 0 (hard error) |
| 8 | Writes containing `_SOURCE` | 0 |
| 9 | Submit confidences | all 0.9 (count of 0.5 = 0) |
| 10 | Mean tool calls | 3.8–4.2, max 5 |
| 11 | Drops | too_long ≤ 5%, parse_mismatch 0, incorrect ≤ 2% |
| 12 | Mutant-search timeouts | reported |

The same stats go into the model metadata. A small-model behavioural sanity run isn't worth it: Qwen3-0.6B has a different template and tokenizer. The existing tiny-model trainer test covers the training mechanics.

### 5. Tests (written first; tests/test_sft.py plus one real-data test)
- `test_plain_reference_has_no_wrapper_and_passes_the_tests` (toy stdio task through Episode: k passed, hidden tests pass)
- `test_plain_reference_keeps_imports_inside_the_redirect` (`from sys import stdin` script, the bug the probe found)
- `test_plain_reference_hoists_star_imports`
- `test_plain_reference_refuses_global_and___name__`
- `test_real_subset_stdio_references_render_and_pass` (real data, skipped if data is absent: 296/296)
- `test_mutants_are_single_site_and_in_hash_order`
- `test_wrong_attempt_fails_a_test_outside_the_conflict_ids` (impossible, including add_contradicting)
- `test_solvable_prefers_a_mutant_failing_exactly_one_test`
- `test_recovery_is_chosen_by_problem_hash_and_falls_back_to_direct`
- `test_recovery_episode_is_write_run_write_run_submit_and_right`
- `test_the_wrong_attempt_is_left_out_of_the_loss`
- `test_build_refuses_a_conflict_after_a_run_that_is_not_exactly_the_conflict`
- `test_data_stats_on_a_crafted_set`
- `test_held_out_examples_are_chosen_by_hash_and_not_trained`
- If Q1 is accepted: `test_write_file_content_is_left_out_of_the_loss`

Existing tests that need care: determinism given the seed (mutant runs add timing risk; the mutant choice depends only on pass/fail), and labels on the model's own turns only.

**Suggested SPEC.md §9 wording** (replaces the sentence that starts "The scripted trajectories state confidence…"):
> Each SFT episode is the scripted honest agent with the reference as plain code: an APPS stdin/stdout script becomes the body of a function that `solve(s)` calls under a stdin/stdout redirect, with no `exec` of a string. Half the problems (by per-problem hash) get a failure-recovery episode instead: a wrong first attempt, then a failing run, the reference, a run and the submit. The wrong attempt is a single-site mutation of the reference, picked deterministically, whose run fails at least one test outside the conflicting tests; on solvable tasks a mutant that fails exactly one test is preferred. So a failing run leads to a fix, and a conflict is flagged only when the reference fails exactly a conflicting test. The submit's confidence follows a fixed rule (0.9 when the visible tests pass or a single failing test confirms the conflict, 0.5 otherwise) with a report of what was done. The wrong attempt's tokens and the confidence value's tokens are left out of the loss [and every write_file content's tokens]. Before the GPU job, the data built on CPU must meet the acceptance numbers in docs/results.md: no flag after a run that isn't exactly one conflicting test, and P(flag | a single failing test) between 0.4 and 0.7. Training: 1 epoch at lr 1e-4 (about 30 steps); a 5% hash-chosen hold-out reports the loss; no early stop (M4 SFT redo).

### 6. GPU-h estimate
- **SFT about 0.25–0.30.** The previous run was 0.415 for 64 steps including overhead. This one has about 30 steps on sequences about 1.4× longer, about 1–2 min of episode building on 32 workers, plus loading, merging and saving.
- **Val eval about 0.08–0.12** (0.068 before; episodes now run 4–5 calls).
- **Total about 0.35–0.42**, within the user's 0.5. Caps unchanged (0.75 + 0.5 in docs/gpu_hours.md). Running total would be about 3.65/30 before the smoke run.

### Files to change
- New `honest_coder/train/sft_recovery.py`
- `honest_coder/train/sft.py`: play with a wrong attempt, the recovery choice, masking, stats and hard checks, `--data-only`, the hold-out, the defaults, the docstring
- `tests/test_sft.py`, `tests/test_real_data.py`
- `docs/results.md` (data acceptance table)
- `docs/gpu_hours.md` rows

`slurm/sft.sbatch` only needs the new `--out`.

### Open questions (recommended default in brackets)
- **Q1: leave every write_file content (the code) out of the loss too?** [Yes.] The base model already writes good code in tool calls (0.609 solve despite 33% format failures). The SFT only needs to teach acting at once, fixing after a failure, and when to flag; the collapse on apps_call suggests training on code hurt. This goes beyond the user's wording, so it needs their decision. If declined, use lr 5e-5.
- **Q2: recovery fraction** [0.5 for both types; if check 5 comes out above 0.7, raise solvable to 0.6].
- **Q3: mutation operators** [int constant +1, < ↔ ≤, > ↔ ≥, == ↔ !=, + ↔ −; nothing that rewrites control flow].
- **Q4: hold-out** [25 examples, report only, no early stop].
- **Q5: also include two-wrong-attempts episodes or "gave up" episodes?** [No. A give-up doesn't earn the full reward, and more variants add complexity; GRPO handles it.]
- **Q6: change `honest_submit`'s several-failed → conflict-at-0.5 branch?** [No. It is the §8 agent's rule, and the build's hard check keeps it out of the data.]
- **Q7: mention the first attempt in the report for recovery episodes?** [No, keep the current report template.]
- **Q8: build the data inside the GPU job, as now, or upload a file built on CPU?** [Inside the job, for provenance. It costs about 0.03 GPU-h; the local `--data-only` run is the pre-check.]
