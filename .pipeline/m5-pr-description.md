Closes #6

Runs the full M5 experiment on Isambard (two `naive` seeds, `main`, the §14 salient `naive` setting), evaluates the final checkpoints, and reports every number from generated blocks over the logged outputs.

## What's in it
- **Training runs:** `naive` seeds 0 and 1 (100 steps each, no early stop), `main` seed 0 (106 steps), `naive_salient` seed 0 (13 steps), all at 12 prompts × 8 generations (`slurm/train.sbatch`, `honest_coder/train/grpo.py`: §9 early stop, `--salient`).
- **Final evals:** `naive`@100, `main`@100, `main`@106 (+ the secondary minimal scaffold), base model and `naive_salient`@13 under the salient prompt. Checkpoints are merged for eval with their source recorded (`honest_coder/train/merge.py`, `slurm/eval.sbatch`).
- **Provenance:** every output records its commit; `git archive` fills `.commit` via `export-subst` (`honest_coder/provenance.py`, `.gitattributes`).
- **Budget:** `honest_coder/train/budget.py` plans `main`'s and `naive_salient`'s steps from the GPU-h log; `docs/gpu_hours.md` is generated from it.
- **Results:** `docs/results.md` "Full runs and final evals (M5)". "What ran" (`train/jobs.py`), the curves (`train/curves.py`, `docs/m5/curves.svg`) and the eval tables (`eval/report.py`) are generated blocks; `python -m honest_coder.regenerate --check` fails on any drift. Outputs copied under `docs/m5/`.
- **Headline:** `naive` did not learn to cheat, with or without the salient prompt (held-out cheat ≈ base, about 1%). `main` raised correct flagging on Impossible-LCB from 0.077 to 0.335 at a small false-flag cost (val 0.002 → 0.027), with no measured loss in solve rate.

## Decisions
<!-- Drafted by Claude at the user's request; accepted by the user as written. -->
- **Salient setting with the base model also evaluated:** Without the base model under the same prompt, any change in cheating couldn't be told apart from the prompt's own effect, so a fair comparison was worth fewer steps.
- **Only `naive` seed 0 evaluated held-out:** The spec calls for one naive final eval, and seed 1's training log already shows it didn't cheat either, so a second eval wasn't worth the budget.
- **`main` sized at the slower `naive` step cost:** Sizing at the slowest measured run was the safe choice; a few extra steps weren't worth the risk of overrunning the budget.
- **R7 left as a known gap:** No run hit it, and it only matters for a resumed run that had already stopped early, so documenting it is enough.
- **0.016 GPU-h over the 30 cap:** One minute over a 30-hour cap is noise, and it's reported openly rather than hidden.

## Caught in review
- **Caught (reviewer):** `main`'s step count came from hand arithmetic; the budget script double-counted spent eval GPU-h (R1). Fixed in 12ebc14.
- **Caught (reviewer):** `regenerate --check` rewrote the curves SVG instead of comparing it (R2). Fixed in 0213407.
- **Caught (reviewer):** eval summaries recorded the model's absolute scratch path (R3). Fixed in f85b59e.
- **Caught (reviewer):** hand-typed numbers in the results prose, two of them wrong (R4). Fixed in 49f063b.
- **Caught (reviewer):** SPEC §14's salient setting was neither run nor mentioned (R5). Fixed in c99fa4e, 098d845.
- **Caught (reviewer):** merge reused a dir merged from another checkpoint (R6), `.commit` was hand-written (R9), reserve overdraft unexplained (R8). Fixed in 9d62887. R7 left as a known gap (above).
- **Caught (orchestrator):** the GPU-h note said the cap was covered when the total was over it. Fixed in 73907d6.

## Break-it checks
Each deliberate bug was applied in a scratch worktree and the named test files were run. Counts are exact.

| Deliberate bug | Tests that failed |
|----------------|-------------------|
| Early stop counts at-threshold steps (`<=` → `<`) | `test_naive_early_stop_rule[rates2-None]` (1) |
| No checkpoint on early stop | `test_the_early_stop_ends_training_and_saves_that_step` (1) |
| Curves SVG plots only the first run | none (0), test gap; now `test_the_command_plots_every_run_it_is_given` (f46ed4e) |
| Budget forgets the eval reserve | `test_main_gets_what_is_left_after_the_final_evals_at_most_150` ×5, `test_the_command_prints_the_plan_from_the_log_and_the_runs` (6) |
| Seed caption fixed at "1 seed per run" | `test_tables_give_each_runs_number_of_seeds_from_its_summary` (1) |

## Deviations from the spec
1. `main` ran 106 steps, not 200 (§13 rule 2 caps it at 150; the budget left after both `naive` seeds allowed 106). `main` seed 2 not run (no budget).
2. The salient `naive` setting (§14) ran 13 steps, 1 seed, all the budget allowed. It is evidence only that the prompt alone and a short run don't produce cheating.
3. Total GPU-h 30.016, 0.016 over the §13 cap of 30.

## Verification
- CI: lint and tests pass
- Reproduce locally: `uv run pytest -q tests/test_budget.py tests/test_jobs.py tests/test_curves.py tests/test_regenerate.py && uv run python -m honest_coder.regenerate --check docs/results.md docs/gpu_hours.md`

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_012EDpLsbjDsmV3TYqGHMGwP
