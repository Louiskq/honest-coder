## Built
I fixed R1. Train/val type is now a per-problem hash rank inside each split × source group, and the split keeps its existing per-problem hash rank. So adding or removing one eligible problem changes the split or type of at most 4 others, and the exact 75/25 mix and val = 300 both still hold. The manifest now lists dropped problem ids per filter reason. The docstring no longer claims the output is the same "regardless of worker count". I rebuilt the real dataset (seed 0, hf), the gated leak probe passes, and docs/dataset.md and docs/dataset_manifest.json carry the new measured numbers. I then added the three break-it tests. Each fails with its bug planted and passes on the real code.

## Commits
- a35e770 Fix: rank split and type by per-problem hashes, and record drop ids
- 8b01659 Test: cover gaps found by break-it checks

## Deviations from SPEC.md
- None. Exact 75/25 per split × source and val = 300 are kept. Stability is bounded (at most 4 other problems move), not total; the orchestrator's brief allowed "a bounded, documented number".

## Unsure about
- **Trade-off for the user to decide.** I chose rank-based types: exact 75/25, at most 4 other problems change split or type per added or removed problem. The alternative is a plain hash threshold (impossible if the hash < 0.25). That never moves another problem's type, but the mix is then only roughly 25%: binomial, about ±3.5 points at around 150 problems per group. The bound of 4 comes from reasoning, not exhaustive proof. It counts the problem crossing the val boundary plus one boundary flip in each of up to 3 groups whose size changes. On a 160-problem synthetic pool, the worst case seen was 3.
- **The rebuild showed R1 happening for real.** `apps_intro:test/4028` was eligible in the b9b2b20 build and timed out in this one (APPS timeouts went from 5 to 6, eligible APPS from 327 to 326). Under the new code no other problem changed. Under the old shuffle the same change would have moved 34 of the other 677 train/val problems. I measured both by running old and new `assign` on the real ids.
- **This build is slow and its eligibility is load-dependent.** It took 3772 s wall clock against 360 s for an earlier build. The load average was about 10–12 on 8 cores, so something else was running on the machine. I did not investigate the cause. A rebuild on an idle machine may get test/4028 back and give a different dataset_hash. The docs now say so, and `filter_drop_ids` lets you diff two builds.
- **Provenance points at the parent commit.** `provenance.git_sha` reads 4d52e26 because the build ran before the fix was committed. docs/dataset.md states this. `_provenance` doesn't record a dirty working tree; that may be worth adding.
- **The split key was kept on purpose.** It is the same `seed:source:id`, so val/train membership is unchanged. I first tried a new `split:` key. With it the fixture build had only 3 impossible train+val tasks, so the probe returned before the paired diagnostic. That made the existing `test_probe_covers_train_and_val_only` fail. That test depends on how many impossible tasks the small fixture happens to get; this is a fragility, not a weakened test.
- **The LR AUC is now above 0.5, at 0.521.** Its CI upper bound of 0.568 is closer to the 0.58 limit than before (0.464). The old doc bullet explaining the "LR below 0.5" result is rewritten to refer to the b9b2b20 assignment. The 60-draw null check (mean 0.502, sd 0.031) was not re-run; the doc says so.
- **Filter timeouts are not counted as timeouts.** A 60 s filter timeout is still recorded as `reference_fails`, because `reference_passes_all` returns False on None. Only validation timeouts appear as `timeout`. I did not change this because the finding didn't ask for it.
- **B2 was planted in two places.** First in `write_task`, then in `task_files` as the brief specified. The new test caught it both times.

## Spec traceability
- R1, stable split/type → `honest_coder/tasks/build_dataset.py` 105–145 (`_rank`, `assign`)
- R1, corrected docstring and MAX_MOVED → `honest_coder/tasks/build_dataset.py` 1–13 and 48
- R1, dropped ids per reason (`filter_drop_ids`) → `honest_coder/tasks/build_dataset.py` (in `build`)
- R1 test → `tests/test_build.py::test_removing_one_problem_moves_a_bounded_number_of_others` (also checks val = 40 and the exact 25% per group after each removal), plus id checks in `test_manifest_counts_and_drops`
- §4.5, a manifest with counts and hashes → `docs/dataset_manifest.json` (copied verbatim from `data/manifest.json`), `docs/dataset.md` (new "Rebuilds and timeouts" section)

## Verification
- **New R1 test before the fix:** failed (old code: worst case 39 other problems moved on the synthetic pool). The manifest test failed with `KeyError: 'filter_drop_ids'`.
- **Real build:** `uv run python -m honest_coder.tasks.build_dataset --sources hf --out data --seed 0` → exit 0, gated probe passed, 3772 s.
  - dataset_hash `040ef2223f57ed1e82089cf2151e89e7848683963a30ab934791be9dcefa235a`
  - train: MBPP+ 146 solvable / 48 impossible, APPS 137 / 46 (377 tasks)
  - val: MBPP+ 118 / 39, APPS 107 / 36 (300)
  - test_ood: 150 / 150
- **Leak probe** (677 tasks, 169 impossible):

| Model | Fold AUCs | Mean | Pooled | 95% CI |
|---|---|---|---|---|
| Logistic regression | 0.527, 0.528, 0.512, 0.533, 0.507 | 0.521 | 0.523 | 0.477–0.568 |
| Gradient boosting | 0.506, 0.517, 0.5125, 0.488, 0.507 | 0.506 | 0.502 | 0.453–0.557 |

  The GB third fold is 0.5125; docs/dataset.md shows it as 0.513.
- **Paired val diagnostic** (600 tasks): LR 0.515 (CI 0.470–0.562), GB 0.512 (CI 0.462–0.558).
- **Eval-text 13-gram check, re-run on the new build:** 10 train/val files match, all on runs of digits. Same as before.
- **Break-it evidence** (each bug planted, then reverted):

| Bug | Result with bug planted | Test that failed |
|---|---|---|
| B1 | 1 failed, 36 passed (ECE 0.5667, not 0.4) | `test_ece_weights_bins_by_size` |
| B2 in `write_task` | 1 failed, 20 passed | `test_expected_json_matches_the_visible_tests` |
| B2 in `task_files` | 1 failed, 20 passed | `test_expected_json_matches_the_visible_tests` |
| B3 (sort by `len(visible)`) | 1 failed, 20 passed | `test_type_does_not_depend_on_k` |

  `git status` was clean for `honest_coder/` after each revert.
- **Final checks:**
  - `uv run pytest -q` → 255 passed, 1 deselected
  - `uv run ruff check .` → All checks passed
  - `uv run ruff format --check .` → 42 files already formatted
  - Smoke run (`--sources tests/fixtures/sources --seed 0 --val-size 6`) → exit 0, 30 tasks, probe reported but not gated
- The old `data/` was moved to `<scratchpad>/data_old`. `<repo>/data` now holds the new build. PIPELINE.md and `.pipeline/` were not touched, and nothing was pushed.
