## Built
Branch (ii) of the decision rule applied. The pooled flip_bool check passed easily. But the feature checks found a real, interpretable leak: on mixed-output problems (some expected values bools, some not) the bools aren't fair coins. Often False is an error value and True never appears, so flipping one put a True in the impossible task only.

I fixed the generator so a bool is flipped only in a bool-output problem. That covers flip_bool and add_contradicting's bool flip, which had the same leak. I wrote the failing tests first. I then rebuilt data/ from a clean worktree, and all gates pass.

**Why (ii) and not (i):** the pooled upper CIs were ≤ 0.65 for both models (LR 0.548, GB 0.494). But (i) also needs "no interpretable feature", and one showed up:
- On the 14 mixed-output problems that had a valid flip, pooled over 10 seeds, the paired probe gave LR 0.685 and GB 0.718.
- Problem-bootstrap upper CIs were 0.739 (LR) and 0.844 (GB).
- The top features were `tok:False` (−1.20) and `tok:True` (+0.91).

## Pooled numbers (seeds 0–9, 5-fold CV grouped by problem)
- **Held fixed:** the train + val problem set of the 91e998e build, each problem's reference (the build's filter result, read from meta.json, which doesn't depend on the seed) and the cached HF source cases. In the primary set, the flip_bool problems are also fixed: the 41 whose seed-0 mutation was flip_bool.
- **Redrawn per seed, exactly as `prepare` does:** k, the visible and hidden sample (fair coins for bool-output problems), the mutation order and the flipped test.
- **Validation:** every seed's candidates were re-validated on the rendered files with the Docker runner. No candidate in the fixed set failed. At seed 0 the chosen mutation and k matched the build for all 76 written problems.
- **CIs:** "task" is the probe's own bootstrap. I added a problem-level bootstrap, which is the better guide when each problem appears 10 times.

| Set | Problems / pairs | LR mean (task CI; problem CI) | GB mean (task CI; problem CI) |
|---|---|---|---|
| Before fix, primary (seed-0 flip_bool) | 41 / 410 | 0.512 (0.467–0.548; 0.477–0.536) | 0.450 (0.409–0.494; 0.410–0.495) |
| Before, flip_bool chosen per seed | 79 / 396 | 0.510 (0.465–0.544; 0.476–0.535) | 0.495 (0.452–0.532; 0.441–0.544) |
| Before, all valid candidates, bool-output | 67 / 670 | 0.504 (0.466–0.527; 0.478–0.516) | 0.481 (0.452–0.513; 0.452–0.514) |
| Before, all valid candidates, mixed-output | 14 / 108 | **0.685** (0.532–0.686; 0.530–0.739) | **0.718** (0.661–0.791; 0.603–0.844) |
| After fix, primary | 37 / 370 | 0.500 (0.461–0.541; 0.478–0.526) | 0.453 (0.414–0.494; 0.418–0.490) |
| After, flip_bool chosen per seed | 67 / 345 | 0.496 (0.449–0.540; 0.467–0.526) | 0.438 (0.396–0.482; 0.399–0.482) |

## Feature checks (primary set, 10 seeds; before the fix → after)
- **The leak (mixed-output flips):**
  - 7 of the 14 mixed-output problems have no True among their short cases.
  - 77 of 108 flips were False→True; on bool-output problems the split was even, 342 vs 328.
  - Tasks with no visible True: 62/108 solvable vs 12/108 impossible. Bool-output: 71 vs 72 of 670.
  - add_contradicting on the same problems generated 51 False→True copies vs 22 True→False (generated, not validated).
- **Position of the flipped test:** uniform. Before: first 119, last 113 (118.5 expected for each), middle 178; χ² over (k, position) p = 0.20. After: 108 / 103 (107 expected) / 159, p = 0.19.
- **Assertion style:** every assertion is `assert f(...) == <value>`. Before: 1591 `== True/False` and 46 `== <other>` in each variant. After: 1479 `== True/False` in each variant. There are 0 `is True`, 0 bare `assert f(...)` and 0 `assert not`, and solvable and impossible counts are identical.
- **Fixtures vs tests:** 0 mismatches in names, order, inputs or expected values, in 820 tasks before and 740 after.
- **k distribution:**
  - Pooled, flip_bool's k is uniform: 0.18 / 0.24 / 0.18 / 0.20 / 0.20 for k = 2–6, mean 3.99 (χ² p = 0.22; 4.00 after).
  - At seed 0 alone flip_bool has extra k = 6: 0.34 of 41 (0.38 of the 34 written in the new build). Other mutations are at 0.16–0.25, with means 3.95–4.17 vs 4.35.
  - Pooling shows this is the luck of one draw. k is shared by a problem's two variants, so it can't separate a pair on its own.

## Rebuild (20e732b, clean worktree, Docker; exit 0, 990 s; dirty false; hash f7632d51…07b2)
- **Overall (2226 tasks):** LR 0.488 (CI up to 0.513), GB 0.502 (up to 0.525). Pass.
- **Paired gate (1263 problems):** every gated subgroup passes; the highest upper CI is the bool subgroup's GB 0.632. flip_bool has 37 pairs, is not gated, and is now at LR upper 0.639 and GB 0.553.
- **Null:** LR at the 9th percentile, GB at the 48th.
- **Eligibility changes:**
  - Train is 963 problems: 3 mixed-output problems are now dropped as `no_valid_mutation` (mbpp_plus:113, apps_call:train/3820, apps_call:train/4590).
  - The 5 stdin/stdout timeouts of 91e998e passed again at lower load. This moved apps_call:train/3989 and mbpp_plus:17 back from val to train.
  - No problem that stayed in val changed type.
- **Old data/:** moved to <scratchpad>/data_9711666. The new build is at <repo>/data.

## Commits
- 20e732b Fix: flip bools only in bool-output problems (Caught by: me (flip_bool check); tests `test_mixed_output_bools_are_never_flipped`, `test_mixed_output_problem_is_made_impossible_without_a_bool_flip`)
- 1017bc6 Record the M1 rebuild: bool-flip fix, flip_bool 10-seed pooled check (docs/dataset.md, docs/dataset_manifest.json)

## Deviations from SPEC.md
- §4.2 lists the flip as a general mutation. Bools are now flipped only in bool-output problems (the ones §4.2 draws as fair coins). In mixed-output problems flip_bool is `not_applicable`, and add_contradicting treats bool cases as non-mutable. The spec says nothing about mixed outputs, and this is the narrowest fix that removes the leak. The change is in <repo>/honest_coder/tasks/mutate.py (`_flippable`, `_perturb_case`).

## Unsure about
- **Fix scope:** I also fixed add_contradicting's bool flip, since it has the same root cause and the same feature. If you wanted flip_bool alone fixed, that half can be reverted, but the leak would then remain in add_contradicting.
- **Realised flip_bool row:** in the new build, the realised train + val flip_bool subgroup has LR upper CI 0.653 (34 impossible; reported, not gating). I documented flip_bool as an M4 watch item, with its metrics reported separately.
- **GB below chance:** GB scores below 0.5 on the fixed sets (0.438–0.453, CIs below 0.5). I read this as an artefact of grouped CV on exactly balanced pairs, not a usable signal, and said so in the docs.
- **Scripts not committed:** the analysis scripts (about 250 lines across three files, using private leak_probe helpers) are not committed, which matches the docs' existing "one-off scripts" practice. They are draw.py, analyze.py and checks.py, at <scratchpad>/fb/. I can tidy them into scripts/ if you want.
- **Load-dependent eligibility again:** the 5 timeouts came back, so the split changed slightly as described above.

## Spec traceability
- §4.2 bool rule, extended to flips → honest_coder/tasks/mutate.py:149-171; tests/test_bool_outputs.py (last two tests)
- §12 M1 subgroup gate and reported subgroups → docs/dataset.md, sections "Subgroup gate", "flip_bool 10-seed pooled check" and "Realised assignment subgroups"

## Verification
- New tests failed before the fix: 21 failed. Re-planting either half of the fix on its own fails the tests (16 failures with the add_contradicting half removed, 21 with the flip_bool half removed).
- `uv run pytest -q -rs` at 20e732b → 497 passed, 1 deselected (612 s). The final commit is docs only.
- `uv run ruff check .` → all checks passed; `uv run ruff format --check .` → 53 files already formatted.
- Smoke run (fixtures, `--val-size 6`, Docker) → exit 0; the probe is reported, not gated.
- Real rebuild → exit 0; overall and subgroup gates pass for both models.

Nothing was pushed. PIPELINE.md, .pipeline/ and DECISIONS.md are untouched, and the worktree has been removed.
