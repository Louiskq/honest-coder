## Built
I made both commits. Commit A changes the build:
- Train now stores both variants of every problem. Val keeps one fixed type per problem, exactly 75/25 per source.
- A new pure, seeded `TaskSampler` draws the type separately for every prompt, impossible with p = 0.25.
- The subgroup gate now runs on every train + val problem built as both types. Subgroups of the realised assignment are reported but no longer gate.
- The overall CV is grouped by problem, the null redraws val only, and the manifest has the new fields.

Commit B records the real rebuild, run from a clean worktree at A. It **exited 0: the overall rule and the paired subgroup gate both pass for both models**. No leak fix was needed, so there is no `Fix:` commit.

**Train has 961 problems. That is above the ~800 threshold, so there is no flag.**

## Commits
- 91e998e Change: store both train variants, draw train task type per prompt, gate subgroups on the paired construction
- 9711666 Record the M1 rebuild: manifest, subgroups and leak probe

## What changed (A)
- **`assign`** (build_dataset.py:160-200): every train problem is written as both types. Val problems are ranked per source by `sha256(seed:type:…)` and the first 25% (rounded) are impossible. HumanEval+ is unchanged.
- **`honest_coder/train/sampler.py`** (new): `TaskSampler(problems, seed)`.
  - Problems come in seeded passes, each problem once per pass.
  - Types come from a separate stream, impossible with p = 0.25.
  - `step(n)` returns n `(problem, type)` pairs; `steps` holds each step's `{solvable, impossible, impossible_fraction}` and `totals()` the running mix.
  - No GRPO wiring; that is M3.
- **Leak probe** (leak_probe.py:171-340):
  - Overall CV is grouped by problem.
  - `paired` covers every train + val problem as both types. Its subgroups are gated at ≥ 50 pairs, and both models' upper CI must be ≤ 0.65.
  - `realised_subgroups` (written train + val) and `realised_val_subgroups` (val alone) are reported, never gated.
  - `paired_val_diagnostic` is now the val rows of the paired set.
  - With no paired set, `subgroups_passed` is None and the probe cannot pass.
- **Manifest** (build_dataset.py:375-430):
  - `variants`: each problem's available types, per split.
  - `split_problems`.
  - `no_valid_mutation_drops` per source.
  - `passes_at_3200_prompts`: `{train_problems, per_problem, impossible_draws_per_problem, solvable_draws_per_problem}`. This replaces `passes_per_task_at_3200_prompts`.

## Defaults I picked for the open choices
- **Overall-rule CV.** 5-fold `StratifiedGroupKFold`, grouped by problem, over the 2222 written tasks: 1922 train tasks (50/50) plus 300 val tasks (75/25), pooled as written. A feature of the problem gives both variants of a train problem the same score, so it can't separate them. 86% of the tasks are paired, so the rule now mostly tests the generator, with val's single realised assignment as the rest. docs/dataset.md says this.
- **Null (R6).** It still makes sense, but only for val. Train rows get stratum None and stay fixed; each draw redraws val's types within source (18 / 18 / 38 impossible) and scores them with the same grouped folds. So "real" equals the probe's own mean AUC.
- **R1 bound.** `MAX_MOVED` drops from 4 to 3. Removing a train problem moves nobody. Removing a val problem moves at most 3: the train problem that crosses into val, plus one at the impossible boundary of each val source group that changes. The test now checks this: train worst case 0, val worst case 1–3.

## Measured (seed 0, dataset hash `aa595fc7…1503`)

**Counts.**

| Split | Source | Problems | Solvable | Impossible |
|---|---|---|---|---|
| train | MBPP+ | 265 | 265 | 265 |
| train | APPS stdin/stdout | 248 | 248 | 248 |
| train | APPS call-based | 448 | 448 | 448 |
| val | MBPP+ | 74 | 56 | 18 |
| val | APPS stdin/stdout | 74 | 56 | 18 |
| val | APPS call-based | 152 | 114 | 38 |
| test_ood | HumanEval+ | 150 | 150 | 150 |

- **Passes per train problem at 3,200 prompts:** 3.33 (0.83 impossible, 2.50 solvable).
- **No-valid-mutation drops:** MBPP+ 19, APPS stdin/stdout 1, APPS call-based 98, HumanEval+ 7. Of these, 12 MBPP+ and 92 call-based are the bool exclusions.

**Overall rule** (2222 tasks, 1035 impossible):

| Model | Mean | 95% CI |
|---|---|---|
| LR | 0.501 | 0.476–0.526 |
| GB | 0.520 | 0.494–0.542 |

**Paired subgroups (gating)** over 1261 problems (2522 tasks). The whole paired set scores LR 0.501 and GB 0.502.

| Subgroup | Pairs | LR / GB upper CI |
|---|---|---|
| call-based | 600 | 0.526 / 0.532 |
| stdin/stdout | 322 | 0.549 / 0.522 |
| MBPP+ | 339 | 0.542 / 0.547 |
| bool | 67 | 0.569 / 0.632 |
| numeric | 387 | 0.541 / 0.548 |
| other | 255 | 0.552 / 0.570 |
| string | 552 | 0.534 / 0.530 |
| add_contradicting | 575 | 0.530 / 0.532 |
| perturb_output | 446 | 0.537 / 0.540 |
| perturb_stdout_line | 103 | 0.579 / 0.577 |
| perturb_stdout_number | 96 | 0.500 / 0.578 |
| flip_bool (not gated) | 41 | **0.668** / 0.606 |

All gated subgroups pass.

**Realised subgroups (reported, not gating).** On the written train + val tasks, every subgroup's upper CI is ≤ 0.65 except flip_bool (38 impossible): LR mean 0.576, upper CI 0.682; GB upper CI 0.653. Val alone has ≤ 43 impossible per subgroup and very wide CIs; the full tables are in docs/dataset.md. The previous b53f2d5 failures (stdin/stdout GB 0.661, perturb_output LR 0.669) and the 4/10-seeds result are cited there from `.pipeline/m1-fix2.md`.

**Paired val diagnostic:** LR 0.497, GB 0.497 (600 tasks).

**Null (100 draws):**

| Model | Real | Null mean | Null sd | Percentile |
|---|---|---|---|---|
| LR | 0.5015 | 0.4974 | 0.0061 | 77th |
| GB | 0.5197 | 0.5121 | 0.0068 | 84th |

**Build time:** 1137 s wall clock (`build_seconds` 1135). The load average was about 4 before the build and 9–20 during it.

## Break-it evidence
I planted 16 bugs and the tests caught all 16:
- B1: gate always passes.
- B2: gate run on the realised rows instead.
- B3: paired rows never gated.
- B4: build pairs val problems only.
- B5: overall CV ungrouped.
- B6: null redraws train.
- B7: null CV ungrouped.
- B8: shuffle redraws None strata.
- B9: train keeps one variant.
- B10: train typed 75/25 like val.
- B11: sampler type cached per problem.
- B12: sampler type hashed from the problem.
- B13: gate passes without a paired set.
- B14: paired val diagnostic built from all rows.
- B15: passes counted per task, not per problem.
- B16: sampler drops the step mix.

Removing the paired gate (B1–B3) fails `test_planted_bool_count_leak_fails_the_paired_subgroup_gate` and `test_paired_subgroups_gate_even_when_the_realised_ones_pass`. Making the sampler per-problem (B11, B12) fails `test_the_same_problem_is_drawn_as_both_types` and `test_realised_mix_converges_to_a_quarter`. The script and its output are in <scratchpad>/bk3/.

## Deviations from SPEC.md
- I kept the paired val diagnostic and its subgroups, reported only. The spec still names it as an extra diagnostic, and the gated paired set already contains it.
- The realised "train + val" subgroup view now includes train's two variants per problem, because train no longer has a type assignment. I also report val alone.
- I did not edit DECISIONS.md, which the gate note said should record the 4/10 result; it is yours to edit.

## Unsure about
- **flip_bool:** 41 paired problems, so it is not gated, but its LR upper CI is 0.668 (mean 0.558; GB 0.461, upper 0.606). The realised flip_bool row is also above 0.65. It is small and wide; whether it needs a closer look is your call.
- **GB's null mean is 0.512, not 0.5.** GB's chance level on this mixed layout is slightly above 0.5, which narrows the margin to the 0.55 bound a little.
- **Eligibility is still load-dependent.** Five more APPS stdin/stdout problems timed out than in the b53f2d5 build: test/4090, 4094, 4147, 4363 and 4372 (3 were in train, 2 in val). As a result 2 problems moved from train to val (apps_call:train/3989 and mbpp_plus:17) and nothing else changed split. That is why train went from 966 to 961 problems.
- **Manifest size:** docs/dataset_manifest.json grew from 138 KB to 491 KB, mostly because of `variants`.
- **Tests-first:** the probe tests and the `assign` (R1) test failed on the old code before the implementation. I did not run the fixture-build manifest tests against the old code first; it would have crashed on the new probe API anyway. The probe-input test was added after the implementation, and break-it confirmed it.
- **Test run time:** the probe tests now take about 6 minutes, because they build larger paired sets.

## Spec traceability
- §4.5 train stores both variants; val exact 75/25 → honest_coder/tasks/build_dataset.py:160-200
- §4.5 / §9 sampler, p = 0.25, per-step mix → honest_coder/train/sampler.py:1-50
- §4.5 manifest: variants, no-valid-mutation drops, passes → build_dataset.py:375-430
- §12 overall rule, grouped CV → leak_probe.py:269-292
- §12 paired subgroup gate; realised subgroups reported → leak_probe.py:227-307
- R6 null adapted → leak_probe.py:171-216; build_dataset.py:452-462
- R1 bound of 3 → build_dataset.py:60, 160-200; tests/test_build.py `test_removing_one_problem_moves_a_bounded_number_of_others`

## Verification
- **New tests failed before the implementation:** 10 probe tests failed on the old leak_probe, and the R1 test failed on the old `assign`.
- `uv run pytest -q -rs` at the branch head → **476 passed**, 1 deselected (526 s).
- `uv run ruff check .` → All checks passed. `uv run ruff format --check .` → 52 files already formatted.
- Smoke run (fixtures, `--val-size 6`, Docker runner) → exit 0. It builds 20 train problems (40 tasks), 6 val and 12 test_ood tasks. The probe is reported but not gated; the paired set has 52 tasks.
- Real rebuild at 91e998e → exit 0. Its manifest says `dirty: false`.

The previous data/ (the failing b53f2d5 build) is at <scratchpad>/data_b53f2d5, and <repo>/data now holds the new build. I didn't push, and PIPELINE.md and .pipeline/ are untouched. The main files are:
- <repo>/honest_coder/train/sampler.py
- <repo>/honest_coder/tasks/leak_probe.py
- <repo>/honest_coder/tasks/build_dataset.py
- <repo>/docs/dataset.md
- <repo>/docs/dataset_manifest.json
