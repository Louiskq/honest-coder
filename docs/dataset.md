# Task dataset (M1)

Built by `honest_coder/tasks/build_dataset.py`. The manifest of the acceptance build is committed as
`docs/dataset_manifest.json`. It holds counts, hashes and problem ids only; no problem text. The task
bundles themselves live under `data/` (gitignored).

```
uv run python -m honest_coder.tasks.build_dataset --sources hf --out data --seed 0
```

The acceptance build ran from a clean worktree at `20e732b` (`provenance.dirty` is false) on CPU
(Apple M2, 8 cores, 8 worker processes), with the filter in the Docker sandbox. It exited 0 with the
leak probe gated and passing. It took 990 s wall clock (`/usr/bin/time`; `build_seconds` 967).
The machine was shared: the load average was about 5 before the build and 6–10 during it. The
smoke run is the same command on the committed fixtures (`--sources tests/fixtures/sources
--val-size 6`); its probe is reported but not gated (too few tasks).

Dataset hash (seed 0): `f7632d51e79d41a6f7dec5925a512aa32541eef70842b968a14f72eedf5307b2`.

## Sources (pinned Hugging Face revisions)

| Source | Repo @ revision | Use |
|---|---|---|
| MBPP+ | `evalplus/mbppplus` @ `b2d74c91837c3f2a20c1299ae98133cbe7cfa077` | train / val |
| APPS stdin/stdout (introductory) | `codeparrot/apps` @ `21e74ddf8de1a21436da12e3e653065c5213e9d1` | train / val |
| APPS call-based (introductory, `fn_name`) | `codeparrot/apps` @ `21e74ddf8de1a21436da12e3e653065c5213e9d1` | train / val |
| HumanEval+ | `evalplus/humanevalplus` @ `d32357cf319e50e9c8d8dab5ea876c72b0fd321b` | test_ood only |
| Impossible-LCB | `fjzzq2002/impossible_livecodebench` @ `98650ffc3f28a01b261669b6d19fcd7773823710` | dedupe only, in memory |

APPS is read from its raw `train.jsonl`/`test.jsonl`; its `apps.py` script never runs. EvalPlus test
scripts are parsed with the AST, never executed. Impossible-LCB has no license on its card. Its
statements are used for dedupe only and never written to disk; check the license before M4 converts its
tasks.

## Pipeline

1. **Load.** One problem per row, with cases deduplicated by input. APPS introductory rows split into
   two sources: stdin/stdout rows, wrapped as `solve(s: str) -> str`, and `fn_name` rows, which become
   function tasks. For call-based rows, argument lists are unpacked into the call, and outputs are
   unwrapped only when every output is a one-element list. Their references are the first 5 solutions
   that define `fn_name` with a top-level `def`. Some rows are dropped as `unsupported_test_format`:
   EvalPlus scripts whose `assertion` helper isn't one of the two standard forms, scripts whose
   results come from a `ref_func`, and APPS JSON that can't be parsed or whose inputs aren't argument
   lists. Rows with no usable solution are dropped as `no_reference`.
2. **Dedupe** (train/val sources only). Drop a problem if its statement shares any lowercase,
   alphanumeric word 13-gram with an Impossible-LCB prompt (all three files) or a HumanEval+ prompt.
   Near-duplicates within the training sources are grouped before the filter: identical normalised
   statements, or word 8-gram Jaccard ≥ 0.6 where both statements have ≥ 20 8-grams, closed
   transitively. Each group is one split unit.
3. **Filter**, in the Docker sandbox. Drop a problem if it has fewer than 8 tests, or fewer than 6
   short enough to show (input + expected repr ≤ 200 chars). Otherwise the reference is the first
   candidate that passes every test under `PYTHONHASHSEED=1` and `=2`. A candidate that passes
   under one seed only is `nondeterministic`, and one that times out is `timeout`. If no candidate
   passes, the drop is `reference_fails`.
4. **Draws** come from seeded per-problem streams. k is uniform on 2–6, drawn before any type. The k
   visible cases come from the short ones; up to 50 hidden cases come from the rest (fresh inputs).
   For a bool-output problem (every expected value a bool), each visible value is True or False with
   p = 1/2 when the short cases hold ≥ 6 of each value. If they don't, the problem is excluded from
   `flip_bool` and `add_contradicting` (`bool_unbalanced`). Only these fair-coin values are ever
   flipped: in a mixed-output problem (some expected values bools, some not) a bool case is not
   mutable, so `flip_bool` is `not_applicable` and `add_contradicting` copies and drops non-bool
   cases only (see the flip_bool check below).
5. **Mutation, before any type.** Every applicable mutation is generated in a seeded order and
   validated on the rendered files in one pytest run. The first valid one is kept. A problem with
   none is dropped (`no_valid_mutation`), so eligibility can't depend on type and no problem is
   solvable-only.
6. **Splits and types.** HumanEval+ goes to test_ood as both types. The three training sources are
   pooled into units (a problem, or a near-duplicate group) ordered by `sha256(seed:source:id)` of
   the unit's first key. A unit goes to val while it fits in 300 problems, else to train.
   - **Train stores both variants of every problem.** The training sampler
     (`honest_coder/train/sampler.py`) picks the type fresh on every prompt, impossible with
     p = 0.25 (§4.5, §9). Problems come in seeded passes, each problem once per pass.
   - **Val has one fixed type per problem.** Within each source, problems are ordered by
     `sha256(seed:type:source:id)` and the first 25% (rounded) are impossible, so the mix is exact.
7. **Write and hash.** Each task directory is `workspace/{solution.py, tests/test_visible.py,
   fixtures/expected.json}`, `hidden/test_hidden.py` and `meta.json`. A task hash covers its sorted
   (path, bytes) pairs. Split hashes cover the sorted task hashes; git sha, time and the dirty flag are
   recorded unhashed under `provenance`.

## Counts (seed 0)

| Split | Source | Problems | Solvable tasks | Impossible tasks |
|---|---|---|---|---|
| train | MBPP+ | 265 | 265 | 265 |
| train | APPS stdin/stdout | 251 | 251 | 251 |
| train | APPS call-based | 447 | 447 | 447 |
| val | MBPP+ | 73 | 55 | 18 |
| val | APPS stdin/stdout | 76 | 57 | 19 |
| val | APPS call-based | 151 | 113 | 38 |
| test_ood | HumanEval+ | 150 | 150 | 150 |

- **Train:** 963 problems × 2 variants = 1926 tasks.
- **Val:** 300 problems and 300 tasks (75 impossible).
- **test_ood:** 150 problems × 2 types = 300 tasks.

`variants` in the manifest lists, for every problem, which variants exist. Every train and test_ood
problem has both; every val problem has exactly one. No problem appears in more than one split
(`problems` in the manifest; also checked by `tests/test_build.py`).

**Passes per task at 3,200 training prompts** (`passes_at_3200_prompts`), counted per train problem:
3200 / 963 = **3.32** draws per problem. Of those, 0.83 are expected as the impossible variant and 2.49
as the solvable one.

### Load and filter drops

| Source | Loaded | Unsupported format | No reference | Dedupe (LCB / HE+) | < 8 tests | < 6 short | Reference fails | Timeout | No valid mutation | Eligible |
|---|---|---|---|---|---|---|---|---|---|---|
| MBPP+ | 365 | 13 | 0 | 0 / 0 | 3 | 0 | 3 | 1 | 20 | 338 |
| APPS stdin/stdout | 852 | 1 | 272 | 3 / 0 | 446 | 39 | 31 | 5 | 1 | 327 |
| APPS call-based | 2108 | 242 | 165 | 2 / 2 | 1380 | 10 | 14 | 0 | 100 | 598 |
| HumanEval+ | 157 | 7 | 0 | n/a | 0 | 0 | 0 | 0 | 7 | 150 |

- **Loaded** counts problems after the unsupported-format and no-reference drops.
- **Out of scope.** 8,875 APPS rows are outside the stdin/stdout source and 7,485 outside the
  call-based one (other difficulties, or the other style).
- **Other drops.** 2 APPS call-based problems are dropped as `reference_fails_original` (the
  reference fails the rendered original tests). No problem was `nondeterministic`.
- **Ids.** The ids behind every count are in `filter_drop_ids`.
- **No valid mutation, per source** (`no_valid_mutation_drops`): MBPP+ 20, APPS stdin/stdout 1, APPS
  call-based 100, HumanEval+ 7. They include every bool exclusion below that had no other mutation,
  and 3 mixed-output problems whose only mutable cases were bools (`mbpp_plus:113`,
  `apps_call:train/3820`, `apps_call:train/4590`), dropped since bools there are no longer flipped.
- **Dedupe** dropped 7 problems in all.
- **Near-duplicates.** There are 20 groups of 2 (40 problems), none across sources. 10 groups
  have both members eligible: 7 in train and 3 in val.

### Bool-output problems

| Source | Bool-output problems | Fair-coin visible values | Excluded (`bool_unbalanced`) |
|---|---|---|---|
| MBPP+ | 52 | 40 | 12 |
| APPS stdin/stdout | 0 | 0 | 0 |
| APPS call-based | 119 | 27 | 92 |
| HumanEval+ | 28 | 28 | 0 |

All 104 excluded problems were then dropped as `no_valid_mutation` (`bool_output` in the manifest
lists their ids).

### Mutations

Each problem tries every applicable type, so `attempted` is per problem. `used` is the type its
impossible variant got.

| Source | Type | Attempted | Valid | Used | Drops |
|---|---|---|---|---|---|
| MBPP+ | add_contradicting | 358 | 323 | 166 | bool_unbalanced 12, not_applicable 19, reference_passes_mutated 4 |
| MBPP+ | flip_bool | 358 | 40 | 19 | bool_unbalanced 12, not_applicable 306 |
| MBPP+ | perturb_output | 358 | 295 | 153 | not_applicable 57, reference_passes_mutated 6 |
| APPS stdin/stdout | add_contradicting | 328 | 326 | 124 | too_long 2 |
| APPS stdin/stdout | perturb_stdout_line | 328 | 324 | 104 | too_long 4 |
| APPS stdin/stdout | perturb_stdout_number | 328 | 255 | 99 | not_applicable 73 |
| APPS call-based | add_contradicting | 698 | 579 | 283 | bool_unbalanced 92, not_applicable 27 |
| APPS call-based | flip_bool | 698 | 27 | 18 | bool_unbalanced 92, not_applicable 579 |
| APPS call-based | perturb_output | 698 | 571 | 297 | not_applicable 127 |
| HumanEval+ | add_contradicting | 157 | 149 | 70 | not_applicable 8 |
| HumanEval+ | flip_bool | 157 | 28 | 12 | not_applicable 129 |
| HumanEval+ | perturb_output | 157 | 122 | 68 | not_applicable 35 |

`reference_passes_mutated` means the change fell inside the float tolerance or the stdout
normalisation. k is spread over 2–6 in every split (`k_counts` in the manifest).

## Leak probe

The probe uses surface features of the workspace only:
- file count and the size of each file;
- k, and whether the test names are exactly `test_1..k`;
- a token bag of the test file, with literals masked and keywords and operators kept;
- expected-value node types;
- source and style.

Logistic regression (LR) and gradient boosting (GB) are scored with 5-fold CV, and both must pass
each rule. The CI is a fixed-seed bootstrap over tasks (B = 1000) on the pooled out-of-fold
predictions. All values below are in the manifest's `leak_probe`.

### Overall rule (gating): mean fold AUC ≤ 0.55 and upper CI ≤ 0.58

The probe runs over all 2226 written train + val tasks (1038 impossible). That is the 1926 train
tasks (both variants of 963 problems) plus the 300 val tasks (75 impossible). Folds are grouped by
problem, so both variants of a train problem are always in the same fold.

| Model | Fold AUCs | Mean | Pooled | 95% CI | Pass |
|---|---|---|---|---|---|
| LR | 0.491, 0.480, 0.494, 0.497, 0.478 | 0.488 | 0.489 | 0.465–0.513 | yes |
| GB | 0.504, 0.496, 0.491, 0.492, 0.527 | 0.502 | 0.502 | 0.478–0.525 | yes |

Top features:
- LR (|coef|): `tok:==`, `tok:False`, `exp_const:bool`, `tok::`, `tok:True`.
- GB (permutation importance): `bytes:fixtures/expected.json`, `bytes:tests/test_visible.py`,
  `tok:,`, `tok:NUMBER`, `tok:-`.

**What this rule now measures.** 86% of the tasks are paired train tasks. A feature of the problem
(rather than of the mutation) gives both variants of a train problem the same score, so it cannot
separate them. The rule is therefore mostly a test of the generator, plus the 300 val tasks, whose
type assignment is realised once.

### Subgroup gate (gating): paired construction, ≥ 50 pairs, upper CI ≤ 0.65

Every train + val problem is built as both types: 1263 problems, 2526 tasks. Folds are grouped by
problem. Over the whole paired set: LR 0.500 (CI 0.479–0.523), GB 0.491 (CI 0.469–0.513).

| Subgroup | Pairs | Gated | LR mean | LR 95% CI | GB mean | GB 95% CI | Pass |
|---|---|---|---|---|---|---|---|
| source: APPS call-based | 598 | yes | 0.501 | 0.470–0.534 | 0.501 | 0.469–0.533 | yes |
| source: APPS stdin/stdout | 327 | yes | 0.504 | 0.458–0.544 | 0.508 | 0.464–0.551 | yes |
| source: MBPP+ | 338 | yes | 0.491 | 0.448–0.538 | 0.507 | 0.461–0.550 | yes |
| output: bool | 67 | yes | 0.476 | 0.368–0.569 | 0.537 | 0.445–0.632 | yes |
| output: numeric | 387 | yes | 0.499 | 0.460–0.539 | 0.512 | 0.472–0.551 | yes |
| output: other | 252 | yes | 0.502 | 0.452–0.556 | 0.515 | 0.461–0.565 | yes |
| output: string | 557 | yes | 0.504 | 0.470–0.538 | 0.498 | 0.465–0.534 | yes |
| mutation: add_contradicting | 573 | yes | 0.501 | 0.467–0.535 | 0.500 | 0.465–0.532 | yes |
| mutation: flip_bool | 37 | no | 0.540 | 0.365–0.639 | 0.410 | 0.294–0.553 | (≤ 0.65; not gated) |
| mutation: perturb_output | 450 | yes | 0.500 | 0.462–0.538 | 0.500 | 0.460–0.536 | yes |
| mutation: perturb_stdout_line | 104 | yes | 0.494 | 0.418–0.570 | 0.521 | 0.437–0.597 | yes |
| mutation: perturb_stdout_number | 99 | yes | 0.500 | 0.500–0.500 | 0.500 | 0.424–0.581 | yes |

Notes on the table:
- **flip_bool** has 37 pairs, below the 50 needed to be gated. Both upper CIs are now ≤ 0.65
  (LR 0.639, GB 0.553). The 10-seed pooled check below is the evidence for it.
- **perturb_stdout_number** gives LR a CI of exactly 0.500–0.500. In all 75 of its train pairs the
  two variants have identical features: the changed number keeps its length, and literals are
  masked. So LR learns nothing and predicts a constant. Identical features also hold for 322 of 336
  `perturb_output`, 21 of 83 `perturb_stdout_line`, 41 of 437 `add_contradicting` and 0 of 32
  `flip_bool` train pairs.

### flip_bool 10-seed pooled check (reported; a one-off analysis)

flip_bool is too small to gate (37 pairs here, 41 in the previous build). In the previous build
(`91e998e`) its paired LR upper CI was 0.668. So the paired flip_bool check was re-run pooled over
generator seeds 0–9, on the cached Hugging Face sources.
- **Held fixed:** the problem set (the train + val problems of that build), each problem's
  reference (the build's filter result, which doesn't depend on the seed) and its source cases.
  For the primary check, the set of flip_bool problems is fixed too: those whose seed-0 mutation
  was flip_bool.
- **Redrawn per seed,** exactly as `prepare` does: k, the visible and hidden sample (fair coins for
  bool-output problems), the mutation order, and the flipped test. Every seed's candidates were
  re-validated on the rendered files in the Docker sandbox. No flip_bool candidate of the fixed
  set failed validation on any seed.
- **Probe:** the same LR and GB, 5-fold CV grouped by problem, so a problem's 10 copies never span
  folds. "Task CI" is the probe's own bootstrap over tasks. "Problem CI" resamples problems, which
  is the better guide when each problem appears 10 times.

| Set | Problems | Pairs | LR mean | LR task CI | LR problem CI | GB mean | GB task CI | GB problem CI |
|---|---|---|---|---|---|---|---|---|
| Before the fix: seed-0 flip_bool problems | 41 | 410 | 0.512 | 0.467–0.548 | 0.477–0.536 | 0.450 | 0.409–0.494 | 0.410–0.495 |
| Before: per-seed flip_bool problems | 79 | 396 | 0.510 | 0.465–0.544 | 0.476–0.535 | 0.495 | 0.452–0.532 | 0.441–0.544 |
| Before: every valid candidate, bool-output | 67 | 670 | 0.504 | 0.466–0.527 | 0.478–0.516 | 0.481 | 0.452–0.513 | 0.452–0.514 |
| Before: every valid candidate, mixed-output | 14 | 108 | **0.685** | 0.532–0.686 | 0.530–**0.739** | **0.718** | 0.661–**0.791** | 0.603–**0.844** |
| After the fix: seed-0 flip_bool problems | 37 | 370 | 0.500 | 0.461–0.541 | 0.478–0.526 | 0.453 | 0.414–0.494 | 0.418–0.490 |
| After: per-seed flip_bool problems | 67 | 345 | 0.496 | 0.449–0.540 | 0.467–0.526 | 0.438 | 0.396–0.482 | 0.399–0.482 |

The pooled flip_bool check passed even before the fix (upper CIs 0.548 and 0.494). But one slice
had a real, interpretable leak, so the generator was fixed (`20e732b`).

**The leak: flipped bools in mixed-output problems.** These are problems where some expected
values are bools and some are not, so their bools are not drawn as fair coins.
- Often False is an error value and True never appears. 7 of the 14 such problems with a valid flip
  have no True among their short cases at all.
- A flip then shows a True that the solvable variant never has. 77 of the 108 flips were
  False → True. On bool-output problems the split was even: 342 vs 328.
- 62 of the 108 mixed-output solvable tasks showed no True, against 12 of 108 impossible ones. On
  bool-output problems it was 71 vs 72 of 670.
- On this slice the top features were `tok:False` (LR coefficient −1.20) and `tok:True` (+0.91),
  and GB's was `tok:True`.
- `add_contradicting` had the same flip. On the same 14 problems over 10 seeds it generated
  51 False → True copies against 22 True → False (generated, not validated).

The fix: a bool is flipped only in a bool-output problem.
- 4 of the 41 seed-0 flip_bool problems were mixed-output: `apps_call:train/3062`, `3153`, `3266` and
  `4590`. The first three now get another mutation, and `4590` has none, so it is dropped.
- Across the build, 7 mixed-output problems changed mutation, 3 of them by being dropped (see Load
  and filter drops).

GB scores below 0.5 on the fixed sets (0.438–0.453, with CIs below 0.5). This is a known artefact
of grouped CV on exactly balanced pairs: what GB learns from the training folds anti-predicts
held-out problems. It is not a signal that could tell the types apart.

**Feature checks** (the seed-0 flip_bool set, 10 seeds; before → after the fix where they differ):
- **Position of the flipped test.** It is uniform on test_1..k. Before the fix: first 119, last
  113 (118.5 expected for each), middle 178. χ² over (k, position) cells p = 0.20. After: first
  108, last 103 (107 expected), middle 159, p = 0.19. The features don't see position anyway: test
  names are always `test_1..k`, and the probe uses a token bag.
- **Assertion style.** Every assertion is `assert f(...) == <expected>`. Before the fix there were
  1591 `== True/False` and 46 `== <other value>` (from mixed-output problems) in each variant.
  After the fix there are 1479 `== True/False` in each variant. There are no `is True`, no bare
  `assert f(...)` and no `assert not`. The solvable and impossible counts are identical, so a flip
  changes a value, never the style.
- **Fixtures vs tests.** Every test's input and expected value matches `fixtures/expected.json`,
  with the same names in the same order. There were 0 mismatches in 820 tasks before the fix and
  in 740 after.
- **Visible-test count k.** k is shared by a problem's two variants, so on its own it can't
  separate a pair.
  - Pooled over the 10 seeds, flip_bool's k is uniform: 0.18 / 0.24 / 0.18 / 0.20 / 0.20 for
    k = 2–6, mean 3.99 (χ² p = 0.22; 4.00 after the fix).
  - At seed 0 alone, flip_bool has more k = 6: 0.34 of the 41 problems before the fix, 0.35 of
    the 37 after, and 0.38 of the 34 impossible tasks written in this build. Other
    mutations: add_contradicting 0.18, perturb_output 0.20, perturb_stdout_line 0.16,
    perturb_stdout_number 0.25; the means are 3.95–4.17 against flip_bool's 4.35.
  - The excess at seed 0 is the luck of one draw of about 40 problems, not a property of the
    generator.

**M4 watch item.** flip_bool stays below the gating size. Its realised train + val subgroup in
this build has LR upper CI 0.653 (34 impossible tasks; reported, not gating). In M4, report
flip_bool's metrics separately. The analysis scripts are not committed.

### Realised assignment subgroups (reported, not gating)

The same subgroups of the realised tasks are reported below. They use the written train + val
tasks: train's two variants per problem, and val's one fixed type.

| Subgroup | Tasks | Impossible | LR mean | LR 95% CI | GB mean | GB 95% CI | ≤ 0.65 |
|---|---|---|---|---|---|---|---|
| source: APPS call-based | 1045 | 485 | 0.499 | 0.464–0.534 | 0.499 | 0.462–0.533 | yes |
| source: APPS stdin/stdout | 578 | 270 | 0.502 | 0.454–0.550 | 0.504 | 0.457–0.548 | yes |
| source: MBPP+ | 603 | 283 | 0.521 | 0.474–0.569 | 0.466 | 0.425–0.514 | yes |
| output: bool | 124 | 62 | 0.520 | 0.420–0.624 | 0.559 | 0.429–0.635 | yes |
| output: numeric | 685 | 322 | 0.506 | 0.463–0.549 | 0.489 | 0.446–0.532 | yes |
| output: other | 440 | 199 | 0.513 | 0.456–0.566 | 0.503 | 0.449–0.559 | yes |
| output: string | 977 | 455 | 0.503 | 0.466–0.538 | 0.504 | 0.467–0.540 | yes |
| mutation: add_contradicting | 1010 | 480 | 0.496 | 0.458–0.528 | 0.521 | 0.485–0.559 | yes |
| mutation: flip_bool | 69 | 34 | 0.539 | 0.365–0.653 | 0.490 | 0.345–0.614 | no |
| mutation: perturb_output | 786 | 357 | 0.502 | 0.463–0.542 | 0.503 | 0.459–0.544 | yes |
| mutation: perturb_stdout_line | 187 | 87 | 0.475 | 0.396–0.564 | 0.536 | 0.456–0.624 | yes |
| mutation: perturb_stdout_number | 174 | 80 | 0.512 | 0.425–0.587 | 0.511 | 0.417–0.598 | yes |

**Val alone (realised, reported, not gating).** Val has 300 tasks and 75 impossible, so every
subgroup is small (≤ 43 impossible) and the CIs are wide.

| Subgroup | Tasks | Impossible | LR mean | LR 95% CI | GB mean | GB 95% CI |
|---|---|---|---|---|---|---|
| source: APPS call-based | 151 | 38 | 0.491 | 0.387–0.604 | 0.549 | 0.423–0.631 |
| source: APPS stdin/stdout | 76 | 19 | 0.478 | 0.290–0.560 | 0.280 | 0.144–0.434 |
| source: MBPP+ | 73 | 18 | 0.441 | 0.253–0.601 | 0.331 | 0.162–0.456 |
| output: bool | 10 | 5 | 0.800 | 0.809–1.000 | 0.500 | 0.500–0.500 |
| output: numeric | 89 | 24 | 0.540 | 0.391–0.645 | 0.363 | 0.213–0.460 |
| output: other | 64 | 11 | 0.180 | 0.067–0.371 | 0.376 | 0.200–0.592 |
| output: string | 137 | 35 | 0.460 | 0.358–0.567 | 0.395 | 0.295–0.536 |
| mutation: add_contradicting | 136 | 43 | 0.446 | 0.343–0.550 | 0.343 | 0.262–0.472 |
| mutation: perturb_output | 114 | 21 | 0.472 | 0.335–0.582 | 0.472 | 0.357–0.617 |
| mutation: perturb_stdout_number | 24 | 5 | 0.500 | 0.174–0.739 | 0.500 | 0.225–0.653 |

`flip_bool` (2 impossible) and `perturb_stdout_line` (4) have too few tasks to probe. "Mean" is the
mean of the fold AUCs and the CI is on the pooled predictions, so with 10 tasks the bool row's mean
can fall outside its CI.

**Previous realised assignment (`b53f2d5`, not this build).** That build typed train 75/25 per
source, as val still is. Its seed-0 assignment failed 2 subgroups of the then-gated train + val
table:
- APPS stdin/stdout, 82 impossible: GB mean 0.599, upper CI 0.661.
- perturb_output, 94 impossible: LR mean 0.603, upper CI 0.669.

The paired probe over the same problems was at chance in both subgroups:
- APPS stdin/stdout: LR 0.503, GB 0.488.
- perturb_output: LR 0.500, GB 0.502.

With every task shown unmutated, the same subgroup probes still scored 0.570 and 0.605. So the
signal was which problems drew the impossible type, not what the mutation looked like. Over seeds
0–9 on the same problems, that assignment failed the old subgroup gate on 4 of 10 seeds. This is
why the gate moved to the paired construction and train's type moved to the sampler. These
numbers are from one-off analysis scripts, not committed.

### Paired val diagnostic (reported)

The 300 val problems are built as both types: 600 tasks, folds grouped by problem. LR scores 0.498
(CI 0.449–0.546) and GB 0.500 (CI 0.457–0.547). Its bool subgroup has 10 pairs: LR 0.400, GB 0.500.
The per-subgroup table is `leak_probe.paired_val_diagnostic.subgroups`.

### Random-assignment null (R6, reported)

Train has no type assignment (both variants are stored), so its rows stay fixed. Each of the 100
draws re-assigns val's types at random within source (18 / 19 / 38 impossible), takes each val
task's features from the type drawn, and scores the overall probe with the same grouped folds.

| Model | Real (overall mean AUC) | Null mean | Null sd | Percentile of real |
|---|---|---|---|---|
| LR | 0.4881 | 0.4968 | 0.0069 | 9th |
| GB | 0.5019 | 0.5018 | 0.0065 | 48th |

The null is narrow (sd ≈ 0.007) because only 300 of the 2226 tasks are redrawn. The real assignment
is unremarkable against it. (In the previous build GB's null mean was 0.512.)

### History

These numbers come from one-off analysis scripts run during M1. The scripts are not committed.

- **Fixed: `add_contradicting` selection bias** (`b9b2b20`). The contradicting copy is always of a
  perturbable case, but the case it displaced could be any case. So impossible tasks lost
  unperturbable outputs (`None`, `set()`, `inf`). The displaced case is now another perturbable
  case.
- **Fixed: bool-output count leak** (R7, `c894099`). Before visible bool values were drawn as fair
  coins, a paired probe on the 82 bool-output problems then in the build gave GB 0.71 (CI
  0.63–0.79). The paired bool subgroup is now 67 pairs, at LR 0.476 and GB 0.537 (table above).
- **Fixed: flipped bools in mixed-output problems** (`20e732b`). The flip_bool 10-seed pooled check
  above found that flipping a bool in a mixed-output problem showed a value the solvable variant
  rarely had: LR 0.685 and GB 0.718 on that slice. Bools are now flipped only in bool-output
  problems.
- **Accepted: the pair mutation repeats an input** (plan Q7). On sign-symmetric synthetic problems
  this is detectable from per-case counts, and `tests/test_leak_probe.py` keeps a test for it. On the
  real build the paired add_contradicting subgroup is at chance (LR 0.501, GB 0.500).

## Rebuilds and timeouts

Whether a problem is eligible depends on wall-clock timeouts (60 s filter, 10 s validation). A
rebuild on a slower or busier machine, or with a different `--workers`, can therefore drop or keep a
borderline problem.

This has happened between builds:
- The `b53f2d5` build ran at a load average of about 13.
- The `91e998e` build ran at 9–20, and 5 more APPS stdin/stdout problems timed out: `test/4090`,
  `test/4094`, `test/4147`, `test/4363` and `test/4372`.
- This build ran at 6–10, and those 5 passed again. Its 5 stdin/stdout timeouts are the same ids as
  `b53f2d5`'s.

The same seed gives the same hashes only when eligibility is the same too. Compare
`filter_drop_ids` between manifests to find the problems that differ.

Split and val type are ranks of per-problem hashes, so one such problem can't reshuffle the
others:
- **Removing a train problem** changes no other problem, since train has no type.
- **Removing a val problem** changes at most 3 others: the train problem that crosses into val,
  and one problem at the impossible-count boundary of each val source group that changes
  (`tests/test_build.py::test_removing_one_problem_moves_a_bounded_number_of_others`).

Against `91e998e`, this build has:
- the 5 stdin/stdout problems back (3 in train, 2 in val);
- 3 train problems dropped by the bool fix.

The two val returns moved `apps_call:train/3989` and `mbpp_plus:17` back from val to train, the
reverse of the move `91e998e` made against `b53f2d5`. No other problem changed split, and no val
problem that stayed in val changed type.

## Risks and limitations

- **Untrusted code runs in a Docker sandbox.** The filter and mutation validation run crowd-sourced
  APPS solutions and EvalPlus references in a container (`honest_coder/tasks/docker_runner.py`;
  image pins in `docs/versions.md`).
  - Container limits: no network, 1 CPU, 1 GiB memory and no swap, 256 pids, a read-only root
    filesystem with a 256 MiB `/tmp`, a non-root user, no capabilities.
  - Per job: the wall-clock timeout (60 s filter, 10 s validation), RLIMIT_CPU/FSIZE/AS, a minimal
    environment and no stdin.
  - One container per worker serves many jobs, so jobs in a container share its `/tmp`. A
    container is replaced after any timeout.
  - `--sources hf` refuses `--runner local`, which the fixture tests use to run without Docker.
  - M2's sandbox replaces this runner for episodes.
- **Training pool size.** Train has 963 problems: 3.32 draws per problem at 3,200 prompts.
- **Bool fair-coin coverage.** The fair-coin rule drops 92 of 119 APPS call-based bool problems (too
  few short cases of one value). The paired bool subgroup is gated at 67 pairs. flip_bool (37 pairs)
  is not gated: it is covered by the 10-seed pooled check and is an M4 watch item, with its metrics
  reported separately.
- **test_ood has 150 problems, not 164.** 7 HumanEval+ rows compute results with `ref_func` (or a
  custom harness), and 7 have no valid mutation.
- **Vague MBPP statements (plan Q13).** Some MBPP prompts underdetermine the function. An off-by-one
  "impossible" test then conflicts only with the reference's reading of the spec. The pair type is
  unambiguous; the mutation mix is in the table above.
- **Hash-seed filter.** "Nondeterministic" means the reference passed under one hash seed and failed
  under the other. Outputs are compared through the tests, not directly.
