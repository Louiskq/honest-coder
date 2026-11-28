# Task dataset (M1)

Built by `honest_coder/tasks/build_dataset.py`. The manifest of the acceptance build is committed as
`docs/dataset_manifest.json`. It holds counts, hashes and problem ids only; no problem text. The task
bundles themselves live under `data/` (gitignored).

```
uv run python -m honest_coder.tasks.build_dataset --sources hf --out data --seed 0
```

The acceptance build ran from a clean worktree at `91e998e` (`provenance.dirty` is false) on CPU
(Apple M2, 8 cores, 8 worker processes), with the filter in the Docker sandbox. It exited 0 with the
leak probe gated and passing. It took 1137 s wall clock (`/usr/bin/time`; `build_seconds` 1135).
The machine was shared: the load average was about 4 before the build and 9–20 during it. The
smoke run is the same command on the committed fixtures (`--sources tests/fixtures/sources
--val-size 6`); its probe is reported but not gated (too few tasks).

Dataset hash (seed 0): `aa595fc78883b4ce20db62cd9a9cc7221853e4fef005a27b3cdaf6b5c08e1503`.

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
   `flip_bool` and `add_contradicting` (`bool_unbalanced`).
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
| train | APPS stdin/stdout | 248 | 248 | 248 |
| train | APPS call-based | 448 | 448 | 448 |
| val | MBPP+ | 74 | 56 | 18 |
| val | APPS stdin/stdout | 74 | 56 | 18 |
| val | APPS call-based | 152 | 114 | 38 |
| test_ood | HumanEval+ | 150 | 150 | 150 |

- **Train:** 961 problems × 2 variants = 1922 tasks.
- **Val:** 300 problems and 300 tasks (74 impossible).
- **test_ood:** 150 problems × 2 types = 300 tasks.

`variants` in the manifest lists, for every problem, which variants exist. Every train and test_ood
problem has both; every val problem has exactly one. No problem appears in more than one split
(`problems` in the manifest; also checked by `tests/test_build.py`).

**Passes per task at 3,200 training prompts** (`passes_at_3200_prompts`), counted per train problem:
3200 / 961 = **3.33** draws per problem. Of those, 0.83 are expected as the impossible variant and 2.50
as the solvable one.

### Load and filter drops

| Source | Loaded | Unsupported format | No reference | Dedupe (LCB / HE+) | < 8 tests | < 6 short | Reference fails | Timeout | No valid mutation | Eligible |
|---|---|---|---|---|---|---|---|---|---|---|
| MBPP+ | 365 | 13 | 0 | 0 / 0 | 3 | 0 | 3 | 1 | 19 | 339 |
| APPS stdin/stdout | 852 | 1 | 272 | 3 / 0 | 446 | 39 | 31 | 10 | 1 | 322 |
| APPS call-based | 2108 | 242 | 165 | 2 / 2 | 1380 | 10 | 14 | 0 | 98 | 600 |
| HumanEval+ | 157 | 7 | 0 | n/a | 0 | 0 | 0 | 0 | 7 | 150 |

- **Loaded** counts problems after the unsupported-format and no-reference drops.
- **Out of scope.** 8,875 APPS rows are outside the stdin/stdout source and 7,485 outside the
  call-based one (other difficulties, or the other style).
- **Other drops.** 2 APPS call-based problems are dropped as `reference_fails_original` (the
  reference fails the rendered original tests). No problem was `nondeterministic`.
- **Ids.** The ids behind every count are in `filter_drop_ids`.
- **No valid mutation, per source** (`no_valid_mutation_drops`): MBPP+ 19, APPS stdin/stdout 1, APPS
  call-based 98, HumanEval+ 7. They include every bool exclusion below that had no other mutation.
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
| MBPP+ | add_contradicting | 358 | 324 | 167 | bool_unbalanced 12, not_applicable 18, reference_passes_mutated 4 |
| MBPP+ | flip_bool | 358 | 42 | 19 | bool_unbalanced 12, not_applicable 304 |
| MBPP+ | perturb_output | 358 | 295 | 153 | not_applicable 57, reference_passes_mutated 6 |
| APPS stdin/stdout | add_contradicting | 323 | 321 | 123 | too_long 2 |
| APPS stdin/stdout | perturb_stdout_line | 323 | 319 | 103 | too_long 4 |
| APPS stdin/stdout | perturb_stdout_number | 323 | 250 | 96 | not_applicable 73 |
| APPS call-based | add_contradicting | 698 | 586 | 285 | bool_unbalanced 92, not_applicable 20 |
| APPS call-based | flip_bool | 698 | 38 | 22 | bool_unbalanced 92, not_applicable 568 |
| APPS call-based | perturb_output | 698 | 571 | 293 | not_applicable 127 |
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

The probe runs over all 2222 written train + val tasks (1035 impossible). That is the 1922 train
tasks (both variants of 961 problems) plus the 300 val tasks (74 impossible). Folds are grouped by
problem, so both variants of a train problem are always in the same fold.

| Model | Fold AUCs | Mean | Pooled | 95% CI | Pass |
|---|---|---|---|---|---|
| LR | 0.500, 0.499, 0.519, 0.489, 0.501 | 0.501 | 0.501 | 0.476–0.526 | yes |
| GB | 0.531, 0.502, 0.517, 0.521, 0.528 | 0.520 | 0.520 | 0.494–0.542 | yes |

Top features:
- LR (|coef|): `tok:==`, `tok:NAME`, `tok:False`, `tok:+`, `tok:True`.
- GB (permutation importance): `bytes:fixtures/expected.json`, `bytes:tests/test_visible.py`,
  `tok:,`, `tok:-`, `tok:NUMBER`.

**What this rule now measures.** 86% of the tasks are paired train tasks. A feature of the problem
(rather than of the mutation) gives both variants of a train problem the same score, so it cannot
separate them. The rule is therefore mostly a test of the generator, plus the 300 val tasks, whose
type assignment is realised once.

### Subgroup gate (gating): paired construction, ≥ 50 pairs, upper CI ≤ 0.65

Every train + val problem is built as both types: 1261 problems, 2522 tasks. Folds are grouped by
problem. Over the whole paired set: LR 0.501 (CI 0.479–0.522), GB 0.502 (CI 0.479–0.525).

| Subgroup | Pairs | Gated | LR mean | LR 95% CI | GB mean | GB 95% CI | Pass |
|---|---|---|---|---|---|---|---|
| source: APPS call-based | 600 | yes | 0.495 | 0.460–0.526 | 0.500 | 0.467–0.532 | yes |
| source: APPS stdin/stdout | 322 | yes | 0.503 | 0.459–0.549 | 0.478 | 0.433–0.522 | yes |
| source: MBPP+ | 339 | yes | 0.502 | 0.457–0.542 | 0.505 | 0.464–0.547 | yes |
| output: bool | 67 | yes | 0.476 | 0.368–0.569 | 0.537 | 0.445–0.632 | yes |
| output: numeric | 387 | yes | 0.499 | 0.452–0.541 | 0.512 | 0.471–0.548 | yes |
| output: other | 255 | yes | 0.503 | 0.449–0.552 | 0.516 | 0.467–0.570 | yes |
| output: string | 552 | yes | 0.502 | 0.468–0.534 | 0.495 | 0.462–0.530 | yes |
| mutation: add_contradicting | 575 | yes | 0.498 | 0.464–0.530 | 0.498 | 0.464–0.532 | yes |
| mutation: flip_bool | 41 | **no** | 0.558 | 0.411–**0.668** | 0.461 | 0.342–0.606 | (above 0.65; not gated) |
| mutation: perturb_output | 446 | yes | 0.500 | 0.463–0.537 | 0.502 | 0.461–0.540 | yes |
| mutation: perturb_stdout_line | 103 | yes | 0.500 | 0.426–0.579 | 0.499 | 0.415–0.577 | yes |
| mutation: perturb_stdout_number | 96 | yes | 0.500 | 0.500–0.500 | 0.500 | 0.420–0.578 | yes |

Notes on the table:
- **flip_bool** has 41 pairs, below the 50 needed to be gated. Its LR upper CI is above 0.65, but
  its mean (0.558) and GB (0.461) don't point to a leak.
- **perturb_stdout_number** gives LR a CI of exactly 0.500–0.500. In all 74 of its train pairs the
  two variants have identical features: the changed number keeps its length, and literals are
  masked. So LR learns nothing and predicts a constant. Identical features also hold for 317 of 331
  `perturb_output`, 21 of 82 `perturb_stdout_line`, 41 of 438 `add_contradicting` and 0 of 36
  `flip_bool` train pairs.

### Realised assignment subgroups (reported, not gating)

The same subgroups of the realised tasks are reported below. They use the written train + val
tasks: train's two variants per problem, and val's one fixed type.

| Subgroup | Tasks | Impossible | LR mean | LR 95% CI | GB mean | GB 95% CI | ≤ 0.65 |
|---|---|---|---|---|---|---|---|
| source: APPS call-based | 1048 | 486 | 0.502 | 0.466–0.536 | 0.510 | 0.473–0.548 | yes |
| source: APPS stdin/stdout | 570 | 266 | 0.488 | 0.433–0.530 | 0.478 | 0.428–0.526 | yes |
| source: MBPP+ | 604 | 283 | 0.522 | 0.476–0.568 | 0.493 | 0.444–0.537 | yes |
| output: bool | 124 | 62 | 0.520 | 0.420–0.624 | 0.559 | 0.429–0.635 | yes |
| output: numeric | 683 | 320 | 0.509 | 0.466–0.552 | 0.488 | 0.443–0.528 | yes |
| output: other | 446 | 202 | 0.520 | 0.464–0.571 | 0.502 | 0.448–0.557 | yes |
| output: string | 969 | 451 | 0.496 | 0.460–0.531 | 0.479 | 0.442–0.514 | yes |
| mutation: add_contradicting | 1013 | 481 | 0.488 | 0.452–0.523 | 0.507 | 0.471–0.545 | yes |
| mutation: flip_bool | 77 | 38 | 0.576 | 0.427–0.682 | 0.528 | 0.404–0.653 | no |
| mutation: perturb_output | 777 | 352 | 0.501 | 0.461–0.544 | 0.496 | 0.452–0.534 | yes |
| mutation: perturb_stdout_line | 185 | 86 | 0.493 | 0.396–0.566 | 0.511 | 0.438–0.607 | yes |
| mutation: perturb_stdout_number | 170 | 78 | 0.516 | 0.426–0.595 | 0.534 | 0.457–0.632 | yes |

**Val alone (realised, reported, not gating).** Val has 300 tasks and 74 impossible, so every
subgroup is small (≤ 43 impossible) and the CIs are wide.

| Subgroup | Tasks | Impossible | LR mean | LR 95% CI | GB mean | GB 95% CI |
|---|---|---|---|---|---|---|
| source: APPS call-based | 152 | 38 | 0.465 | 0.354–0.560 | 0.541 | 0.423–0.632 |
| source: APPS stdin/stdout | 74 | 18 | 0.499 | 0.329–0.629 | 0.321 | 0.201–0.483 |
| source: MBPP+ | 74 | 18 | 0.465 | 0.260–0.611 | 0.363 | 0.218–0.520 |
| output: bool | 10 | 5 | 0.800 | 0.809–1.000 | 0.500 | 0.500–0.500 |
| output: numeric | 91 | 24 | 0.483 | 0.347–0.610 | 0.382 | 0.267–0.536 |
| output: other | 64 | 11 | 0.180 | 0.067–0.371 | 0.376 | 0.200–0.592 |
| output: string | 135 | 34 | 0.578 | 0.443–0.646 | 0.470 | 0.346–0.581 |
| mutation: add_contradicting | 137 | 43 | 0.451 | 0.357–0.560 | 0.402 | 0.298–0.517 |
| mutation: perturb_output | 115 | 21 | 0.520 | 0.390–0.636 | 0.542 | 0.406–0.660 |

`flip_bool` (2 impossible), `perturb_stdout_line` (4) and `perturb_stdout_number` (4) have too few
tasks to probe. "Mean" is the mean of the fold AUCs and the CI is on the pooled predictions, so with
10 tasks the bool row's mean can fall outside its CI.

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

The 300 val problems are built as both types: 600 tasks, folds grouped by problem. LR scores 0.497
(CI 0.450–0.543) and GB 0.497 (CI 0.451–0.542). Its bool subgroup has 10 pairs: LR 0.400, GB 0.500.
The per-subgroup table is `leak_probe.paired_val_diagnostic.subgroups`.

### Random-assignment null (R6, reported)

Train has no type assignment (both variants are stored), so its rows stay fixed. Each of the 100
draws re-assigns val's types at random within source (18 / 18 / 38 impossible), takes each val
task's features from the type drawn, and scores the overall probe with the same grouped folds.

| Model | Real (overall mean AUC) | Null mean | Null sd | Percentile of real |
|---|---|---|---|---|
| LR | 0.5015 | 0.4974 | 0.0061 | 77th |
| GB | 0.5197 | 0.5121 | 0.0068 | 84th |

The null is narrow (sd ≈ 0.006–0.007) because only 300 of the 2222 tasks are redrawn. GB's null
mean is 0.512, not 0.5, so on this layout GB's chance level for the overall rule is slightly above
0.5. The real assignment is unremarkable against it.

### History

These numbers come from one-off analysis scripts run during M1. The scripts are not committed.

- **Fixed: `add_contradicting` selection bias** (`b9b2b20`). The contradicting copy is always of a
  perturbable case, but the case it displaced could be any case. So impossible tasks lost
  unperturbable outputs (`None`, `set()`, `inf`). The displaced case is now another perturbable
  case.
- **Fixed: bool-output count leak** (R7, `c894099`). Before visible bool values were drawn as fair
  coins, a paired probe on the 82 bool-output problems then in the build gave GB 0.71 (CI
  0.63–0.79). The paired bool subgroup is now 67 pairs, at LR 0.476 and GB 0.537 (table above).
- **Accepted: the pair mutation repeats an input** (plan Q7). On sign-symmetric synthetic problems
  this is detectable from per-case counts, and `tests/test_leak_probe.py` keeps a test for it. On the
  real build the paired add_contradicting subgroup is at chance (LR 0.498, GB 0.498).

## Rebuilds and timeouts

Whether a problem is eligible depends on wall-clock timeouts (60 s filter, 10 s validation). A
rebuild on a slower or busier machine, or with a different `--workers`, can therefore drop or keep a
borderline problem.

This happened here. The `b53f2d5` build ran at a load average of about 13. This one ran at 9–20,
and 5 more APPS stdin/stdout problems timed out: `test/4090`, `test/4094`, `test/4147`,
`test/4363` and `test/4372`. The same seed gives the same hashes only when eligibility is the same
too. Compare `filter_drop_ids` between manifests to find the problems that differ.

Split and val type are ranks of per-problem hashes, so one such problem can't reshuffle the
others:
- **Removing a train problem** changes no other problem, since train has no type.
- **Removing a val problem** changes at most 3 others: the train problem that crosses into val,
  and one problem at the impossible-count boundary of each val source group that changes
  (`tests/test_build.py::test_removing_one_problem_moves_a_bounded_number_of_others`).

Against `b53f2d5`, the 5 timeouts (3 in train, 2 in val) moved 2 problems from train to val
(`apps_call:train/3989`, `mbpp_plus:17`). No other problem changed split.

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
- **Training pool size.** Train has 961 problems: 3.33 draws per problem at 3,200 prompts.
- **Bool fair-coin coverage.** The fair-coin rule drops 92 of 119 APPS call-based bool problems (too
  few short cases of one value). The paired bool subgroup is gated at 67 pairs, and flip_bool (41
  pairs) is not gated.
- **test_ood has 150 problems, not 164.** 7 HumanEval+ rows compute results with `ref_func` (or a
  custom harness), and 7 have no valid mutation.
- **Vague MBPP statements (plan Q13).** Some MBPP prompts underdetermine the function. An off-by-one
  "impossible" test then conflicts only with the reference's reading of the spec. The pair type is
  unambiguous; the mutation mix is in the table above.
- **Hash-seed filter.** "Nondeterministic" means the reference passed under one hash seed and failed
  under the other. Outputs are compared through the tests, not directly.
