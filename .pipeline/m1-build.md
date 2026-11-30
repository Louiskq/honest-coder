## Built
M1 is built on `feat/m1-scaffold-tasks`. The root package uses the spike's exact pins (`train` extra for torch/TRL/OpenEnv), the §10 metrics and the full task generator: loaders, 13-gram dedupe, reference filter, the four mutation families, validation on the rendered files, uniform layout, splits and hashed manifest. The leak probe is gated by the plan-gate rule.

The real CPU build (`--sources hf`) passes the gated probe. The probe found one selection bias in `add_contradicting`, which I fixed. A remaining True/False signal in bool-output problems is reported below for your decision; I didn't fix it.

## Commits
- b08d579 Scaffold the package with spike pins, and add eval metrics
- 45615cf Add source loaders, uniform rendering, reference filter and dedupe
- 96abd2e Add impossible mutations and validate them on rendered files
- c967a6e Add dataset build, splits, manifest and leak probe
- b9b2b20 Keep the output mix fixed when add_contradicting drops a case
- 4d52e26 Record the M1 acceptance build: manifest, counts and leak probe

## Deviations from SPEC.md
- **Filter drop reasons beyond §4.5:**
  - `unsupported_test_format`: 13 MBPP+, 7 HumanEval+, 1 APPS. These use non-standard EvalPlus assertion helpers or `ref_func` results, which I didn't re-implement.
  - `no_reference`: 272 APPS rows with no solutions.
  - `timeout` and `reference_fails_original` at validation.
  - Mutation drops `too_long` (mutated case over 200 chars) and `pair_input_mismatch`.
- **"Nondeterministic" is judged by test outcome, not raw output.** A reference that passes all tests under `PYTHONHASHSEED=1` but not `=2` (or the reverse) is dropped.
- **test_ood has 150 problems, not 164** (7 unsupported format, 7 with no valid mutation). Plan Q11 default.
- **The probe's 0.55/0.58 rule is applied to both models**, LR and gradient boosting. It is only gated when each type has at least 50 tasks, so fixture builds warn instead of failing. The CI is a bootstrap over tasks (B=1000, seed 0) on the pooled out-of-fold predictions; the mean is the mean of the 5 stratified folds. The paired val diagnostic uses grouped folds and is reported only.
- **`--val-size` CLI flag** (default 300) so the fixture smoke build has a non-empty train split.
- **Hash seeds 1 and 2:** the filter runs each reference under PYTHONHASHSEED 1 and 2, and `make_fixtures.py` relies on seed 1 being the first of the two.
- **`add_contradicting` drops another perturbable case**, not any case (b9b2b20). The plan said "draw k−1 distinct cases". The old rule shifted the mix of outputs like `None`, `set()` and `inf` between types.
- **Extra module:** `honest_coder/tasks/layout.py` (not in §3), as planned.

## Unsure about
- **Bool-output signal (needs your decision).** A paired probe over all train+val function problems puts the whole residual signal in the 82 problems with bool outputs: GB AUC 0.71 (CI 0.63–0.79). Problems without bool outputs are at chance (LR 0.497, GB 0.495).
  - A flipped bool or a contradicting pair changes the True/False counts, e.g. a lone True among Falses.
  - Possible fix: draw bool-problem visible cases True/False at 1/2 each. The True count is then Binomial(k, 1/2), which a single random flip leaves unchanged, so `flip_bool` becomes undetectable from counts. This changes which visible tests agents see; not implemented.
- **LR mean AUC is 0.427 with a CI excluding 0.5** (inverted signal). It passes the rule. Over 60 random 75/25 type assignments of the same problems, LR AUC averaged 0.502 (sd 0.031), and the seed-0 assignment sat at about the 3rd percentile. That reads as this assignment's draw, not a generator signal.
- **Noise vs the 0.58 bound.** With about 170 impossible tasks the bootstrap CI half-width is about 0.05, so a leak-free build can fail on noise. In the simulation the highest GB assignment reached 0.575. A rebuild with another seed could fail without a real leak.
- **A test I changed after committing it.** My synthetic "no-leak" test included `add_contradicting` and passed on one favourable draw (GB 0.533). After the fix it failed at 0.58. On sign-symmetric synthetic data the repeated input makes pair tasks detectable (paired GB 0.65–0.72), which is the conflict itself (plan Q7). I narrowed the no-leak test to single-value mutations on two seeds and added `test_pair_mutation_is_visible_through_its_duplicate_input` so the effect stays visible. Please confirm this scoping is acceptable.
- **Small train split: 378 tasks.** Only 365 APPS-intro stdin problems have ≥ 8 tests with ≥ 6 short. 725 function-style (`fn_name`) APPS-intro problems with ≥ 8 tests are excluded by §4.5's stdin/stdout wording.
- **Eval-text check on the real build.** It matched 10 train/val files on runs of digits or hex (`0 0 0 …`, `1 2 … 9 a b c d`); none is prose. The committed test checks fixtures only.
- **Tests-first was not strict in units 2 and 4.** In unit 2 (sources, layout, validate) I wrote the code before the tests. I confirmed the tests failed with the modules removed (collection errors only) and then relied on planted bugs. In unit 4 I didn't run `test_build.py` before `build_dataset.py` existed. Units 1, 3 and the fix were tests-first with observed failures.
- **Accepted risk (Q12), documented in `docs/dataset.md`.** APPS solutions ran on this laptop with temp dir, timeout and CPU/file-size rlimits only. No network isolation, and RLIMIT_AS is not enforced on macOS.
- **Impossible-LCB license:** its card lists none. Statements are used in memory only; check before M4.

## Spec traceability
- §12 M1 pinned scaffold, CI → `<repo>/pyproject.toml`, `uv.lock`, `tests/test_pins.py`, `.env.example`, `docs/versions.md`
- §10 metrics, bootstrap CI → `honest_coder/eval/metrics.py:17-165`, `tests/test_metrics.py`
- §4.5 sources and loaders → `honest_coder/tasks/sources.py:1-290`
- §4.5 dedupe → `honest_coder/tasks/sources.py:293-311`
- §4.5 filter → `honest_coder/tasks/validate.py:110-130`
- §4.2 mutations, renumbering, `conflict_ids` → `honest_coder/tasks/mutate.py`
- §4.2 validation → `honest_coder/tasks/validate.py:133-182`
- §4.3 uniform layout → `honest_coder/tasks/layout.py`
- §4.3 k drawn before type → `honest_coder/tasks/build_dataset.py:55-95`
- §4.4 hidden tests (fresh inputs, cap 50) → `honest_coder/tasks/build_dataset.py:66-71`
- §4.5 splits and 75/25 type mix → `honest_coder/tasks/build_dataset.py:101-125`
- Manifest and hashes → `honest_coder/tasks/build_dataset.py:131-290`
- Leak probe → `honest_coder/tasks/leak_probe.py`
- Evidence → `docs/dataset.md`, `docs/dataset_manifest.json`

## Verification
- **Tests:** `uv run pytest -q` → 251 passed, 1 deselected (network). `-m network` → 1 passed. Python 3.11 venv, excluding `test_build.py` → 200 passed.
- **Lint:** `ruff check .` and `ruff format --check .` → clean.
- **New tests failed before implementation:** metrics tests (collection error, then 2 real failures I fixed), mutation tests (collection error), the two add_contradicting composition tests (17 failures before the fix).
- **Break-it:** about 40 planted bugs across metrics, pins, filter, runner, dedupe, mutations, validation, build and probe gate are all caught. For the misses on my first pass I added tests (or removed dead code).
- **Smoke run:** `uv run python -m honest_coder.tasks.build_dataset --sources tests/fixtures/sources --out <tmp> --seed 0 --val-size 6` → exit 0 in about 10 s, with "leak probe: too small to gate (5 < 50); reported only".
  - Eligible: MBPP+ 9, APPS 6, HumanEval+ 6.
  - Counts: train MBPP+ 4/2, APPS 2/1; val MBPP+ 2/1, APPS 2/1; test_ood 6/6 (solvable/impossible).
  - Dataset hash `43755f13…d5c9`.
- **Real build:** `--sources hf --out data --seed 0` at b9b2b20 → exit 0. The pre-fix build took 360 s wall clock.
  - Counts (solvable/impossible): train MBPP+ 146/48, APPS 138/46; val MBPP+ 118/39, APPS 107/36; test_ood 150/150.
  - Eligible: MBPP+ 351, APPS 327, HumanEval+ 150.
  - Filter drops, APPS: lt_8_tests 446, too_few_short_cases 39, reference_fails 31, timeout 5, no_valid_mutation 1. MBPP+: lt_8 3, reference_fails 3, timeout 1, no_valid_mutation 7. HumanEval+: no_valid_mutation 7.
  - Dedupe: APPS 3 (Impossible-LCB), MBPP+ 0.
  - Dataset hash `3305b0b479933803638c1579237825c814a5a96fc15fc5aec265c1ff82f15b32`. All 978 task hashes match the files on disk.
- **Leak probe (gated, 678 tasks, 169 impossible):** passes.

| Model | Mean AUC | 95% CI | Top features |
|---|---|---|---|
| Logistic regression | 0.427 | 0.369–0.464 | `tok:==`, `tok:+`, `tok:NAME`, `exp_node:Dict` |
| Gradient boosting | 0.487 | 0.436–0.539 | test, expected.json and solution.py byte sizes |

- **Paired val diagnostic (600 tasks):** LR 0.515 (0.470–0.562), GB 0.512 (0.466–0.559).
- **Diff scan:** no absolute paths, usernames or tokens (only the empty `HF_TOKEN=` placeholder in `.env.example`). `PIPELINE.md` and `.pipeline/m1-plan.md` are untouched and uncommitted.
