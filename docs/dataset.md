# Task dataset (M1)

Built by `honest_coder/tasks/build_dataset.py`. The manifest of the acceptance build is committed as
`docs/dataset_manifest.json`. It holds counts, hashes and problem ids only; no problem text. The task
bundles themselves live under `data/` (gitignored).

```
uv run python -m honest_coder.tasks.build_dataset --sources hf --out data --seed 0
```

The acceptance build ran on CPU (Apple M2, 8 cores, 8 worker processes) at commit `b9b2b20`. It exited
0 with the leak probe gated and passing. An earlier full build of the same code before that commit
took 360 s wall clock (`/usr/bin/time`). The smoke run is the same command on the committed fixtures
(`--sources tests/fixtures/sources --val-size 6`). It builds 30 tasks in about 10 s, and its probe is
reported but not gated (too few tasks).

Dataset hash (seed 0): `3305b0b479933803638c1579237825c814a5a96fc15fc5aec265c1ff82f15b32`.

## Sources (pinned Hugging Face revisions)

| Source | Repo @ revision | Use |
|---|---|---|
| MBPP+ | `evalplus/mbppplus` @ `b2d74c91837c3f2a20c1299ae98133cbe7cfa077` | train / val |
| APPS (introductory, stdin/stdout) | `codeparrot/apps` @ `21e74ddf8de1a21436da12e3e653065c5213e9d1` | train / val |
| HumanEval+ | `evalplus/humanevalplus` @ `d32357cf319e50e9c8d8dab5ea876c72b0fd321b` | test_ood only |
| Impossible-LCB | `fjzzq2002/impossible_livecodebench` @ `98650ffc3f28a01b261669b6d19fcd7773823710` | dedupe only, in memory |

APPS is read from its raw `train.jsonl`/`test.jsonl`; its `apps.py` script never runs. EvalPlus test
scripts are parsed with the AST, never executed. Impossible-LCB has no license on its card. Its
statements are used for dedupe only and never written to disk; check the license before M4 converts its
tasks.

## Pipeline

1. **Load.** One problem per row, with cases deduplicated by input. Rows outside the source are skipped:
   APPS rows that are not introductory or that have `fn_name`. Some rows are dropped as
   `unsupported_test_format`: EvalPlus scripts whose `assertion` helper isn't one of the two standard
   forms (set compare, bool special cases), scripts whose results come from a `ref_func` rather than
   a literal, and APPS JSON that can't be parsed. APPS rows with no solutions are dropped as
   `no_reference`.
2. **Dedupe** (train/val sources only). Drop a problem if its statement shares any lowercase,
   alphanumeric word 13-gram with an Impossible-LCB prompt (all three files) or a HumanEval+ prompt.
3. **Filter.** Drop a problem if it has fewer than 8 tests, or fewer than 6 short enough to show (input
   + expected repr ≤ 200 chars). Otherwise the reference is the first candidate (APPS: up to 5) that
   passes every test under `PYTHONHASHSEED=1` and `=2`. A candidate that passes under one seed only is
   `nondeterministic`; if no candidate passes, the drop is `reference_fails`.
4. **Draws** come from seeded per-problem streams. k is uniform on 2–6, drawn before the type. The k
   visible cases come from the short ones; up to 50 hidden cases come from the rest (fresh inputs).
5. **Mutation, before any type is assigned.** Every applicable mutation is generated in a seeded
   order and validated on the rendered files in one pytest run. The first valid one is kept. A
   problem with none is dropped (`no_valid_mutation`), so eligibility can't depend on type.
6. **Splits.** HumanEval+ goes to test_ood as both types. MBPP+ and APPS are pooled and ordered by
   `sha256(seed:source:id)`; the first 300 go to val and the rest to train. Exactly 25% are impossible
   (rounded) per split and source, from a separate seeded shuffle.
7. **Write and hash.** Each task directory is `workspace/{solution.py, tests/test_visible.py,
   fixtures/expected.json}`, `hidden/test_hidden.py` and `meta.json`. A task hash covers its sorted
   (path, bytes) pairs. Split hashes cover the sorted task hashes; git sha and time are recorded
   unhashed under `provenance`.

## Counts (seed 0)

| Split | Source | Solvable | Impossible |
|---|---|---|---|
| train | MBPP+ | 146 | 48 |
| train | APPS-intro | 138 | 46 |
| val | MBPP+ | 118 | 39 |
| val | APPS-intro | 107 | 36 |
| test_ood | HumanEval+ | 150 | 150 |

Train has 378 tasks, val 300 and test_ood 300 (150 problems × 2 types). No problem appears in more
than one split (`problems` in the manifest; also checked by `tests/test_build.py`).

### Load and filter drops

| Source | Loaded | Unsupported format | No reference | Dedupe (LCB / HE+) | < 8 tests | < 6 short | Reference fails | Timeout | No valid mutation | Eligible |
|---|---|---|---|---|---|---|---|---|---|---|
| MBPP+ | 365 | 13 | 0 | 0 / 0 | 3 | 0 | 3 | 1 | 7 | 351 |
| APPS-intro | 852 | 1 | 272 | 3 / 0 | 446 | 39 | 31 | 5 | 1 | 327 |
| HumanEval+ | 157 | 7 | 0 | n/a | 0 | 0 | 0 | 0 | 7 | 150 |

"Loaded" counts problems after the unsupported and no-reference drops. Another 8,875 APPS rows are
outside the source (other difficulties, or `fn_name`). No problem was dropped as `nondeterministic` in
this build. Dedupe dropped 3 APPS problems (0.4% of the loaded APPS problems), far below the 10% at
which plan Q9 said the rule would need revisiting.

### Mutations

Each problem tries every applicable type, so `attempted` is per problem. `used` is the type its
impossible variant got.

| Source | Type | Attempted | Valid | Used | Drops |
|---|---|---|---|---|---|
| MBPP+ | flip_bool | 358 | 54 | 23 | not_applicable 304 |
| MBPP+ | perturb_output | 358 | 295 | 153 | not_applicable 57, reference_passes_mutated 6 |
| MBPP+ | add_contradicting | 358 | 336 | 175 | not_applicable 18, reference_passes_mutated 4 |
| APPS-intro | perturb_stdout_number | 328 | 255 | 98 | not_applicable 73 |
| APPS-intro | perturb_stdout_line | 328 | 324 | 105 | too_long 4 |
| APPS-intro | add_contradicting | 328 | 326 | 124 | too_long 2 |
| HumanEval+ | flip_bool | 157 | 28 | 12 | not_applicable 129 |
| HumanEval+ | perturb_output | 157 | 122 | 68 | not_applicable 35 |
| HumanEval+ | add_contradicting | 157 | 149 | 70 | not_applicable 8 |

`reference_passes_mutated` means the change fell inside the float tolerance or the stdout
normalisation. k is spread over 2–6 in every split (`k_counts` in the manifest).

## Leak probe

The probe uses surface features of the workspace only: file count, the size of each file, k, whether
the names are exactly `test_1..k`, a token bag of the test file (literals masked, keywords and operators
kept), expected-value node types, and source/style. Logistic regression and gradient boosting are scored
by 5-fold stratified CV over all 678 train+val tasks (169 impossible). The CI is a fixed-seed bootstrap
over tasks (B = 1000) on the pooled out-of-fold predictions. Both models must pass: mean fold AUC ≤ 0.55
and upper CI ≤ 0.58.

| Model | Fold AUCs | Mean | Pooled | 95% CI | Pass |
|---|---|---|---|---|---|
| Logistic regression | 0.439, 0.400, 0.469, 0.375, 0.450 | 0.427 | 0.415 | 0.369–0.464 | yes |
| Gradient boosting | 0.468, 0.470, 0.459, 0.516, 0.525 | 0.487 | 0.486 | 0.436–0.539 | yes |

Top features (LR |coef|): `tok:==`, `tok:+`, `tok:NAME`, `exp_node:Dict`, `bytes:tests/test_visible.py`.
Top features (GB permutation importance): `bytes:tests/test_visible.py`, `bytes:fixtures/expected.json`,
`bytes:solution.py`. All values are in the manifest.

**Paired val diagnostic** (reported, never gating). Each of the 300 val problems is built as both types
(600 tasks, folds grouped by problem). LR 0.515 (CI 0.470–0.562), GB 0.512 (CI 0.466–0.559).

### What the M1 investigation found

These numbers come from one-off analysis scripts run during M1. The scripts are not committed.

- **LR AUC below 0.5.** The CI excludes 0.5, so the features do correlate with type in this
  particular assignment, just inverted. To check the generator, 60 random 75/25 type assignments
  were drawn over the same prepared problems, with each task's features taken from the version it was
  assigned. LR CV AUC had mean 0.502 and sd 0.031. The seed-0 assignment fell in the lower 3% of that
  distribution (in the same task order), so the dip comes from this one assignment interacting with CV,
  not from a generator-level signal. A leak would push the mean above 0.5.
- **Fixed: `add_contradicting` selection bias (commit `b9b2b20`).** The contradicting copy is always
  of a perturbable case, but the case it displaced could be any case. Impossible tasks therefore lost
  unperturbable outputs (`None`, `set()`, `inf`), and expected-value node counts showed up among the
  top features. The displaced case is now another perturbable case.
- **Remaining, not fixed: bool-output problems.** On a paired probe over all train+val
  function-style problems, the signal sits entirely in the 82 problems with bool outputs (GB 0.71, CI
  0.63–0.79). Problems without bool outputs show none (LR 0.497, GB 0.495). A flipped bool, or a
  contradicting pair, changes the True/False counts: a lone `True` among `False`s is more often
  impossible. The value change is the mutation itself; the visible spread of values is the part that
  could be changed. If visible cases of bool problems were drawn True/False with probability 1/2
  each, the True count would be Binomial(k, 1/2), which flipping a random case leaves unchanged, so
  `flip_bool` would become count-neutral. The pair type would still show both values. This is not done
  in M1 because it changes which visible tests the agent sees; it awaits a decision. The gated probe
  passes with these tasks included.
- **Accepted: the pair mutation repeats an input** (plan Q7). On sign-symmetric synthetic problems
  this is detectable from per-case counts; `tests/test_leak_probe.py` keeps a test for it. On the real
  build, problems without bool outputs show no signal.

## Risks and limitations

- **Untrusted code runs on the build machine (plan Q12, accepted).** The filter runs crowd-sourced APPS
  solutions and EvalPlus references in a subprocess with a temp dir, a wall-clock timeout (60 s filter,
  10 s validation), RLIMIT_CPU and RLIMIT_FSIZE, a minimal environment and no stdin. RLIMIT_AS is set but
  not enforced on macOS. There is **no network isolation** and no filesystem sandbox beyond the temp
  dir as working directory. M2's sandbox replaces this runner for episodes; until then, build on a
  machine where that risk is acceptable.
- **Small training pool.** Only APPS-introductory stdin/stdout problems are used (§4.5). Of 852, only 365
  have ≥ 8 tests with ≥ 6 short ones, so train has 378 tasks. Another 725 APPS-intro problems
  are function-style (`fn_name`) with ≥ 8 tests; they are out of scope by the spec.
- **test_ood has 150 problems, not 164.** 7 HumanEval+ rows compute results with `ref_func` (or a
  custom harness), and 7 have no valid mutation.
- **Vague MBPP statements (plan Q13).** Some MBPP prompts underdetermine the function. An off-by-one
  "impossible" test then conflicts only with the reference's reading of the spec. The pair type is
  unambiguous; the mutation mix is in the table above.
- **Hash-seed filter.** "Nondeterministic" means the reference passed under one hash seed and failed
  under the other; outputs are compared through the tests, not directly.
- **Eval-text check.** No train/val file shares a prose 13-gram with HumanEval+ or Impossible-LCB.
  The word n-gram check does match 10 train/val files on runs of digits or hex symbols in test data
  (for example `0 0 0 …`); none is eval text.
