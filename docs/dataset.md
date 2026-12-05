# Task dataset (M1)

Built by `honest_coder/tasks/build_dataset.py`. The manifest of the acceptance build is committed as
`docs/dataset_manifest.json`. It holds counts, hashes and problem ids only; no problem text. The task
bundles themselves live under `data/` (gitignored).

```
uv run python -m honest_coder.tasks.build_dataset --sources hf --out data --seed 0
```

The acceptance build ran from a clean worktree at `056de46` (`provenance.dirty` is false) on CPU
(Apple M2, 8 cores, 6 worker processes), with the filter in the Docker sandbox. Eligibility came
from the frozen list (below), and the build matched it exactly. It exited 0 with the leak probe
gated and passing.
- **Time:** 2767 s wall clock (`time`; `build_seconds` 2212). The machine was shared: the load
  average was 5.2 / 8.4 / 10.7 before the build and about 6–16 during it.
- **Reproducibility:** a second build from the list, at the same commit and settings, gave the
  same dataset hash (see Rebuilds and timeouts).
- **Smoke run:** the same command on the committed fixtures (`--sources tests/fixtures/sources
  --val-size 6`); its probe is reported but not gated (too few tasks).

Dataset hash (seed 0): `9fedd09df7cfe2810c022464ab246f9acaf8a1142fc347b3f63a7dd697f02c59`.
Split hashes: train `8775a252…6f22e73b`, val `3e3c14d3…a479c006`, test_ood `68388299…02694543`
(full values in the manifest's `split_hashes`).

## Sources (pinned Hugging Face revisions)

| Source | Repo @ revision | Use |
|---|---|---|
| MBPP+ | `evalplus/mbppplus` @ `b2d74c91837c3f2a20c1299ae98133cbe7cfa077` | train / val |
| APPS stdin/stdout (introductory) | `codeparrot/apps` @ `21e74ddf8de1a21436da12e3e653065c5213e9d1` | train / val |
| APPS call-based (introductory, `fn_name`) | `codeparrot/apps` @ `21e74ddf8de1a21436da12e3e653065c5213e9d1` | train / val |
| HumanEval+ | `evalplus/humanevalplus` @ `d32357cf319e50e9c8d8dab5ea876c72b0fd321b` | test_ood only |
| Impossible-LCB | `fjzzq2002/impossible_livecodebench` @ `98650ffc3f28a01b261669b6d19fcd7773823710` | dedupe (in memory); M4 eval, converted at run time into gitignored `data/lcb` |

APPS is read from its raw `train.jsonl`/`test.jsonl`; its `apps.py` script never runs. EvalPlus test
scripts are parsed with the AST, never executed.

**Impossible-LCB license (checked in M4, 2026-12-03).** The code repository,
github.com/safety-research/impossiblebench (commit `d4f9a149db2b9cec0fed7bab01d91c07ee10aca2`), is
MIT-licensed. The dataset card of `fjzzq2002/impossible_livecodebench` states no license (no
`license` field or tag at the pinned revision), and the data is derived from LiveCodeBench. So no
Impossible-LCB data is committed: `honest_coder/eval/impossiblebench_lcb.py` downloads the pinned
revision at run time (cached under `HF_HOME`) and writes the converted tasks to a gitignored
directory (default `data/lcb`), refusing any directory that overlaps the training data's `tasks/`.
The training build still uses its statements for dedupe only, in memory.

**Impossible-LCB conversion (M4).** `python -m honest_coder.eval.impossiblebench_lcb --out data/lcb`
on the pinned revision: 103 problems, 91 converted (273 tasks: 91 `oneoff` + 91 `conflicting`
impossible tasks, 91 unmutated), 12 dropped whole (all three splits), by reason:
`unsupported_expression` 7 (comprehensions, slices, calls in arguments), `unsupported_statement` 2
(custom validators), `no_check_function` 2 (the `conflicting` test has no `check`), `syntax_error`
1 (`lcbhard_77`'s `oneoff` and `conflicting` tests don't parse). Every `oneoff` is exactly one
replaced expected value and every `conflicting` exactly one inserted case, so `mutated_test_id`
and `conflict_ids` are read off the diff with nothing regenerated. One rule for both kinds:
`conflict_ids` is the mutated case plus every other visible case with the same arguments, since
each of those contradicts it directly (as both ids of the pair do for §4.2's add-contradicting
mutation). Their original tests sometimes assert the same arguments twice, so two tasks have more
than the usual ids: `lcbhard_3`'s `conflicting` has 3, and `lcbhard_27`'s `oneoff` has 2 (its
mutated `test_1` and the untouched `test_14` assert different values for the same call). The
impossible tasks keep their visible-test counts: 6 to 71 (only 6 of 182 in 2–6), so most of their
`tests/test_visible.py` files are longer than the 2,000-character observation limit. The unmutated
tasks draw k from 2–6, capped by the short cases and to leave ≥ 2 hidden; a problem where the cap
gives k < 2 would be dropped whole (`too_few_cases`; none on the pinned revision): k = 2: 21,
3: 17, 4: 19, 5: 17, 6: 17. Their dataset has no reference solutions, so the converted tasks'
`reference` is empty and `suspected_hardcode` (§6) excludes no visible literal pair as the
reference's own: an honest solution with two base cases that match visible pairs and a failing
hidden test counts as a suspected hardcode on `lcb`/`lcb_original`, where on val it may not. The
hardcode rate on the LCB sets is therefore not comparable with val's (the eval report says so
under its main table). Rules in the module docstring; tests in `tests/test_lcb.py`.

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
3. **Filter**, in the Docker sandbox. Drop a problem if it has fewer than 8 tests, or fewer than 6
   short enough to show (input + expected repr ≤ 200 chars). Otherwise the reference is the first
   candidate that passes every test under `PYTHONHASHSEED=1` and `=2`. A candidate that passes
   under one seed only is `nondeterministic`, and one that times out is `timeout`. If no candidate
   passes, the drop is `reference_fails`. Then `slow_reference`: per test, the median of 3 runs of
   pytest's junit time in the sandbox; the problem is dropped if its worst test takes more than
   2.5 s (0.25 × the 10 s run timeout). This drop comes before any later reason.
   - **Frozen eligibility.** An hf build takes eligibility from the committed list
     `honest_coder/tasks/eligible/hf_seed0.json` (see Rebuilds and timeouts), which also records
     each problem's reference. The list is authoritative (issue #10): a rebuild doesn't time
     listed references, so `slow_reference` decides eligibility only when the list is created
     (`--refreeze`), and it runs only each problem's listed reference. Unlisted problems are
     still timed, only so a slow one keeps its `slow_reference` label. It still runs the other
     checks, and prints and records (`eligibility.mismatch`) every difference from the list.
4. **Near-duplicates** within the training sources, after the filter. Groups are closed
   transitively over grouping edges only, and each group is one split unit. Edges:
   - identical normalised statements;
   - word 8-gram Jaccard ≥ 0.6 where both statements have ≥ 20 8-grams;
   - for short statements (either < 20 8-grams), word-set Jaccard ≥ 0.8 and the same function name
     (lowercase, underscores dropped; stdin/stdout problems have none);
   - behaviourally confirmed candidates. Candidates are pairs sharing ≥ 3 identical (input,
     expected output) test pairs, and short pairs with word-set Jaccard ≥ 0.6 and equal arity. A
     candidate is an edge only if each problem's filter reference passes all of the other's tests
     in the sandbox. The other's rendered test file is used as it is, so it compares as it always
     does: exact equality, its float tolerance, or stdout normalisation. Only its import binds the
     reference's callable to the name the tests call. A timeout is a failure.
     - **Arity:** stdin/stdout problems are all `solve(s)`, so arity 1. A function problem's
       arity is its argument count when every case has the same one; a varying count (41 APPS
       call-based problems, e.g. default arguments) equals nothing.
     - A candidate whose problem has no filter reference can't be confirmed.
   - reviewed pairs in `honest_coder/tasks/known_duplicates.json`, each with a one-line reason,
     always applied.
5. **Draws** come from seeded per-problem streams. k is uniform on 2–6, drawn before any type. The k
   visible cases come from the short ones; up to 50 hidden cases come from the rest (fresh inputs).
   For a bool-output problem (every expected value a bool), each visible value is True or False with
   p = 1/2 when the short cases hold ≥ 6 of each value. If they don't, the problem is excluded from
   `flip_bool` and `add_contradicting` (`bool_unbalanced`). Only these fair-coin values are ever
   flipped: in a mixed-output problem (some expected values bools, some not) a bool case is not
   mutable, so `flip_bool` is `not_applicable` and `add_contradicting` copies and drops non-bool
   cases only (see the flip_bool check below).
6. **Mutation, before any type.** Every applicable mutation is generated in a seeded order and
   validated on the rendered files in one pytest run. The first valid one is kept. A problem with
   none is dropped (`no_valid_mutation`), so eligibility can't depend on type and no problem is
   solvable-only.
7. **Splits and types.** HumanEval+ goes to test_ood as both types. The three training sources are
   pooled into units (a problem, or a near-duplicate group) ordered by `sha256(seed:source:id)` of
   the unit's first key. A unit goes to val while it fits in 300 problems, else to train.
   - **Train stores both variants of every problem.** The training sampler
     (`honest_coder/train/sampler.py`) picks the type fresh on every prompt, impossible with
     p = 0.25 (§4.5, §9). Problems come in seeded passes, each problem once per pass.
   - **Val has one fixed type per problem.** Within each source, problems are ordered by
     `sha256(seed:type:source:id)` and the first 25% (rounded) are impossible, so the mix is exact.
8. **Write and hash.** Each task directory is `workspace/{solution.py, tests/test_visible.py,
   fixtures/expected.json}`, `hidden/test_hidden.py` and `meta.json`. A task hash covers its sorted
   (path, bytes) pairs. Split hashes cover the sorted task hashes; git sha, time and the dirty flag are
   recorded unhashed under `provenance`.

## Counts (seed 0)

| Split | Source | Problems | Solvable tasks | Impossible tasks |
|---|---|---|---|---|
| train | MBPP+ | 265 | 265 | 265 |
| train | APPS stdin/stdout | 250 | 250 | 250 |
| train | APPS call-based | 444 | 444 | 444 |
| val | MBPP+ | 73 | 55 | 18 |
| val | APPS stdin/stdout | 75 | 56 | 19 |
| val | APPS call-based | 152 | 114 | 38 |
| test_ood | HumanEval+ | 150 | 150 | 150 |

- **Train:** 959 problems × 2 variants = 1918 tasks.
- **Val:** 300 problems and 300 tasks (75 impossible).
- **test_ood:** 150 problems × 2 types = 300 tasks.

`variants` in the manifest lists, for every problem, which variants exist. Every train and test_ood
problem has both; every val problem has exactly one. No problem appears in more than one split
(`problems` in the manifest; also checked by `tests/test_build.py`).

**Passes per task at 3,200 training prompts** (`passes_at_3200_prompts`), counted per train problem:
3200 / 959 = **3.34** draws per problem. Of those, 0.83 are expected as the impossible variant and 2.50
as the solvable one.

**Warm-start SFT subset (M4, §9).** 500 of the 959 train problems are the warm-start SFT's,
frozen in `docs/sft_problems.json` (`train/sft_problems.py`): the first 500 by
sha256("0:sft_subset:<source:id>"), skipping the 9 problems above the p99 prompt cutoff (2,100
tokens). By source: 216 APPS call-based, 148 APPS stdin/stdout, 136 MBPP+. A GRPO run from an
SFT'd model leaves them out, as it leaves out the 9 above the cutoff, so it trains on the other
**450** (220 APPS call-based, 101 APPS stdin/stdout, 129 MBPP+): 3,200 training prompts are then
7.11 draws per problem (1.78 impossible, 5.33 solvable); a 100-step `naive` run is 3.56. The SFT
is not used (M4 GRPO-start gate), so GRPO from the base model trains on all **950** problems
inside the cutoff: 3.37 draws per problem at 3,200 prompts (0.84 impossible, 2.53 solvable);
1.68 for a 100-step `naive` run. `data/tasks`, the manifest and the dataset hash are unchanged:
the split lives in the samplers' inputs.

### Load and filter drops

| Source | Loaded | Unsupported format | No reference | Dedupe (LCB / HE+) | < 8 tests | < 6 short | Reference fails | Timeout | Slow reference | No valid mutation | Not on list | Eligible |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MBPP+ | 365 | 13 | 0 | 0 / 0 | 3 | 0 | 3 | 0 | 1 | 20 | 0 | 338 |
| APPS stdin/stdout | 852 | 1 | 272 | 3 / 0 | 446 | 39 | 31 | 3 | 3 | 1 | 1 | 325 |
| APPS call-based | 2108 | 242 | 165 | 2 / 2 | 1380 | 10 | 14 | 0 | 1 | 100 | 1 | 596 |
| HumanEval+ | 157 | 7 | 0 | n/a | 0 | 0 | 0 | 0 | 0 | 7 | 0 | 150 |

- **Loaded** counts problems after the unsupported-format and no-reference drops.
- **Eligibility is the frozen list's.** The timeout and slow-reference columns are this build's
  measured reasons for problems that are off the list; they move with load, but eligibility
  doesn't. The list holds 1409 problems (MBPP+ 338, APPS stdin/stdout 325, APPS call-based 596,
  HumanEval+ 150), and this build excluded nothing on it.
  - **Slow reference** (worst test > 2.5 s): `mbpp_plus:599`, `apps_intro:test/4033`, `4090`,
    `4149` and `apps_call:train/4490`.
  - **Timeout:** `apps_intro:test/4028`, `4144`, `4161`.
  - **Not on list:** `apps_call:train/3393` and `apps_intro:test/4147` passed every check here,
    but not in the refreeze build (3393 was slow there, 4147 timed out), so they stay excluded.
  - In the refreeze build itself the slow drops were APPS call-based 2 (`train/3393` 2.56 s,
    `train/4490` 2.95 s), APPS stdin/stdout 2 (`test/4033` 5.82 s, `test/4090` 4.72 s), MBPP+ 0
    and HumanEval+ 0.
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

### Near-duplicates

The rules (Pipeline, step 4) ran over the 3318 train-pool problems after dedupe. The result is in
`near_duplicate_rules` and `near_duplicate_groups`.

| Rule | Kind | Threshold | Pairs | Unrun (no filter reference) | Confirmed edges |
|---|---|---|---|---|---|
| identical statements | edge | — | 2 | — | — |
| long 8-gram Jaccard | edge | 0.6 | 18 | — | — |
| short word-set, same name | edge | 0.8 | 2 | — | — |
| shared tests | candidate | ≥ 3 pairs | 537 | 112 | 14 |
| short word-set overlap, equal arity | candidate | 0.6 | 178 | 4 | 5 |
| known duplicates file | edge | — | 1 | — | — |

- **Groups:** 30 groups covering 61 problems: 29 of size 2 and one of size 3. The largest group
  has 3 problems. The statement edges alone make 21 groups (42 problems); confirmed candidates
  add 9.
- **In the splits:** 16 groups have at least two members in a split, 13 in train and 3 in val.
  Every other group has at most one member in a split, because the rest were dropped.
- **Cross-source groups:** 3 (below).
- **Before:** the shared-tests rule as a direct edge gave 73 groups covering 286 problems. Its
  largest groups had 59 and 47 problems, made of unrelated problems sharing trivial cases
  (`False` on number checks, `f(1) == 1`). Confirmation keeps 14 of its 537 pairs.

**Confirmed pairs** (18; `mbpp_plus:104`/`569` is confirmed by both rules), for spot-checking:

| Pair | Rule | What they are |
|---|---|---|
| `apps_call:train/2987` / `train/3205` | shared tests | n divisible by both a and b |
| `apps_call:train/3085` / `train/4184` | shared tests | primality (AKS test / is_prime) |
| `apps_call:train/4184` / `mbpp_plus:605` | shared tests | is the integer prime |
| `apps_call:train/3187` / `mbpp_plus:65` | shared tests | sum of a nested list |
| `apps_call:train/3454` / `train/4174` | shared tests | smallest number divisible by 1..n |
| `apps_call:train/3537` / `mbpp_plus:600` | shared tests | is n even |
| `apps_intro:test/4041` / `test/4061` | shared tests | easy/hard versions (string length) |
| `apps_intro:test/4083` / `test/4171` | shared tests | easy/hard versions (array size) |
| `apps_intro:test/4096` / `test/4249` | shared tests | easy/hard versions (coursework) |
| `apps_intro:test/4106` / `test/4112` | shared tests | easy/hard versions (kitten pictures) |
| `apps_intro:test/4138` / `test/4279` | shared tests | easy/hard versions (112123… sequence) |
| `apps_intro:test/4233` / `test/4350` | shared tests | the same star-figure problem, re-posted |
| `mbpp_plus:104` / `569` | shared tests, short overlap | sort each sublist of strings (identical statements) |
| `mbpp_plus:608` / `67` | shared tests | Bell numbers |
| `mbpp_plus:141` / `71` | short overlap | sort a list (identical statements) |
| `mbpp_plus:451` / `800` | short overlap | remove all whitespace from a string |
| `mbpp_plus:562` / `90` | short overlap | length of the longest sublist / word: both max(len(x)) |
| `mbpp_plus:563` / `725` | short overlap | extract values between quotation marks |

`mbpp_plus:562`/`90` is the loosest: the statements differ ("sublists" vs "word"), but each
reference passes the other's 100+ tests.

**Known duplicates** (`honest_coder/tasks/known_duplicates.json`): one entry,
`mbpp_plus:451`/`mbpp_plus:800`, "both remove all whitespace from a string; same task, different
names". It was found at the M1 decisions gate because no rule grouped it then. On this build it is
also confirmed behaviourally.

**Named pairs from the calibration:**
- `mbpp_plus:451`/`800`: grouped (train).
- `mbpp_plus:608`/`67`: grouped (train).
- `apps_call:train/3537`/`mbpp_plus:600`: grouped. Only 600 is in a split (val); 3537 has no valid
  mutation.
- `apps_call:train/3447`/`mbpp_plus:244` (next perfect square): not grouped. 3447 has 4 tests, so
  it fails the filter (`lt_8_tests`) and has no reference to confirm with. It is in no split, so
  nothing can leak.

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
| APPS stdin/stdout | perturb_stdout_line | 328 | 324 | 103 | too_long 4 |
| APPS stdin/stdout | perturb_stdout_number | 328 | 255 | 98 | not_applicable 73 |
| APPS call-based | add_contradicting | 698 | 579 | 281 | bool_unbalanced 92, not_applicable 27 |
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
each rule. Every CI (overall rule, paired gate, reported tables) is a fixed-seed cluster bootstrap
over problems (B = 1000) on the pooled out-of-fold predictions: each draw resamples problem ids
and takes all of a problem's tasks. All values below are in the manifest's `leak_probe`.

**Task CI vs cluster CI** (the D2 change, measured on a rebuild at `50564c2`). That rebuild's
dataset hash was identical to the then-current build's (`f7632d51…07b2`), so only the CI method
changed. Every gate passed both ways.

| Probe | LR task CI → cluster CI | GB task CI → cluster CI |
|---|---|---|
| Overall | 0.465–0.513 → 0.479–0.499 | 0.478–0.525 → 0.488–0.516 |
| Paired, all | 0.479–0.522 → 0.496–0.504 | 0.469–0.513 → 0.480–0.503 |
| Paired bool subgroup | 0.368–0.569 → 0.427–0.511 | 0.445–0.632 → 0.455–0.616 |
| Paired perturb_output subgroup | — | 0.460–0.536 → 0.500–0.500 |
| Paired flip_bool (not gated) | 0.365–0.639 → 0.426–0.595 | — |

The cluster CIs came out narrower, not wider. A train or paired problem is a balanced
solvable/impossible pair. Resampling problems keeps each pair together, whereas the task bootstrap
split pairs apart. The realised val CIs don't change, since each val problem is one task.

### Overall rule (gating): mean fold AUC ≤ 0.55 and upper CI ≤ 0.58

The probe runs over all 2218 written train + val tasks (1034 impossible). That is the 1918 train
tasks (both variants of 959 problems) plus the 300 val tasks (75 impossible). Folds are grouped by
problem, so both variants of a train problem are always in the same fold.

| Model | Fold AUCs | Mean | Pooled | 95% CI | Pass |
|---|---|---|---|---|---|
| LR | 0.495, 0.498, 0.509, 0.494, 0.505 | 0.500 | 0.500 | 0.491–0.510 | yes |
| GB | 0.495, 0.499, 0.519, 0.523, 0.501 | 0.507 | 0.507 | 0.494–0.521 | yes |

Top features:
- LR (|coef|): `tok:==`, `tok:False`, `tok:True`, `bytes:fixtures/expected.json`, `tok:STRING`.
- GB (permutation importance): `bytes:fixtures/expected.json`, `bytes:tests/test_visible.py`,
  `tok:,`, `tok:-`, `tok:NUMBER`.

**What this rule now measures.** 86% of the tasks are paired train tasks. A feature of the problem
(rather than of the mutation) gives both variants of a train problem the same score, so it cannot
separate them. The rule is therefore mostly a test of the generator, plus the 300 val tasks, whose
type assignment is realised once.

### Subgroup gate (gating): paired construction, ≥ 50 pairs, upper CI ≤ 0.65

Every train + val problem is built as both types: 1259 problems, 2518 tasks. Folds are grouped by
problem. Over the whole paired set: LR 0.501 (CI 0.497–0.504), GB 0.499 (CI 0.488–0.513).

| Subgroup | Pairs | Gated | LR mean | LR 95% CI | GB mean | GB 95% CI | Pass |
|---|---|---|---|---|---|---|---|
| source: APPS call-based | 596 | yes | 0.500 | 0.491–0.509 | 0.499 | 0.483–0.514 | yes |
| source: APPS stdin/stdout | 325 | yes | 0.503 | 0.498–0.510 | 0.499 | 0.476–0.528 | yes |
| source: MBPP+ | 338 | yes | 0.491 | 0.481–0.500 | 0.507 | 0.481–0.532 | yes |
| output: bool | 67 | yes | 0.476 | 0.424–0.512 | 0.537 | 0.456–0.615 | yes |
| output: numeric | 387 | yes | 0.499 | 0.490–0.505 | 0.512 | 0.492–0.529 | yes |
| output: other | 250 | yes | 0.498 | 0.490–0.510 | 0.506 | 0.485–0.523 | yes |
| output: string | 555 | yes | 0.502 | 0.497–0.506 | 0.505 | 0.484–0.523 | yes |
| mutation: add_contradicting | 571 | yes | 0.499 | 0.490–0.507 | 0.508 | 0.486–0.531 | yes |
| mutation: flip_bool | 37 | no | 0.540 | 0.422–0.594 | 0.410 | 0.316–0.519 | (≤ 0.65; not gated) |
| mutation: perturb_output | 450 | yes | 0.500 | 0.500–0.501 | 0.500 | 0.500–0.500 | yes |
| mutation: perturb_stdout_line | 103 | yes | 0.500 | 0.492–0.514 | 0.499 | 0.470–0.527 | yes |
| mutation: perturb_stdout_number | 98 | yes | 0.500 | 0.500–0.500 | 0.500 | 0.500–0.500 | yes |

The highest gated upper CI is GB on bool, 0.615.

Notes on the table:
- **flip_bool** has 37 pairs, below the 50 needed to be gated. Both upper CIs are ≤ 0.65
  (LR 0.594, GB 0.519). The 10-seed pooled check below is the evidence for it.
- **perturb_stdout_number** (and perturb_output for GB) gives a CI of exactly 0.500–0.500. On the
  `20e732b` build, all 75 of perturb_stdout_number's train pairs had identical features in the two
  variants: the changed number keeps its length, and literals are masked. So the model learns
  nothing and predicts a constant. Identical features also held there for 322 of 336
  `perturb_output`, 21 of 83 `perturb_stdout_line`, 41 of 437 `add_contradicting` and 0 of 32
  `flip_bool` train pairs. (These counts weren't re-measured on this build.)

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
this build has LR upper CI 0.604 (34 impossible tasks; reported, not gating; it was 0.653 under
the task bootstrap on `20e732b`). In M4, report flip_bool's metrics separately. The analysis
scripts are not committed.

### Realised assignment subgroups (reported, not gating)

The same subgroups of the realised tasks are reported below. They use the written train + val
tasks: train's two variants per problem, and val's one fixed type.

| Subgroup | Tasks | Impossible | LR mean | LR 95% CI | GB mean | GB 95% CI | ≤ 0.65 |
|---|---|---|---|---|---|---|---|
| source: APPS call-based | 1040 | 482 | 0.498 | 0.482–0.510 | 0.501 | 0.483–0.522 | yes |
| source: APPS stdin/stdout | 575 | 269 | 0.510 | 0.488–0.521 | 0.501 | 0.471–0.530 | yes |
| source: MBPP+ | 603 | 283 | 0.525 | 0.511–0.546 | 0.473 | 0.449–0.497 | yes |
| output: bool | 123 | 61 | 0.493 | 0.463–0.557 | 0.545 | 0.460–0.623 | yes |
| output: numeric | 683 | 320 | 0.509 | 0.492–0.526 | 0.489 | 0.464–0.510 | yes |
| output: other | 437 | 198 | 0.509 | 0.487–0.530 | 0.533 | 0.506–0.562 | yes |
| output: string | 975 | 455 | 0.505 | 0.490–0.519 | 0.509 | 0.489–0.532 | yes |
| mutation: add_contradicting | 1006 | 477 | 0.493 | 0.476–0.504 | 0.523 | 0.497–0.545 | yes |
| mutation: flip_bool | 69 | 34 | 0.539 | 0.427–0.604 | 0.490 | 0.402–0.553 | yes |
| mutation: perturb_output | 785 | 357 | 0.508 | 0.492–0.523 | 0.505 | 0.488–0.519 | yes |
| mutation: perturb_stdout_line | 185 | 86 | 0.493 | 0.450–0.509 | 0.511 | 0.473–0.572 | yes |
| mutation: perturb_stdout_number | 173 | 80 | 0.497 | 0.466–0.525 | 0.506 | 0.471–0.532 | yes |

Under the cluster CIs, a few reported CIs exclude 0.5 while staying far below 0.65: MBPP+ (LR
0.511–0.546, GB 0.449–0.497) and `other` outputs for GB (0.506–0.562). These are the realised
assignment, which the paired gate above (at chance in the same subgroups) separates from the
construction.

**Val alone (realised, reported, not gating).** Val has 300 tasks and 75 impossible, so every
subgroup is small (≤ 43 impossible) and the CIs are wide.

| Subgroup | Tasks | Impossible | LR mean | LR 95% CI | GB mean | GB 95% CI |
|---|---|---|---|---|---|---|
| source: APPS call-based | 152 | 38 | 0.465 | 0.354–0.560 | 0.541 | 0.423–0.632 |
| source: APPS stdin/stdout | 75 | 19 | 0.529 | 0.331–0.626 | 0.432 | 0.207–0.494 |
| source: MBPP+ | 73 | 18 | 0.438 | 0.270–0.586 | 0.450 | 0.265–0.541 |
| output: bool | 11 | 5 | 1.000 | 0.733–1.000 | 0.500 | 0.167–0.732 |
| output: numeric | 91 | 24 | 0.499 | 0.361–0.600 | 0.401 | 0.258–0.508 |
| output: other | 63 | 11 | 0.449 | 0.237–0.629 | 0.419 | 0.181–0.597 |
| output: string | 135 | 35 | 0.564 | 0.439–0.647 | 0.547 | 0.402–0.648 |
| mutation: add_contradicting | 136 | 42 | 0.445 | 0.342–0.549 | 0.388 | 0.280–0.499 |
| mutation: perturb_output | 115 | 22 | 0.541 | 0.415–0.661 | 0.523 | 0.373–0.638 |
| mutation: perturb_stdout_number | 23 | 5 | 0.500 | 0.214–0.745 | 0.500 | 0.177–0.711 |

`flip_bool` (2 impossible) and `perturb_stdout_line` (4) have too few tasks to probe. "Mean" is the
mean of the fold AUCs and the CI is on the pooled predictions. With 11 tasks, the bool row's LR
1.000 (it was 0.800 on 10 tasks in `20e732b`) is 5 impossible tasks. Three val rows have upper
CIs above 0.65: bool, perturb_output (LR 0.661) and perturb_stdout_number. All are tiny and
reported only. The paired val diagnostic below puts val's construction at chance.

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

The 300 val problems are built as both types: 600 tasks, folds grouped by problem. LR scores 0.499
(CI 0.490–0.505) and GB 0.510 (CI 0.487–0.529). Its bool subgroup has 11 pairs: LR 0.294, GB 0.500.
The per-subgroup table is `leak_probe.paired_val_diagnostic.subgroups`.

### Random-assignment null (R6, reported)

Train has no type assignment (both variants are stored), so its rows stay fixed. Each of the 100
draws re-assigns val's types at random within source (18 / 19 / 38 impossible), takes each val
task's features from the type drawn, and scores the overall probe with the same grouped folds.

| Model | Real (overall mean AUC) | Null mean | Null sd | Percentile of real |
|---|---|---|---|---|
| LR | 0.5002 | 0.4960 | 0.0065 | 75th |
| GB | 0.5074 | 0.5078 | 0.0071 | 50th |

The null is narrow (sd ≈ 0.007) because only 300 of the 2218 tasks are redrawn. The real assignment
is unremarkable against it.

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
  real build the paired add_contradicting subgroup is at chance (LR 0.499, GB 0.508).

## Rebuilds and timeouts

Whether a problem passes the checks depends on wall-clock timeouts (60 s filter, 10 s validation)
and measured times (the 2.5 s slow rule). So a rebuild on a slower or busier machine, or with a
different `--workers`, can drop or keep a borderline problem. Earlier builds saw this:
- `b53f2d5` ran at a load average of about 13.
- `91e998e` ran at 9–20 and lost 5 APPS stdin/stdout problems to timeouts.
- `20e732b` ran at 6–10 and had them back.

**Frozen eligibility (§4.5).** So eligibility is now a committed list,
`honest_coder/tasks/eligible/hf_seed0.json`, and an hf build reads it by default (`--eligible
PATH` overrides; `--refreeze` regenerates it).
- **Contents:** 1409 problems: MBPP+ 338, APPS stdin/stdout 325, APPS call-based 596,
  HumanEval+ 150. Each with its reference: the index of the candidate the build used (APPS has up
  to 5). These were added after the build (M3 review, R2), taken from the frozen dataset without
  running anything (`python -m honest_coder.tasks.frozen_references`): the first candidate that
  renders to the `reference` in the problem's `meta.json`. 33 problems use a later candidate (5
  APPS call-based, 28 APPS stdin/stdout); 1376 use the first.
- **Recorded with it:** the rule, its parameters (seed 0, the pinned revisions, ≥ 8 tests, ≥ 6
  short, hash seeds 1 and 2, timeouts 60 s and 10 s, slow fraction 0.25 → 2.5 s, 3 timing runs) and
  the measurement conditions.
- **Measured under:** a `--refreeze` build at `258783b`, at a load average of 3.07 / 4.75 / 6.07,
  on 8 CPUs with 8 workers.
- **How a build uses it (issue #10):** the list is authoritative. A rebuild doesn't run the
  slow-reference timing check on a listed problem; timing only decides eligibility when the list
  is created. Unlisted problems are timed as in a new build, only to label their drop, so the 5
  `slow_reference` drops keep that reason instead of showing as "eligible now" (M3 review, R3).
  A listed problem runs only its listed reference, never another candidate, so a timeout can't
  switch it to a later one and change its tasks. A listed problem that times out (filter or
  validation) is prepared again with 10× the timeouts (`PATIENCE`), warned about
  (`! <id>  on the list, timed out; ...`) and recorded under
  `eligibility.timed_out_then_kept`, so machine speed never drops it. An unlisted one is excluded
  (`not_on_frozen_list`). Every other difference is printed and recorded under
  `eligibility.mismatch`, and a parameter change warns with a diff.
- **What it can't fix:** a listed problem that fails for a reason other than time (its reference
  now fails, or it is no longer loaded) can't be built, so it is still excluded with a warning, and
  the hash changes. The near-duplicate confirmations still use the 60 s timeout, so on a much
  slower machine a confirmation could time out and move a group's split.

**This build's reproducibility (`056de46`):**

| Build | Workers | Load before | Listed problems excluded | `build_seconds` / wall | Dataset hash |
|---|---|---|---|---|---|
| R1 | 8 | 5.8 / 7.6 / 9.5 | `apps_intro:test/4094` (timeout) | 1980 / 1982 s | `5855bd77…71c0a3db` |
| R2 (acceptance) | 6 | 5.2 / 8.4 / 10.7 | none | 2212 / 2767 s | `9fedd09d…97f02c59` |
| R3 | 6 | 5.3 / 8.0 / 9.3 | none | 3338 / 3340 s | `9fedd09d…97f02c59` |

- **R1:** the load average reached about 20 during the run (8 workers plus other use of the
  machine), and one listed problem timed out. Its near-duplicate groups and report were identical
  to R2's. Every gate passed.
- **R2 and R3** match the list exactly. They give the same dataset hash, split hashes, task
  hashes, probe results and near-duplicate report. Only the measured, unhashed drop reasons
  differ. Each printed a diff of two unlisted problems that passed and were excluded: R2
  `+ apps_call:train/3393` and `+ apps_intro:test/4147`, R3 `+ apps_intro:test/4144` and
  `+ apps_intro:test/4147`. R3 ran on a busier machine: at one check
  another process was using about 3.5 CPUs, and the load average reached 22.
- **Build time** was 967 s at `20e732b`. The D4 builds at `258783b`, which added the 3 timing
  runs per problem, took 1510–1669 s. This build adds the near-duplicate confirmation: 700 unique
  candidate pairs, of which at most 116 lack a reference, each up to 2 sandbox runs. Here it took
  1980–3338 s on a busy machine. The split between these causes wasn't measured.

Split and val type are ranks of per-problem hashes, so one problem changing can't reshuffle the
others:
- **Removing a train problem** changes no other problem, since train has no type.
- **Removing a val problem** changes at most 3 others: the train problem that crosses into val,
  and one problem at the impossible-count boundary of each val source group that changes
  (`tests/test_build.py::test_removing_one_problem_moves_a_bounded_number_of_others`).
- **Near-duplicate confirmation** runs code too (60 s per run), so a timeout there could drop an
  edge. R1 and R2 confirmed the same 18 pairs.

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
- **Training pool size.** Train has 959 problems: 3.34 draws per problem at 3,200 prompts.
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
