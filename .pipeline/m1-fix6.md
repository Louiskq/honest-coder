## Built
D3b and E are both committed. Shared tests and short word overlap now only propose candidates. A candidate becomes a grouping edge only when the two problems have equal arity and each reference passes all of the other's tests in the sandbox. There is also a committed known-duplicates file. The real dataset was rebuilt from the frozen list on a clean tree at D3b, and a second rebuild gave an identical hash. All gates pass under cluster CIs. **The largest near-duplicate group has 3 problems, so no group has more than 5.** Train has 959 problems, above ~800.

## Commits
- 056de46 Change: group near-duplicate candidates only when behaviourally confirmed, plus a known-duplicates file
- 97877c6 Record the M1 rebuild: frozen eligibility, cluster CIs, near-dupe groups

## D3b details
- **Known-duplicates file:** `honest_coder/tasks/known_duplicates.json`.
  - It is JSON because pyyaml is only a transitive dependency (via huggingface-hub), not a declared one.
  - Each entry is `{"pair": [key, key], "reason": str}`. A malformed entry raises an error: missing or blank reason, a self-pair, or not exactly 2 keys.
  - It starts with `mbpp_plus:451` / `800`, with the user's reason.
  - Every build applies it. Entries are recorded with `in_pool`.
- **Arity:**
  - stdin/stdout problems are arity 1 (`solve(s)`).
  - A function problem's arity is its argument count when every case has the same one.
  - If the count varies, arity is `None`, which equals nothing. That covers 41 APPS call-based problems.
  - Equal arity is required both for short-overlap candidates and for confirmation.
- **How the comparison works:** `validate.passes_others_tests(problem, ref, other)` runs `other`'s own rendered test file unchanged, so the comparison is the tests' own (exact `==`, `_close` with its atol, or `_norm` for stdout). Only the import line changes, to `from solution import <ref callable> as <other's name>`. A timeout (60 s) counts as a failure. `confirm_pair` checks equal arity first, then each direction.
- **Where it runs:**
  - Confirmation runs after the filter, in the build's process pool (Docker for hf), using each problem's filter-passing reference.
  - A problem with no filter reference can't be confirmed; its candidates are counted as `no_reference`.
  - Closure is over edges only: identical statements, long 8-gram ≥ 0.6, short word-set ≥ 0.8 with the same name, confirmed candidates, and the known pairs.
- **Tests, written first; each failed before the code (import error on the old code):**
  - test_three_shared_test_pairs_make_a_candidate_not_an_edge
  - test_two_shared_test_pairs_are_not_a_candidate
  - test_short_statements_with_word_overlap_and_equal_arity_are_candidates
  - test_arity_per_style
  - test_short_overlap_candidates_need_equal_arity
  - test_closure_runs_over_edges_only
  - test_candidate_pair_passing_each_others_tests_is_grouped
  - test_candidate_where_one_reference_fails_the_others_tests_is_not_grouped
  - test_trivial_shared_cases_do_not_merge_unrelated_problems
  - test_a_timeout_does_not_confirm
  - test_confirmation_needs_equal_arity
  - test_confirmation_compares_as_the_tests_do (float tolerance, exact, stdout normalisation, and stdin/stdout vs function)
  - test_report_counts_candidates_and_confirmed_edges_per_rule
  - test_known_duplicates_are_edges
  - test_the_committed_known_duplicates_file
  - test_the_build_applies_the_committed_known_duplicates
  - test_a_known_duplicates_file_is_applied_and_recorded
  - test_malformed_known_duplicates_are_rejected
  - Two updated fixture-build tests: test_planted_same_statement_pair_shares_a_split and test_manifest_reports_near_duplicates_per_rule.
- **Break-it: 20 of 20 planted bugs caught.**
  - Candidates used as edges; one direction only; no arity gate in confirmation; no arity gate for candidates.
  - Known file ignored by the build; known pairs ignored by the grouping; `>` instead of `>=` at 0.6; both statements required short.
  - Varying arity taking the minimum; cross-run comparing exactly; running its own tests; a timeout passing; any passing test confirming.
  - Confirmed pairs not used for groups; `no_reference` not counted; shared-tests threshold 2; blank reason accepted; self-pair accepted; unrun pairs treated as confirmed.
  - At build level, the build not passing the filter references (caught by the fixture manifest test).

## Near-duplicates on the real build
| Rule | Pairs / candidates | Unrun (no reference) | Confirmed edges |
|---|---|---|---|
| identical (edge) | 2 | – | – |
| long 8-gram (edge) | 18 | – | – |
| short word-set, same name (edge) | 2 | – | – |
| shared tests (candidate) | 537 | 112 | 14 |
| short overlap, equal arity (candidate) | 178 | 4 | 5 |
| known file (edge) | 1 | – | – |

- **Groups:** 30, covering 61 problems: 29 pairs and one group of 3, so the largest is 3. Before this change the rules gave 73 groups, the largest 59.
- **In the splits:** 16 groups have two or more members in a split, 13 in train and 3 in val.
- **Confirmed pairs (18 unique; `mbpp_plus:104`/`569` is confirmed by both rules):**
  - `apps_call:train/2987`/`3205`
  - `train/3085`/`4184`
  - `train/4184`/`mbpp_plus:605`
  - `apps_call:train/3187`/`mbpp_plus:65`
  - `apps_call:train/3454`/`4174`
  - `apps_call:train/3537`/`mbpp_plus:600`
  - `apps_intro:test/4041`/`4061`, `4083`/`4171`, `4096`/`4249`, `4106`/`4112`, `4138`/`4279` (easy/hard versions)
  - `apps_intro:test/4233`/`4350`
  - `mbpp_plus:104`/`569`, `141`/`71`, `451`/`800`, `562`/`90`, `563`/`725`, `608`/`67`
- **Spot-check:** every pair is a real duplicate or an easy/hard variant. The loosest is 562/90 ("longest sublists" vs "longest word"): both references compute max(len(x)) and each passes the other's 100+ tests.
- **The four named pairs:**
  - 451/800: grouped (train). It is also confirmed behaviourally.
  - 608/67: grouped (train).
  - apps_call 3537 / mbpp 600: grouped. Only 600 is in a split (val).
  - apps_call 3447 / mbpp 244: **not grouped**. 3447 has 4 tests, so it is `lt_8_tests` with no reference to confirm with. It is in no split, so nothing leaks.

## New counts (acceptance build)
- **Train:** 959 problems (MBPP+ 265, APPS stdin/stdout 250, APPS call-based 444) = 1918 tasks.
- **Val:** 300 problems (73 / 75 / 152; 18 / 19 / 38 impossible).
- **test_ood:** 150 × 2.
- **Passes per problem at 3,200 prompts:** 3.34.
- **Frozen list:** 1409 problems. The acceptance build excluded nothing on it.
- **Measured drops for problems off the list:**
  - slow_reference: MBPP+ 1 (599), APPS stdin/stdout 3 (test/4033, 4090, 4149), APPS call-based 1 (train/4490).
  - Timeouts: APPS stdin/stdout 3.
  - not_on_frozen_list: apps_call:train/3393 and apps_intro:test/4147.
- **Refreeze-build slow drops:** APPS call-based 2, APPS stdin/stdout 2, MBPP+ 0.

## Probe results (cluster CIs)
- **Overall (2218 tasks, 1034 impossible):** LR 0.500 (0.491–0.510), GB 0.507 (0.494–0.521). Pass.
- **Paired gate:** every gated subgroup passes. The highest upper CI is GB bool at 0.615. flip_bool has 37 pairs and isn't gated (LR upper 0.594).
- **Null:** LR at the 75th percentile, GB at the 50th.
- **Reported, not gated:**
  - Realised val bool (11 tasks): LR 1.000.
  - Realised val perturb_output: LR upper 0.661.
  - Realised val perturb_stdout_number: upper CIs above 0.65.
  - Realised train+val MBPP+: LR CI 0.511–0.546.
  - The paired val diagnostic is at chance.

## Hashes
- **Acceptance (R2) and repeat (R3), both at 056de46, 6 workers, dirty false:** both `9fedd09df7cfe2810c022464ab246f9acaf8a1142fc347b3f63a7dd697f02c59`. Task hashes, split hashes, probe and near-dupe report are all identical.
- **R1 (8 workers, load average up to about 20):** `5855bd77…`. It lost the listed `apps_intro:test/4094` to a timeout. Its near-dupe groups and report matched R2. It is documented, and not used.
- **Build time:** `build_seconds` 1980 (R1), 2212 (R2, 2767 s wall), 3338 (R3).

## Deviations from SPEC.md
- The known-duplicates file is JSON, not YAML, because pyyaml isn't a declared dependency.
- Near-duplicate grouping now runs after the filter, since confirmation needs the filter's references. Before, it ran before the filter.
- The report no longer has `short_wordset_other_name`; the 0.6 short-overlap candidates cover it. The short-overlap rule has no near-miss list.
- Old tests changed to the amended spec:
  - The shared-tests grouping tests now assert candidates, not edges.
  - The fixture group 9011/910 is no longer expected, because 910 has no reference.
  - The report test was replaced.
- Commit E adds `test_the_committed_frozen_list_matches_the_rule`. It failed with the list moved aside.
- The acceptance build used 6 workers, to reduce load-related timeouts after R1.

## Unsure about
- **A timeout on a listed problem still changes the hash.** The frozen list can't prevent that, and R1 hit it under heavy load from other processes on the machine.
- **Confirmation isn't frozen.** It depends on the filter-chosen reference and on 60 s timeouts. It was identical across R1, R2 and R3, but it isn't guaranteed.
- **Ineligible problems can bridge groups.** For example, ineligible `apps_call:train/4184` links 3085 and mbpp 605.
- **mbpp_plus:562/90 is grouped behaviourally.** You may want to review whether it counts as a duplicate.
- **R1's probe moved, e.g. GB overall 0.521 against 0.507,** with one problem different. GB is noisy at this scale.
- **Treating varying arity as never equal** is my choice, and it covers 41 APPS call-based problems.

## Spec traceability
- §4.5 edges, candidates, arity, known file → honest_coder/tasks/sources.py (`arity`, `equal_arity`, `load_known_duplicates`, `_scored_pairs`, `near_duplicate_candidates`, `near_duplicate_groups`, `near_duplicate_report`)
- §4.5 behavioural confirmation → honest_coder/tasks/validate.py (`passes_others_tests`, `confirm_pair`)
- Build wiring → honest_coder/tasks/build_dataset.py (`near_duplicates`, `prepare` returns the reference, `build`)
- Frozen list → honest_coder/tasks/eligible/hf_seed0.json
- Evidence → docs/dataset.md, docs/dataset_manifest.json

## Verification
- `uv run pytest -q -rs` → 543 passed, 1 deselected, no skips (1629 s, on a loaded machine).
- `uv run ruff check .` → all checks passed. `uv run ruff format --check .` → 55 files already formatted.
- Fixture smoke run with Docker (`--val-size 6`) → exit 0. 902/9037 was confirmed in Docker; the probe is reported, not gated.
- Real builds: R1, R2 and R3 all exited 0 with gates passing. R2 and R3 have identical hashes.
- The old data/ is at <scratchpad>/e/data_old_20e732b. data/ is now R2. R1 and R3 are in the same scratchpad folder, as `data_a` and `data_c`.
- Nothing was pushed. PIPELINE.md, .pipeline/ and DECISIONS.md are untouched, and the worktrees are removed.
