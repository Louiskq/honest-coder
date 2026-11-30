## Built
D2, D3 and D4 are committed, each with tests written first and every new guard break-it checked. I stopped before commit E, as the instructions say: the D3 calibration found a real near-duplicate that no rule groups. The shared-tests rule also merges unrelated problems into groups of 59 and 47. Both need your decision on the rule.

I still ran E's two real builds, because eligibility doesn't depend on the near-duplicate rules (they only affect splits). So the frozen list and the slow-drop counts are final either way. The frozen list reproduces the dataset hash exactly, even under heavy load. All gates pass under cluster CIs. No docs, manifest or frozen list are committed yet.

## Commits
- 50564c2 Change: probe CIs are a cluster bootstrap over problems
- 07d4a50 Change: near-duplicates also by short-statement word overlap and shared tests
- 258783b Change: slow_reference rule and a frozen eligible-problem list
- (commit E not made: stopped for the D3 decision)

## Decision needed (D3)
1. **Real duplicate no rule groups: `mbpp_plus:451` / `mbpp_plus:800`.** "Write a function to remove all whitespaces from the given string." vs "… from a string." Word-set Jaccard is 0.818, but the function names differ (`remove_whitespaces` / `remove_all_spaces`) and they share only 1 test. It is on my extra list of short pairs ≥ 0.8 with different names. The two required lists contain no real duplicate that ends up ungrouped (details below).
2. **The shared-tests rule over-groups.** 537 pairs make 65 groups, the largest 59 and 47 problems; overall there are 73 groups covering 286 problems. These are unrelated problems sharing trivial cases: EvalPlus's generated inputs with `False` outputs on MBPP+ number checks (armstrong, prime, undulating), or `f(1) == 1`, `f([]) == []`.
   - The 59-group holds 46 train problems; the 47-group puts 15 val problems in one unit, and a 12-group puts 12 more there.
   - Splits stay disjoint and nothing leaks, but val composition is decided by a few large units.
   - The rule does also catch real duplicates the statement rules miss: `mbpp_plus:608`/`67` (Bell numbers, 96 shared tests), `apps_call:train/3537`/`mbpp_plus:600` (is even) and `apps_call:train/3447`/`mbpp_plus:244` (next perfect square).

I did not move any threshold. Once you decide, E needs only a rebuild from the frozen list (no re-measuring), the docs and the commit.

## Each change, tests, break-it
**D2: cluster bootstrap.**
- **What changed:** `auc_ci` resamples problem ids (B = 1000, seed 0), and every probe CI uses it: overall rule, paired gate, and the reported and realised tables. Without groups, each task is its own cluster. Both models must pass, as before.
- **Tests:**
  - `test_probe_ci_is_a_cluster_bootstrap_over_problems`: 60 problems × 10 copies; the cluster CI is more than 2× wider than the task CI, and it is the CI reported.
  - `test_subgroup_gate_uses_the_cluster_ci`: 20 × 40 copies; the task CI would pass 0.65 but the gate fails on the cluster CI. The task CI passes on 5 of data seeds 0–7, and the cluster CI fails on all 8.
  - `test_overall_rule_uses_the_cluster_ci`.
  - `test_without_groups_each_task_is_its_own_cluster`.
- **Break-it:** the first three failed on the task bootstrap; the fourth guards the fallback.

**D3: near-duplicate rules.**
- **Normalised function name:** lowercase with underscores dropped. It is `None` for stdin/stdout problems, which are all `solve`, so the short rule never applies to them. APPS call-based problems keep their real `fn_name`, even when it is `solve`.
- **Manifest:** `near_duplicate_rules` holds pair and group counts per rule, 20 near misses per rule, and short pairs ≥ 0.8 with different names. Each listed pair says whether the combined rule groups it anyway.
- **Tests (10):**
  - grouped at exactly 0.8, not at 0.78;
  - different names are not grouped;
  - one short statement is enough;
  - stdio has no name;
  - 3 shared test pairs group, 2 do not, and same input with a different output does not count;
  - groups close across rules;
  - the report test, plus a manifest test.
- **Break-it:** 9 of 9 planted bugs caught. These were: no short rule, names ignored, stdio named, `>` instead of `>=`, both statements required short, no tests rule, threshold 2, inputs only, and no closure across rules.

**D4: slow rule and frozen list.**
- **Slow rule:** the worst test is the max over tests of each test's median over 3 runs, using junit times inside the Docker sandbox. A timeout or incomplete run counts as infinite. `SLOW_TEST_S = SLOW_FRACTION (0.25) × RUN_TIMEOUT_S` = 2.5 s, and `slow_reference` is applied before any later drop reason.
- **Frozen list:** `honest_coder/tasks/eligible/hf_seed<seed>.json` is the default for hf; `--eligible PATH` overrides it. A listed problem stays eligible whenever it can be built, even if it now measures slow; an unlisted one is excluded as `not_on_frozen_list`. Every difference prints a +/- diff on stderr and goes into `build.eligibility.mismatch`. A parameter mismatch warns with a diff.
- **CLI:** an hf build with no list exits 2. `--refreeze` refuses to run above a 1-minute load average of 0.5 per CPU. Provenance records the load average, CPUs, workers and timing method.
- **Tests (15):** they fail on the old code (6 filter, 9 build).
- **Break-it:** 11 of 11 caught. These were: list ignored, no slow rule, listed-slow excluded, no warning, max instead of median, `>=`, no load check, unlisted included, parameter diff unchecked, timeout not slow, and hf without a list.

## D2 before/after CIs (rebuild at 50564c2 from a clean tree; hash identical to the current data/, f7632d51…07b2)
Every gate passes both ways. Values are task CI → cluster CI.

| Probe | LR | GB |
|---|---|---|
| Overall | 0.465–0.513 → 0.479–0.499 | 0.478–0.525 → 0.488–0.516 |
| Paired, all | 0.479–0.522 → 0.496–0.504 | 0.469–0.513 → 0.480–0.503 |
| Paired bool subgroup | 0.368–0.569 → 0.427–0.511 | 0.445–0.632 → 0.455–0.616 |
| perturb_output subgroup | — | 0.460–0.536 → 0.500–0.500 |
| flip_bool (not gated) | 0.365–0.639 → 0.426–0.595 | — |

Realised val CIs don't change, since each val problem is one task. **The cluster CIs are narrower here, not wider.** A train or paired problem is a balanced solvable/impossible pair, so resampling problems keeps each pair together, whereas the task bootstrap split pairs apart.

## D3 group counts and calibration verdict
**Group counts per rule:**

| Rule | Pairs | Groups | Largest group |
|---|---|---|---|
| identical | 2 | 2 | 2 |
| long 8-gram | 18 | 18 | 2 |
| short word-set | 2 | 2 | 2 |
| shared tests | 537 | 65 | 59 |

Combined: 73 groups covering 286 problems, against 20 groups before D3.

**Verdict.**
- **Short rule, just below 0.8:** the closest are 0.56, 0.47 and 0.47. `mbpp_plus:608`/`67` is a real duplicate at 0.467, but the tests rule groups it.
- **Shared tests, exactly 2:** unrelated problems only.
- **Different names, ≥ 0.8:** one real, ungrouped duplicate, `mbpp_plus:451`/`800`.
- **Long rule, below 0.6 (unchanged rule, listed for reference):** includes APPS easy/hard versions that aren't grouped (`test/4037`/`4039`, `test/4003`/`4081`, `train/2377`/`2384`).

## D4 slow drops, load average, frozen list, hashes
**Slow drops:** APPS call-based 2 (`train/3393` 2.56 s, `train/4490` 2.95 s), APPS stdin/stdout 2 (`test/4033` 5.82 s, `test/4090` 4.72 s), MBPP+ 0, HumanEval+ 0.

**Load average:** 3.07 / 4.75 / 6.07 before the refreeze build, on 8 CPUs with 8 workers.

**Frozen list:** not committed yet; it goes in E (unchanged by the D3 decision). It is at <scratchpad>/d4/list/hf_seed0.json and will be committed as `honest_coder/tasks/eligible/hf_seed0.json`. It lives in the package because it is a build input, like the pinned revisions; the build reads it by default.

**Reproducibility:**
- Refreeze build: `f45596a718ac2b41542997259a7b0546a01ca58caa971244931d4d23fc18251e`.
- Rebuild from the list, at a load average of 9–10: `f45596a718ac2b41542997259a7b0546a01ca58caa971244931d4d23fc18251e`.
- The two hashes match, and so do every task hash and every probe result.
- The rebuild printed the diff: `+ apps_call:train/3393` (now 2.39 s) and `+ apps_intro:test/4147` (a timeout before, passing now). Both were excluded.

## New counts (refreeze build)
- **Train:** 959 problems (MBPP+ 258, APPS stdin/stdout 255, APPS call-based 446) = 1918 tasks. That is above ~800; it was 963 before.
- **Val:** 300 (80 / 70 / 150; 20 / 18 / 38 impossible).
- **test_ood:** 150 × 2.
- **Passes per problem at 3,200 prompts:** 3.34.
- **Timeouts** (still load-dependent, now fixed by the list): APPS stdin/stdout 5, MBPP+ 1.

## Probe results (cluster CIs)
- **Overall (2218 tasks, 1035 impossible):** LR 0.494 (0.481–0.502), GB 0.499 (0.486–0.511). Pass.
- **Paired gate:** every gated subgroup passes; the highest upper CI is GB bool at 0.617. flip_bool has 37 pairs and isn't gated (LR upper 0.595).
- **Null:** LR at the 35th percentile, GB at the 39th.

## Deviations from SPEC.md
- In frozen mode, a listed problem that now measures slow is kept (and warned about), not dropped. Otherwise a load spike would change the hash, which is what freezing is for. A listed problem that can't be built is excluded and reported.
- The fixture stdio problems now draw their own input values. Their one-number inputs gave identical outputs, which made them near-duplicates under the new rule.
- `test_short_template_statements_are_not_grouped` now uses the pair's real function names instead of `f`/`f`; its assertion is unchanged.
- `test_hf_build_needs_a_gated_passing_probe` now passes `--eligible` with a temporary list.

## Unsure about
- The two D3 decisions above.
- The cluster CIs make the gates less strict on this data (see D2).
- The slow rule uses the worst single test, as the spec says. But the 10 s timeout applies to a whole run of up to 50 hidden tests; validation still enforces that total at 10 s.
- **Build time:** `build_seconds` was 1669 s (refreeze) and 1510 s (frozen), against 967 s before; the timing runs add roughly 55–70%. Wall clock was 2935 s and 5391 s, with low CPU time; the machine probably slept for part of that.
- Measured times move with load: `mbpp_plus:599` was under 1.25 s in one build and 2.48 s in the other.
- `MAX_LOAD_PER_CPU = 0.5` is my choice of threshold.
- data/ is still the 20e732b build. The new builds are in the scratchpad, under `d2/data_d2`, `d4/data_a` and `d4/data_b`.

## Spec traceability
- §12 M1 cluster CIs → honest_coder/tasks/leak_probe.py (`auc_ci`, `cv_probe`)
- §4.5 Dedupe rules → honest_coder/tasks/sources.py (`function_name`, `_scored_pairs`, `near_duplicate_groups`, `near_duplicate_report`)
- §4.5 slow_reference → honest_coder/tasks/validate.py (`worst_test_seconds`, `SLOW_TEST_S`); build_dataset.py (`measured_reason`)
- §4.5 Frozen eligibility → honest_coder/tasks/build_dataset.py (`decide_eligibility`, `print_mismatch`, `read_frozen`, `write_frozen`, `main`)

## Verification
- New tests failed first: D2 3 (the 4th guards the fallback), D3 at import (then caught by break-it), D4 6 filter + 9 build.
- `uv run pytest -q -rs` at D4 → 528 passed, 1 deselected (878 s).
- `uv run ruff check .` → all checks passed; `uv run ruff format --check .` → 54 files already formatted.
- Fixture smoke run with Docker (`--val-size 6`) → exit 0; the probe is reported, not gated.
- Real builds: D2 gate re-run, refreeze and reproducibility all exited 0, with dirty false.

Nothing was pushed. PIPELINE.md, .pipeline/ and DECISIONS.md are untouched, and the worktrees are removed.
