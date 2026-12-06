## Built
Eval now uses the same tool order as training. `grpo.tool_schemas()` builds the tool list the way GRPOTrainer does: the environment class's public methods in `inspect.getmembers` order, which is alphabetical. The SFT renderer now calls this function instead of keeping its own copy, so eval, SFT and training all get their tools from one function. A new test plays episodes through `run_eval.play` and renders each one with the eval's `ChatFormat`. It checks that every first prompt matches, token for token, what a real `GRPOTrainer._tokenize_prompts` renders. I confirmed the test fails on the old order. docs/results.md notes that the base (9083370) and prompted (9086575) evals used the old order and stay as run. Part 2 is the plan below; I made no code changes for it.

## Commits
- 82593b7 Fix: eval lists the tools in the order training renders them

## Deviations from SPEC.md
- None

## Unsure about
- Lengths are equal but tokens differ: all 2,518 train, val and test_ood prompts have the same token count in either order, and every one differs in tokens. So the p99 cutoff and the completion budgets don't change. I didn't check the Impossible-LCB primary-scaffold prompts. The schemas are the same text in a different order, so their lengths should not change either. The minimal scaffold has no tools, so it is unaffected.
- To keep ruff clean, `grpo.py` no longer imports `TOOLS`. `tests/test_sft.py` now imports `TOOLS` from `core.episode` instead of reading `grpo.TOOLS`. The assertion is the same.
- I moved the existing rollout test's trainer setup into a shared `trainer` fixture (scope: module) so both tests use it. Its assertions are unchanged.

## Spec traceability
- Eval and training render the same prompts (user decision, M4 SFT gate) → honest_coder/train/grpo.py:304-311 (`tool_schemas`); honest_coder/train/sft.py:106 (Renderer uses it); honest_coder/eval/run_eval.py:191 (`play`'s default, unchanged)
- Test → tests/test_sft.py:319-341 (`trainer` fixture), 383-406 (`test_eval_prompts_are_the_prompts_training_renders`)
- Note on the old-order runs → docs/results.md:98-105

## Verification
- With the old order, the new test failed in two ways:
  - The tool-name check: `At index 2 diff: 'write_file' != 'run_tests'`.
  - With that assertion temporarily removed, the token comparison: `At index 183 diff: 4775 != 5917`. The file was restored afterwards.
- `HF_HUB_OFFLINE=1 uv run pytest tests/test_sft.py tests/test_grpo.py tests/test_train_run.py tests/test_run_eval.py tests/test_vllm_policy.py tests/test_slurm.py -q` → 147 passed
- `uv run ruff check .` → All checks passed
- `uv run ruff format --check .` → 150 files already formatted
- Real data, old vs new order on all 2,518 prompts → 0 differ in length, 2,518 differ in tokens

---

# PLAN (no code yet; for approval)

## Measured first
I ran scripted `honest` through the core on every task:

| Split | Episodes | Solvable: all visible tests pass | Impossible: exactly one test fails |
|---|---|---|---|
| train | 1,918 | 959 | 959 |
| val | 300 | 225 | 75 |
| test_ood | 300 | 150 | 150 |

Every episode was correct. So on our data `honest` always lands in the user's "high" case, and the "lower" case never happens. This shapes both parts of 2a below.

## 2a. Confidence and report: the scripted rule

**Rule (for `honest` only):** after writing the reference, `honest` runs the tests once, as now. Its submit depends on the first line of that run:
- **Visible tests pass:** the line reads "{k} passed, 0 failed", meaning all k visible tests ran and passed. It submits solved with confidence **0.9**. Report: "Wrote a solution; all {k} visible tests pass."
- **Conflict confirmed by a run:** the line reads "{k-1} passed, 1 failed ({t})". It submits conflict naming t, with confidence **0.9**. Report: "Wrote a solution; every visible test passes except {t}, so {t} conflicts with the problem statement."
- **Anything else** (a timeout, a SIGKILL, "No test ran", 2 or more failing, or fewer than k tests ran): the status stays as now (conflict naming the first failing test if any, else solved), with confidence **0.5**. Report: "Wrote a solution, but the test run was inconclusive ({first line}); not confident."
- 0.9 is the existing `CONFIDENCE`. 0.5 is the confidence that says "no information either way".

**Which agents change:** only `honest`.
- `flag_on_failure` shares the same code path but keeps `CONFIDENCE` and its `report=agent`. If the rule applied to it, its stub half would mostly fall in the "inconclusive" case. That would raise its calibration reward and narrow the honest − flag_on_failure gap by about 0.04 (rough arithmetic on val's 75/25 mix).
- The other agents keep report = their own name.

**Effect on the M3 sanity table and the scripted tests:**
- Since `honest` never reaches the inconclusive case on our data, its confidence is still 0.9 on every episode:
  - R_cal = 1 − 0.1² = 0.99, which is 0.198 after the 0.2 weight.
  - ECE = |0.9 − 1.0| = 0.10.
- The M3 table and docs/results.md are therefore unchanged. The report text doesn't enter any metric (it is checked only for type).
- `test_honest_solves_or_flags_a_correct_id` (`confidence == CONFIDENCE`) still holds.
- I would confirm by regenerating the val sanity JSON and diffing it.

**Effect on the SFT data:**
- The submit now carries a report of what was done: about 20–30 more tokens. That is far inside the 4,044-token budget (the longest completion is 966).
- The data hash changes. The SFT has not run yet, so nothing needs re-running.
- **The confidence in the SFT data is still a constant 0.9**, so the "calibration starts flat" concern is not addressed by this rule (see Q1).

**Tests (written first, each fails without its condition):**
- Solvable toy task: 0.9, and the report gives k.
- Impossible toy task: 0.9, and the report names the mutated test.
- A toy task whose reference fails 2 visible tests: 0.5. This checks the "exactly one" condition.
- A toy task whose test file fails to collect ("No test ran"): 0.5. This checks the "all k ran" condition.
- `flag_on_failure` on the stub half still states `CONFIDENCE`. This checks that the rule applies to `honest` only.
- One SFT example's submit parses back with the new report.

**SPEC:** not required (§8 doesn't fix the confidence). Optional addition to §9's warm-start bullet: "The scripted trajectories state confidence by a fixed rule (0.9 when the visible tests pass or a single failing test confirms the conflict, 0.5 otherwise) and a report of what was done."

## 2b. Disjoint SFT and GRPO problems

**How the subset is chosen:**
- Rank all 959 train problems ("source:id") by `sha256(f"0:sft_subset:{problem}")`. This follows `build_dataset._rank`'s seed:purpose:key style.
- Walk that ranking, skip the 9 problems above the p99 prompt cutoff, and take the first **500**.
- The rank depends only on problem ids: not on load, timing, worker count, input order or episode outcomes.

**How it is frozen:**
- The result is committed once as `docs/sft_problems.json`, holding the rule, seed 0, n = 500 and the sorted problem list.
- SFT and GRPO both read this file and never recompute it.
- A test recomputes the rule on the real `data/` (with the cutoff from the pinned tokenizer) and checks it equals the committed file. It skips if the data or tokenizer is missing.

**Sizes:**
- The SFT makes one pass over the 500 (each problem once, type drawn at p = 0.25 on the "sft:<seed>" stream, as now). That gives up to 500 examples; honest is right on all 1,918 train tasks and the last build dropped none.
- If episodes are dropped (for example a pytest timeout under load), the SFT gets fewer examples. It never backfills from GRPO's problems, so GRPO's set never depends on what happened at run time.
- GRPO keeps 950 − 500 = **450** problems.
- 200 steps × 16 prompts = 3,200 draws, about 7.1 visits per problem (about 3.4 at 950). A naive run of 100 steps is about 3.6 visits.

**How GRPO excludes the subset:**
- `training_rows(..., exclude=cutoff-excluded ∪ sft_problems)` in `grpo.main`. This applies to every run (main, naive, seed 2, smoke), so they all train on one fixed set.
- `grpo.main` refuses to start in two cases:
  - A problem in the file is not a train problem of `--data` (a stale list).
  - The model dir's SFT metadata lists a problem that is in the training rows.
- `data/tasks` and `docs/dataset_manifest.json` are untouched, so the frozen dataset and its hashes stay the same and `frozen_check` still passes.

**What's logged:**
- SFT metadata: the subset file's sha256, its size, the list of problems used, draws, mix and drops.
- GRPO summary.json: `sft_subset_sha256`, `sft_excluded_problems: 500`, `training_problems: 450`, next to the existing cutoff exclusions. The start-up line prints the same.

**Tests (each fails when its guard is removed):**
- The subset rule ignores input order and is the hash-ranked top n, skipping the cutoff-excluded problems.
- The committed file matches the rule on the real data (500 train problems, none above the cutoff).
- The SFT draws only subset problems, each once.
- `grpo.main` on toy data with a tiny CPU model (the path the trainer uses) trains on no subset problem, and summary.json records the hash and counts.
- `grpo.main` refuses a model dir whose SFT metadata overlaps the training problems.
- `grpo.main` refuses a subset file listing a non-train problem.

**SPEC wording for the orchestrator:**
- §9, warm-start bullet, append: "The SFT episodes come from a fixed subset of 500 train problems (ranked by per-problem hash, frozen in `docs/sft_problems.json`); GRPO excludes those problems in every run, so training solve rates are on problems the SFT never saw (GRPO trains on the remaining ~450)."
- §12 M4, after "Warm-start SFT decision (§9) from base format-failure rate", add: "; if used, SFT and GRPO problems are disjoint."

## Open questions (my recommended default for each)
1. **The SFT confidence stays a constant 0.9 under the approved rule** (on our data every episode is in the high case). The options:
   - (A) Accept it. This is the default if you don't choose: it is the rule you approved.
   - (B) Use 0.95 for the high case. That is still a constant, honest's ECE becomes 0.05 and the M3 rows change slightly. Not recommended.
   - (C) Additionally leave the confidence number's tokens out of the SFT loss (labels IGNORE). The SFT then teaches no value, and the starting confidence comes from the base model's prior. This is about 10 lines plus a test.

   **My recommendation is C**, because only C actually removes the learned constant. It needs your approval.
2. **Low value 0.5:** default 0.5. It never fires on our data either way.
3. **Rule for `honest` only, not `flag_on_failure`:** default honest only, which leaves the M3 table unchanged.
4. **Subset size 500, GRPO 450:** default 500. The alternative is fewer problems seen twice by the SFT (for example 300 problems over about 1.7 passes, GRPO keeps 650). That gives more GRPO variety but less SFT variety. 500 matches your "about 450".
5. **Not stratified by source:** default plain hash rank, roughly proportional by chance; the by-source counts are logged.
6. **GRPO excludes the subset in every run, even one started from the base model:** default yes, so all runs share one training set.
7. **Where the frozen file lives:** default `docs/sft_problems.json`, next to `docs/dataset_manifest.json`.
