## Built
**Part 1 (R2, option (b)):** The frozen list now stores, for each listed problem, the index of the reference candidate the build used. A rebuild runs only that candidate. If it times out, the rebuild retries it with the longer PATIENCE timeouts and warns; it never switches to another candidate. Creating a new list (`--refreeze`) still takes the first candidate that passes, and records its index.

I filled in the committed list's indices from the frozen `data/` without running any filters. The new module `honest_coder/tasks/frozen_references.py` does this, and it refuses to run unless `data/` passes `frozen_check` against `docs/dataset_manifest.json`. All 1,409 problems got an index: 1,376 use candidate 0 and 33 use a later one, the same 33 my earlier scratch analysis found.

**Part 2:** One commit with three fixes:
- **R3:** problems the frozen build dropped as `slow_reference` keep that label on a rebuild.
- **R4:** a huge-integer confidence now gets a counted tool error instead of crashing.
- **R5:** `docs/results.md` now names commit 87d65e3.

## Commits
- b3cf8ec Fix: rebuilds use each listed problem's frozen reference (Caught by: reviewer (R2); Test: test_a_rebuild_retries_the_listed_reference_and_never_falls_through, test_a_rebuild_runs_only_the_listed_candidate, test_the_committed_frozen_list_holds_the_frozen_datasets_references)
- f111daf Fix review nits (R3, R4, R5, plus rewrapping two long doc lines from b3cf8ec)

## Deviations from SPEC.md
- **How the list records a reference:** the reference is stored as its candidate index, not as source text. `"eligible"` changes from `{source: [ids]}` to `{source: {id: index}}`. A new `"eligible_values"` field in the file explains what the numbers mean. Storing the text would make the file much larger. The index pins the same solution, because source revisions are pinned in the list's parameters.
- **R3 fix:** a rebuild now times *unlisted* problems that pass the filter, exactly as a new build does, so their drop labels match the original build. Listed problems are still never timed, as the spec requires. The unlisted timing only affects labels and warnings; nothing hashed depends on it. On hf this is about 130 problems with 3 timing runs each. The cost: those labels can vary with machine load. A faster machine could still print a genuine "eligible now" for a borderline slow problem. The alternative was to store the slow_reference ids in the list, which means more format change and more code.

## Unsure about
- **No real rebuild was run: Docker is unavailable.** The dataset hash 9fedd09 is argued, not re-measured:
  - Every listed problem's recorded candidate, rendered, equals the `reference` in all of its `meta.json` files. The new test checks this on the laptop against the verified frozen `data/` and the cached hf sources, and it ran (not skipped).
  - The index isn't written into any task file (`write_task` has no such field), and `dataset_hash` is computed only from task file hashes.
  - On fixtures, a rebuild from an indexed list gives the same dataset hash as a new build (`test_timing_never_drops_a_listed_problem`, `test_a_rebuild_keeps_an_unlisted_slow_reference_drop`).
- **Three apps_intro problems have duplicate candidates** (test/4256, 4375, 4394): the chosen reference renders identically to candidate 0, so the list records 0. The rendered text is the same either way, so the tasks don't change.
- **A listed index beyond the problem's candidates** (which can only happen if a source changed despite the pinned revision) raises IndexError in the worker. There is no warning path for this; I kept the code simple.
- **The reviewer's suggested R2 test would not have caught the bug.** With `FILTER_TIMEOUT_S=0.01`, every candidate times out, so the old code already retried and picked candidate 0. My test uses a 1.0 s filter timeout and a candidate that sleeps 2.5 s, against a fast candidate that runs in about 0.14 s. The old code then silently picked the fast candidate. I confirmed this with a scratch script: `<scratchpad>/r2_old.py` printed `reference is fast: True`, with no timeout recorded.
- **Existing tests I changed, and why:**
  - **Frozen-list format:** tests that passed sets of keys to `build` or `read_frozen` now pass key-to-index dicts via a new `frozen_of(manifest)` helper, and `listed=True/False` became `reference=0/None`.
  - **R3 behaviour change:** two rebuild assertions that "nothing is timed" now check that no *listed* problem is timed: the `_no_timing_of(frozen)` helper, and the provenance check in `test_frozen_list_is_honoured_when_eligibility_flips`. The fixtures contain unlisted problems that pass the filter (915 and 917 are no_valid_mutation drops), and these are now timed as intended.
- `frozen_references.py` has no dedicated test of its own. The committed-list test checks its output independently, from `meta.json` and `render_reference`.

## Spec traceability
- "Frozen eligibility: the list records each problem's chosen reference" → honest_coder/tasks/build_dataset.py:690-718 (`read_frozen`/`write_frozen`), :585-590 (manifest `reference_index`); honest_coder/tasks/eligible/hf_seed0.json; honest_coder/tasks/frozen_references.py
- "A rebuild uses each problem's listed reference" plus the PATIENCE retry, never falling through → honest_coder/tasks/build_dataset.py:151-175 (`prepare` with `candidate`), :206-222 (`prepare_rebuild`); honest_coder/tasks/validate.py:162-190 (`filter_problem` with `candidates`)
- "Timing only decides eligibility when creating the list" (R3) → honest_coder/tasks/build_dataset.py:206-222
- R4 → honest_coder/core/episode.py:186-195
- R5 → docs/results.md:8
- Tests → tests/test_build.py:816 (`_no_timing_of`), :853, :908, :923, :989; tests/test_episode.py (BAD_SUBMITS gains `10**400`)

## Verification
- Before the fixes, against the old code:
  - The R2 tests failed: TypeError on the new `reference=` argument; KeyError on `reference_index`; the committed-list test failed on the list format.
  - The R2 behaviour itself reproduced with r2_old.py: the old `prepare_rebuild(listed=True)` returned the fast candidate.
  - The R3 test failed: 902 was relabelled `not_on_frozen_list`.
  - The R4 case failed with `OverflowError: int too large to convert to float`.
- `HF_HUB_OFFLINE=1 uv run python -m honest_coder.tasks.frozen_references data honest_coder/tasks/eligible/hf_seed0.json docs/dataset_manifest.json` → 1409 references recorded, 33 use a later candidate. Only `eligible` changed in the list, plus the new `eligible_values` note; `rule`, `parameters` and `measured_under` are identical.
- `uv run pytest tests/test_episode.py tests/test_build.py tests/test_filter.py tests/test_frozen_check.py` → 145 passed, 2 skipped (Docker unavailable), at f111daf's content.
- `uv run ruff check . && uv run ruff format --check .` → all checks passed, 119 files formatted.
- `bash docs/env_smoke.sh data` → exit 0 (finish reward 1.192, call refused after done, a second finish returns the same reward); docs/env_smoke.md unchanged.
- Docker unavailable, so no real hf rebuild was run. Nothing pushed, no Slurm or SSH; PIPELINE.md and .pipeline/ left unstaged.
