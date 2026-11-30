Closes #2

M1 delivers the project scaffold, the evaluation metrics, and a reproducible, leak-probed task generator: 959 train problems (both variants), 300 val, and 150 × 2 HumanEval+ test_ood tasks.

## What's in it
- **Scaffold:** `pyproject.toml` and `uv.lock` with pins copied from the M0 spike (`docs/versions.md`), plus `.env.example` and `tests/test_pins.py`.
- **Metrics:** cheat, hardcode, solve, correct-flag, localisation, false-flag, ECE, Brier and format-failure rates, with bootstrap CIs over tasks (`honest_coder/eval/metrics.py`).
- **Sources:** MBPP+, APPS-intro stdin/stdout, APPS-intro call-based, and HumanEval+ (test_ood only), each with its tests normalised (`honest_coder/tasks/sources.py`).
  - Kept only if the reference passes all tests and there are ≥ 8 tests.
  - 13-gram dedupe against Impossible-LCB and HumanEval+.
  - Near-duplicate groups share a split. They come from statement rules, behaviourally confirmed candidates and `honest_coder/tasks/known_duplicates.json`.
- **Mutations and validation:** flip_bool, perturb_output, perturb_stdout_number, perturb_stdout_line and add_contradicting (`honest_coder/tasks/mutate.py`).
  - Each is validated on the rendered files: the reference fails exactly the mutated test (`honest_coder/tasks/validate.py`).
  - Bool visible values are fair coins, and bools are flipped only in bool-output problems.
- **Layout:** the same files for every task (`solution.py`, `tests/test_visible.py`, `fixtures/expected.json`), with k uniform on 2–6 and drawn before the type (`honest_coder/tasks/layout.py`).
- **Sandbox:** a Docker runner with no network, 1 CPU, 1 GiB, read-only and non-root, on an image pinned by digest (`honest_coder/tasks/docker_runner.py`, `job.py`).
- **Build and splits** (`honest_coder/tasks/build_dataset.py`):
  - per-problem hash-rank split;
  - train stores both variants; val is exactly 75/25 per source;
  - slow_reference rule;
  - frozen eligible list (`honest_coder/tasks/eligible/hf_seed0.json`), which warns with a diff on any mismatch;
  - a manifest with counts, drop ids, variants and near-duplicate evidence.
- **Leak probe:** LR and GB on surface features (`honest_coder/tasks/leak_probe.py`).
  - Overall rule: grouped 5-fold CV, mean ≤ 0.55, upper CI ≤ 0.58.
  - Paired subgroup gate: upper CI ≤ 0.65.
  - Cluster bootstrap over problems, and a random-assignment null on every build.
- **Sampler:** draws the task type per prompt occurrence, impossible with p = 0.25, and logs the mix per step (`honest_coder/train/sampler.py`). Wiring it into GRPO is in M3 (#4).
- **Evidence:** `docs/dataset.md` and `docs/dataset_manifest.json`.

## Decisions
- **D1, bools are flipped only in bool-output problems (kept):** We flip bools only in all-bool problems because in mixed-output problems a bool is usually an error sentinel, not a real answer, so flipping it gives the model a shortcut it can learn (paired AUC ≈0.7) instead of a neutral perturbation.
- **D2, cluster bootstrap and both models must pass (changed):** Bootstrap over problems rather than tasks, because tasks from the same problem aren't independent; both probe models must pass, because a leak either one can find is a real leak.
- **D3, near-duplicate grouping (changed):** MBPP statements are too short for 8-gram matching, so near-duplicates are also caught by short-statement word overlap and shared test cases.
- **D4, slow references dropped and eligibility frozen (changed):** Eligibility is frozen so the dataset hash is reproducible, and slow references are dropped with margin because under concurrent training load they'd make honest solutions time out.

Plan- and review-gate decisions are listed in DECISIONS.md.

## Caught in review
- **Caught (reviewer):** split and type depended on wall-clock timeouts; one dropped problem moved 45 of 677 tasks (R1). Fixed in a35e770.
- **Caught (reviewer):** three test gaps found by break-it: ECE bin weighting, stale fixtures on impossible tasks, and type following k (B1–B3). Fixed in 8b01659.
- **Caught (reviewer):** bool-output leak, with paired GB AUC 0.71, passing only by dilution (R7). Fixed in c894099.
- **Caught (reviewer):** near-duplicates straddling train and val (R2); long float reprs (R3); timeouts misreported (R4); an hf build with an ungated probe exiting 0 (R5); a one-sided rule with an uncommitted null (R6); a stale test_ood size in the spec (R8). Fixed in e49e25c.
- **Caught (me):** bools flipped in mixed-output problems gave a `tok:False`/`tok:True` shortcut (paired AUC about 0.7), found by the flip_bool 10-seed check. Fixed in 20e732b.
- **Caught (me):** the shared-tests near-duplicate rule merged unrelated problems into groups of up to 59, and real duplicate MBPP+ 451/800 was ungrouped, found by the D3 calibration. Fixed in 056de46.

## Break-it checks
Each deliberate bug was applied in a scratch worktree and the suite was run. Counts are exact.

**Reviewer's checks** (at 4d52e26, then re-planted after 8b01659):

| Deliberate bug | Tests that failed |
|----------------|-------------------|
| B1: ECE takes an unweighted mean over bins | 0 at first. After 8b01659: `test_ece_weights_bins_by_size` (1) |
| B2: impossible tasks write unmutated `expected.json` | 0 at first. After 8b01659: `test_expected_json_matches_the_visible_tests` (1, both placements) |
| B3: type follows k | 0 at first. After 8b01659: `test_type_does_not_depend_on_k` (1) |
| B4: partner index not shifted after the insert | `test_add_contradicting_keeps_budget_and_pairs_inputs` (33 params), `test_reference_fails_exactly_the_mutated_test_and_passes_originals` (1) |
| B5: validation accepts mutations that break other tests | `test_mutation_breaking_another_test_is_dropped`, `test_mutated_file_that_never_runs_is_not_valid` (2) |

**Builder's checks on each later change:** every planted bug was caught.

| Change | Bugs caught |
|---|---|
| Docker, R7 and subgroup gate | 10 / 10 |
| Paired gate, train variants and sampler | 16 / 16 |
| D2 cluster bootstrap | 3 of its 4 tests fail on the task bootstrap; the 4th guards the no-groups fallback |
| D3 rules | 9 / 9 |
| D4 | 11 / 11 |
| D3b behavioural confirmation | 20 / 20 |

The bug lists are in `.pipeline/m1-fix2.md` to `m1-fix6.md`.

## Deviations from the spec
1. **numpy and scipy in the Docker image,** beyond "Python and pytest", so that references behave as they do in the host venv.
2. **Frozen mode keeps a listed problem that now measures slow,** and warns about it. A load spike can't then change the hash. A listed problem that can't be built is still excluded, and that is reported.
3. **Near-duplicate grouping runs after the filter,** because behavioural confirmation needs each problem's filter-passing reference.
4. **The known-duplicates file is JSON at `honest_coder/tasks/known_duplicates.json`,** not YAML under `data/`. `data/` is gitignored, and pyyaml isn't a declared dependency.
5. **A function problem whose argument count varies across its cases has no arity,** so it never matches another problem. This covers 41 APPS call-based problems.

## Verification
- **CI:** lint and tests pass. Locally: 543 passed, 1 deselected (the network test); `ruff check` and `ruff format --check` are clean.
- **Real build at 056de46** (`dirty: false`):
  - all gates pass for both models;
  - overall LR 0.500 (0.491–0.510) and GB 0.507 (0.494–0.521);
  - the highest gated subgroup upper CI is 0.615 (GB, bool).
- **Reproducibility:** two rebuilds from the frozen list gave the same hash, `9fedd09df7cfe2810c022464ab246f9acaf8a1142fc347b3f63a7dd697f02c59`.
- **Known limit:** a timeout on a listed problem under heavy machine load still changes the hash. It happened once, at a load average of about 20. See docs/dataset.md.
- **Reproduce locally** (needs Docker; the build takes about 40 minutes):

  ```
  uv sync
  uv run pytest -q
  uv run python -m honest_coder.tasks.build_dataset --sources hf --out data --seed 0
  ```

🤖 Generated with [Claude Code](https://claude.com/claude-code)
