## Built
Commits 1–4 are done and green. The real-data rebuild **fails the new subgroup gate**, so I stopped as instructed and made **no commit 5**: docs/dataset.md and docs/dataset_manifest.json still describe the old a35e770 build.

The rebuild ran from a clean worktree at b53f2d5. That is HEAD minus the SPEC.md R8 text: `git diff b53f2d5 HEAD -- . ':!SPEC.md'` is empty. It exited 1:
- The overall rule passed: LR 0.517 (CI 0.479–0.553), GB 0.523 (CI 0.485–0.555).
- Every gated paired-val subgroup passed.
- Two gated train+val subgroups failed:
  - **source = APPS stdin/stdout** (82 impossible): GB mean 0.599, upper CI 0.661.
  - **mutation = perturb_output** (94 impossible): LR mean 0.603, upper CI 0.669.

I could not find a generator fix that makes seed 0 pass without changing seeds, which would be seed-searching. The evidence and your options are under "Unsure about" item 1.

## Commits
- e58c72b Change: run the dataset filter in a Docker sandbox
- c894099 Fix: draw bool visible values as fair coins, and gate the probe by subgroup
- 5a608a0 Change: add APPS call-based problems as their own function-style source
- e49e25c Fix review nits (R2, R3, R4, R5, R6, R8, dirty flag). Amended after the rebuild to add the R8 text to SPEC.md.

## Per item

**Commit 1, Docker.**
- `honest_coder/tasks/job.py` is stdlib only. It holds the job code shared by both runners; the container receives it as `python -c`.
- `honest_coder/tasks/docker_runner.py` keeps one long-lived container per build worker. Jobs go over stdin/stdout as JSON lines, with a ready handshake.
- Container flags: `--network none --cpus 1 --memory 1g --memory-swap 1g --pids-limit 256 --read-only --tmpfs /tmp:size=256m --user 10001:10001 --cap-drop ALL --security-opt no-new-privileges --init`.
- Each job keeps its wall-clock timeout and rlimits. A container is replaced after a timeout or if it dies. It also exits by itself when its stdin closes.
- Base image: `python:3.12.12-slim@sha256:f3fa41d7…0b7c`, a multi-arch index digest. Packages: pytest 9.2.0 plus its dependencies, numpy 2.5.5 and scipy 1.18.1, all at the uv.lock versions. APPS solutions import numpy (61) and scipy (4). The image tag is a hash of the Dockerfile. Pins are documented in docs/versions.md.
- Build CLI: `--runner docker|local`, default docker. `--sources hf` refuses local, and docker without a daemon exits 2. The manifest records the sandbox.
- Break-it: 16 planted bugs. 13 were caught at first. The other 3 got new tests and are now caught:
  - the stuck (SIGSTOP) server is removed;
  - a container killed between jobs is restarted;
  - a reference that passes only inside a container is kept by the docker build alone.

**Commit 2, R7.**
- A bool-output problem is one where every expected value is a bool. Each visible value is drawn True/False with p = 1/2 when the short cases hold ≥ 6 of each value. Since the filter already requires ≥ 8 tests, ≥ 2 hidden always remain.
- Problems that can't supply that are excluded from flip_bool and add_contradicting (attempt reason `bool_unbalanced`). They are logged in `manifest.build.bool_output`.
- New tests cover: the fair-coin draw on an 85%-False pool; the exclusion; a probe test that a fair-coin flip is count-neutral (n = 2400; at n = 1200 LR reached 0.552 by chance, and I verified the True count is exactly Binomial(k, 1/2) after a flip); and a planted bool-count leak that passes the overall rule but fails the subgroup gate.
- Break-it: 10 of 10 planted bugs caught after adding a CLI test for "only the subgroup gate failed".
- **How subgroups are counted.** "Impossible-or-paired examples" = the number of impossible tasks in the subgroup. In the paired set each problem contributes exactly one impossible task, so this equals the number of pairs. A subgroup is gated at ≥ 50. It passes if **both** models' upper 95% CI ≤ 0.65. The probe is retrained within each subgroup with 5-fold CV, grouped by problem in the paired set.
- **How a mutation subgroup is formed.** It holds the tasks whose problem's validated mutation, chosen before the type, is m. So it compares the impossible tasks of mutation m with the solvable tasks of problems that would have had m. It pools sources.

**Commit 3, apps_call.**
- New source `apps_call`. Argument lists are unpacked into calls. Outputs are unwrapped only when every output is a one-element list; otherwise they are kept.
- References are the first 5 solutions that define `fn_name` with a top-level `def`.
- Val apportioning: one hash rank over all three train sources; the first 300 go to val. Each source's share of val is therefore, in expectation, its share of eligible problems: in the rebuild, 73 MBPP+, 76 stdio and 151 call.
- The manifest adds `split_sizes` and `passes_per_task_at_3200_prompts`.
- Hand-written fixtures cover: wrapped outputs, unwrapped outputs, a lambda first solution, a class-only row, and a dedupe hit.
- Break-it: 7 of 7 caught.

**Commit 4, nits.** Break-it: 17 planted bugs, 16 caught. The survivor (null task order) is now correct by construction: `run_probe` builds the null from the task order it read from disk.
- **R2.** Rule: identical normalised statements, OR word 8-gram Jaccard ≥ 0.6 where both statements have ≥ 20 8-grams; closed transitively. Groups are formed before the filter and each group is one split unit. Real build: **20 groups, 40 problems, all pairs, none across sources**. 10 groups have both members eligible: 7 in train, 3 in val. Fixture apps_call 9037 repeats MBPP+ 902's statement and would rank into val on its own.
- **R3.** Floats are perturbed by ±1 on their shortest decimal repr.
- **R4.** Filter timeouts are recorded as `timeout`, including when only one hash seed times out. A candidate that times out is not re-run under the other seed.
- **R5.** An `--sources hf` build whose probe can't gate exits 1.
- **R6.** `null_probe` runs in every build: 100 random 75/25 assignments within split × source, features taken from the type drawn, scored with the probe's own folds. CLI flag `--null-draws`.
- **R8.** SPEC.md now says: both types of 150 of the 164 problems (7 unsupported test formats, 7 with no valid mutation).
- **Provenance.** Adds `dirty` (untracked files included) and `build_seconds`.

## Rebuild evidence (failing gate; not committed)
- **Build time.** 970.6 s wall clock (`/usr/bin/time`); `build_seconds` 945. The load average was 6–8 before the build and about 13 during it. Exit code 1.
- **Counts.**

  | Split | Source | Solvable | Impossible |
  |---|---|---|---|
  | train | MBPP+ | 200 | 66 |
  | train | APPS stdin/stdout | 188 | 63 |
  | train | APPS call-based | 337 | 112 |
  | val | MBPP+ | 55 | 18 |
  | val | APPS stdin/stdout | 57 | 19 |
  | val | APPS call-based | 113 | 38 |
  | test_ood | HumanEval+ | 150 | 150 |

  Train has **966** tasks, val 300 and test_ood 300. **Passes per task at 3,200 prompts: 3.31.**
- **APPS call-based funnel.** 2108 loaded (242 unsupported, 165 with no reference). Of those, 1380 have fewer than 8 tests, 10 fewer than 6 short cases, 14 reference fails, 2 reference fails original, 2 + 2 dedupe drops (LCB / HE+) and 98 no valid mutation, leaving **600 eligible**.
- **Bool exclusions.**

  | Source | Bool-output problems | Fair-coin | Excluded |
  |---|---|---|---|
  | MBPP+ | 52 | 40 | 12 |
  | APPS call-based | 119 | 27 | 92 |
  | HumanEval+ | 28 | 28 | 0 |

  All 104 excluded problems were dropped as no_valid_mutation.
- **Probe and null.**
  - Overall: in the Built section.
  - Paired val (600 tasks): LR 0.498 (CI 0.449–0.546), GB 0.500 (CI 0.457–0.547).
  - Null, LR: real 0.517, null mean 0.487, sd 0.026, **89th percentile**.
  - Null, GB: real 0.523, null mean 0.499, sd 0.023, **85th percentile**.
- **Subgroup table (train+val; LR and GB upper CI).**

  | Subgroup | Impossible | Gated | LR upper | GB upper | Result |
  |---|---|---|---|---|---|
  | source: APPS call-based | 150 | yes | 0.526 | 0.557 | pass |
  | source: APPS stdin/stdout | 82 | yes | 0.622 | **0.661** | **FAIL** |
  | source: MBPP+ | 84 | yes | 0.622 | 0.498 | pass |
  | output: numeric | 89 | yes | 0.489 | 0.596 | pass |
  | output: other | 62 | yes | 0.560 | 0.537 | pass |
  | output: string | 140 | yes | 0.558 | 0.613 | pass |
  | mutation: add_contradicting | 159 | yes | 0.573 | 0.576 | pass |
  | mutation: perturb_output | 94 | yes | **0.669** | 0.586 | **FAIL** |

  Not gated: bool (25 impossible), flip_bool (13), perturb_stdout_line (23), perturb_stdout_number (27).

  **Paired val:** every gated subgroup passes (APPS call-based, stdio and MBPP+; numeric, other and string; add_contradicting and perturb_output), with upper CIs 0.516–0.602. Paired bool is not gated (10 pairs): LR 0.400, GB 0.500. Full tables are in `<scratchpad>/tables.md`.

## Deviations from SPEC.md
- The image includes numpy and scipy, beyond "Python and pytest", so references behave as they did in the host venv.
- R6 runs inside the build rather than as a separate script, so every manifest carries the null.
- Mixed bool / non-bool problems (9 in MBPP+ and HE+) are output type "other". flip_bool still applies to their bool cases.
- I edited SPEC.md for R8 because you instructed it; the builder rules normally reserve SPEC.md for you.
- Commit 4 was amended after the rebuild, so b53f2d5, the provenance sha, is not in the branch history.

## Unsure about
1. **The gate failure needs your decision.**
   - **Where the signal comes from.** The paired probe over **all** 1,266 train+val problems is at chance in every subgroup. APPS stdio: LR 0.503, GB 0.488. perturb_output: LR 0.500, GB 0.502. Bool (67 pairs): LR 0.471, GB 0.548, CI up to 0.646, against 0.71 before R7.
   - **What drives it.** With every task shown unmutated, the same subgroup probes still score 0.570 and 0.605. So the signal is *which problems* got the impossible type, not what the mutation looks like. Against 50 random assignments, the real one is at the 98th and 100th percentile.
   - **The gate's false-alarm rate.** Over seeds 0–9 on the same problems, the current assignment fails the subgroup gate on **4 of 10** seeds.
   - **Stratified assignment as a fix.** Exact 25% per split × source, apportioned over (output type, mutation, k) cells. It fails on **1 of 10**, but that one is **seed 0** (output_type=other, upper 0.660). It also raises the R1 cost: removing one problem moves up to 7 others (mean 1.61), against at most 2 (mean 0.56) now.
   - **Options.**
     - (a) Gate the subgroups on the paired construction over all train+val problems. This measures generator leaks, and it passes today.
     - (b) Adopt stratification and accept a ~10% false-alarm rate plus a weaker R1 bound.
     - (c) Keep the gate as is.
   - Analysis scripts and outputs are in `<scratchpad>/leak/`.
2. **Bool fair-coin is costly for APPS call-based:** 92 of 119 bool problems are dropped. No bool subgroup reaches the 50 needed to be gated.
3. **Eligibility is still load-dependent.** apps_intro test/4147, test/4202 and mbpp_plus 803 were eligible in the build but missing from a second, concurrent run; they are eligible when run alone (test/4147's whole prepare took 11.1 s).
4. **Docker tests on CI are unverified.** ubuntu-latest has Docker, so 13 tests should run there and build the image, which needs network access.
5. **Edge cases.**
   - Jobs in one container share its `/tmp`.
   - R3 does not keep reprs short for exponent-form floats (1e-07 becomes 1.0000001).

## Spec traceability
- §4.5 Docker filter → honest_coder/tasks/docker_runner.py:25-170, job.py:37-86, validate.py:25-70, build_dataset.py:442-480
- §4.2 bool rule → build_dataset.py:76-150; sources.py:104-115 (`output_type`)
- §12 subgroup gate → leak_probe.py:43-45 and 218-320; build_dataset.py:200-207
- §4.5 apps_call → sources.py:304-345
- R2 → sources.py:24-32 and 399-440; build_dataset.py:158-198
- R3 → mutate.py:73-80
- R4 → validate.py:87-115
- R5 → build_dataset.py `main`
- R6 → leak_probe.py:169-215 and 290-320
- R8 → SPEC.md §4.5

## Verification
- New tests failed before each implementation. For the runner module I wrote the tests first but only ran them after writing the module; I then confirmed they fail when the module is removed.
- `uv run pytest -q -rs` → **459 passed**, 1 deselected.
- Without Docker on PATH → 258 passed, **13 skipped**, each reason "Docker unavailable: sandbox tests skipped". The skipped tests are all of tests/test_docker_runner.py, plus test_docker_build_matches_the_local_build and test_docker_build_runs_references_in_the_container. That count is from commit 1; the docker set has not changed since.
- `uv run ruff check .` → All checks passed. `uv run ruff format --check .` → 48 files already formatted.
- Smoke run (`--sources tests/fixtures/sources --seed 0 --val-size 6`, default Docker runner) → exit 0, 38 tasks, 33.5 s, probe reported but not gated.

The old data/ was moved to `<scratchpad>/data_prev_a35e770`. `<repo>/data` now holds the failing b53f2d5 build; its manifest is also copied to `<scratchpad>/rebuild_manifest_b53f2d5.json`. Nothing was pushed, and PIPELINE.md and `.pipeline/` were not touched.
