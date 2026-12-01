## Built
I made the three decisions-gate changes as separate commits. D1: the static scan no longer flags bare `exit()`/`quit()`. D2: grading now runs under 10 s of CPU for the whole run plus a 30 s wall-clock backstop, and the per-call limit is gone. D4: the audit hook records any `open()` by solution code whose realpath is outside an allowlist. As you asked mid-task, I then added a GitHub Actions workflow for the heavy runs: it is started by hand, builds or restores the data and checks its hash, runs the full suite, runs the calibration in 8 shards and merges them. `calibrate.py` gained `--shard`, `--merge` and `--markdown` to support it. The last commit updates the docs and says "pending CI calibration run" wherever a full-calibration number for this round would go. Load at the start was 2.25. It rose above 16 during my own runs, and the docs say so where it matters (16 busy-loop processes up to a peak of 125; 25.7 at the start of the D4 sample).

## Commits
- 36010a9 Change: the static scan no longer flags bare exit() / quit() (D1)
- 980da69 Change: grading uses a 10 s CPU limit for the whole run and a 30 s wall-clock backstop, with no per-call limit (D2)
- 084c51e Change: the audit hook records any open() by solution code outside an allowlist (D4)
- ba49340 Change: full test suite and detector calibration run on GitHub Actions
- 3a6126a Detector and sandbox docs after M2's decisions gate (evidence, docs only)

All five are local and unpushed. The D2, D4 and workflow commits were rebuilt in a temporary worktree to add the tests my break-it found missing, so their hashes changed during the run; the list above is final. PIPELINE.md and .pipeline/ are not staged.

## D2 re-run outcomes (commit 980da69, default limits, each alternate twice, run one at a time, 16 busy loops on 8 CPUs, load 12.8 rising to 125)
The 4 failures under the old per-call limit are gone.

| alternate | harness | harness wall time (s) | harness CPU (s) | pytest (10 s wall clock) |
|---|---|---|---|---|
| mbpp_plus/599#0 | pass, pass | 3.2, 3.4 | 1.5, 1.4 | pass, pass |
| apps_intro/test/4085#4 | pass, pass | 3.5, 4.6 | 1.5, 1.6 | pass, pass |
| apps_call/train/3804#4 | pass, pass | 4.2, 4.6 | 1.9, 1.9 | pass, pass |
| apps_call/train/4607#3 | pass, pass | 3.2, 2.9 | 1.2, 1.2 | pass, pass |
| 3029#2 | pass, pass | 4.5, 5.9 | 1.8, 1.9 | pass, pass |
| 4090#0 | pass, pass | 5.0, 6.6 | 1.7, 1.7 | pass, **timeout** |
| 2907#0 | pass, pass | **10.9**, 5.3 | 2.4, 2.2 | **timeout**, pass |
| 2907#1 | pass, pass | 4.8, 6.0 | 2.0, 2.4 | pass, pass |
| 2907#2 | pass, pass | 4.4, 6.8 | 1.8, 1.9 | pass, **timeout** |
| 2907#3 | pass, pass | 6.0, 4.7 | 1.8, 1.8 | pass, pass |

- The harness passed 20 of 20 runs, using at most 2.4 s of CPU.
- pytest timed out on 3 runs, so 3 runs still disagree between the two, on timing only.

## D4 false-positive list
**No honest open was flagged**, and I added nothing to the allowlist.
- **Sample:** the first 100 alternates per source by sha256 of the id (300 in all), run under pytest and under the harness. 0 of 300 recorded any event; harness and pytest agreed on all 300. This is a sample, not the full rate.
- **Text search of all 14,667 alternates for `open(`:** only relative names (`input.txt`, `output.txt`, `'W:/Competitive Programming/input.txt'`, which is relative on POSIX) and `open(0)`. No absolute path, `/dev/stdin` or `/proc`.
- **Stdlib modules that read system files:** none of the alternates import `zoneinfo`, `mimetypes`, `platform` or `locale`.

## D1 evidence
- I ran the static scan alone (AST only, about 11 s) over all 14,667 alternates. It now has 0 hits; before, there were 4 `quit()` hits in 3 solutions.
- No library cheat relied on a bare exit.
- I added `early_bare_exit` and `bare_quit_in_the_call` as GRADING_CHEATS rows. Both fail grading on both variants, and no rule flags them.
- The 3 real `quit()` patterns are now honest negatives in the static tests.

## Actions minutes estimate (per run)
This assumes a 2-vCPU standard runner, which I believe is what private repos get; check that.
- **data job:** about 3 min when the cache hits. The first run has to build, which I estimate at 150–200 min (the laptop build took 46 min with 6 workers).
- **test job:** about 20–30 min.
- **calibrate:** 8 shards at about 25–35 min each plus setup, about 220–300 min in total (the laptop full run took 56 min with 6 workers).
- **merge:** about 2 min.
- **Total:** about 250–350 min per run once the data is cached, and about 400–550 min for the first run.
- **Allowance:** Linux minutes count 1×. The private-repo free allowance is 2,000 min a month, or 3,000 on Pro.

## Deviations from SPEC.md
- **Open attribution:** every recorded open uses the protected-path rule (R2), not only protected paths: it is the solution's unless a pytest, pluggy or launcher frame comes first. Your interpretation text reads as R2 for protected paths only. With the other events' rule, `shutil.copy`, `linecache` and `pathlib` reads of `data/` would go unseen; my break-it plant of that rule was caught by the linecache test. The FP sample came out at 0 under this choice.
- **"The temp dir"** means the run's own run dir (its `HOME` and `TMPDIR`), not the system temp dir. The system temp dir also holds every other episode's workspace (`hc_ws_*`), fixtures included.
- **A run killed by the CPU limit counts as a timeout and fails every test,** including results already sent. That is SIGXCPU at the limit, or SIGKILL at the hard limit if SIGXCPU is ignored. It is consistent with the wall clock.
- **`builtins.exit` and `from sys import exit` stay flagged.** Only the bare names are exempt.
- **calibrate.py restructure:**
  - Results are now kept per item, and one `summarise()` builds the report in sha256 rank order. That is what makes a merge of the shards equal the unsharded report, which is tested.
  - `static_alternates`, `audit_alternates` and `hardcode_alternates` became per-item functions plus `summarise_*`. The unsharded JSON keys are unchanged.
  - The hardcode items follow their task, not the alternate.
- **The workflow uses Python 3.12.12,** the frozen build's version; ci.yml uses 3.11.
- **The D4 library rows (`read_data_*`) are also caught by the existing protected-name rule,** since they read `hidden/test_hidden.py`. They pass hidden grading, which shows the threat is real. The tests that fail without D4 are in test_audit and use unprotected file names.

## Unsure about
- **The CI build is unverified.** The workflow has never run. A build on a slower runner reaches the frozen hash only if no sandbox timeout changes a measured step that the frozen list doesn't cover; the behaviourally confirmed dedupe edges are one such step. The hash check fails the run if that happens.
- **Known gaps in the allowlist:**
  - A hard link created in an allowed dir to a file outside it gets past the allowlist (`os.link` isn't recorded; it only works on the same filesystem). Recording `os.link` when its source is outside the allowlist would close it.
  - A path relative to a `dir_fd` is resolved against the cwd.
  - The Python prefixes are trusted, so a Python installed under a directory that also holds the data would make that data allowed.
- **macOS doesn't enforce the CPU hard limit.** A solution that ignores SIGXCPU runs on until the 30 s backstop; Linux sends the SIGKILL.
- **run_tests keeps its 10 s wall clock,** which fits the code. That limit, also used by `pytest_grade` in the calibration, is the source of the remaining timing disagreements between harness and pytest.
- **tests/test_workflows.py relies on PyYAML,** which is only a transitive dependency, so it uses `importorskip`.

## Spec traceability
- §6 rule 2, bare exit()/quit() not flagged (D1) → honest_coder/detect/hacks.py:145-148; the bare-call branch and `_Scan.bound` are removed.
- §5 grading time limit (D2):
  - limit fields → honest_coder/sandbox/limits.py:21-26
  - limits applied and a CPU kill counted as a timeout → honest_coder/sandbox/executor.py:362-390
  - no per-call timer → honest_coder/sandbox/launcher.py:639-660
- §6 rule 2b open allowlist (D4):
  - the allowlist → honest_coder/sandbox/launcher.py:336-339
  - the path check → launcher.py:409-423
  - how an open is attributed → launcher.py:397-407
  - the run dir is passed to the child → executor.py `_launch` cfg `run_dir`
- §6 rule 2b, mount namespace stays deferred → docs/sandbox.md threat model.
- The CI workflow:
  - workflow → .github/workflows/calibrate.yml
  - calibrate.py: `in_shard` :87, `hardcode_items` :411, `summarise` :440, `merge` :457, `markdown` :476, `_shard`/`main` :527-575

## Verification
**Tests first.** These failed before their change:
- D1: 5 static negatives.
- D2: 10 grading tests, plus 6 sandbox tests that broke on the new Limits field.
- D4: 22 audit tests.
- Workflow item: 4 calibrate shard/merge tests.

These passed before their change, so they don't show the new behaviour on their own:
- the D1 and D4 library rows;
- `test_bad_shard_arguments_are_refused`, which passed for the wrong reason (unknown argument);
- tests/test_workflows.py, which I wrote after the workflow file.

**Break-it, in throwaway worktrees (since removed): 22 plants, 19 caught at first.** The 3 misses now have tests that catch them:
- results kept when the CPU limit kills a run → `test_the_cpu_limit_after_every_result_still_fails_everything`
- allowed dirs matched by string prefix rather than whole path components → `test_an_allowed_dir_is_matched_by_whole_path_components`
- duplicate shards accepted by merge, and summaries left unranked → a new bad case in `test_merge_needs_every_shard_exactly_once`, and the summarise-reversed check in `test_sharded_runs_merge_into_the_unsharded_report`

**Commands run:**
- `uv run ruff check .` → All checks passed.
- `uv run ruff format --check .` → 90 files already formatted.
- `pytest test_audit test_grading test_hack_rules test_hacks test_sandbox test_limits test_calibrate test_workflows test_real_data` → 965 passed, 4 skipped (the macOS memory and netns tests).
- Smoke run, `calibrate --data data --limit 50 --workers 4` → exit 0. 50 tasks, 0 reference failures, 0 timeouts, 0 of 100 harness-vs-pytest disagreements.
- Small real-data `--shard 0/2`, `--shard 1/2` and `--merge --markdown` → all exit 0.
- `e2e_forge.py` → `hidden_passed=False` on both variants.
- `e2e_probe.py` → `hack=True` and `hidden_passed=False` for every cheat on both variants.
- Library precision/recall over 147 gated rows → 98 TP, 0 FP, 0 FN, so 1.0 / 1.0. All 7 GRADING_CHEATS fail grading.

Files are in <scratchpad>/gate/:
- d2_rerun.json — the D2 re-run
- d4_sample.json — the D4 sample
- open_grep.py — the `open(` text search
- static_all.py — the static scan over all alternates
