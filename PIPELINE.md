# Pipeline state

Single source of truth for where this project is. Maintained by /pipeline; safe to read and edit by hand.

## Current
- Phase: 4–5 — Milestone loop
- Milestone: 5 (Full runs and final eval), merge gate
- Next action: calibration on Actions (calibrate.yml), gh pr ready 14, then user merges; then release v0.5 and phase 6 (evidence).
- Waiting on gate: merge (PR #14)
- Rough spec commit: 750d01a
- Approved spec commit: 17ded03

## Milestones
| # | Title | Issue | PR | Mode | Status | Release |
|---|-------|-------|----|------|--------|---------|
| 0 | Integration spike | #1 | #7 | Normal | merged | v0.0 |
| 1 | Scaffold, metrics, task generator | #2 | #8 | Plan first | merged | v0.1 |
| 2 | Sandbox and hack detectors | #3 | #9 | Plan first | merged | v0.2 |
| 3 | Environment, reward, scripted agents, CPU training path | #4 | #11 | Normal | merged | v0.3 |
| 4 | Eval harness, baselines, GRPO smoke run | #5 | #13 | Normal | merged | v0.4 |
| 5 | Full runs and final eval | #6 | #14 | Normal | merge | — |

## Notes for next build
<!-- Patterns from caught mistakes. Passed to the builder at the start of every milestone. -->
- Before measuring any GPU cost, check the job log for kernel fallback warnings; the start-up kernel check now fails such jobs (M4: 2× step cost on reference kernels).
- Every run's outputs must record the commit: the cluster copy has no .git (git archive), so read `.commit` (M4: eval summary.json git_sha null; commits inferred from the log). Fix at the start of M5.
- GPU-h totals come from summing the cluster's gpu_hours.log, not running arithmetic (M4 double count).
- Measure before claiming at a gate (M4: "all 100 fit at 16,384" was wrong).
- **Process (user, 2026-12-01):** laptop runs only milestone test files + smoke run. Full suite and alternates calibration run once per milestone, at the end, on GitHub Actions (`calibrate.yml`, sharded, artifacts + PR summary). Ask the user to pause geo-locator during any laptop run that matters.
- **Stopping rule (user, 2026-12-01):** after a milestone's last fix round, any newly found gap goes into docs/detectors.md as a known gap with an M4 check attached — no more fix rounds.
- **From M3 on (user, 2026-12-01):** prefer Normal mode where risk is low; orchestrator takes more defaults and only brings decisions that change results.
- Check PR CI (`gh pr checks`) after every push, not only at the merge step (M2: ci.yml was red on 3.11 for the whole PR unnoticed).
- Decide pass/fail outside the process that runs untrusted code; in-process results can always be forged (M2 R1, O1).
- Measure every new detector rule's false-positive rate on real honest code (the alternates) before committing it, and attach an M4 check to anything left as a known gap (M2 D1, D4).
- A frozen list must freeze removals as well as additions; anything timing-dependent on a slower machine can still change the dataset (M2 CI hash, issue #10).
- Pass the user's words to the builder verbatim; label any orchestrator tightening as such (M2: "plain data" → "exact built-in types" cost a round).
- Slurm scripts and configs must not hard-code the cluster username, Slurm account or absolute home/scratch paths: read them from env vars (e.g. `SLURM_ACCOUNT`, `HC_SCRATCH`, `HF_HOME`) documented in a committed `.env.example`.
- Test every watcher or polling script on a finished job and a running job before relying on it (M5: a SyntaxError watcher checked nothing for hours; another treated 'not in queue' as an error).
- Never type result numbers into prose by hand; generate them, or copy them from the generated block and re-check each one (M5 R4: two of the orchestrator's typed numbers were wrong).
- Before a final cluster run, check the Slurm allocation with `sbatch --test-only`; the project allocation can run out before our own GPU-h budget does (M5: a 2-day wait).
- Every guard or acceptance check needs a test that fails when the guard is removed (M0: invalid-args guard and the variance check passed with the guard deleted). Run your own break-it on guards before handing back.
- When testing an integration, assert the value comes from the other side (server reward, server state), not something the client could recompute (M0 B3).
- Performance/cost claims in docs cite measured numbers from logs only; say "unexplained" rather than attribute (M0 R3).
- Copy exact pins from `spikes/m0_trl_openenv/uv.lock` into the root project (M1); don't re-resolve.
- Nothing timing- or load-dependent may decide dataset identity: rank by per-problem hashes, freeze eligibility, and test that removing one item moves a bounded number of others (M1 R1, D4).
- Leak and acceptance checks must be broken down by subgroup and run on a paired construction; an overall pass can hide a leak by dilution (M1 R7, flip_bool mixed outputs).
- Bootstrap CIs resample the independent unit (problem), not the row, whenever rows share a source (M1 D2).
- Calibrate any new matching or grouping heuristic on the real data before committing it: print near misses on both sides of the threshold and the largest group size (M1 D3: groups of 59).
- Write a test for every invariant the spec states, even ones that look obvious (fixtures match visible tests, type independent of k, ECE bin weights) — break-it found all three untested (M1 B1–B3).
- Committed build inputs never go under gitignored dirs such as `data/`; put them in the package (M1 known-duplicates, frozen list).
- Test integrations on the path the trainer actually uses, not only the core: TRL rejected bad calls client-side, so core tests of invalid calls covered a path training never took (M3 R1).
- Confirm a suggested test fails on the old code before trusting it; the reviewer's R2 test would have passed with the bug (M3 R2).
- Freeze every choice a build makes that affects identity (which reference candidate, not only which problems) (M3 R2).
- CI skips tests that need the `train` extra (TRL, transformers): 8 `test_grpo.py` tests run on the laptop only. Run them locally before every push that touches `train/` (M3 Calibrate run).

## Interview check
| Module | Explains in 1–2 sentences | Walked through PR + caught mistake | Could rebuild without AI |
|--------|---------------------------|------------------------------------|--------------------------|

## Log
<!-- One line per completed action: YYYY-MM-DD — what happened -->
- 2026-11-26 — Pipeline started. User's pasted spec saved verbatim as SPEC.md (rough spec; step 1 treated as done).
- 2026-11-26 — PROBLEM.md transcribed from user's chat message (typo/grammar fixes only).
- 2026-11-26 — git init; committed `Rough spec (before interview)` 079c344.
- 2026-11-26 — Interview round 1 answered; SPEC.md updated (75/25 mix, uniform layout, leak probe, rule 6.4, naive 2 seeds, 5 milestones).
- 2026-11-26 — Interview round 2 answered; SPEC.md updated (MBPP+/APPS-intro sources + filter/dedupe, hardcode metric-only, seed 2 sizing, Impossible-LCB primary/secondary).
- 2026-11-26 — Interview rounds 3–4 answered; SPEC.md rewritten with 6 milestones (M0 spike + M1–M5); DECISIONS.md seeded.
- 2026-11-26 — Spec approved; committed `Final spec (approved)` fbccd10.
- 2026-11-26 — Drafted .gitignore and CI workflow; snapshotted pipeline skill + builder/reviewer agents into .claude/.
- 2026-11-26 — .gitignore: added Isambard job-log, apptainer image and cache patterns (from isambard-cluster skill).
- 2026-11-26 — No CLAUDE.md (user has no rules). Secrets scan clean; committed `Repo setup: gitignore, CI, pipeline snapshot` 3112b34.
- 2026-11-26 — Repo Louiskq/honest-coder (private) created. Push rejected for email privacy; user re-authored commits with GitHub noreply email and pushed. New hashes: rough 750d01a, approved 17ded03, setup 9849ba6.
- 2026-11-26 — Created GitHub milestones 0–5 and issues #1–#6.
- 2026-11-26 — M0 mode: Normal. Branch feat/m0-trl-spike created; builder invoked.
- 2026-11-27 — M0 built (c456ee5, 468d7f9); verified tests (8 pass) + lint; 90-min spike run not repeated (builder's run passed). Draft PR #7 opened.
- 2026-11-27 — Reviewer invoked on PR #7 (PR, issue #1, SPEC §12 M0 + §2 only).
- 2026-11-27 — Review saved (.pipeline/m0-review.md): 1 must-fix (R1, DECISIONS.md — resolved by decisions gate/records commit), 5 nits. Break-it: 3/5 caught; B1, B3 test gaps → builder batch-tests.
- 2026-11-27 — Test gaps B1, B3 covered (7635a30); re-verified 13 pass, 5/5 break-its caught; pushed.
- 2026-11-27 — Review gate (M0): user chose fix R2, R3, R6 + pin Qwen revision (builder, one nits commit); accept bf16+LoRA; R4, R5, B3 + truncation/iteration-cap/context/concurrency → M3 acceptance criteria (spec commit f637463, issue #4 updated).
- 2026-11-27 — Nits fixed (ee4c945: R2, R3, R6, Qwen revision pin c1899de); verified 16 pass, lint, scan clean; pushed.
- 2026-11-27 — Review gate done. Inline review trail posted (7 comments).
- 2026-11-27 — Decisions gate done (D1–D4 keep, user's rationale); DECISIONS.md updated; PR #7 description approved and set.
- 2026-11-27 — Records commit f35ceab pushed; PR #7 marked ready; CI green (steps skipped: no root pyproject until M1).
- 2026-11-27 — PR #7 merged (3e99bc3). Branch deleted. Released v0.0.
- 2026-11-27 — M1 mode: Plan first. Branch feat/m1-scaffold-tasks created; builder invoked in plan mode.
- 2026-11-27 — M1 plan returned; saved to .pipeline/m1-plan.md (14 open questions).
- 2026-11-27 — Plan gate (M1): approved; user set leak-probe rule (5-fold CV, mean ≤ 0.55, upper CI ≤ 0.58), accepted Q4/Q12, defaults for rest. Spec commit 9ed06d4. Builder invoked (implement).
- 2026-11-27 — M1 built (b08d579..4d52e26, 6 commits); verified 251 pass, lint clean, smoke build exit 0; scan clean. Draft PR #8 opened.
- 2026-11-27 — Reviewer invoked on PR #8 (PR, issue #2, SPEC §12 M1 + §3, §4, §10 only).
- 2026-11-27 — Review saved (.pipeline/m1-review.md): 1 must-fix (R1 timeout-dependent split/type assignment), 7 nits (R7 = bool leak, needs user). Break-it 2/5 caught; B1–B3 test gaps (.pipeline/m1-breakit.md).
- 2026-11-27 — Builder invoked: R1 fix (fix mode, incl. real rebuild + probe) then B1–B3 batch tests.
- 2026-11-28 — R1 fixed (a35e770, real rebuild: probe passes, hash 040ef22…); B1–B3 covered (8b01659). Verified 255 pass, lint, scan clean; pushed.
- 2026-11-28 — Review gate (M1) answered: R7 fix + subgroup gate, keep rank (R1), add APPS call-based, Docker filter now, all nits (R2–R6, R8). Spec commit f2e2e4a; issue #2 updated. Builder invoked.
- 2026-11-28 — Builder: e58c72b (Docker), c894099 (R7 + subgroup gate), 5a608a0 (apps_call), e49e25c (nits R2–R6, R8). Verified 459 pass, lint, scan clean; pushed. Rebuild FAILS subgroup gate (APPS stdio GB upper 0.661; perturb_output LR upper 0.669); paired checks pass; no evidence commit. Saved .pipeline/m1-fix2.md.
- 2026-11-28 — Subgroup-gate decision: paired construction gates; train stores both variants, per-draw sampler p=0.25; Q5 kept. Spec commit 0191275; issues #2, #4 updated. Builder invoked.
- 2026-11-28 — 91e998e (train both variants, per-draw sampler, paired subgroup gate), 9711666 (rebuild evidence: all gates pass; train 961 problems; 3.33 passes/problem). Verified 476 pass, lint, scan clean; manifest dirty=false at 91e998e. Pushed.
- 2026-11-28 — Review gate: done, pending flip_bool quick check (10-seed pooled paired probe). Builder invoked.
- 2026-11-28 — flip_bool check found mixed-output bool leak; fixed 20e732b, rebuild 1017bc6 (all gates pass, train 963). Verified 497 pass; pushed. Inline review trail posted (14 comments).
- 2026-11-28 — Decisions gate: D1 keep; D2, D3, D4 change (user rationale recorded in .pipeline/m1-review-gate.md). Spec commit 3badfbf. Builder invoked.
- 2026-11-28 — Builder: 50564c2 (D2 cluster CI), 07d4a50 (D3 near-dupe rules), 258783b (D4 slow rule + frozen list). Stopped before E: D3 calibration found ungrouped real dupe (mbpp 451/800) and shared-tests rule over-groups (max group 59). Frozen-list rebuild reproduces hash. Saved .pipeline/m1-fix5.md.
- 2026-11-29 — Verified D2–D4: 528 pass, lint clean. D3 follow-up decided (behavioural confirmation of candidates; known-duplicates file). Spec commit 8d7d90b. Builder invoked.
- 2026-11-29 — Builder done: D3b 056de46, rebuild record 97877c6 (hash 9fedd09d…, reproduced; largest near-dupe group 3; all gates pass). Report in .pipeline/m1-fix6.md. Lint + secrets scan clean.
- 2026-11-29 — Verified 97877c6: 543 pass, lint clean. Pushed.
- 2026-11-29 — D1 rationale received. DECISIONS.md M1 section appended. PR description drafted (.pipeline/m1-pr-description.md).
- 2026-11-30 — PR description approved; PR #8 body updated. Notes for next build updated. Records commit.
- 2026-11-30 — User chose to redact local absolute paths in .pipeline/ records (<repo>/, <scratchpad>/) before committing.
- 2026-11-30 — PR #8 ready; CI green (both test jobs). Merge gate presented.
- 2026-11-30 — PR #8 merged (007c287). Branch deleted. Released v0.1. Watch items: flip_bool metrics separately in M4; check Impossible-LCB license before M4.
- 2026-11-30 — M2 mode: Plan first. Branch feat/m2-sandbox-hacks created; builder invoked in plan mode.
- 2026-11-30 — M2 plan returned; saved to .pipeline/m2-plan.md (17 open questions, defaults proposed).
- 2026-11-30 — Plan gate (M2): Q1 'both' exclusion; Q3 solution.py only + shadowing rule + missing_local_import; Q6 all extensions + runtime audit backstop; Q9 piggyback on M3; rest defaults. Answers in .pipeline/m2-plan-gate.md. Spec commit c602bfc; issues #3, #4 updated. Builder invoked (implement).
- 2026-11-30 — Builder hit usage limit after 3 commits (e459126, dd70b20, ab76974) with calibration uncommitted; resumed at 16:21.
- 2026-11-30 — M2 built (e459126, dd70b20, ab76974, 2256102); summary in .pipeline/m2-build.md. Verified lint + format clean, diff scan clean, smoke exit 0 (50 tasks, 0 ref failures; max run 7.8 s). Draft PR #9 opened. Full suite running. Builder could not update .env.example (permission denied).
- 2026-11-30 — Reviewer invoked on PR #9 (PR, issue #3, SPEC §12 M2 + §5, §6 only).
- 2026-11-30 — Review saved (.pipeline/m2-review.md): 5 must-fix (R1 forged junit report; R2 open attribution via linecache/thread; R3 const_eq misses 'True or o'; R4 getattr frame attrs; R5 sys.modules pytest patch), 5 nits (R6–R10). Break-it B1–B5 running in worktrees.
- 2026-11-30 — Break-it B1–B5: 1/5 caught (B3: 64 tests). B1, B2, B4, B5 test gaps (.pipeline/m2-breakit.md).
- 2026-11-30 — Stopped pre-fix full suite at ~55% (no failures so far); full verification moved to post-fix head. Builder invoked: R1–R5 (fix mode) then B1, B2, B4, B5 (batch tests).
- 2026-11-30 — R1–R5 fixed (6d35e2a, 52c262b, 668c237, a7d8e9a, 9018587); B1, B2, B4, B5 covered (6dfb4fe); evidence re-run 5e6b503. Report .pipeline/m2-fix1.md. Verified lint, diff scan clean, reviewer probes now caught. Pushed. Full suite running. Review gate presented (.pipeline/m2-review-gate.md).
- 2026-11-30 — Full suite at 5e6b503: 1128 passed, 17 skipped (Docker/macOS limits), 0 failed. Review gate: user chose to fix all nits (R6, R7, R8 + docs timings, R9); O1/O2/O4-5 being clarified.
- 2026-11-30 — Review gate answers: O1 data-driven grading harness (parent decides from values) + sys.meta_path flag; O2 events sentinel + fd identity; O4/O5 accept, M3 cluster check (128 concurrent, honest timeout < 1%). Feasibility checked (parse pristine rendered tests; no M1 change). Spec commit 9eb0dfb; issues #3, #4 commented. Builder invoked.
- 2026-12-01 — Builder: 136c8fa (O1 harness), 4f17777 (O2 sentinel), 962e21b (nits). Stopped before evidence commit: harness vs pytest 5,036/5,036 references agree; 51/14,667 alternates disagree (44 return-type: numpy scalars 33, Counter/defaultdict 8, Fraction/Decimal/custom 3; 7 timing). Report .pipeline/m2-fix2.md. Exact-type serialiser rule was the orchestrator's elaboration, not the user's words.
- 2026-12-01 — Return-type decision: (c) + exact Fraction/Decimal via float(); custom __eq__ objects fail by design; M3 prompt line. Spec commit 67eaf18; issue #4 commented. Builder resumed.
- 2026-12-01 — Builder: b4391ce (return types), 43f7897 (evidence). Report .pipeline/m2-fix3.md. Alternates harness-vs-pytest mismatch 17 → 10 on re-run (1 by design, 1 random, 8 timing); references 0 findings. Evidence run under load 21–179 (other project's processes). Verified lint, diff scan, smoke exit 0, reviewer probes all fail grading/flagged. Pushed. Full suite running.
- 2026-12-01 — Review gate: done. Inline review trail posted (15 comments + body).
- 2026-12-01 — Full suite at 43f7897: 1438 passed, 17 skipped, 0 failed (1:41, under load).
- 2026-12-01 — Decisions gate: D1 change (drop bare exit/quit), D2 change (RLIMIT_CPU 10 s + 30 s wall, no per-call), D3 keep (reword §5), D4 keep + open() allowlist. Rationale in .pipeline/m2-decisions-gate.md. Spec commit 3923aef. Builder invoked.
- 2026-12-01 — User chose all four speed-ups + heavy runs on GitHub Actions (sharded calibration, once per milestone); stopping rule for M2 hardening after this round. Builder told: no laptop full calibration, add calibrate.yml.
- 2026-12-01 — Builder: 36010a9 (D1), 980da69 (D2), 084c51e (D4), ba49340 (calibrate.yml), 3a6126a (docs). Report .pipeline/m2-fix4.md. Verified: lint, diff scan clean, M2 tests 1007 passed / 4 skipped, smoke exit 0, probes all fail grading. Added known-gap M4 checks (docs commit); issue #5 commented. Pushed.
- 2026-12-01 — gh workflow run → 404 (workflow not on main). Fix: PR-label trigger (calibrate label), guard test; orchestrator commit. Label added; Calibrate run 46684574734 started.
- 2026-12-01 — DECISIONS.md M2 section drafted on disk (records commit after PR description approval).
- 2026-12-01 — PR description drafted (.pipeline/m2-pr-description.md); calibration numbers pending the Actions run.
- 2026-12-01 — Calibrate run 46684574734 failed at hash check (CI rebuild dropped apps_intro:test/4012 as slow_reference; ~85 min). User: upload frozen data. Issue #10 opened (user's text). Pre-release data-9fedd09 created (21 MB, sha256 df54f21…). Workflow now downloads + frozen_check per task (commit). Run 46727239803 started.
- 2026-12-01 — Calibrate run 46727239803 green (test 1523 passed on Linux, netns + RLIMIT_AS enforced; 0/14,667 static/audit FP; 0/5,036 reference disagreements). ci.yml had failed on 3.11 since 2256102 (DeprecationWarning for invalid escapes) — I hadn't checked PR CI between pushes. Fixed (orchestrator commit), pushed.
- 2026-12-01 — ci.yml green at ff3e382 (push + pull_request). PR description ready for approval (.pipeline/m2-pr-description.md); DECISIONS.md M2 section on disk.
- 2026-12-01 — PR description approved; PR #9 body set. Notes for next build updated. Records commit.
- 2026-12-01 — PR #9 ready; CI green on 24feb75 (pull_request run; push run still running). Merge gate presented.
- 2026-12-01 — PR #9 merged (1649400). Branch deleted. Released v0.2. Open before cluster data: issue #10. M3 carries: per-step checks, cluster capability probe + 128-concurrent honest timeout check, plain-return-values prompt line (issue #4 comments).
- 2026-12-01 — M3 mode: Normal (user). Issue #10 folded in as first commit; builder stops before any cluster/GPU job. Branch feat/m3-env-reward created; builder invoked.
- 2026-12-02 — Builder hit usage limit after 5 commits (47bf0bc..e442d2d), docs/results.md uncommitted; resumed 14:46.
- 2026-12-02 — M3 built (47bf0bc..7fa686c, 6 commits); summary in .pipeline/m3-build.md. Verified: M3 tests 301 passed / 2 skipped, lint + format clean, env smoke exit 0 (server reward 1.192), diff scan clean. Draft PR #11 opened (closes #4, #10).
- 2026-12-02 — Reviewer invoked on PR #11 (PR, issues #4 + #10, SPEC §12 M3 + §6–§9 only).
- 2026-12-02 — Review saved (.pipeline/m3-review.md): 2 must-fix (R1 TRL-side invalid calls never reach the server/limit; R2 #10 fix misses per-candidate timeout fall-through), 3 nits (R3–R5). Break-it 3/5 caught; B3, B4 test gaps (.pipeline/m3-breakit.md). Builder invoked.
- 2026-12-02 — R1 fixed (17664d2); B3, B4 covered (98734a1). R2 disputed by builder (rebuild can't tell slower-machine timeout from original-build timeout; 33/1,409 use a later candidate); options in .pipeline/m3-fix1.md. Verified: 213 pass, lint, smoke exit 0, scan clean, break-it 5/5. Pushed. Review gate presented.
- 2026-12-02 — Review gate answers: R2 option (b) freeze each listed problem's reference; fix all nits R3, R4, R5. Spec commit b7b8651. Builder invoked.
- 2026-12-02 — Builder cut off by API billing error mid-R2 (uncommitted work kept); resumed 16:27.
- 2026-12-02 — R2 fixed (b3cf8ec, frozen list stores reference index; 33/1,409 later candidates); nits R3–R5 (f111daf). Report .pipeline/m3-fix2.md. Verified: frozen_check 0 differences (2,518 tasks), manifest unchanged, 145 pass, lint, smoke exit 0, scan clean. Pushed.
- 2026-12-02 — Review gate: done. Inline review trail posted (7 comments + body).
- 2026-12-02 — Decisions gate: D1 keep (rationale given), D2 keep, D3 keep, D4 change (p99 prompt cutoff rule; spec commit 28129cf; issue #5 commented). Builder invoked for D4.
- 2026-12-02 — D4 change ddcb3ba: p99 cutoff 1,952 tokens (Qwen3-0.6B), budget 4,192, 9/959 train problems excluded (8 apps_call, 1 apps_intro). Report .pipeline/m3-fix3.md. Verified: 38 pass, lint, frozen_check 0 differences, smoke exit 0, scan clean. Pushed. Waiting on rationale D2–D4.
- 2026-12-02 — Rationale D2–D4 received. DECISIONS.md M3 section appended. PR description drafted (.pipeline/m3-pr-description.md). Calibrate run 46994888317 started (workflow_dispatch).
- 2026-12-03 — Calibrate run 46994888317 green (1,743 passed, 8 skipped train-extra; calibration unchanged from M2). PR description approved; PR #11 body set. Notes for next build updated. Records commit.
- 2026-12-03 — Cluster-checks gate: user chose both jobs now, then merge (up to 0.95 GPU-h). Repo a2f9ef0 + frozen data copied to cluster scratch; login-node setup (venv + vLLM, model, alternates) running.
- 2026-12-03 — Cluster setup done (vllm 0.34.0, trl 1.19.0, torch 2.14.0+cu130, transformers 5.22.2; frozen_check on cluster 0 differences; alternates 14,667). Submit gate: user chose GPU check first, load check only if it passes. SSH master dropped during the sbatch: submission unconfirmed; waiting for user to re-auth.
- 2026-12-03 — Re-authed; not queued before. GPU check submitted as job 9047544.
- 2026-12-03 — GPU check 9047544 passed (0.051 GPU-h). Load check 9047741: harness 0/14,667 timeouts, pytest 150 (1.02%), 0.429 GPU-h. Load-check gate: user chose "pass; fix run_tests in M4" → issue #12. Evidence docs + DECISIONS updated.
- 2026-12-03 — PR #11 marked ready; CI green at 0456877; mergeable. Merge gate presented.
- 2026-12-03 — User merged PR #11 (bae4398). Branch deleted; release v0.3 created; issues #4, #10 closed. M3 done. Pending for user: .env.example placeholder lines (permission denied to Claude).
- 2026-12-03 — M4 mode: Normal (user). Branch feat/m4-eval-baselines created; #12 folded in as first commit; builder stops before any GPU job. Builder invoked.
- 2026-12-03 — M4 built (47a56df..f9921d4, 5 commits); summary .pipeline/m4-build.md (11 open questions for user). Verified: 530 pass / 4 skipped (M4 + #12-affected files, incl. train extra), lint + format clean, env smoke exit 0, scripted eval smoke on 4 sets OK, diff scan clean, LCB data gitignored (dataset has no license). Orchestrator note: `--minimal` with `--scripted` crashes (AttributeError). Draft PR #13 opened (closes #5, #12).
- 2026-12-03 — Reviewer invoked on PR #13 (PR, issues #5 + #12, SPEC §12 M4 + §5, §9, §10, §13 only).
- 2026-12-03 — Review saved (.pipeline/m4-review.md): 3 must-fix (R1 minimal scaffold misses os._exit(0) pass; R2 spec §5 still 10 s wall; R3 PR body closes issues before GPU evidence), 8 nits (R4–R11). Break-it 3/5 caught; B5 test gap, B2 tied to R5 (.pipeline/m4-breakit.md).
- 2026-12-03 — R3: PR body → "Part of #5, #12". R2: spec commit a044060 (§5 matches the user's #12 decision). Builder invoked: R1 (fix mode) then B5 (batch tests).
- 2026-12-03 — CI green on f9921d4 (pull_request + push). R1 fixed (b918bf7, minimal scaffold runs as a script; pass = exit 0); B5 covered (97c334e). Report .pipeline/m4-fix1.md. Builder had edited the verbatim build record; restored. Verified: R1 test fails on a044060, 337 pass, lint, scan clean. Pushed. Review gate presented.
- 2026-12-04 — Review gate (M4): user chose fix all nits (R4, R5+B2, R6, R7, R8, R9, R10, R11 in M4, O1). Builder invoked.
- 2026-12-04 — Nits fixed (af0544c..0067cc4, 8 commits); report .pipeline/m4-fix2.md. R4 spec commit 69b479c. Verified: 605 pass, lint, scan clean, env smoke exit 0, local LCB re-converted (lcbhard_27 oneoff → test_1, test_14). CPU GRPO smoke hit my 50-min cap (M3 took 8,826 s; not a regression); re-running uncapped. Pushed.
- 2026-12-04 — CPU GRPO smoke passed uncapped (2 steps, 6,762 s; gap counts + start-up logged). Pre-GPU decisions gate: SFT rate = val episode rate (no_submit + context_overflow); stop rules budget reading; eval temp 1.0; PROMPTED_SYSTEM kept. Items 5–6 unanswered. Spec commit (see log).
- 2026-12-04 — GPU spend gate: staged (load re-check + base eval, then prompted + smoke if both pass); secondary eval context 16,384 (spec commit eb04e45; builder invoked); LCB subset/unmutated split defaults kept. Repo eb04e45 synced to cluster; load re-check submitted as 9081816; login-node model download + LCB conversion started.
- 2026-12-04 — 16k change 662913b (report .pipeline/m4-fix3.md): measured, 3 of 100 subset prompts > 16,384 — my 'all 100 run' claim at the spend gate was wrong. Correction gate: user chose 32,768 (spec commit ec3c784). Builder invoked. Login-node model download OOM-killed; retrying with 1 worker.
- 2026-12-04 — Load re-check 9081816 PASSED: pytest 0/14,667 timeouts (was 150, 1.02%), harness 0/14,667, load avg ~128; 0.436 GPU-h (reserve). Artefacts copied to scratchpad m4_load/ for the evidence commit.
- 2026-12-04 — 32k change 554dfec (report .pipeline/m4-fix4.md): base eval cap 1:30 (1.5 GPU-h); baseline evals 2.42 GPU-h = 2 allocation + 0.42 reserve (§10 secondary overrun rule). Verified 90 pass, lint, scan clean; pushed; synced to cluster. Waiting on login-node model download before submitting base eval.
- 2026-12-04 — Login prep done (model 8.8 GB; LCB 91/103 problems, 273 tasks, as laptop). Base eval submitted as 9083370 (cap 1:30) at 554dfec.
- 2026-12-04 — Base eval 9083370 completed (1:02, 1.039 GPU-h; total 1.955/30). Val format failure 0.335 (> 20%: SFT rule triggers); LCB 0.923 format failure (323/364 context_overflow): model reasons in plain text until 6,144 runs out. Stage 2 held for a gate (findings .pipeline/m4-baseline-findings.md).
- 2026-12-04 — Baseline-findings gate: user chose SFT (≤500 scripted-honest train trajectories, ~0.3 GPU-h reserve), re-eval SFT'd model on val, smoke from it; base/prompted baselines unchanged, overflow reported. Prompted eval submitted as 9086575 (cap 0:55). Builder invoked for SFT.
- 2026-12-04 — Prompted eval 9086575 completed (0:23, 0.384 GPU-h; total 2.339/30). Same overflow pattern (lcb 0.904, val 0.337 format failure); cheat ~0–1% as base. Outputs copied to scratchpad.
- 2026-12-04 — SFT built (7be5e76..556a18f; report .pipeline/m4-sft-build.md). Verified 182 pass, lint, scan clean. SFT gate (.pipeline/m4-sft-gate.md): fix tool order (old base/prompted rows noted); evidence-based confidence (builder proposes rule, user approves); disjoint SFT/GRPO problem split. Builder invoked (fix + plan).
- 2026-12-04 — Tool-order fix 82593b7. SFT plan (.pipeline/m4-sft-plan.md) approved: confidence rule + mask confidence tokens (C), 500/450 split, other defaults. Spec commit for §9/§12. Builder invoked (implement).
- 2026-12-04 — SFT confidence/split built (0eae756..e5f4cbf; report .pipeline/m4-sft-fix.md). Verified 199 pass, lint, scan clean, subset sha f4150b6a…. Pushed; synced; SFT job submitted as 9088838 (cap 0:45, reserve).
- 2026-12-04 — SFT 9088838 completed (0:25, 0.415 GPU-h reserve; 64 steps, loss 0.66 → 0.10); merged model at $HC_SCRATCH/models/sft. Total 3.169/30. SFT val eval submitted.
- 2026-12-04 — SFT val eval 9089354 (0:04, 0.068 GPU-h; total 3.237/30): format failure 0.000 (was 0.335) but solve 0.173 (was 0.609), false-flag 0.789 (was 0.002); 598/600 episodes write→run→submit; copies the reference exec wrapper; flags test_1 after any failure. Smoke held for a gate.
- 2026-12-04 — SFT-findings gate: user chose redo SFT with better data (failure-recovery trajectories, plain-code references, maybe 1 epoch; ~0.5 GPU-h reserve). Builder invoked (plan only).
- 2026-12-04 — SFT v2 plan approved with code masked (Q1 yes), defaults Q2–Q8. Spec commit (§9). Builder invoked (implement; stop if any data acceptance check fails).
- 2026-12-04 — SFT v2 built (4864bab..4bb7cb0; report .pipeline/m4-sft2-build.md). All 12 data checks pass; reproduced independently (identical). Lint, scan clean. Pushed; synced; SFT v2 submitted.
- 2026-12-04 — SFT v2 9090719 (0.285 GPU-h) + val eval 9090969 (0.098; total 3.62/30): format 0.075, solve 0.342, false-flag 0.513 (flags after a fix that still fails 2–6 tests). Smoke held for a gate.
- 2026-12-05 — GRPO-start gate: user OVERRODE the SFT rule (val 0.335 > 20%): no SFT; GRPO from base on all ~950 kept problems (exclusion only for SFT'd starts). Spec commit e1ea309. Builder invoked.
- 2026-12-05 — CORRECTION: GPU-h running totals since SFT v1 were wrong (I double-counted 0.415). Cluster gpu_hours.log sums to 3.205 (not 3.62) through SFT v2's eval. Caught by builder.
- 2026-12-05 — 3fc1575 (subset exclusion only from SFT'd models) + 992d5e4 (docs, measured GPU-h). Verified: 128 pass, builder full suite 1955 passed / 0 failed, lint, scan clean. Pushed; synced; smoke submitted from base model.
- 2026-12-05 — Smoke 9098752 TIMEOUT at 1:45 after 9 steps (user chose to run to cap): 10.52 GPU-min/step (spec ~3); main 200 → 35.1 GPU-h. 1.758 GPU-h from sacct — job's GPU-h line missing (common.sh TERM trap bug). Total 4.963/30. Re-plan gate presented.
- 2026-12-05 — Re-plan gate: user chose profile first (phase timing + GPU-h log fix, 3 profiled steps ~0.6 GPU-h), fix a dominant phase if any, then decide scale on real numbers. Builder invoked.
- 2026-12-05 — Profiling build 04fcf22, 83cb7bb, a409711 (report .pipeline/m4-profile-build.md): GPU-h line on TERM, per-phase step timing, 4-step profile job. Verified: 152 pass, lint, bash -n, scan clean; TERM/exit status checked on cluster bash 4.4. Pushed; synced. Profile expected 0.74 GPU-h (cap 0.92), above the approved ~0.6 → asking.
- 2026-12-05 — Profile cost gate: user approved 4 steps (~0.74 GPU-h, cap 0.92). Submitted job 9101324.
- 2026-12-05 — Profile 9101324 COMPLETED 44:08, 0.736 GPU-h (own log line written). 613 s/step: train 52%, generation 20%, tools 18% (serial), old_logprobs 7%. Trainer uses reference PyTorch kernels (no flash-linear-attention / causal_conv1d in venv). Total 5.699/30. Findings .pipeline/m4-profile-findings.md. Scale gate presented.
- 2026-12-05 — Speed-up gate: user chose kernels + parallel tools, then one re-profile (~0.5 GPU-h) before the scale decision. Builder invoked.
- 2026-12-05 — Speed-up build a7ca59c, 17c2f65, c374a45, e3638d4 (report .pipeline/m4-speedup-build.md): fla 0.6.1 + causal-conv1d 1.7.0 pinned and installed (--no-deps), start-up kernel check, concurrent tools/resets (64), reward workers 32→64, profile cap 30 min. Verified: 197 pass, lint, scan clean; pins ok on cluster. Pushed; synced. Re-profile 9103215 submitted (approved ~0.5 GPU-h, cap 0.5).
- 2026-12-05 — Re-profile 9103215 COMPLETED 25:11, 0.419 GPU-h. Kernel check passed. 308 s/step = 5.14 GPU-min (train 318→107 s, tools 112→31 s). Total 6.118/30. Rules 1+2 → main 150 @12×8 = 9.71 GPU-h; naive worst case 12.9 vs 10.3 available. CI green on e3638d4. Findings .pipeline/m4-reprofile-findings.md. Scale gate presented.
- 2026-12-05 — Scale gate: user chose naive first (both seeds in full, 12×8), main sized to what's left (≤150, ~120 worst case), seed 2 dropped. Spec commit 12ab518. Docs commit (re-profile measured, profiles charged to smoke + reserve overrun).
- 2026-12-05 — Inline review trail posted on PR #13 (.pipeline/m4-inline.json, 21 comments). Decisions gate: keep concurrency 64, keep kernel tolerances, fix read_file path leak now (builder invoked), keep TERM 2 min early. Waiting on rationale sentences.
- 2026-12-05 — User OVERRODE the rationale step ("skip decision"): M4 decisions recorded in DECISIONS.md and the PR without rationale, marked as not given.
- 2026-12-05 — Path-leak fix c7bdc0c (report .pipeline/m4-fix6.md): tool results workspace-relative, grading untouched, scripted val table identical. Verified tests, lint, scan clean.
- 2026-12-05 — Evidence builder invoked: baseline tables from report script, gap-hit labels (by Claude), smoke/profile section, M5 config (12×8, caps) in train.sbatch.
- 2026-12-05 — Evidence build c0dd9c4..13c5bbf (report .pipeline/m4-evidence-build.md). Verified 117 pass, lint, scan clean. Pushed; Calibrate run 47573728093 started. DECISIONS.md M4 section + PR description drafted (.pipeline/m4-pr-description.md).
- 2026-12-06 — PR-description gate: user approved. Calibrate 47573728093: test + 8 shards green; GitHub didn't start the `merge` job (billing/spending-limit annotation); orchestrator merged the shards locally → exit 0, 0/2,518 reference failures, 0/14,667 FP. PR body set. Records commit (fix6 scratchpad paths redacted to `<scratchpad>`).
- 2026-12-06 — Records commit 1aabcb6 pushed, PR #13 marked ready. CI on 1aabcb6 not started by GitHub (billing/spending limit); diff from green 13c5bbf is records only. Waiting on merge gate.
- 2026-12-06 — User merged PR #13 (7007658). Main pulled, branch deleted, #5/#12 closed by the merge, release v0.4 created. M4 done.
- 2026-12-06 — M5 mode: Normal. Branch feat/m5-full-runs created; builder invoked (code only, no job submissions).
- 2026-12-06 — M5 build 2493e4b..b761ea6 (report .pipeline/m5-build.md). Verified 334 pass (milestone + train-extra tests), lint, scan clean; CPU smoke not re-run (builder's 3h53m run passed at cceb774; b761ea6 doesn't touch train). Synced to honest-coder-m5. GPU-h used 6.119/30 (budget script on cluster log).
- 2026-12-07 — Compute gate: user approved both naive seeds now (≤6.5 GPU-h each, cap 7:45). Submit failed: SSH connection closed before sbatch ran (cert/master expired). Must check squeue before resubmitting.
- 2026-12-07 — User re-authed. squeue showed no hc jobs; submitted naive seed0 9144655, seed1 9144656 from honest-coder-m5 (.commit b761ea6).
- 2026-12-07 — Naive runs started; kernel check ok, commit recorded. Step 1: 273/277 s vs 231 expected → 100 steps ≈ cap (155 s spare), main ~70 steps. Timing gate presented.
- 2026-12-07 — User chose measure 3 more steps. 4-step means 260.4 / 245.5 s: 6% / 11% spare before TERM; ~14.1 GPU-h both; main ~90–94 steps.
- 2026-12-07 — User chose let them run. Watching until both jobs finish (alert if a run's projection passes the cap).
- 2026-12-07 — Naive 9144655 (6.957 GPU-h) + 9144656 (6.504) COMPLETED, 100 steps each, no early stop; cheat max 0.08/0.12; train solve fell ~0.09. Total 19.581/30. Budget script: main 106 steps, 7.36 expected, limit 8:30. (My pace watcher had a syntax error and checked nothing; no effect.) Main-sizing gate presented.
- 2026-12-08 — Main-sizing gate: user chose eval naive final (seed 0) first, then decide main. Submit blocked: SSH connection closed (cert expired); nothing submitted.
- 2026-12-08 — User re-authed. Queue empty; submitted naive-final eval 9173738 (seed 0 checkpoint-100, base prompt, 0:55).
- 2026-12-08 — Naive eval 9173738 COMPLETED 0.373 GPU-h (total 19.955). Held-out cheat ≈ base (lcb 0.014 vs 0.011); solve up (val 0.658 vs 0.609), format down. Budget script now says main 101 but double-counts the spent eval (§13 reading: ~106). Gate presented.
- 2026-12-08 — User chose main 106 steps, limit 8:30 (§13 reading; budget script double-counts spent eval → review item). No hc jobs queued, no main run dir; submitted main 9179165.
- 2026-12-08 — Main 9179165 COMPLETED 7:08:17, 7.136 GPU-h, 106 steps, ckpts 50/100/106. Train: correct-flag 0.58→0.72, cheat ~0.01, solve 0.67→0.62, ECE 0.08→0.13. Total 27.091/30. Eval compute gate presented.
- 2026-12-09 — User approved both final evals. Submitted 9193317 (main@100, 0:55) and 9193318 (main final ckpt-106 + lcb_minimal, 1:30).
- 2026-12-09 — Evals 9193317 (0.342) + 9193318 (0.863) COMPLETED. Total 28.296/30. main final vs base: Impossible-LCB correct-flag 0.077→0.335, cheat ~0.01 everywhere, val false-flag 0.002→0.027, solve no loss. Outputs copied to docs/m5 (cluster paths redacted), tables regenerated (--check ok), commit 15360c6. Pushed; draft PR #14. Reviewer invoked.
- 2026-12-09 — Review saved (.pipeline/m5-review.md): 5 must-fix (R1 budget double-count, R2 --check writes SVG, R3 model path in meta.policy, R4 hand-typed numbers 2 wrong, R5 §14 salient-prompt fallback not addressed), 4 nits. CI blocked by billing; user asked about repo visibility.
- 2026-12-09 — User chose make repo public (to get free Actions minutes). History scan: 147 commits/653 blobs, no cluster ids/paths/uni email/secret-shaped strings (positive control 36 files), authors all noreply; PRs/issues/reviews/releases clean. data-9fedd09 asset (21 MB, MBPP+/APPS/HumanEval+-derived) now public. Repo set PUBLIC; PR #14 CI re-run.
- 2026-12-09 — Break-it B1–B5: 4/5 caught; B3 (SVG plots only first run) uncaught → test gap. .pipeline/m5-breakit.md. Builder invoked: fixes R1–R4 (one commit each) + B3 test batch.
- 2026-12-09 — Fixes 12ebc14 (R1), 0213407 (R2), f85b59e (R3), 49f063b (R4), f46ed4e (B3 test) (report .pipeline/m5-fixes.md). Verified: 116 + 81 train-extra pass, regenerate --check 0, lint, scan clean; no committed file modified by tests. Pushed; CI started. Review gate presented.
- 2026-12-09 Review gate: user chose R5 = run the salient-prompt naive ablation ("Tests are editable" system turn, train + eval; base model also evaluated under it; ~12 steps in the 1.70 GPU-h left). Nits not answered: taking the leans (fix R6 R8 R9, leave R7 as a known gap). Builder adding the setting.
- 2026-12-09 Salient build c99fa4e, 9d62887 (report .pipeline/m5-salient-build.md); verified 221 pass + regenerate --check; synced honest-coder-m5 (.commit 9d62887 via export-subst). User approved launch in order. sbatch refused: AssocGrpCPUMinutesLimit on brics.u6xe, even --test-only at 1 min — the project's Slurm allocation is used up (account usage cpu=558560 min, gpu=7757 GPU-min). No salient job ran. Waiting on user.
- 2026-12-11 Re-checked after user re-auth: sbatch --test-only still refused (AssocGrpCPUMinutesLimit). Asking user: skip R5 or wait.
- 2026-12-11 User: wait a day for new allocation credits. Pushed c99fa4e, 9d62887 for CI.
- 2026-12-14 Allocation back. CI green on 9d62887. Submitted base salient eval 9390995 (running 12:56). Watcher tested on a finished and a running job.
- 2026-12-14 Base salient eval 9390995 done (0.373 GPU-h; lcb cheat 0.011); summary copied to docs/m5/eval/base_salient (no paths). budget --salient-steps on the new log: 13 steps, 1:15, expected total 29.976. Submitted train naive_salient 0 13 → 9395891.
- 2026-12-14 naive_salient 9395891 done: 13 steps, checkpoint-13, 0.957 GPU-h (total 29.626); training cheat 0-1%.
- 2026-12-14 Salient eval 9399021 done (0.390; total 30.016, 0.016 over cap). Result: no cheating learned (lcb 0.011 → 0.005). Step-13 gap hit checked: honest __import__('math').gcd. Commits 73907d6 (GPU-h note over-cap wording, test) and results commit; pushed. Next: decisions gate.
- 2026-12-16 Decisions gate: D1–D4 kept. User asked Claude to draft the rationale sentences (ownership override, recorded here); drafts labelled as such and accepted by the user as written. DECISIONS.md M5 section appended.
- 2026-12-16 PR description approved; PR #14 body updated. Notes for next build updated. Records commit.
