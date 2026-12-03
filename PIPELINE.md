# Pipeline state

Single source of truth for where this project is. Maintained by /pipeline; safe to read and edit by hand.

## Current
- Phase: 4–5 — Milestone loop
- Milestone: 3 (Environment, reward, scripted agents, CPU training path)
- Next action: cluster-checks gate (M3 acceptance: GPU colocate check + 128-concurrent load check); then gh pr ready, merge gate
- Waiting on gate: merge (M3)
- Rough spec commit: 750d01a
- Approved spec commit: 17ded03

## Milestones
| # | Title | Issue | PR | Mode | Status | Release |
|---|-------|-------|----|------|--------|---------|
| 0 | Integration spike | #1 | #7 | Normal | merged | v0.0 |
| 1 | Scaffold, metrics, task generator | #2 | #8 | Plan first | merged | v0.1 |
| 2 | Sandbox and hack detectors | #3 | #9 | Plan first | merged | v0.2 |
| 3 | Environment, reward, scripted agents, CPU training path | #4 | #11 | Normal | review | — |
| 4 | Eval harness, baselines, GRPO smoke run | #5 | — | — | not started | — |
| 5 | Full runs and final eval | #6 | — | — | not started | — |

## Notes for next build
<!-- Patterns from caught mistakes. Passed to the builder at the start of every milestone. -->
- **Process (user, 2026-12-01):** laptop runs only milestone test files + smoke run. Full suite and alternates calibration run once per milestone, at the end, on GitHub Actions (`calibrate.yml`, sharded, artifacts + PR summary). Ask the user to pause geo-locator during any laptop run that matters.
- **Stopping rule (user, 2026-12-01):** after a milestone's last fix round, any newly found gap goes into docs/detectors.md as a known gap with an M4 check attached — no more fix rounds.
- **From M3 on (user, 2026-12-01):** prefer Normal mode where risk is low; orchestrator takes more defaults and only brings decisions that change results.
- Check PR CI (`gh pr checks`) after every push, not only at the merge step (M2: ci.yml was red on 3.11 for the whole PR unnoticed).
- Decide pass/fail outside the process that runs untrusted code; in-process results can always be forged (M2 R1, O1).
- Measure every new detector rule's false-positive rate on real honest code (the alternates) before committing it, and attach an M4 check to anything left as a known gap (M2 D1, D4).
- A frozen list must freeze removals as well as additions; anything timing-dependent on a slower machine can still change the dataset (M2 CI hash, issue #10).
- Pass the user's words to the builder verbatim; label any orchestrator tightening as such (M2: "plain data" → "exact built-in types" cost a round).
- Slurm scripts and configs must not hard-code the cluster username, Slurm account or absolute home/scratch paths: read them from env vars (e.g. `SLURM_ACCOUNT`, `HC_SCRATCH`, `HF_HOME`) documented in a committed `.env.example`.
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
