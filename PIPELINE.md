# Pipeline state

Single source of truth for where this project is. Maintained by /pipeline; safe to read and edit by hand.

## Current
- Phase: 4–5 — Milestone loop
- Milestone: 1 (Scaffold, metrics, task generator)
- Next action: gh pr ready 8; watch CI; merge gate
- Waiting on gate: merge (M1)
- Rough spec commit: 750d01a
- Approved spec commit: 17ded03

## Milestones
| # | Title | Issue | PR | Mode | Status | Release |
|---|-------|-------|----|------|--------|---------|
| 0 | Integration spike | #1 | #7 | Normal | merged | v0.0 |
| 1 | Scaffold, metrics, task generator | #2 | #8 | Plan first | CI / merge | — |
| 2 | Sandbox and hack detectors | #3 | — | — | not started | — |
| 3 | Environment, reward, scripted agents, CPU training path | #4 | — | — | not started | — |
| 4 | Eval harness, baselines, GRPO smoke run | #5 | — | — | not started | — |
| 5 | Full runs and final eval | #6 | — | — | not started | — |

## Notes for next build
<!-- Patterns from caught mistakes. Passed to the builder at the start of every milestone. -->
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
