# Pipeline state

Single source of truth for where this project is. Maintained by /pipeline; safe to read and edit by hand.

## Current
- Phase: 4–5 — Milestone loop
- Milestone: 0 (Integration spike)
- Next action: CI green → merge gate for PR #7
- Waiting on gate: merge (M0)
- Rough spec commit: 750d01a
- Approved spec commit: 17ded03

## Milestones
| # | Title | Issue | PR | Mode | Status | Release |
|---|-------|-------|----|------|--------|---------|
| 0 | Integration spike | #1 | #7 | Normal | in review | — |
| 1 | Scaffold, metrics, task generator | #2 | — | — | not started | — |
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
