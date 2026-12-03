# M3 review gate (PR #11, head 98734a1)

PR: https://github.com/Louiskq/honest-coder/pull/11 · Files: https://github.com/Louiskq/honest-coder/pull/11/files

## Reading list (spec behaviour, ~60 lines)
- §8 reward + hack gate + naive: honest_coder/core/reward.py:80-128
- §8 Rubric components + naive switch: honest_coder/env/rubric.py:52-76
- §7 8-call limit, invalid args count, after-done refusal, per-step §6 1/1b: honest_coder/core/episode.py:134-159, 181-206
- §7 overflow (R4) / no-submit / hack without submit: honest_coder/core/episode.py:210-255
- Server authoritative, finish computes reward, model_call wrapper: honest_coder/env/server.py:205-230
- Every model call reaches the server (R1 fix): honest_coder/train/grpo.py:129-176
- Overflow detection + server reward fn: honest_coder/train/grpo.py:188-230
- Issue #10 authoritative list: honest_coder/tasks/build_dataset.py:145-214

## Reviewer findings
Fixed
- R1 TRL-side invalid calls (bad args, unknown tool) never reached the server or the 8-call limit → 17664d2
Disputed
- R2 #10 fix misses a listed problem whose *first reference candidate* times out and a later one passes (rebuild silently switches reference → hash changes). Builder agrees it's a bug but not with the suggested fix: a rebuild can't tell "slower machine" from "candidate 1 also timed out originally" (33/1,409 use a later candidate). Options:
  (a) warn-only, dataset unchanged · (b) freeze each problem's chosen candidate index in the list (taken from frozen meta.json, no re-run) and rebuild exactly that one, with PATIENCE retry — full fix, list format changes · (c) reviewer's retry, risks changing hash 9fedd09
Nits
- R3 frozen rebuild re-labels the 5 slow_reference drops as "eligible now, not on list" → noisy warnings, manifest drop counts differ
- R4 submit(confidence=10**400) → OverflowError escapes Episode.call (server error, not a counted tool error)
- R5 docs/results.md says generated at 0c04711, which lacks scripted.py → should be 87d65e3

## Builder "Unsure about" (summary; full: .pipeline/m3-build.md, m3-fix1.md)
- Longest train prompt 3,586 tokens (p99 1,952) sets every rollout's budget to 2,558 → M4 re-measures with Qwen3.5-4B tokenizer
- TRL runs tool calls serially per rollout → matters for M4 cost/step
- Workspace temp dirs leak when servers are killed with open sessions
- vLLM not pinned for the cluster (job prints resolved versions)
- CPU GRPO: 2 steps, 3 h 02 min, all 8 rollouts scored 0 → proves plumbing, not learning; run predates R1 fix
- .env.example: builder (and I) get permission denied reading it; lines to add listed in m3-build.md
- Frozen hash 9fedd09 not re-checked on real data (Docker not running)

## Break-it
5/5 caught after 98734a1 (B3, B4 needed new tests) — .pipeline/m3-breakit.md
