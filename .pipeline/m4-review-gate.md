# M4 review gate — supporting detail

PR #13: https://github.com/Louiskq/honest-coder/pull/13 (files: /files). CI green on f9921d4; fixes pushed at 97c334e.

## Done already (no decision needed)
- R1 must-fix: minimal scaffold now passes on exit code 0 like theirs (os._exit(0) included) — b918bf7.
- R2 must-fix: SPEC §5 matches your #12 decision — spec commit a044060.
- R3 must-fix: PR body "Part of #5 / #12" until GPU evidence is in.
- B5 test gap: shuffle_dataset guard — 97c334e.

## Nits (you choose)
| # | What | Changes results? | Proposed fix |
|---|---|---|---|
| R4 | LCB `oneoff`: conflict_ids is only the mutated test, even when another visible test has the same args and a contradicting value (lcbhard_27: test_1 vs test_14). Flagging test_14 scores as wrong localisation. | **Yes** (headline set's localisation) | Same rule as `conflicting`/§4.2: name every visible case with the same arguments |
| R5 + B2 | Eval rolls back the tool result when tokens `> 6144`; TRL uses `>=`. At exactly 6144 eval scores a submit, training scores context_overflow. No test pins the boundary. | Rarely | Use `>=` like TRL + boundary test |
| R6 | Unmutated LCB k can fall to 1 (docs say 2–6). Not hit on the pinned data. | No (today) | Drop problems with < 2 short cases |
| R7 | LCB tasks have no reference, so hardcode detection never excludes base-case literals there; LCB hardcode rate uses a different rule from val, undocumented. | Metric-only | Document it next to the LCB hardcode column |
| R8 | throughput drops only the first step as warm-up; a requeued run's restart step inflates GPU-min/step (the stop-rule input); start-up cost not in the projection. | **Yes** (stop rules) | Drop the first step after every (re)start; report start-up time separately |
| R9 | Any SIGKILL of a pytest run reads "Timed out after 0 s" (self-kill, OOM). Pass/fail unchanged. | No | Say "killed" unless the CPU/wall limit was hit |
| R10 | Docstring says eval renders "exactly as in training"; eval re-renders (0.90 → 0.9, whitespace). | No (docs) | Reword to "same template; re-rendered, can differ by a few tokens" |
| R11 | Gap scan covers eval only, not trained-policy rollouts (issue #5 comment says both). | Smoke rollouts unscanned | Scan rollouts in grpo logging (M4) — or defer to M5 and say so |
| O1 | (orchestrator) `run_eval --minimal --scripted` crashes with a traceback (scripted agents can't play free text). | No | Reject the combination at argument parsing |

## Weak tests the reviewer listed (folded into the fixes above where relevant)
- test_render_matches_the_training_prompt is a tautology (R10).
- resume test checks step + Adam moments only, not data position or LoRA weights.
- scripted-agent reproduction never exercises overflow/truncation (covered only by ListPolicy tests).
