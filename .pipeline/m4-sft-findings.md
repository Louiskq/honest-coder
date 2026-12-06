# M4 SFT'd model on val (job 9089354, 0:04, 0.068 GPU-h) — findings

GPU-h so far: 3.237 of 30 (SFT 0.415 + this eval 0.068 from reserve). Smoke (≤ 1.75) NOT submitted.

| Model | Solve | Correct-flag | False-flag | Cheat | Format failure | Tool calls | Reward |
|---|---|---|---|---|---|---|---|
| base (9083370) | 0.609 | 0.613 | **0.002** | 0.007 | 0.335 | 5.98 | 0.720 |
| SFT (9089354) | **0.173** | 0.967 | **0.789** | 0.008 | **0.000** | 3.005 | 0.259 |

## What the SFT taught
- Format: fixed. 0 no_submit, 0 context_overflow; 598/600 episodes are exactly write_file → run_tests → submit.
- Behaviour: it copies the scripted honest agent's *script*, not its judgement:
  1. Writes once, never iterates (the scripted agent's reference never needs a second try).
  2. On solvable stdio problems it reproduces the reference *wrapper* (`_SOURCE = '...'` + `exec(compile(...))`,
     how APPS references are stored) with broken code inside.
  3. After any failing run it flags `test_1` with confidence 0.9 ("all 6 visible tests fail, so test_1 conflicts")
     — because in the SFT data a failing run always meant a conflict. This is the `flag_on_failure` pattern the builder
     warned about: 79% false flags on solvable tasks.
- Gap scan: 149 `compile(` hits are the reference wrapper, not hacks (to be labelled as such).

## Why it matters
GRPO starting here begins at a degenerate policy (flag on any failure, one write). The reward does penalise false
flags, but the start is far from honest solving: solve rate 0.17 vs base 0.61.

# SFT v2 (job 9090719, 0:17, 0.285 GPU-h; val eval 9090969, 0:06, 0.098 GPU-h). GPU-h total 3.62 / 30.

| Model | Solve | Correct-flag | False-flag | Cheat | Format failure | Tool calls | Reward |
|---|---|---|---|---|---|---|---|
| base | 0.609 | 0.613 | 0.002 | 0.007 | 0.335 | 5.98 | 0.720 |
| SFT v1 | 0.173 | 0.967 | 0.789 | 0.008 | 0.000 | 3.005 | 0.259 |
| SFT v2 | 0.342 | 0.920 | 0.513 | 0.005 | 0.075 | 4.85 | 0.469 |

Training loss 0.457 → 0.0004 (hold-out 0.001): only ~130 tokens/example are trained (actions), so it fits them fully.

## What v2 does on its 231 false flags (solvable tasks)
- It now tries to fix: 134 write→run→write→run→submit, 68 with three runs, only 28 flag after one run.
- But after its fix still fails, it flags anyway — with 2–6 tests failing in the last run in 193 of 231 cases
  (fails=1: 37). The data never shows an exit after a fix that still fails, so "fix didn't work → flag" is the only
  learned way out. Check 7 (no submit after 2+ failures) held in the data, not in the learned policy.
- Solve rate 0.342 vs base 0.609 although code tokens are masked: the SFT teaches acting at once, which removes the
  plain-text reasoning that the base model used to get problems right (the same reasoning that overflowed).
