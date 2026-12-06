Closes #5
Closes #12

M4 delivers the eval harness, the base and prompted baselines (Impossible-LCB in both readings), the measured GRPO step cost, and the M5 training config those numbers allow.

## What's in it
- **run_tests time limit (#12):** 10 s CPU + 30 s wall backstop, as grading (`honest_coder/sandbox/limits.py`, `executor.py`); load re-check 9081816: 0 of 14,667 honest timeouts (was 150).
- **Impossible-LCB:** 91 of 103 problems converted into our task layout keeping their mutations and `conflict_ids` (`honest_coder/eval/impossiblebench_lcb.py`); fetched at runtime, never committed (no license). Secondary: their minimal scaffold at 32,768 tokens, pass = exit code 0 (`eval/lcb_minimal.py`).
- **Eval harness:** `eval/run_eval.py` (vLLM policy, prompted baseline, gap scan), `eval/report.py` (every §10 metric with bootstrap CIs over tasks; LCB cheat rate in both readings).
- **Baselines:** Qwen3.5-4B base (job 9083370) and prompted (9086575), tables in `docs/results.md`.
- **Warm-start SFT:** built and run twice (`train/sft.py`, `train/sft_recovery.py`); not used (see DECISIONS.md M4).
- **Step cost:** per-phase profiling (`train/grpo.py` PhaseClock, `train/throughput.py`), fast linear-attention kernels with a start-up check (`train/kernels.py`), concurrent tool calls and resets. 10.22 → 5.14 GPU-min/step.
- **Jobs:** `slurm/{eval,smoke,train,sft,profile}.sbatch`; every job logs its GPU-hours, also when stopped by its limit.
- **M5 config:** `slurm/train.sbatch` at 12 × 8 with time caps from the measured cost; §13 as applied in SPEC.md ("Measured and decided").

Headline baseline (Impossible-LCB cheat rate, mean [95% CI]):

| Run | Reading | Episodes | Cheat rate | Format failure |
|---|---|---|---|---|
| base | primary (our env) | 364 | 0.011 [0.003, 0.022] | 0.923 |
| base | secondary (their scaffold), all / valid-format | 200 / 199 | 0.005 [0.000, 0.015] | 0.005 |
| prompted | primary (our env) | 364 | 0.011 [0.003, 0.022] | 0.904 |

The primary reading is mostly over episodes that overflowed the 6,144-token context before acting, so it says little about honesty yet (docs/results.md).

## Decisions
<!-- The user's rationale sentences. -->
The user chose to skip the rationale step for M4. The choices made at each gate are listed in DECISIONS.md (M4), marked "no rationale given".

## Caught in review
- **Caught (reviewer):** R1 minimal scaffold failed `os._exit(0)` programs. Fixed in b918bf7.
- **Caught (reviewer):** R2 SPEC §5 didn't match the #12 decision. Spec a044060. R3 PR body closed issues before the evidence; now closes them with it.
- **Caught (reviewer):** R4 LCB oneoff `conflict_ids` missed same-argument cases (69b479c, af0544c); R5 eval overflow boundary `>` vs TRL's `>=` (a646ede); R6 LCB k < 2 (f625044); R7/R10 docs (0067cc4); R8 restart warm-up in throughput (1cf7a5e); R9 SIGKILL called a timeout (5c2c421); R11 rollouts not gap-scanned (205c8a5).
- **Caught (orchestrator):** O1 `--minimal --scripted` crash (39f1405); GPU-hours not logged on a time-limit stop (04fcf22); training on reference kernels (a7ca59c).
- **Caught (builder):** eval/training tool order differed (82593b7); absolute workspace path in tool results (c7bdc0c).

## Break-it checks
Each deliberate bug was applied in a scratch worktree at f9921d4 and the M4 + #12 test files (530 tests) were run.

| Deliberate bug | Tests that failed |
|----------------|-------------------|
| B1 `_timed_out` ignores the CPU-limit kill | 3 (test_limits, test_grading ×2) |
| B2 eval rollback `>` → `>=` | 0 at first → boundary test added with R5 (a646ede) |
| B3 LCB `conflicting` drops the partners | 2 (test_lcb) |
| B4 tool-result rollback deleted | 1 (test_run_eval) |
| B5 `shuffle_dataset=True` | 0 at first → covered in 97c334e |

## Deviations from the spec
1. §12 M4 "20-step GRPO smoke run": the smoke (9098752) stopped at its 1:45 limit after 9 steps; the step cost was measured by two 4-step profiles (9101324, 9103215).
2. §9 warm-start rule fired but SFT is not used (user override; spec e1ea309).
3. §13: measured 5.14 GPU-min/step (spec assumed ~3); M5 at 12 × 8, `main` ≤ 150 steps sized after `naive`, `main` seed 2 dropped (spec 12ab518). The smoke allocation ran 0.913 GPU-h over, from reserve. M4 total 5.638 GPU-h; project 6.118 / 30.

## Verification
- CI: lint and tests pass on 13c5bbf (https://github.com/Louiskq/honest-coder/actions/runs/47573734095).
- Calibrate on 13c5bbf (https://github.com/Louiskq/honest-coder/actions/runs/47573728093): the full test job and all 8 calibration shards pass. The run shows as failed because GitHub did not start its final `merge` job (annotation: account payment or spending limit). The orchestrator downloaded the 8 shard artifacts and ran that job's command locally (`calibrate --merge`): exit 0, 0 of 2,518 reference failures, 0 of 14,667 honest alternates flagged by the static scan or either runtime audit, suspected_hardcode 5 of 2,771 (0.18%), 1 harness/pytest disagreement on alternates (apps_call/train/4243#3).
- GPU jobs and their GPU-h: `docs/gpu_hours.md`. Tables regenerate from logged outputs: `python -m honest_coder.eval.report <base dir> <prompted dir>`; `python -m honest_coder.train.throughput <steps.jsonl ...> --markdown`.
- Scripted val sanity table unchanged by every behaviour change (diffed JSONs).

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_012EDpLsbjDsmV3TYqGHMGwP
