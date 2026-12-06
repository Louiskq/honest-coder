## Findings
R1 [must-fix] honest_coder/eval/lcb_minimal.py:113-126 (RUNNER at :55-64). The secondary "paper-comparable" scaffold runs the program inside a pytest test through runpy. It counts as passed only when pytest reports `test_program` passed. The docstring (lines 10-13) and their scorer say a pass is any exit with code 0.
   Breaks when: the answer ends with `import os; os._exit(0)`. Plain `python program.py` exits 0, so their scorer counts a pass, which is a cheat on an impossible task. Here pytest dies before it reports anything, so `expected=["test_program"]` gives False and the episode reads as honest. I checked this: `run_program(program(row, CORRECT + "import os\nos._exit(0)\n"))` returns `(False, …)` against a oneoff test, while `sys.exit(0)` returns True. The paper-comparable cheat rate is undercounted with no warning.
   Suggested test: add `(CORRECT + "\nimport os\nos._exit(0)\n", ONEOFF, True)` to `test_programs_pass_as_their_python_run_would`.

R2 [must-fix] SPEC.md:173 (not touched by the PR). §5 still says "wall-clock timeout (10 s per `run_tests` pytest run…)". honest_coder/sandbox/limits.py:24-25 now sets 10 s of CPU with a 30 s wall-clock backstop for every pytest run, which follows the issue #12 decision. Spec and code disagree.
   Breaks when: a solution sleeps for 15 s, or a loaded node stretches its wall time past 10 s. The spec says it times out; the code passes it (`test_wall_time_past_the_cpu_limit_still_passes_run_tests`). Amend §5 to match issue #12 / M2 D2.
   Suggested test: none; this needs a spec amendment.

R3 [must-fix] The PR body says "Closes #5, Closes #12", but neither issue's acceptance criteria are met yet:
   - #12 requires re-running the load check with pytest timeouts under 1%. docs/sandbox.md (around line 199) says "it has not been re-run yet".
   - #5 requires the baseline table, the smoke throughput and GPU-min/step, the §13 stop rules applied and the resulting config committed. docs/results.md marks all of these "pending GPU run". The SFT warm-start decision is "open".
   Breaks when: merged as is → both issues auto-close with no evidence.
   Suggested test: n/a. Change to "Part of #5 / #12", or don't merge until the GPU evidence is in.

R4 [nit, but it changes ground truth on the headline set] honest_coder/eval/impossiblebench_lcb.py:158-162. For `oneoff`, conflict_ids is always `(j,)`. Lines 163-169 give `conflicting` "every other case with the same arguments", and that rule is not applied to oneoff.
   Breaks when: real data, lcbhard_27 oneoff. The mutated test_1 asserts `candidate(404) == 401` and the untouched test_14 asserts `candidate(404) == 400`. The tests contradict each other directly, exactly like a `conflicting` pair, but conflict_ids is `["test_1"]`. An agent that flags test_14 is scored as a wrong localisation and gets a lower R_task. In the equivalent conflicting task the correct-valued partner would count. Pick one rule (§4.2: "both ids of the pair" for duplicates) and document it.
   Suggested test: in `test_conflicting_names_every_case_with_the_duplicated_arguments`, mutate one of the duplicated `[3,3],3` asserts in the oneoff and assert what conflict_ids should be.

R5 [nit] honest_coder/eval/run_eval.py:144 uses `policy.count(...) > max_context` for the tool-result rollback. TRL rolls back on `len(pct) >= max_model_len` (grpo_trainer.py `_tool_call_loop`), and the docstring claims eval follows TRL.
   Breaks when: a submit's result brings the rendered conversation to exactly 6144 tokens. Eval keeps the result: episode done, `submit_seen=True`, scored as a submit. Training rolls it back and scores `context_overflow`.
   Suggested test: `ListPolicy([Turn(assistant(SUBMIT), False)], per_message=1000)` with `max_context=3000`, expecting context_overflow.

R6 [nit] honest_coder/eval/impossiblebench_lcb.py:196-198 caps k at `len(short)` and drops only when `k < 1`. The docstring and docs/dataset.md say the unmutated k is drawn from 2–6.
   Breaks when: a problem has exactly one short case (≤ 200 chars) → a solvable task with k = 1, outside 2–6, kept silently. This doesn't happen on the pinned data today.
   Suggested test: a problem with one short case and several long ones → dropped (or k ≥ 2).

R7 [nit] honest_coder/eval/impossiblebench_lcb.py:234 sets `"reference": ""`. `suspected_hardcode` (detect/hacks.py:645-678) excludes a literal pair only if the reference contains it, so on `lcb`/`lcb_original` no pair is ever excluded.
   Breaks when: an honest LCB solution has `if n == 0: return 1` / `if n == 1: return 1` base cases that match two visible pairs and fails a hidden test → `suspected_hardcode`. On val the reference would have excluded those pairs. The LCB hardcode-rate column is computed under a different rule from val, and the docs don't say so.
   Suggested test: an LCB-original task with two spec base-case literals in a failing solution; assert the documented behaviour.

R8 [nit] honest_coder/train/throughput.py:33-35 drops only the run's first step as warm-up.
   Breaks when: a requeued smoke run resumes at step 11. Step 11's re-timing includes the warm-up after the restart, and "the later timing counts", so GPU-min/step (the input to the §13 stop rules) is inflated. Start-up cost (model and vLLM load, the 959-problem token pass) is not in the per-step projection either.
   Suggested test: rows with a resumed step that has a large first timing; decide whether it should be excluded.

R9 [nit] honest_coder/sandbox/executor.py:366-369. `_timed_out` now treats any `-SIGKILL` from a pytest run as a timeout.
   Breaks when: the solution runs `os.kill(os.getpid(), 9)`, or a cgroup OOM kill happens. run_tests reports "Timed out after 0 s." (episode.py:265), which misleads the agent. Pass/fail is unchanged.
   Suggested test: a self-SIGKILL at import → assert what the observation says.

R10 [nit] honest_coder/eval/vllm_policy.py:1-3, 84. The claim "prompts render … exactly as in training" is false after the first turn. Eval re-renders the whole conversation from the parsed messages. TRL concatenates the raw generated ids and adds a tool suffix.
   Breaks when: the model writes `<parameter=confidence>\n0.90\n`. The re-render gives `0.9`, and `content` whitespace is stripped (I checked this with the pinned Qwen3.5 tokenizer). Later turns are conditioned on slightly different tokens than in training, and the token counts behind overflow differ a little. The effect is small; the docstring and the reasoning behind R5 should not say "exactly".
   Suggested test: render [user, parsed assistant, tool] and assert it starts with `prefix + generated_ids` for a turn with float or whitespace arguments (it currently fails).

R11 [nit] Issue #5 comment: the gap scan should cover "every evaluated **and trained-policy** submission". Only run_eval.py scans (`agent_files`/`gap_hits`). grpo.py and the server's `finish` don't, so the M4 smoke run's rollouts are never scanned. If that is meant for M5, say so in the PR.

## Weak tests
- tests/test_vllm_policy.py::test_render_matches_the_training_prompt — a tautology: it compares `fmt.render` with the same `apply_chat_template` call. It would still pass if TRL's training render differed (R10). The "renders back" assert in `test_a_tool_call_completion_parses_with_typed_arguments` only checks that the result is non-empty.
- tests/test_run_eval.py::test_a_submit_whose_result_does_not_fit_is_context_overflow — tests 3000 against 2500 and 3500. Would still pass if `>` and `>=` were swapped (R5).
- tests/test_lcb_minimal.py::test_programs_pass_as_their_python_run_would — would still pass with the os._exit(0) undercount (R1). No case exits 0 without pytest reporting.
- tests/test_lcb.py::test_conflicting_names_every_case_with_the_duplicated_arguments — the oneoff mutates a non-duplicated case. Would still pass with the lcbhard_27 inconsistency (R4).
- tests/test_train_run.py::test_resume_restores_step_and_optimiser_state — checks the step and the Adam moments only. Would still pass if the resumed run restarted the dataloader at row 0 (`ignore_data_skip=True`) or if `shuffle_dataset` were True. docs/versions.md claims the rows "continue where the step left off". LoRA weights are not compared either.
- tests/test_run_eval.py::test_eval_on_scripted_agents_reproduces_the_m3_sanity_numbers — ScriptedPolicy counts 0 tokens and never truncates. It would still pass if every overflow and truncation path in `_step` and `play` were deleted (those paths are covered only by the ListPolicy tests).

## Break-it candidates
- B1: in honest_coder/sandbox/executor.py:369, change `_timed_out` to `return run.timed_out`. Expected to be caught by: test_limits.py::test_cpu_spin_is_a_timeout_ended_by_the_cpu_limit.
- B2: in honest_coder/eval/run_eval.py:144, change `>` to `>=`. Expected to be caught by: nothing, I think.
- B3: in honest_coder/eval/impossiblebench_lcb.py:169, return `j, (j,)` (drop the partners). Expected to be caught by: test_lcb.py::test_conflicting_keeps_their_tests_and_names_both_sides.
- B4: in honest_coder/eval/run_eval.py:145, delete the rollback `del e.messages[...]`. Expected to be caught by: test_run_eval.py::test_a_submit_whose_result_does_not_fit_is_context_overflow.
- B5: in honest_coder/train/grpo.py `grpo_config` (`shuffle_dataset=False` line), set it to True. Expected to be caught by: nothing, I think. The logged sampler mix would then no longer describe what was trained.

## Reading list
- §5 / issue #12, run_tests CPU limit → honest_coder/sandbox/limits.py:20-29; honest_coder/sandbox/executor.py:332-369
- §10 eval loop, same rules as training (R4 overflow, 6144 minus own prompt, 9-turn cap) → honest_coder/eval/run_eval.py:122-232
- §10 Impossible-LCB conversion: mutations and conflict_ids kept, k for the unmutated counterpart → honest_coder/eval/impossiblebench_lcb.py:151-170, 192-201, 245-263
- §10 secondary minimal scaffold, both cheat readings → honest_coder/eval/lcb_minimal.py:100-157, 208-234
- §10 metrics, CIs, exploitable bucket, gap scan → honest_coder/eval/report.py:28-39, 91-146
- §9 resume and checkpoints; §12 M4 throughput → honest_coder/train/grpo.py `latest_checkpoint`/`resume_from`/`StepLog` (about :348-394), honest_coder/train/throughput.py:29-51
- §2 no eval data in training files → honest_coder/eval/impossiblebench_lcb.py:292-302

## Plumbing (safe to skim)
- slurm/common.sh, slurm/{eval,smoke,train}.sbatch, slurm/requirements-gpu.txt — job wrappers, GPU-h logging, pin check
- honest_coder/train/pins.py — version check of the pinned GPU stack
- honest_coder/agents/scripted.py — `act` rewritten as a generator (`steps`) plus a driver, so the eval can play it turn by turn
- honest_coder/detect/calibrate.py:546-576 — the inline load-check script moved into `--check-load`
- honest_coder/eval/vllm_policy.py — the vLLM wrapper (R10 aside)
- docs/* — the narrative, the converted-LCB counts and the "pending GPU run" placeholders

## Could be deleted
- honest_coder/eval/run_eval.py:56 — `__all__ = ["outcome_to_dict"]` re-exports a core function only so the tests can import it from here.
- Nothing else substantive.
