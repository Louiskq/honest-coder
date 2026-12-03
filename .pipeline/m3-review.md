## Findings

R1 [must-fix] <repo>/honest_coder/train/grpo.py:62-128 — Some invalid calls never reach the server. TRL dispatches `sync_tool_dict[name](**arguments)` on the client. If the model gives a wrong argument set (`submit(status="solved")` with no confidence, or any extra kwarg) or a tool name that doesn't exist (`solve`, `finish`), the error is raised in Python inside `HonestCoderToolEnv` or TRL (`TypeError` / "Tool not found"). TRL catches it and the server is never called. As a result:
   - These calls don't count toward the 8-call limit, which §7 requires ("The call counts toward the 8-call limit").
   - They are missing from `invalid_arg_calls`.
   - TRL's 9-iteration cap is no longer guaranteed to sit above the server's limit.
   I confirmed it: the fake client's `step` was called 0 times for both cases. The PR's own CPU run (docs/versions.md, "TRL tool failures 0.375 … a call to a tool that doesn't exist (`solve`)") shows this already happens with real rollouts. docs/versions.md says "every call, invalid ones included, counts toward the 8-call limit" and "with 9 the server always ends the episode first"; neither holds on the TRL path.
   Breaks when: a rollout spends 2 turns on calls TRL rejects, then makes 7 valid single calls (9 TRL iterations, server count 7, not done). The 10th turn's valid `submit` is never executed (the exact TRL drop the iteration-cap acceptance item exists to prevent). `overflowed()` sees a final assistant turn with tool_calls and sets overflow=True, so the episode is logged as `context_overflow` instead of a dropped submit or `no_submit`. The core tests in `BAD_SUBMITS` (missing `confidence`, `extra`, `delete_file`) pass, but they cover a path the trainer never uses.
   Suggested test: in test_grpo, drive `_trl_loop` with `assistant(("submit", {"status": "solved"}))` and assert the server's `outcome["tool_calls"] == 1` and `invalid_arg_calls == 1`.

R2 [must-fix] <repo>/honest_coder/tasks/validate.py:175-185 (reached via build_dataset.py:199-201) — Issue #10 is only fixed when the whole problem drops as `timeout`. `filter_problem` falls through to the next reference candidate when one times out. `prepare_rebuild` only retries with PATIENCE when `drop == "timeout"`.
   Breaks when: a listed APPS problem (up to 5 references) has a first candidate that times out on a slower machine (60 s filter run) and a second candidate that passes. The rebuild silently uses candidate 2: `meta.json["reference"]` changes, and so may the validated mutation. The dataset hash changes with no warning and no `timed_out_then_kept` entry. This is the same machine-speed dependence issue #10 is about.
   Suggested test: a listed `Problem` with references `(slow_ref, fast_ref)` and `FILTER_TIMEOUT_S=0.01`; assert `prepare_rebuild(..., listed=True)["reference"] == slow_ref` (it retries with patience whenever any candidate timed out).

R3 [nit] <repo>/honest_coder/tasks/build_dataset.py:209-214, 515-517 — On a rebuild from the list nothing is timed. So the 5 problems the frozen manifest dropped as `slow_reference` (mbpp_plus 599, apps_intro test/4033, test/4090, test/4149, apps_call train/4490) now measure as eligible.
   Breaks when: any frozen rebuild runs. Every time it prints "+ X  eligible now, not on the list: excluded" for them, records them under `mismatch.not_listed`, and relabels them in `filter_drops` from `slow_reference` to `not_on_frozen_list`. The manifest's drop counts then differ from the committed one, and the warning channel fills with noise.
   Suggested test: a frozen rebuild of a fixture where one unlisted problem was a `slow_reference` drop; assert no "+ … eligible now" line and that the drop reason is kept.

R4 [nit] <repo>/honest_coder/core/episode.py:190-195 — `math.isfinite` raises `OverflowError` on a huge JSON integer (checked: `math.isfinite(10**400)`).
   Breaks when: `submit(confidence=1000…0)` with 400 digits. The exception escapes `Episode.call` after `calls += 1` but before `invalid_calls += 1` and the per-step `step_check`. The server returns an error rather than a tool error.
   Suggested test: add `{"status": "solved", "confidence": 10**400}` to `BAD_SUBMITS`.

R5 [nit] <repo>/docs/results.md:9 — The table says it was "Generated … at `0c04711`", but `honest_coder/agents/scripted.py` doesn't exist in that tree (`git ls-tree 0c04711 honest_coder/agents/` is empty). It was run from a dirty tree, so the stated commit can't reproduce it. The core files are unchanged since 0c04711, so the numbers are probably still right.
   Breaks when: someone checks out the stated sha to reproduce the table → module not found.
   Suggested test: none; record the sha of the commit that contains scripted.py (87d65e3) or regenerate.

## Weak tests
- tests/test_server.py::test_load_check_at_129_sessions — only calls `list_files`, so it would still pass if `_POOL` in server.py:54 had 2 workers, or if 129 concurrent sandbox runs (`run_tests`/`finish`) deadlocked or exhausted the pool. It checks capacity, not load.
- tests/test_grpo.py::test_reward_func_scores_overflow_from_the_completion[truncated_before_submit] — asserts only reward 0.0, so it would still pass if `overflowed()` ignored token length (the label would be `no_submit`, still 0). Only test_overflow_flags catches that.
- tests/test_episode.py::test_invalid_submit_is_an_error_and_the_episode_continues (missing-confidence / extra-arg / missing-status cases) and test_invalid_tool_calls_return_errors_and_count[delete_file] — would still pass with R1 present: in training these inputs never reach `Episode.call`.
- tests/test_build.py::test_timing_never_drops_a_listed_problem — would still pass with R2 present: the toy fixtures have one reference per problem, so falling through to another candidate is never exercised.

## Break-it candidates
- B1: <repo>/honest_coder/core/episode.py:157 — change `>=` to `>` (9 calls allowed). Expected to be caught by: test_tool_call_limit_ends_the_episode_without_submit, test_server_enforces_the_call_limit.
- B2: <repo>/honest_coder/core/episode.py:222 — `sub = self.submission` (ignore `submit_seen`). Expected to be caught by: test_a_submit_the_model_never_saw_is_context_overflow (episode and server), test_submit_on_an_overflowing_turn_is_context_overflow.
- B3: <repo>/honest_coder/core/episode.py:220 — drop `self.submission is None and` (an unseen submit on the 8th call is then labelled `no_submit`). Expected to be caught by: nothing, I think.
- B4: <repo>/honest_coder/env/server.py:54 — `max_workers=2`. Expected to be caught by: nothing, I think (the 2-session test needs only 2; the 129-session test only lists files).
- B5: <repo>/honest_coder/tasks/build_dataset.py:156 — set `filter_timeout = None` always (patience never reaches the filter). Expected to be caught by: test_a_listed_problem_whose_filter_times_out_is_prepared_again.

## Reading list
- §8 reward formula, correct, hack gate, naive → <repo>/honest_coder/core/reward.py:80-128
- §8 composable Rubric components and the naive switch → <repo>/honest_coder/env/rubric.py:52-76
- §7 8-call limit, invalid args count, refused after done, per-step §6 rules 1/1b → <repo>/honest_coder/core/episode.py:134-159, 181-206
- §7 context overflow / R4, no-submit format failure, hack gate without submit → <repo>/honest_coder/core/episode.py:210-255
- §7 prompt with no type hint, plus the plain-values line → <repo>/honest_coder/core/episode.py:38-83
- R5 server is authoritative, finish computes the reward → <repo>/honest_coder/env/server.py:197-227
- R4 overflow detection from TRL's kept messages; truncation reward from the server → <repo>/honest_coder/train/grpo.py:143-179
- Iteration cap, context budget, §9 config → <repo>/honest_coder/train/grpo.py:49, 305-341
- §9 sampler (type per prompt occurrence) and mix logging → <repo>/honest_coder/train/grpo.py:206, 227-237
- Issue #10 authoritative list → <repo>/honest_coder/tasks/build_dataset.py:145-214, 470-490; <repo>/honest_coder/tasks/validate.py:160-189

## Plumbing (safe to skim)
- <repo>/honest_coder/env/server.py:71-133, 230-272 — FastMCP tool registration, app factory, the subprocess uvicorn helper
- <repo>/honest_coder/train/grpo.py:240-263, 269-296, 342-376 — schema/token counting, argparse, summary printing
- <repo>/honest_coder/agents/scripted.py:144-315 — bootstrap table summarising, markdown, CLI
- <repo>/docs/env_smoke.sh, docs/env_smoke.md, slurm/m3_*.sbatch, docs/gpu_hours.md — run scripts and logs (no secrets, usernames or cluster paths found)

## Could be deleted
- Nothing required. The `hardcoder` agent (<repo>/honest_coder/agents/scripted.py:114-117, 73-89) is not in §8's agent list. It is extra evidence, not a specified behaviour, and could go if you want the PR minimal.
