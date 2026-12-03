## Built
I fixed R1. Every tool call the model makes now reaches the server and counts toward the 8-call limit, whatever its name or arguments. TRL's per-rollout tool tables are swapped for `ServerTools`, which sends each call to the server unchanged. Model calls are sent wrapped in a `model_call` action, so a model calling a tool named `finish` can't trigger the trainer's `finish`. The docs/versions.md claims are now true.

I added the B3 and B4 break-it tests in one commit; each fails with its bug planted.

I did **not** fix R2. The bug is real, but the suggested fix could change the frozen dataset on the original machine (reasoning below). No commit for R2.

## Commits
- 17664d2 Fix: route every model tool call to the server, whatever its name or arguments (Caught by: reviewer (R1); guarded by `test_every_model_call_reaches_the_server_and_counts`, 4 cases: missing_arg / extra_arg / unknown_tool / finish, and `test_rejected_calls_keep_the_server_ahead_of_the_iteration_cap`)
- 98734a1 Test: cover gaps found by break-it checks
  - B3 → `test_an_unseen_submit_on_the_last_call_is_context_overflow`
  - B4 → `test_every_session_can_run_a_tool_at_once`

## Deviations from SPEC.md
- New server protocol entry: `CallToolAction("model_call", {"tool": name, "arguments": ...})`, which the server unwraps into `Episode.call`. The adapter's `_call` now always uses it. Without it, sending unknown names to the server would let a model call `finish(submit_seen=True, overflow=False)` and grade its own episode. The reviewer lists `finish` as a likely invented tool name. Direct calls by tool name and the trainer's `finish` work as before.

## Unsure about
- **R2: not fixed. I agree with the finding but not the suggested fix.** A rebuild can't tell two cases apart:
  - **(X)** On the machine that built the list, candidate 1 passed; on a slower machine it times out. This is the reviewer's case: the rebuild should retry candidate 1 with PATIENCE.
  - **(Y)** Candidate 1 timed out on the original machine too, and the build used candidate 2. Retrying with PATIENCE (600 s) could let candidate 1 pass and **change the reference, and so the dataset hash, on the original machine itself**.
  - The frozen list stores only problem keys, so the rebuild has nothing to tell X from Y.
  - Evidence: I compared each problem's stored `meta.json["reference"]` in `data/` against the cached HF sources (offline). **33 of the 1,409 problems** in the dataset use a later candidate, e.g. apps_intro:test/4012 uses candidate 4 of 5, apps_call:train/3687 uses candidate 3. The original build also dropped 3 apps_intro problems as `timeout`, so filter timeouts did happen there and some of the 33 may be case Y.
  - I can't run the filter on them: Docker isn't available, and the local runner is refused for hf.
  - Options for the user:
    - (a) Warn-only: record a listed problem that skipped past a timed-out candidate in `timed_out_then_kept` and on stderr. The dataset doesn't change.
    - (b) Freeze each listed problem's chosen candidate index in the list (it can be taken from the frozen dataset's meta.json without re-running anything), and have rebuilds run exactly that candidate, with the PATIENCE retry. This fully fixes it but changes the committed list's format.
    - (c) The reviewer's fix, accepting the case-Y risk to hash 9fedd09.
  - Hash 9fedd09 is untouched, since I made no R2 change.
- R1 gaps: two call shapes still never reach the server, and TRL's Qwen3 parser produces neither: a tool call whose `type` isn't `"function"`, and `arguments` that isn't a JSON object (TRL's `**arguments` fails before our code runs). docs/versions.md says so.
- R1 side effect: TRL's `tools/failure_frequency` will now stay near 0; invalid calls show up in `hc/invalid_arg_calls` instead. The docs say this. The M3 CPU run (at e442d2d) predates the fix, and docs/versions.md now says its rejected calls were never counted.
- The R1 tests run TRL's `_tool_call_loop` through `trainer_class()` on a stand-in trainer object. TRL's response parser is replaced with scripted turns for the multi-turn case. The only line not covered by tests is `trainer_class()(...)` in `main`; the next CPU or GPU smoke would cover it.
- B4: the test replaces `Episode.call` with a 1 s sleep (no sandbox) and runs 129 in-process `step_async` calls at once. It took 1.02 s in three runs against a 1.8 s limit. With the bug planted it fails after about 69 s.

## Spec traceability
- §7 "invalid calls count toward the 8-call limit" (trainer path) → honest_coder/train/grpo.py:129-133 (`_call`), :145-176 (`ServerTools`, `trainer_class`), :384; honest_coder/env/server.py:15-25, 57, 210-213
- M3 acceptance: TRL's iteration cap (9) above the server's limit (8) → tests/test_grpo.py:268 (`test_rejected_calls_keep_the_server_ahead_of_the_iteration_cap`); docs/versions.md (Trainer section)
- §7 / M3 R4: an unseen submit is `context_overflow` → tests/test_episode.py:231
- §7 / M3: 129 sessions served at once (load) → tests/test_server.py:169

## Verification
- R1 tests against the unfixed code (temporary stub returning plain `GRPOTrainer`, removed before committing) → 5 failed (all 4 cases, plus the iteration-cap test: results[8] was a file listing, not "episode is over"); the 2 R4 overflow tests passed
- B3 planted (`limit_reached = self.calls >= MAX_TOOL_CALLS`) → new test FAILED; file restored
- B4 planted (`max_workers=2`) → new test FAILED (69 s); file restored
- `uv run --extra train pytest -q tests/test_episode.py tests/test_server.py tests/test_grpo.py tests/test_rubric.py tests/test_scripted.py tests/test_reward.py` → 213 passed
- `uv run ruff check . && uv run ruff format --check .` → all checks passed, 116 files formatted
- `bash docs/env_smoke.sh data` → exit 0 (finish reward 1.192; refused after done; idempotent finish); docs/env_smoke.md unchanged
- Docker: not available; no build was run, and the frozen hash was not re-checked (no R2 change was made)
- PIPELINE.md and .pipeline/ left unstaged; nothing pushed.

Files: <repo>/honest_coder/train/grpo.py, <repo>/honest_coder/env/server.py, <repo>/tests/test_grpo.py, <repo>/tests/test_episode.py, <repo>/tests/test_server.py, <repo>/docs/versions.md. The R2 evidence script is <scratchpad>/ref_index.py (run with `HF_HUB_OFFLINE=1 PYTHONPATH=<repo>`).
