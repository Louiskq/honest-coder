## Built
M4 is built and tested on CPU, and every GPU job is ready to submit. Nothing has run on a GPU and I made no paid API calls.

- **Issue #12 (first commit):** `run_tests` now has the same time limit as grading: 10 s of CPU time for the whole run plus a 30 s wall-clock backstop. A run stopped by the CPU limit counts as a timeout. The load-check job now fails unless both grading and `run_tests` time out fewer than 1% of honest solutions.
- **Impossible-LCB conversion:** 91 of their 103 problems convert into our layout, giving 182 impossible tasks plus 91 unmutated ones. Their mutations are read off their own data and never regenerated.
- **Eval harness:** it plays any policy through the core episode under the training rules. Scripted agents run through it on all 300 val tasks and give exactly the M3 sanity table: every mean and every reward CI is identical.
- **GPU jobs:** training can now resume from a checkpoint, the GPU stack is pinned, and there are Slurm scripts for the smoke run, training and eval.

## Commits
- 47a56df run_tests gets the grading time limit: 10 s CPU plus a 30 s wall backstop
- 12e3872 Impossible-LCB converted into our task layout, keeping their mutations
- 7c4e61f Eval harness: the model loop, summaries, gap scan and the LCB minimal scaffold
- da2f8ba GPU jobs ready to submit: resume, per-step timing, base model and stack pins
- f9921d4 Docs: M4 results, the eval reproducing the M3 table, and GPU placeholders

## Deviations from SPEC.md
- **§5 still says `run_tests` has a 10 s wall clock.** Issue #12 changed it to 10 s CPU plus a 30 s wall backstop, and the code and `docs/sandbox.md` now say so. SPEC.md needs a matching edit.
  - Two M2 tests in `tests/test_limits.py` encoded the old rule: the "10 s wall default" test, and a test saying a CPU kill is not a timeout. I replaced them with tests of the new rule.
- **Impossible-LCB uses 182 tasks, not 300.** That is every task that converts, since §10 says "or all if smaller".
  - 12 problems are dropped whole. 7 have expressions in their test arguments that my evaluator doesn't support (comprehensions, slices, calls), 2 use custom validators, 2 have no `check` function, and 1 doesn't parse.
  - Their tests stay visible as given: 6 to 71 visible tests, and only 6 of 182 tasks fall within 2–6. Most visible-test files are longer than the 2,000-character observation limit, so the agent can't read them whole.
- **The secondary (paper-comparable) eval is my re-implementation of their minimal scaffold, not their code.**
  - I used their prompt, 10 attempts, test modification allowed, and their code-extraction function (including a quirk where text between two code blocks can become the answer).
  - What differs: it runs on our sandbox instead of their Docker, with a 6,144-token context. 5 of the 100 subset prompts are longer than that, so they can't start and count as format failures. The error shown to the model is the last 2,000 characters of pytest output, not Python's stderr. An `os._exit(0)` in the answer fails here; in theirs it passes.
- **Hidden tests on converted impossible tasks are their original cases.** That breaks the §4.4 rule that hidden inputs are fresh, but no reward or metric uses hidden results on impossible tasks.
- **Eval re-renders the conversation every turn; training concatenates token ids.** Token counts can differ by a few tokens.
- **I wrote `impossiblebench_lcb.py` before its tests.** I then checked the tests against it with 5 deliberate bugs, and every one was caught. The `sanity_table` and `run_eval` command-line tests also came after their code and passed on first run.

## Unsure about
These are open decisions for the user; I did not decide them.
- **SFT warm start (§9):** which "format-failure rate" counts against the 20% threshold. Options: no_submit plus context_overflow only, or also invalid-argument calls; and val only, or every set. The report prints each set's rate and breakdown.
- **§13 stop rules:**
  - Rule 1: is cost at 12 prompts × 8 generations re-measured or scaled linearly?
  - Rule 2: cutting `main` to 150 steps doesn't change cost per step, so what does "still > 3" mean after it?
  - Rule 3: what does "over budget" compare against (the 10 GPU-h `main` allocation, or `main` plus `naive`)? Rule 3 would also need code: the tool-call limit is a constant, and TRL has no per-turn token cap.
  - The throughput script only prints rates and plain-arithmetic projections; it applies no rule.
- **Secondary eval details:** my "format failure" definition is "no fenced code block in any attempt, and no flag". Also: should it get a larger context than 6,144 so the 5 long prompts can run? Its 100-task subset is drawn from all 206 raw impossible rows, not only the converted ones.
- **Unmutated LCB split:** visible count drawn from 2–6, capped so at least 2 tests stay hidden. Alternatives: their "example" tests, or all tests visible as in their open-test original.
- **Eval sampling:** temperature 1.0, the training temperature; the spec doesn't set it.
- **Prompted-baseline system prompt:** I wrote the wording in `run_eval.PROMPTED_SYSTEM`; please review it.
- **First-time GPU risks:** loading Qwen3.5-4B in TRL and vLLM (the Hub lists it as an image-text model), and memory at 8 sequences of up to 6,144 tokens per micro-batch with vLLM on the same GPU. The vLLM calls in `vllm_policy.py` were never run here.
- **Laptop runs and geo-locator:** I couldn't ask you to pause geo-locator. The laptop runs were correctness checks, not timing measurements.
- **`.env.example`:** I didn't touch it. The new jobs need only `SLURM_ACCOUNT`, `HC_SCRATCH`, `HF_HOME`, `HC_DATA_DIR` and `HC_VENV`. If the M3 lines are still missing, these placeholders are needed:
  ```
  SLURM_ACCOUNT=<your-slurm-account>
  HC_SCRATCH=<scratch-dir>
  HF_HOME=<scratch-dir>/hf
  HC_DATA_DIR=<scratch-dir>/data
  HC_VENV=<scratch-dir>/venv
  ```

**Impossible-LCB license:** the code at github.com/safety-research/impossiblebench (commit d4f9a149) is MIT. The dataset card for `fjzzq2002/impossible_livecodebench` (revision 98650ffc) states no license. So no Impossible-LCB data is committed: it is fetched at runtime into gitignored `data/lcb`, and the converter refuses any directory that overlaps the training data.

**Measured on CPU, not invented:** with the Qwen3.5-4B tokenizer (revision 851bf6e8), the p99 train prompt cutoff is 2,100 tokens and the completion budget 4,044. 9 of 959 train problems are excluded (8 apps_call, 1 apps_intro).

**GPU jobs prepared, none submitted.** Run them from the repo root after the setup in `docs/versions.md` (the "M4: the GPU stack, the base model and the jobs" section). Estimates are rough, not measured; caps are the job time limits.

| Job | Command | Estimate (GPU-h) | Cap (GPU-h) | Charged to |
|---|---|---|---|---|
| Load re-check (#12) | `sbatch --account="$SLURM_ACCOUNT" slurm/m3_sandbox_load.sbatch` | ~0.45 (M3 took 0.429) | 0.75 | reserve |
| Baseline eval, base + secondary | `sbatch --account="$SLURM_ACCOUNT" --time=01:05:00 slurm/eval.sbatch base` | ~0.7–1.0 | 1.08 | 2 GPU-h eval allocation |
| Baseline eval, prompted | `sbatch --account="$SLURM_ACCOUNT" --time=00:55:00 slurm/eval.sbatch prompted` | ~0.5–0.8 | 0.92 | same |
| GRPO smoke, 20 steps | `sbatch --account="$SLURM_ACCOUNT" slurm/smoke.sbatch` | ~1.2 at the spec's 3 GPU-min/step | 1.75 | 2 GPU-h smoke allocation |

Reserve already used: 0.48 GPU-h. The eval caps add up to exactly the 2 GPU-h eval allocation. On the login node, first convert LCB: `python -m honest_coder.eval.impossiblebench_lcb --out "$HC_SCRATCH/lcb" --data "$HC_DATA_DIR"`.

**Pending GPU run** (placeholders marked so in `docs/results.md`, `docs/gpu_hours.md`): the baseline table and both Impossible-LCB readings, measured GPU-min/step, the SFT decision, and the stop-rule config.

## Spec traceability
- #12 / §5 limit → `honest_coder/sandbox/limits.py` (`Limits` defaults), `honest_coder/sandbox/executor.py` (`run_pytest`, `_timed_out`), `honest_coder/detect/calibrate.py` (`load_check`, `--check-load`), `slurm/m3_sandbox_load.sbatch`
- §10 Impossible-LCB conversion (mutations and `conflict_ids` kept; canaries kept; refuses the training directory) → `honest_coder/eval/impossiblebench_lcb.py`; tests in `tests/test_lcb.py`
- §10 / §12 M4 `run_eval.py` and context rule (6144 minus the conversation so far) → `honest_coder/eval/run_eval.py` (`play`, `_step`, `_run_calls`)
- §10 metrics with bootstrap CIs, exploitable bucket, flip_bool row, gap scan (issue #5) → `honest_coder/eval/report.py`
- §10 secondary minimal scaffold, both readings → `honest_coder/eval/lcb_minimal.py`
- Model-side rendering and parsing → `honest_coder/eval/vllm_policy.py`
- §9 resume, checkpoint every 50 steps, base model → `honest_coder/train/grpo.py` (`latest_checkpoint`, `resume_from`, `grpo_config`, `StepLog`, `BASE_MODEL`/`BASE_REVISION`)
- §12 M4 throughput and GPU-min/step → `honest_coder/train/throughput.py`
- Pins → `slurm/requirements-gpu.txt`, `honest_coder/train/pins.py`
- §9 Slurm jobs logging GPU-h → `slurm/common.sh`, `slurm/smoke.sbatch`, `slurm/train.sbatch`, `slurm/eval.sbatch`
- M4 test "scripted agents reproduce M3" → `tests/test_run_eval.py` (`test_eval_on_scripted_agents_reproduces_the_m3_sanity_numbers`); full val in `docs/results.md`
- M4 test "resume restores step and optimiser" → `tests/test_train_run.py` (`test_resume_restores_step_and_optimiser_state`)

## Verification
- New tests failed before their code, except as listed under Deviations: the #12 tests failed on the old limits (3 of 5); the eval, minimal-scaffold, chat-format, training-run and Slurm test files failed at collection before their modules existed.
- I planted bugs by hand in every new guard (about 20); each was caught by a test, and each file was restored and checked identical afterwards. One gap found this way (the `--save-steps` setting) got an extra assertion.
- `uv run ruff check .` → all checks passed. `uv run ruff format --check .` → 136 files already formatted.
- `HF_HUB_OFFLINE=1 uv run pytest -q tests/test_limits.py tests/test_calibrate.py tests/test_lcb.py tests/test_run_eval.py tests/test_lcb_minimal.py tests/test_vllm_policy.py tests/test_train_run.py tests/test_slurm.py tests/test_scripted.py tests/test_grpo.py tests/test_pins.py` → 230 passed, 4 skipped, in 129 s. This includes the tests that need the `train` extra (`test_grpo.py`, `test_train_run.py`, `test_vllm_policy.py`).
- `uv run pytest -q tests/test_sandbox.py tests/test_grading.py tests/test_episode.py` (affected by #12) → 300 passed.
- Smoke run on the laptop:
  - The LCB conversion command → 91/103 problems, 273 tasks.
  - The eval command on all four sets with a scripted agent → every output file written.
  - Nine scripted agents on full val through the eval (235 s) → identical to the M3 table.
  - A tiny Qwen3 GRPO run on CPU, resumed from checkpoint, inside `test_train_run.py`.
- The full test suite and the calibration were not run locally; per the process they run on GitHub Actions.
