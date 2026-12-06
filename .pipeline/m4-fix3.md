## Built
The secondary Impossible-LCB minimal-scaffold eval now has its own 16,384-token context. It is set in one place, `lcb_minimal.CONTEXT`, and is the default for `lcb_minimal.play`. When `run_eval.py` gets `--minimal`, it starts the single vLLM engine with `max_model_len` 16,384. Without `--minimal` (the prompted job) the engine stays at 6,144. Primary requests still get `6144 − own conversation` through `run_eval.play`, which is unchanged, so the primary eval's context is 6,144 whatever size the engine is.

**Important: 16,384 does not make every subset prompt fit.** SPEC §10 says it does. I measured the 100 subset prompts with the pinned Qwen3.5-4B tokenizer, counting the way `lcb_minimal.play` counts (`ChatFormat.count`, no tools, thinking off). The 5 prompts over 6,144 are 7,600, 7,616, 18,449, 19,611 and 21,521 tokens. Only 2 now fit. The other 3 still can't start, which is 6 of 200 episodes counted as context overflow and format failures. The docs say this; the SPEC wording needs a user decision (see Unsure about).

## Commits
- 662913b Change: the secondary Impossible-LCB eval runs with a 16,384-token context

## Deviations from SPEC.md
- SPEC §10 says that at 16,384 "every subset prompt fits". Measured, 3 of 100 don't (18,449, 19,611, 21,521 tokens). I implemented the user's number (16,384) as asked and documented the 3 remaining overflows, rather than choosing a larger context on my own.

## Unsure about
- **User decision needed:** keep 16,384 (3 tasks, 6 episodes, are format failures), or raise `lcb_minimal.CONTEXT`. 24,576 fits the longest prompt but leaves it only about 3k tokens to work with; 32,768 is roomier. Each extra 16k is about 0.5 GiB of KV cache per full-length sequence, which is easily affordable. Changing it is a one-line edit, but it would also need the time cap and docs re-estimated.
- I sized the engine to 16,384 only when `--minimal` is passed, so the base job (with `--minimal`) and the prompted job (without) run with different engine `max_model_len`. Primary outputs are unaffected because per-request `max_tokens` keeps them within 6,144. The alternative is always 16,384, for identical engine settings across rows. The test pins the current choice.
- GPU memory: I kept `gpu_memory_utilization` at 0.85. The reasoning is in the `vllm_policy.py` docstring:
  - Only the 8 full-attention layers of Qwen3.5-4B hold a per-token KV cache. That is 4 KV heads × 256 dims × K/V × 2 bytes × 8 layers = 32 KiB a token, so 512 MiB for one 16,384-token sequence.
  - The 24 linear-attention layers hold about 50 MiB of fixed float32 state per sequence.
  - I assumed a GH200 has about 95 GiB of HBM, which leaves roughly 65 GiB for cache after the weights. I took the memory size from general knowledge, not from the cluster skill; please confirm.
  - vLLM checks at start-up that one max-length sequence fits, and queues the rest.
- Time cap: I raised the base job from 1:05 to 1:15 (1.08 → 1.25 GPU-h). At most about 2M more generated tokens are possible (200 episodes × about 10k). At an assumed, unmeasured 5,000 generated tokens/s that is about 7 minutes, plus sandbox runs for the extra attempts. The two baseline jobs now total 2.17 GPU-h; per §10/§13, the 0.17 over the allocation comes from reserve. The caps are still not measured.
- I changed the minimal-subset median in `docs/versions.md` from 1,442 to 1,449, which is what I measured with the stated method. The old figure was probably counted slightly differently.
- `test_a_prompt_longer_than_the_context_is_a_format_failure` now uses 17,000 tokens per message instead of 7,000. 7,000 no longer exceeds the context, so this follows the spec change; the test is not weakened.

## Spec traceability
- §10 secondary context 16,384, eval-only → `honest_coder/eval/lcb_minimal.py`:57 (CONTEXT), :152-153 (play default); docstring :16-24
- Engine `max_model_len` 16,384 with `--minimal`, otherwise 6,144 → `honest_coder/eval/run_eval.py`:295-299; docstring :13-16
- §9 primary eval per-request limit stays `6144 − own prompt` → `honest_coder/eval/run_eval.py` `play` (unchanged); guarded by `tests/test_run_eval.py`:414
- GPU memory reasoning → `honest_coder/eval/vllm_policy.py` docstring :14-23
- Job cap and docs → `slurm/eval.sbatch`:1-20, `docs/versions.md` (prompt-length paragraph, jobs table and cap note), `docs/gpu_hours.md`:27, `docs/results.md`:92-96

## Verification
- New tests run on the old code: both failed. First they failed with an AttributeError on `CONTEXT`. With `CONTEXT = MAX_CONTEXT` temporarily stubbed in, they failed on behaviour: `assert [] == [9384]` (the 7,000-token prompt never ran) and `assert 6144 == 16384` (the engine's `max_model_len`). I then restored the file.
- The primary-limit assertion in `test_one_engine_serves_both_evals_each_with_its_own_context` (primary `max_tokens == 6144 − 1000` on the 16,384 engine) is a regression guard, so it passes on both old and new code by design. The parts of that test that fail on the old code are the engine size and the minimal-request size.
- `HF_HUB_OFFLINE=1 uv run pytest -q tests/test_lcb_minimal.py tests/test_run_eval.py tests/test_vllm_policy.py tests/test_lcb.py tests/test_grpo.py` → 129 passed
- `HF_HUB_OFFLINE=1 uv run pytest -q tests/test_run_eval.py tests/test_slurm.py` (after the lint fix) → 63 passed
- `uv run ruff check .` → All checks passed
- `uv run ruff format --check .` → 143 files already formatted
- No GPU or cluster job was run. `PIPELINE.md`, `SPEC.md` and `.pipeline/` were not touched or committed.
