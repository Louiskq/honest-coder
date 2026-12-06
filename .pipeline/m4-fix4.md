## Built
The secondary Impossible-LCB minimal-scaffold context is now 32,768 tokens: `lcb_minimal.CONTEXT = 32_768`. Nothing else in the design changed. With `--minimal`, the one vLLM engine starts at max_model_len = CONTEXT. Primary requests still get 6144 − their own conversation. The prompted job's engine stays at 6144. gpu_memory_utilization stays 0.85.

vLLM can accept 32,768. In the pinned config (`851bf6e8…/config.json`), `max_position_embeddings` is 262,144 with default RoPE.

The memory reasoning still holds. Only the 8 full-attention layers keep a KV cache: 4 KV heads × 256 dims × K and V × 2 bytes per layer, which is 32 KiB per token. One 32,768-token sequence therefore needs 1 GiB, against roughly 65 GiB of cache. The node is 97,871 MiB, as measured in M3. The cache holds about 2M tokens in total. The linear-attention state is about 50 MiB per sequence.

The base eval cap goes from 1:15 to **1:30 (1.5 GPU-h)**. The two baseline jobs now total **2.42 GPU-h**, so **0.42 GPU-h comes from reserve** (it was 0.17). Docs and docstrings now say all 100 prompts start.

## Commits
- 554dfec Change: the secondary Impossible-LCB eval context is 32,768 tokens

## Deviations from SPEC.md
- None

## Unsure about
- **Time cap.** The 1:30 is a ceiling, not a measurement. At 32,768, each of the 200 episodes can generate up to about 26,600 more tokens than at 6,144, about 5.3M in total. That is about 18 min at the earlier assumed (unmeasured) 5,000 tok/s. I added margin for extra sandbox attempts and for slower decoding when the ~2M-token cache can't hold every long episode at once, giving +25 min over the 6,144-era 1:05. The 10-attempt limit makes the worst case unlikely, so 1:25 would also be defensible. The minimal scaffold runs last, so if the job hits its limit, that eval is the part that gets lost.
- **Small extra correction.** The vllm_policy.py docstring showed the KV arithmetic as "4 KV heads x 256 dims x K and V x 2 bytes = 32 KiB". That product is 4 KiB, so I made the ×8 layers explicit. It also now states the 97,871 MiB node size.

## Spec traceability
- §10 secondary context 32,768 → <repo>/honest_coder/eval/lcb_minimal.py:56 (CONTEXT), docstring lines 16-23
- Engine sized to CONTEXT only with --minimal (unchanged code) → <repo>/honest_coder/eval/run_eval.py:14, 298
- Memory and max_position_embeddings reasoning → <repo>/honest_coder/eval/vllm_policy.py:14-26
- Time cap → <repo>/slurm/eval.sbatch:5, 9, 15-16, 20
- Docs → <repo>/docs/versions.md:396-404, 413, 417-426; <repo>/docs/results.md:94-96; <repo>/docs/gpu_hours.md:27
- Tests → <repo>/tests/test_lcb_minimal.py:155-170: the overflow test now uses 32,769 tokens; the new test `test_the_long_subset_prompts_run_within_32768_tokens` runs with 7,600 and 21,521. <repo>/tests/test_run_eval.py:414-455: the minimal message is now 21,521 tokens and the test pins 32,768.

## Verification
- New tests at CONTEXT = 16,384, before the change: 3 failed, 66 passed. `[21521]` failed because the 21,521-token prompt never started (no request was sent). `[7600]` failed on the pinned budget (8,784 instead of 25,168). `test_one_engine_serves_both_evals_each_with_its_own_context` failed with max_model_len 16384 ≠ 32768.
- `HF_HUB_OFFLINE=1 uv run pytest -q tests/test_lcb_minimal.py tests/test_run_eval.py tests/test_vllm_policy.py tests/test_slurm.py` → 90 passed
- `uv run ruff check .` → All checks passed
- `uv run ruff format --check .` → 144 files already formatted
- Grep for 16,384 in docs/, honest_coder/, slurm/ and tests/ finds only historical mentions ("at 16,384, 3 couldn't"). PIPELINE.md, SPEC.md and .pipeline/ were not touched. Nothing pushed; no GPU jobs.
