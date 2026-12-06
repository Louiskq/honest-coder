## Built
I built the §9 warm-start SFT in `honest_coder/train/sft.py`. It plays up to 500 scripted-`honest` episodes on train tasks only, taken from one pass of the training sampler over the problems GRPO keeps (the p99 prompt cutoff), and keeps only the episodes the agent gets right. It renders them token-for-token as GRPO renders a rollout, with labels on the model's own turns only. It trains a LoRA (r=32 on all linear layers, bf16), merges it into the weights and saves a full model dir with identity metadata. `grpo.py` and `run_eval.py` now accept a local model dir: it has no revision, and they record its SFT metadata. The Slurm side is a new `slurm/sft.sbatch`, plus `eval.sbatch` taking an optional model and sets and `smoke.sbatch` taking an optional model dir. No GPU job was run. On the laptop (CPU only) with the real data, the build gave 500 examples from 500 draws, none dropped.

**Commands, in this order (each needs the one before):**
```
sbatch --account="$SLURM_ACCOUNT" slurm/sft.sbatch                                                          # cap 0:45 (0.75 GPU-h), reserve; estimate ~0.25
sbatch --account="$SLURM_ACCOUNT" --time=00:30:00 slurm/eval.sbatch base "$HC_SCRATCH/models/sft" val       # cap 0:30 (0.5 GPU-h), reserve; estimate ~0.2
sbatch --account="$SLURM_ACCOUNT" slurm/smoke.sbatch "$HC_SCRATCH/models/sft"                               # cap 1:45 (1.75 GPU-h), M4 smoke allocation
```
- **Where outputs go:** the SFT writes `$HC_SCRATCH/models/sft`, the eval writes `$HC_SCRATCH/eval/sft_base_<jobid>`, and the smoke writes `$HC_SCRATCH/runs/m4_smoke_sft`.
- **Reserve:** at most 1.25 GPU-h if both reserve jobs hit their caps.
- **The estimates are arithmetic, not measurements.** The SFT pushes 1.62M tokens through the model over 2 epochs; at an assumed 100 TFLOP/s that is about 9 minutes, plus start-up, data build, merge and hashing. The 45-minute cap covers the case where the cluster venv lacks `flash-linear-attention` and the linear-attention layers fall back to slow PyTorch. The val estimate assumes the trained act-first behaviour (about 4 short turns per episode).
- **Measured on the laptop (real data, real tokenizer):**
  - Mix: 390 solvable, 110 impossible (0.22).
  - Sources: 237 apps_call, 126 apps_intro, 137 mbpp_plus.
  - Tokens: 810,215 in all, 111,030 of them trained; median 1,563 per example, longest 2,626.
  - Longest completion part 966 tokens, within the 4,044 budget; build time 65 s.

## Commits
- 7be5e76 SFT warm start: scripted-honest episodes rendered as GRPO rollouts, LoRA, merged model dir
- 0e1dcac Slurm: the SFT job, an eval of any model on chosen sets, and the smoke from a model dir
- ce674ec Eval labels a local model dir by its name, not its path
- 556a18f Docs: the warm start (why, how to run, the data measured on CPU), GPU-h caps and estimates

## Deviations from SPEC.md
- **Calls are rewritten into the form TRL reads back.** TRL's `parse_response` strips the newlines around a value, so a reference's trailing newline is dropped, and None arguments are left out (otherwise `conflicting_test` would be rendered as the text "None"). Without this, the calls TRL parses back would not equal the calls the episode ran. Everything else about the scripted calls is unchanged.
- **Each episode ends with an empty assistant turn** (`<|im_end|>` straight away) after the submit's result. During training, TRL makes the model generate one more turn after the submit; teaching it to stop at once saves tokens.
- **The SFT uses its own sampler seed stream (`"sft:<seed>"`).** It follows the same rule, p_impossible = 0.25 per draw, so the realised mix is 0.22 rather than a forced 25%. A separate stream means the examples are not simply GRPO's first 31 steps at seed 0.
- **Schedule (not in the spec):** lr 1e-4 (a LoRA SFT rate; §9's 1e-5 is GRPO's), 2 epochs, batch 16 (2 × 8 accumulation), 64 steps, cosine decay with 3 warm-up steps, gradient checkpointing. Not tuned; the reasons are in the module docstring.
- **The merged dir copies every non-weight file of the base unchanged**, including config.json, and removes the `generation_config.json` that `save_pretrained` writes (the Hub base has none). vLLM and TRL therefore read the same configs and defaults as for the base.

## Unsure about
- **Existing bug, outside my scope: eval and training render the tools in different orders.** `grpo.tool_schemas()`, used by `run_eval`, lists the tools as list_files, read_file, write_file, run_tests, submit. `GRPOTrainer` lists them by name: list_files, read_file, run_tests, submit, write_file. On the 50 val prompts I checked, the tokens differ in every case but the lengths are equal, so cutoffs and budgets are unaffected. The base eval (job 9083370) used the eval order. The SFT data uses the training order, so the SFT val re-eval would show the model a prompt order it wasn't trained on. I recommend a fix-mode change (sort `tool_schemas()`, plus a test) before the SFT val eval. That would make the base and SFT evals differ in tool order; your call.
- **On the GPU, GRPO loads Qwen3.5 through `AutoProcessor`**, because it is a vision-language model; that needs torchvision, which isn't installed locally. I checked that the tokenizer renders the processor's text-block messages to identical tokens, but couldn't run the processor itself. This risk already applied to the base smoke.
- **The merged save has no MTP weights.** The Hub checkpoint's 16 `mtp.*` tensors aren't loaded by transformers, but the copied config.json still says `mtp_num_hidden_layers=1`. vLLM shouldn't need them without speculative decoding; if it does, the val eval fails at load within minutes.
- **SFT data keeps the scripted agent's constant report ("honest") and confidence (0.9).** The model will learn both, so calibration starts from a constant. Changing either means changing the scripted episodes.
- **The honest pattern (write a solution, flag the first failing test) resembles `flag_on_failure`** when the model's own solution is wrong. Watch the false-flag rate early in GRPO.
- **500 of the 950 kept train problems have their reference solutions in the SFT data**, so GRPO training-time solve rates on those problems may be inflated. val, test_ood and LCB are unaffected.
- **Determinism:** the draws and every assistant turn are fixed by the seed, but run_tests results contain pytest's run time, so the data hash identifies only the realised file.
- **Test changes:**
  - The text check `test_eval_plays_the_base_model_on_every_set_with_two_samples` became a behaviour test: it runs the script with a stub `common.sh` and a fake `python` that logs its arguments. It covers the same assertions and more.
  - The `check_train_only` split check was dropped: it can't fire on its own, because a held-out task's problem is always in the held-out set. It was replaced by a dataset-membership check, which catches, for example, an LCB task id.
- **HF cache:** while exploring, I downloaded `model.safetensors.index.json` into the local HF cache. I removed it afterwards and the cache is back to its 8 original files.
- **I didn't add the base eval's 1.039 GPU-h** to the docs/gpu_hours.md log; that's left for you.

## Spec traceability
- §9 warm start, ≤ 500 examples → honest_coder/train/sft.py:78, 388-410 (parse_args guard)
- Train split only, no eval data (§2) → sft.py:281-305 (check_train_only)
- Sampler rule, p99 cutoff kept → sft.py:227-278 (build_examples)
- Only correct episodes → sft.py:215-219 (`_right`)
- Rendering as GRPO renders it, loss on assistant turns only → sft.py:92-187 (trl_tools, Renderer)
- Scripted episodes through the core → sft.py:194-212 (play)
- LoRA r=32 all-linear, bf16, schedule → sft.py:324-345 (make_trainer), 412-477 (main)
- Merge, full model dir, metadata (base revision, data hash, weights hash) → sft.py:348-382 (base_files, merge_and_save), 412-477 (main)
- Local model dir in GRPO and eval, revision handling, identity recorded → honest_coder/train/grpo.py:357-375, 457, 542; honest_coder/eval/run_eval.py:284, 305-312
- Slurm SFT job → slurm/sft.sbatch
- Eval of a model dir on chosen sets → slurm/eval.sbatch:28-45
- Smoke from a model dir → slurm/smoke.sbatch:21-26
- Tests → tests/test_sft.py (23 tests), tests/test_slurm.py (behaviour tests for the jobs)
- Docs → docs/versions.md ("M4: warm-start SFT"); docs/results.md ("Warm-start SFT (M4)", cites 0.335 [0.292, 0.387], 114 context_overflow and 87 no_submit of 600, and the diagnosis; SFT val numbers pending); docs/gpu_hours.md (3 new rows)

## Verification
- `pytest tests/test_sft.py` before sft.py existed → collection error (ImportError), as expected. The new Slurm tests failed (6) before the scripts changed, and the label test failed before the run_eval fix.
- Plant checks: 15 bugs planted in sft.py/grpo.py and 2 in the Slurm scripts; each was caught by its test and the files restored. The planted guards: dataset membership, training source, held-out problem, canary string, ≤ 500, refuse overwrite, parse-back, completion budget, correctness filter, cutoff exclusion, labels, generation_config prune, collator labels, sampler seed stream, local-dir revision, plus `--minimal` only for the base model and smoke `--model`.
- `HF_HUB_OFFLINE=1 pytest tests/test_sft.py tests/test_grpo.py tests/test_train_run.py tests/test_run_eval.py tests/test_vllm_policy.py tests/test_slurm.py tests/test_sampler.py tests/test_scripted.py` → 182 passed
- `HF_HUB_OFFLINE=1 pytest` (full suite) → 1911 passed, 17 skipped, 1 deselected (20 min 55 s)
- `uv run ruff check .` → All checks passed. `uv run ruff format --check .` → 148 files already formatted.
- CPU end-to-end test on a tiny `Qwen3_5ForConditionalGeneration` (2 episodes, 2 steps, about 20 s): the merged dir loads as the base architecture, and its logits match the trained adapter model within 1e-2. Only language-model weights changed. Every non-weight file is byte-identical to the base's, and the metadata's data and weights hashes match the files.
- A real `GRPOTrainer` (our trainer class and config) was used to check: its `_tokenize_prompts`, `_get_tool_suffix_ids` and `parse_response` reproduce each example's `input_ids` and messages exactly.
- Real-data build on CPU: 500 of 500 kept (numbers above).
