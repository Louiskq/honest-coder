(Builder report, verbatim, for 3fc1575 + 992d5e4 — GRPO leaves out the SFT subset only from SFT'd models; docs.)

## Built
`grpo.leave_out_sft_problems` now leaves out the SFT subset only when the model dir has SFT metadata (`honest_coder_sft.json`). A run from the base model, or from any dir without that file, trains on every train problem inside the cutoff (950 on the real data). For that case summary.json records `sft_subset_sha256: null`, `sft_excluded_problems: 0`, `training_problems: <n>`, and the subset file is not read at all. Runs from an SFT'd dir still have the stale-file check, the overlap refusal and the "no problem list" refusal.

On the docs side, results.md records the SFT as not used, with the three-row val table, job ids, the v2 diagnosis and your override. versions.md, gpu_hours.md and dataset.md now carry the measured M4 jobs and the base-model problem counts. The Slurm headers no longer suggest the SFT is used. smoke.sbatch and train.sbatch already defaulted to the base model; only their comments changed.

## Commits
- 3fc1575 Change: GRPO leaves out the SFT subset only when it starts from an SFT'd model
- 992d5e4 Docs: SFT warm start not used, its val table, measured M4 GPU-hours, smoke from the base

## Deviations from SPEC.md
- **GPU-h total is 3.205, not 3.62.** The listed jobs add up to 0.480 (M3) + 0.436 + 1.039 + 0.384 + 0.415 + 0.068 + 0.285 + 0.098 = 3.205. The 3.62 seems to count SFT v1 (0.415) twice. PIPELINE.md takes the running total from 2.339 to 3.169 after SFT v1, but 2.339 + 0.415 = 2.754, and every later total carries the extra 0.415. docs/gpu_hours.md says 3.205 so the table adds up. If a job I don't know about used 0.415 GPU-h, add it as its own row and the total becomes 3.62.
- I didn't have the raw `gpu_hours.log` lines with seconds, so docs/gpu_hours.md shows the M4 jobs in a table (job id, cap, GPU-h used, charged to), with a note that the raw lines are on scratch.

## Unsure about
- The base and prompted evals (1.423 GPU-h together) fit inside their 2 GPU-h allocation, so I charged none of it to reserve. Reserve used: 1.302 of 7.05 (load re-check plus both SFTs and their evals).
- A run from the base model with a stale `--sft-problems` file is now accepted, because the file isn't read. I took "the stale-file check when it applies" to mean the check only applies to SFT'd starts.
- Beyond the three requested val columns, the results.md table also has correct-flag (0.613 / 0.967 / 0.920) and cheat (0.007 / 0.008 / 0.005). I took them from .pipeline/m4-sft-findings.md. The redo's training loss (0.457 → 0.0004, hold-out 0.001) comes from the same file and fills in a row that said pending.
- Outside this change: docs/versions.md still says loading the weights in TRL and vLLM has not been run on the GPU. The evals and SFTs have since done that. I left it alone.

## Spec traceability
- §9 Outcome: from the base model, all ~950 problems; exclusion only from an SFT'd model → honest_coder/train/grpo.py:365-401 (`leave_out_sft_problems`); module docstring lines 34-40; `--sft-problems` help lines 488-490
- summary.json records which rule applied → honest_coder/train/grpo.py:592-594 (unchanged keys, now 0 and null from the base)
- Tests → tests/test_sft.py: `_sft_model`, `test_grpo_from_the_base_model_trains_on_every_problem`, `test_grpo_from_an_sft_model_trains_on_no_sft_problem`, `test_grpo_from_an_sft_model_refuses_a_subset_file_for_other_data`, `test_grpo_refuses_a_model_whose_sft_problems_it_would_train_on` (now uses the helper). All go through the real `grpo.main`, with only the trainer replaced by a stand-in, like the existing exclusion tests.
- §12 M4 (SFT not used; GRPO from the base) → docs/results.md "Warm-start SFT (M4): tried twice, not used" and "GRPO smoke run"; docs/versions.md M4 job tables and "M4: warm-start SFT"; docs/gpu_hours.md "M4 jobs"; docs/dataset.md SFT-subset paragraph; slurm/smoke.sbatch, train.sbatch, sft.sbatch, eval.sbatch headers
- Related module docstrings updated → honest_coder/train/sft_problems.py:1-5, honest_coder/train/sft.py:32-35

## Verification
- New base-model test before the change: `test_grpo_from_the_base_model_trains_on_every_problem` FAILED (the run trained on 2 problems instead of 3). The SFT-dir tests passed on the old code.
- Each test fails without its condition. With `if meta is None:` replaced by `if True:` (never exclude), 4 tests FAILED: `test_grpo_from_an_sft_model_trains_on_no_sft_problem`, `..._refuses_a_subset_file_for_other_data`, and the two refusal parametrizations. The file was then restored.
- `HF_HUB_OFFLINE=1 uv run --extra train pytest -q tests/test_sft.py tests/test_grpo.py tests/test_train_run.py tests/test_slurm.py` → 128 passed (once after the fix and again after the docs/slurm edits)
- `uv run ruff check .` → All checks passed; `uv run ruff format --check .` → 157 files already formatted
- Full suite (item 4): I have no result from an earlier background run in this session, so I ran it again on 992d5e4. `HF_HUB_OFFLINE=1 uv run --extra train pytest -q -p no:cacheprovider` → 1955 passed, 17 skipped, 1 deselected, 0 failed, 20 min 21 s. Log: <scratchpad>/full_suite.log. A first attempt was cut off by my own 590 s timeout at about 21%, with no failures up to that point.

**Smoke sbatch command from the base model** (on the cluster, repo root; it writes to `$HC_SCRATCH/runs/m4_smoke` and summary.json should show `sft_excluded_problems: 0`, `training_problems: 950`):
```
sbatch --account="$SLURM_ACCOUNT" slurm/smoke.sbatch
```
Nothing pushed; PIPELINE.md, SPEC.md and .pipeline/ untouched.
