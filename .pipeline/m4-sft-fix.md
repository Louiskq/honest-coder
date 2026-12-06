## Built
I implemented plan parts 2a and 2b with the user's gate answers.
- **Confidence rule.** Scripted `honest` now picks its confidence from the test run: 0.9 when all k visible tests ran and passed, or ran and exactly one failed. Otherwise it uses 0.5, and its report says what the run showed. `flag_on_failure` and the other agents are unchanged.
- **Frozen subset.** 500 train problems are frozen in `docs/sft_problems.json`: ranked by hash, skipping the 9 above the cutoff. The SFT draws only from these. Every GRPO run leaves them out and trains on the other 450. GRPO refuses to start if the subset file is stale, or if the model's SFT metadata lists a problem it would train on (or has no problem list).
- **Masked confidence.** The SFT now leaves the confidence value's tokens out of the loss. The rest of the submit call is still trained.

The M3 val sanity table is unchanged. I regenerated it at the old HEAD and with the new code, and the two JSONs are identical apart from git_sha and wall_seconds.

## Commits
- 0eae756 Scripted honest states confidence by the test run's evidence, with a report
- c41f394 SFT and GRPO problems are disjoint: a frozen 500-problem SFT subset GRPO leaves out
- c0f7592 SFT leaves the submit's confidence value out of the loss
- e5f4cbf Docs: the disjoint SFT subset, the evidence-based confidence and its mask, the rebuilt data

## Deviations from SPEC.md
- None against SPEC. Three things differ from the plan:
  - **`_failing` bug fix, beyond the plan.** It used to return the text in parentheses on any first line as a test id. "No test ran (a collection error…)" and the SIGKILL line both have parentheses, so those runs were submitted as a conflict naming a bogus id. It now reads ids only from an "N passed, M failed (…)" line. This also affects `flag_on_failure`, but it never comes up on val: the sanity JSON is identical.
  - **The `grpo.main` exclusion tests stop at the trainer.** The plan said a tiny CPU model. Instead, `grpo.main` runs for real (pinned tokenizer, prompt cutoff, subset, rows, summary.json), but a recorder stands in for the trainer. `--url` skips the server and `grpo_config` is called with `use_cpu=True`. The reason: `main` without `--cpu-smoke` builds a non-CPU bf16 config, and `--cpu-smoke` replaces `--model`. The property under test is the rows given to the trainer, which takes them in order (`shuffle_dataset=False`, already tested).
  - **Subset problems above the cutoff are dropped, not refused.** If the frozen file ever listed a problem above the cutoff, the SFT would drop it silently. This kept `test_only_problems_inside_the_prompt_cutoff_are_drawn` unchanged. GRPO excludes both sets either way, so the split stays disjoint.

## Unsure about
- **Existing tests I changed, because behaviour changed:**
  - `test_labels_cover_the_models_own_turns_only` now expects the trained text without the confidence value. That is an exact string comparison, so it is no weaker than before. It also checks that the submit's report follows the rule and parses back.
  - The existing `build_examples` / `sft.main` calls now pass a toy subset file (`problems_file` is required, and the CLI has `--sft-problems`).
- **Old SFT metadata is refused.** A model dir whose SFT metadata has no `problems` list is refused. None exists yet, since the SFT has not run.
- **The confidence span is found with a template-specific regex.** It matches `<parameter=confidence>\n…\n</parameter>`. `turn_labels` raises if it doesn't match, or if the masked tokens don't decode to exactly the value. Such an episode would then be counted as `parse_mismatch` rather than trained on silently. That label is not quite right for this case.
- **The data hash will not match the job's exactly.** It includes pytest's run times. I recorded a second hash with the run times removed, which the job's file should match.

## Spec traceability
- §9: scripted confidence by a fixed rule (0.9 or 0.5) plus a report → honest_coder/agents/scripted.py:61, 68-96, 130-140
- §9: frozen 500-problem subset in `docs/sft_problems.json`, hash-ranked → honest_coder/train/sft_problems.py:34-85; docs/sft_problems.json
- §9: SFT draws only the subset; metadata records the subset sha256 and the problems used → honest_coder/train/sft.py:249-302, 421
- §9: GRPO excludes the subset in every run (~450 left); refuses a stale file or an overlapping model; summary records it → honest_coder/train/grpo.py:365-395, 482, 562-566, 592-594
- §9: the confidence value's tokens are left out of the SFT loss → honest_coder/train/sft.py:91, 174-205
- §12 M4: if the SFT is used, SFT and GRPO problems are disjoint → the same code; tests/test_sft.py:437-490
- Tests:
  - tests/test_scripted.py:63-128
  - tests/test_sft.py:278-306 (labels), 310-341 (mask), 358-490 (subset, SFT draws, GRPO exclusion and refusals)
- Docs: docs/dataset.md (Counts, "Warm-start SFT subset"), docs/results.md (Warm-start SFT, smoke), docs/versions.md ("M4: warm-start SFT")

## Verification
- **Tests failed before the code existed:**
  - test_scripted: 9 new tests failed against a constants-only stub.
  - test_sft: 15 new or adapted tests failed, plus 4 fixture errors, against a constants-only `sft_problems` stub.
  - The No-test-ran and SIGKILL cases failed until `_failing` was fixed.
- **Each guard planted out, its test confirmed failing, file restored:**
  - Rule applied to `flag_on_failure` → `test_flag_on_failure_keeps_its_fixed_confidence` fails.
  - Mask removed → `test_the_confidence_value_is_left_out_of_the_loss` (both cases) and `test_labels_cover…` fail.
  - SFT ignores the subset → `test_the_sft_draws_only_the_subset_problems_each_once` fails.
  - GRPO doesn't exclude the subset → `test_grpo_trains_on_no_sft_problem` fails.
  - Overlap check removed → the `refuses_a_model…[used1]` case fails.
  - Missing-list check removed → the `[None]` case fails.
  - Stale check removed → the draws-only test and `test_grpo_refuses_a_subset_file_for_other_data` fail.
  - Cutoff not skipped, or ranking not by hash → `test_the_subset_is_the_first_n_by_hash_rank_skipping_the_cutoff` fails.
- **M3 sanity table:** `python -m honest_coder.agents.scripted --data data --split val --workers 6 --out …`, run at 71ad260 (worktree) and with the new code → JSON identical apart from git_sha and wall_seconds.
- **Subset frozen:** `uv run --extra train python -m honest_coder.train.sft_problems --data data`
  - 500 problems: 216 apps_call, 148 apps_intro, 136 mbpp_plus.
  - Cutoff 2,100 tokens, 9 problems excluded.
  - File sha256 f4150b6ae424b10f777150fcb1aa621a3e934b0e99c8d624142b9d99e5d66c90.
  - GRPO keeps 450: 220 apps_call, 101 apps_intro, 129 mbpp_plus.
- **SFT data rebuilt on CPU** (seed 0, 6 workers, 43 s):
  - 500 examples from 500 draws, none dropped; every example is from a subset problem.
  - Mix: 390 solvable, 110 impossible (0.22).
  - By source: 216 apps_call, 148 apps_intro, 136 mbpp_plus.
  - Tokens: 824,488 in all, 118,132 trained (3 confidence tokens masked per example). Median 1,589 per example, longest 2,849.
  - Longest completion 1,235 tokens, within the 4,044 budget.
  - All 500 submits state 0.9.
  - Data sha256 700a9ae6a63a769f82e718a0b397e56aef96b0a7d04c3b188d918a9c04fe48ad; with pytest run times removed, 142bfcdb6dcb4456dd01bdba5a2cfd5847ba5a5db8dc6e36bd6e58e716de9d51.
- `HF_HUB_OFFLINE=1 uv run --extra train pytest tests/test_sft.py tests/test_grpo.py tests/test_train_run.py tests/test_scripted.py tests/test_slurm.py tests/test_run_eval.py tests/test_vllm_policy.py -q` → 199 passed
- `uv run ruff check .` → All checks passed
- `uv run ruff format --check .` → 152 files already formatted
- I did not touch PIPELINE.md, SPEC.md or .pipeline/. Nothing was pushed and no GPU jobs were run.

**Sbatch commands (unchanged).** Run them from the repo root: the default `--sft-problems docs/sft_problems.json` is resolved from there, as the jobs already do.
1. `sbatch --account="$SLURM_ACCOUNT" slurm/sft.sbatch`
2. `sbatch --account="$SLURM_ACCOUNT" --time=00:30:00 slurm/eval.sbatch base "$HC_SCRATCH/models/sft" val`
3. `sbatch --account="$SLURM_ACCOUNT" slurm/smoke.sbatch "$HC_SCRATCH/models/sft"`

The smoke's summary.json will now include `sft_subset_sha256` (f4150b6a…), `sft_excluded_problems: 500` and `training_problems: 450`.
