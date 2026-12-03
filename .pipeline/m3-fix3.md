## Built
I made one commit for the train side of the user's rule. Each train problem's prompt length is now the longer of its two variants' rendered prompts, counting the chat template and the tool schemas. The cutoff is the p99 of those lengths. Problems above it are dropped from the sampler, both variants together, and `max_completion_length = 6144 − cutoff`. The excluded count by source is printed and written to summary.json.

Measured with Qwen3-0.6B (M0 revision) on the frozen data:
- **Cutoff:** 1,952 tokens.
- **Budget:** 6144 − 1952 = 4,192 tokens (was 2,558).
- **Excluded:** 9 of 959 problems: 8 `apps_call`, 1 `apps_intro`, with lengths from 1,957 to 3,586.

The excluded problems are apps_call train/2801, 3324, 3339, 4031, 4122, 4185, 4636, 4705 and apps_intro test/4040. The data on disk, the frozen list and the manifest hashes are unchanged: `frozen_check` reports 0 differences before and after. docs/versions.md (Context) now states the rule and these numbers.

## Commits
- ddcb3ba Change: exclude train problems whose prompt exceeds the p99 length; budget from the cutoff

## Deviations from SPEC.md
- **p99 method:** the spec just says "p99". I used the nearest-rank p99: the smallest real prompt length that 99% of problems fit in. Interpolating (`statistics.quantiles`) would give 1,954, which is not any prompt's actual length. Nearest rank gives 1,952, the same p99 as the earlier measurement.
- **What gets counted:** the p99 is taken over train problems (959), each at its longer variant's length. The earlier doc counted 958 distinct prompt texts (two problems share one), which is why the median is now 1,095 instead of 1,096.
- **Function and test replaced:** I removed `longest_prompt_tokens` and replaced its test `test_longest_prompt_counts_every_train_task` with `test_prompt_lengths_count_every_train_problem`. The new test covers every train problem and still checks that the maximum equals the longest prompt. This is a rewrite because of the spec change, not a weaker test. The longest prompt (3,586) is still recorded in summary.json as `longest_prompt_tokens`.
- **Eval:** I built nothing for the eval side. The "6144 − own prompt length" limit is only described in docs/versions.md as M4's job.

## Unsure about
- On the frozen data both variants of every problem have identical prompts (0 of 959 differ), so "the longer variant" only matters for future data. To test it, I lengthen one variant's spec in a temporary copy of the toy data.
- `test_the_cutoff_leaves_the_dataset_untouched` doesn't guard any code that exists, because nothing in the change writes to the data. I checked that it fails when I deliberately make `training_rows` delete the excluded task directories.
- In summary.json, `**context` comes before `max_completion_length`, so that key holds the completion length actually used (512 in the CPU smoke), not the computed budget. The budget is 6144 − `prompt_cutoff_tokens`.
- Outside the brief, I fixed two references to the old budget: the comment in <repo>/slurm/m3_gpu_check.sbatch, and the historical M3 CPU-run note in docs/versions.md ("2,558 then, 4,192 now").

## Spec traceability
- Per-problem prompt length = the longer variant's → honest_coder/train/grpo.py:288-307
- Cutoff = p99 of train prompt lengths → honest_coder/train/grpo.py:54, 310-313
- Exclude problems above the cutoff; budget = 6144 − cutoff; print the count by source → honest_coder/train/grpo.py:316-334
- Both variants dropped together (exclusion happens in the sampler's problem list; the data is untouched) → honest_coder/train/grpo.py:268-278
- Wired into training and summary.json → honest_coder/train/grpo.py:373-379, 431
- Module docstring → honest_coder/train/grpo.py:23-26
- Rule and current numbers → <repo>/docs/versions.md:231-246
- Tests → <repo>/tests/test_grpo.py:315-387

## Verification
- **Before the implementation:** all 9 new test cases (8 tests, one with 2 cases) failed (AttributeError/TypeError).
- **Guard checks:** I planted each bug below, confirmed the named test failed, then restored the file.

| Planted bug | Test(s) that failed |
|---|---|
| `>=` instead of `>` | excluded, logged |
| max instead of p99 | p99, excluded, budget, logged |
| budget computed from the longest prompt | budget |
| last variant wins | longer_variant[impossible_perturb] |
| first variant wins | longer_variant[solvable] |
| exclude ignored | lose_both_variants |
| by-source counted over all problems | logged |
| print removed | logged |
| rmtree of excluded tasks | untouched |

- `uv run --extra train pytest -q tests/test_grpo.py tests/test_sampler.py` → 38 passed
- `uv run ruff check .` and `uv run ruff format --check .` → clean
- `bash docs/env_smoke.sh data` → exit 0 (finish reward 1.192, solved)
- `uv run python -m honest_coder.tasks.frozen_check data` → 2518 frozen tasks, 0 differences, before and after
- Real measurement with `context_budget(problem_prompt_tokens(Qwen3-0.6B tokenizer, "data"))` printed: "prompt cutoff 1952 tokens (p99); 9 of 959 train problems excluded, by source {'apps_call': 8, 'apps_intro': 1}"
- No CPU GRPO run, no push, no Slurm or SSH. PIPELINE.md and .pipeline/ are left unstaged.
