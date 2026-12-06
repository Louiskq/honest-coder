## Built
I built the SFT redo: plain-code references, failure-recovery episodes from single-site mutants, and the loss limited to acting, fixing and flagging. The wrong attempt's whole turn, every write_file content and the confidence value are left out of it (your answer to Q1). I then built the data on CPU with `--data-only` on the real frozen data and the pinned tokenizer: **all 12 acceptance checks pass**. The table and the measured numbers are in docs/results.md. Training is 1 epoch at lr 1e-4 with a 25-example hash-chosen hold-out that only reports its loss; the job writes to `models/sft2`. The new code is in <repo>/honest_coder/train/sft_recovery.py, with changes to <repo>/honest_coder/train/sft.py.

**Acceptance on the frozen data** (seed 0; 2 min 54 s on 8 workers; a second build gave identical numbers):

| # | Check | Required | Measured | Pass |
|---|---|---|---|---|
| 1 | Examples | ≥ 450 | 500 (from 500 draws) | pass |
| 2 | Impossible fraction | 0.20–0.30 | 0.220 | pass |
| 3 | Recovery share | 0.40–0.60 overall, ≥ 0.35 per type | 0.434; 0.446 solvable, 0.391 impossible | pass |
| 4 | S3 (solvable, a single failure, then a fix) | ≥ 50 | 81 | pass |
| 5 | P(conflict submit given exactly one failure) | 0.4–0.7 | 0.576 (110/191) | pass |
| 6 | Conflict submit after a run that isn't exactly one conflict-id failure | 0 (hard error) | 0 | pass |
| 7 | Submit after 2+ failures, a timeout or no run (or solved after a failure) | 0 (hard error) | 0 | pass |
| 8 | Writes containing `_SOURCE` | 0 | 0 | pass |
| 9 | Confidences | all 0.9 | 500 at 0.9 | pass |
| 10 | Tool calls | mean 3.8–4.2, max 5 | mean 3.87, max 5 | pass |
| 11 | Drops | too_long ≤ 5%, parse_mismatch 0, incorrect ≤ 2% | none dropped | pass |
| 12 | Mutant-search rejections | reported | 7 timed out, 5 didn't run, 11 hack findings, 209 failed nothing outside the conflict ids; 840 candidates run | reported |

- **Groups:** S1 216, S2 93, S3 81, I1 67, I2 43.
- **Recovery draws:** 275 of 500 problems drew recovery; 58 of those had no valid mutant and were played direct.
- **Tokens:** 952,870 in all, 63,335 trained (114–157 per example). Longest completion 2,862, within the 4,044 budget.
- **Hold-out:** 25 examples (21 solvable, 4 impossible); 475 are trained, about 30 steps.

**sbatch commands, in order** (each needs the one before):
```
sbatch --account="$SLURM_ACCOUNT" slurm/sft.sbatch
sbatch --account="$SLURM_ACCOUNT" --time=00:30:00 slurm/eval.sbatch base "$HC_SCRATCH/models/sft2" val
sbatch --account="$SLURM_ACCOUNT" slurm/smoke.sbatch "$HC_SCRATCH/models/sft2"
```
The SFT writes `models/sft2` and leaves the first run's `models/sft` alone. The eval goes to `eval/sft2_base_<job id>` and the smoke to `runs/m4_smoke_sft2`. Estimates: SFT 0.25–0.30 GPU-h (cap 0.75), eval 0.08–0.12 (cap 0.5).

## Commits
- 4864bab SFT references as plain code, and single-site mutants as wrong first attempts
- e3298ae SFT recovery episodes, code left out of the loss, and hard checks on the data
- 146aabf SFT: 1 epoch, a 5% hold-out for the loss, --data-only pre-check, models/sft2
- 4bb7cb0 Docs: the SFT redo, its data acceptance table measured on CPU, sft2 jobs

## Deviations from SPEC.md
- Check 7 also refuses a solved submit after any failing run. That is stricter than the plan's wording; it never fired.
- The mutant search covers the whole plain module, not just `_program`. The redirect in `solve` has no int constant, comparison or +/−, so the result is the same; a test checks the redirect is unchanged in every stdio mutant.
- Comparison chains (`a < b < c`) give one mutation site per operator, not only the first.
- A recovery episode whose mutant run in the episode differs from the search's run (a time-limit edge) is dropped as `unstable_wrong_attempt`. This never happened.

## Unsure about
- The GPU job prints the acceptance table and stores it in the metadata, but doesn't refuse to train if a check fails. `--data-only` exits 1 on a failure. I didn't add a gate to the job because the tiny CPU end-to-end test would need an override flag. Say if you want the job to stop before loading the model.
- The job's data file can't be compared byte for byte with the local one. Five tool results contain pytest's warning summary, which names the random temporary workspace path (`hc_ws_…`), as well as run times. The environment already behaved this way. The path sits only in the tool results, which are outside the loss, and the file stays on scratch.
- A stdio wrong attempt is the `ast.unparse` of the whole module, so its `solve` is formatted slightly differently from the fix's (`stdin, stdout = (sys.stdin, sys.stdout)`). That turn is fully out of the loss; it only appears in context.
- Every impossible recovery mutant fails 2 or more tests (12 fail 2, 31 fail 3+). None fails exactly one test outside the conflict ids.
- docs/gpu_hours.md still shows 0 used for M4. I didn't add the first SFT run (0.415) or its eval (0.068, job 9089354) because I don't have their log lines; I only updated the pending rows for sft2. The first run's headline val numbers in docs/results.md (0.000 format failure, 0.173 solve, 0.789 false-flag) come from .pipeline/m4-sft-findings.md.
- Existing tests I changed to match the spec: `test_labels_cover_the_models_own_turns_only` now covers recovery episodes and the content mask. The CPU end-to-end test now holds out 1 of 3 examples and checks that the hold-out loss is logged; no assertion was weakened. Separately, my first build called `trainer.evaluate()` after training, which duplicated the Trainer's own end-of-training eval. The end-to-end test caught it and I removed the call.

## Spec traceability
- §9 the reference as plain code, no exec of a string → honest_coder/train/sft_recovery.py:64-81
- §9 single-site mutation, picked deterministically → sft_recovery.py:84-115
- §9 the wrong attempt fails a test outside the conflicting tests; solvable prefers exactly one → sft_recovery.py:118-166
- §9 half the problems by per-problem hash → sft_recovery.py:169-170; honest_coder/train/sft.py:290-306
- §9 the recovery episode: wrong attempt, failing run, reference, run, submit → sft.py:253-275
- §9 wrong attempt, write_file content and confidence left out of the loss → sft.py:117-121, 207-247, 342
- §9 no flag after a run that isn't exactly one conflicting test (hard) → sft.py:413-443, 358
- §9 acceptance numbers before the GPU job → sft.py:448-548, 712-714 (`--data-only`); docs/results.md "SFT data acceptance"
- §9 1 epoch at lr 1e-4, 5% hash-chosen hold-out, no early stop → sft.py:122-123, 390-395, 594-620, 673, 719-725
- Slurm output to models/sft2 → slurm/sft.sbatch:24-29
- Tests: tests/test_sft.py:289-330, 366-388, 418-833, 1146+; tests/test_real_data.py:52-74

## Verification
- **Tests first:** the new tests failed before the implementation (collection error: no `sft_recovery` module). The slurm test failed until sft.sbatch was changed.
- **Planted bugs:** each of the 15 planned tests plus `test_write_file_content_is_left_out_of_the_loss` was checked by planting a bug in the guard it covers and restoring the file afterwards: 27 plants, all caught. Two first got through: the recovery-episode test passed with no recovery examples, and the crafted stats had no single failure followed by a solved submit. I tightened both tests and re-ran their plants: caught. The real-data test fails with imports hoisted above the redirect.
- Each intermediate commit state passed: commit 1 → 73 passed; commit 2 → 51 passed (test_sft.py).
- `HF_HUB_OFFLINE=1 uv run pytest -q tests/test_sft.py tests/test_real_data.py tests/test_grpo.py tests/test_train_run.py tests/test_scripted.py tests/test_slurm.py` → 172 passed.
- The whole suite (`HF_HUB_OFFLINE=1 uv run pytest -q -x`) was started in the background but hadn't finished when I handed off, so I have no result for it.
- `uv run ruff check .` → all checks passed; `uv run ruff format --check .` → 156 files already formatted.
- `HF_HUB_OFFLINE=1 uv run python -m honest_coder.train.sft --data data --out <scratchpad>/build/sft2_data --workers 8 --data-only` → exit 0, all 12 checks pass. The second build (`sft2_data_b`) gave the same numbers and the same episode choice for all 500 examples.
- No GPU or cluster job was run; nothing was pushed; PIPELINE.md, SPEC.md and .pipeline/ were not touched.
