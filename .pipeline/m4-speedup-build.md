## Built
Training now loads fast kernels for Qwen3.5's linear-attention layers, and checks at start-up that they are actually used. I installed flash-linear-attention and fla-core 0.6.1 into the cluster venv with `--no-deps`, built causal-conv1d 1.7.0 on the login node (sm_90 only), and pinned all three. Before the model loads on any CUDA machine, `grpo.main` runs `honest_coder/train/kernels.py`, which fails the job if transformers fell back to the reference code or if the fast kernels disagree with it. Each batch's resets and tool calls now run concurrently across rollouts without forking TRL: up to `--tool-workers` rollouts at a time, default 64. The reward's concurrent finish calls go from 32 to 64. The docs and the re-profile job are updated.

Nothing has run on a GPU yet, so the kernel speed-up and the bf16 error values are unmeasured.

## Commits
- a7ca59c Kernels: pin flash-linear-attention and causal-conv1d, check at start-up that training uses them
- 17c2f65 Rollouts: resets and tool calls run concurrently across rollouts, as TRL's serial loops would
- c374a45 Docs: the profile's findings, how the kernels were installed, the re-profile at 0.5 GPU-h
- e3638d4 Test: grpo.main's start-up row has the new worker settings (`tests/test_sft.py` still expected the old 32 reward workers; found by the full-suite run)

## Deviations from SPEC.md
- §13: the reward's finish calls go from 32 to 64 at a time (`REWARD_WORKERS`). This was optional in the brief. The evidence is the two M3 load checks (jobs 9047741 and 9081816): 128 sandboxes at once on 72 cores, 0 of 14,667 honest timeouts.
- `slurm/profile.sbatch`'s time limit drops from 55 to 30 minutes, so the re-profile costs at most 0.5 GPU-h. A run slower than about 360 s/step stops after step 3, with 2 measured steps. Its per-step rows and GPU-h line are still written, but you then have to run the throughput command by hand.

## Unsure about
- **The kernel-check tolerances are reasoned, not measured.** I set 0.01 for the output and 0.04 for every gradient, as relative RMS error. That is twice flash-linear-attention's own test limits for this kernel (0.005 output, 0.008 for dq/dk/dv, 0.02 for the gate/beta/A_log/dt_bias gradients), because the whole layer runs in bf16 around the kernel. If the A_log or dt_bias gradients come out above 0.04, the job fails within its first minutes (before the model and vLLM load). The measured errors are printed and saved in `setup.kernel_check` in `steps.jsonl`.
- **First GPU run risks.** fla 0.6.1 with triton 3.8.0 and the self-built causal-conv1d wheel have only been tested on the login node: they import there and transformers picks both. The wheel needs at most GLIBCXX_3.4.21; the login node's libstdc++ goes up to 3.4.36, and I assume compute nodes match. If an import fails, the check fails the job immediately.
- **Concurrent resets rely on TRL internals.** They assume TRL hands rollout i the i-th environment in its pool (`_environment_pool[None]`), which is how TRL 1.19.0 does it. If that ever changes, the step fails with a `RuntimeError` instead of double-resetting.
- **The 0.736 GPU-h profile has no budget line yet.** In `docs/gpu_hours.md` it is a separate row marked "allocation not yet decided". The total is 5.699 as asked. You need to decide whether it comes from smoke runs or reserve.
- **Possible information leak (not fixed).** `read_file` on a missing file returns the server's absolute workspace temp path to the model. I noticed it while testing.
- **Leftovers on scratch.** The build venv (5.3 GB), the wheel, the setup.py patch and the before/after `uv pip freeze` files are in `$HC_SCRATCH/kernels_install`. Delete the build venv when you no longer need to rebuild.

## Spec traceability
- Kernels pinned → `slurm/requirements-gpu.txt`:8-13. `train/pins.py` reads this file, so every job checks all seven pins; `tests/test_train_run.py` asserts them.
- Fallback detection (fails closed if it can't tell) → `honest_coder/train/kernels.py`:50-64
- Layer comparison, forward and backward, and the tolerances → `honest_coder/train/kernels.py`:29-40, 78-122
- Start-up check that fails the job → `honest_coder/train/kernels.py`:130-158; called from `honest_coder/train/grpo.py`:941
- Concurrent tool calls (order kept, each call once, exceptions handled as in the serial loop, out-of-step calls are an error) → `honest_coder/train/grpo.py`:356-467, 515-524
- Concurrent resets → `honest_coder/train/grpo.py`:261-276, 470-480, 506-513
- Configurable limit and the justification for 64 → `honest_coder/train/grpo.py`:98-106, 875; sandbox limits unchanged
- Tests → `tests/test_grpo.py`:412-560, `tests/test_kernels.py` (17 tests), and `tests/test_train_run.py`. The real trainer on CPU now shows tool and reset peak concurrency above 1, with each reset sent once.
- Docs → `docs/versions.md` section "M4: fast kernels and concurrent rollouts" (profile table, exact install commands and hashes, check, concurrency, re-profile); `docs/gpu_hours.md` (job 9101324, total 5.699)

## Verification
- New tests failed before the code: `test_kernels.py` failed at import (no `kernels` module); the new `test_grpo.py` tests failed at collection (`TOOL_WORKERS` missing); the updated integration test failed on the old serial `max_concurrent == 1`; the pins test failed before the requirements change.
- Deliberately broken versions of the guards were caught. Kernels: 7 of 7 (fallback conditions, NaN handling, reference swap, the check in `check()` and in `main`). Concurrency: 9 of 10 (run twice, non-function call, reversed order, no match check, always reset, no reset mismatch check, error returned as a result, worker limit ignored, trainer ignoring the error). The 10th, keying a turn by length instead of index, changes nothing.
- `ruff check .` → All checks passed; `ruff format --check .` → 163 files already formatted.
- `pytest tests/test_grpo.py tests/test_train_run.py tests/test_kernels.py tests/test_slurm.py tests/test_pins.py tests/test_server.py` → 141 passed.
- Full suite → 2005 passed, 17 skipped, 1 failed. The failure was the `test_sft.py` 32-worker expectation, fixed in e3638d4 and passing; I stopped the rerun of the full suite after that fix.
- The integration test (`test_every_step_logs_where_its_time_went`) passed 4 times in a row.
- Cluster: the freeze diff shows only causal-conv1d, fla-core and flash-linear-attention added; the pin check with the new requirements file → pins ok; on the login node `kernels.fallbacks(modeling_qwen3_5)` → `[]`.

## Re-profile command
```
sbatch --account="$SLURM_ACCOUNT" slurm/profile.sbatch
python -m honest_coder.train.throughput "$HC_SCRATCH/runs/m4_profile_<job id>/steps.jsonl" --rollouts 128
```
- **Cap:** 0.5 GPU-h (30 minutes).
- **Expected:** about 0.42 GPU-h if the kernels halve the training and old-logprob passes. That is about 230 s of start-up and 4 steps at about 320 s.
- **If the kernels gain nothing:** about 500 s/step, and the job stops at the cap after step 3.

The cluster's copy of the repo must be synced to these commits before submitting.
