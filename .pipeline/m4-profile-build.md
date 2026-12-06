## Built
**GPU-hours fix.** Every job that sources `slurm/common.sh` now runs its long python step in the background (`cmd | tee log &`, then `wait $!`). When TERM arrives, the trap passes it on to the step and exits at once, and the EXIT trap writes the GPU-hours line. The jobs also get TERM 2 min before their limit (`#SBATCH --signal=B:TERM@120`).

**Per-step profiling.** GRPO now logs, for every step, the wall seconds in each phase plus an `unaccounted` remainder, and they add up to the step time:
- phases: generation, weight_sync, tools, reward, old_logprobs, rollout_other, train, optimizer, log, checkpoint
- also per step: server calls by kind with their peak concurrency, the number of sequences in each generation call, and GPU utilisation per phase (NVML)

It works by wrapping TRL 1.19.0's own methods on our trainer subclass, without forking TRL. `throughput.py` now prints the per-phase mean seconds and % after warm-up. `slurm/profile.sbatch` runs 4 steps from the base model.

## Commits
- 04fcf22 Fix: jobs run their python step in the background so a TERM logs GPU-hours at once
- 83cb7bb Profiling: each GRPO step's time by phase, with a 4-step profile job
- a409711 Docs: the smoke's measured GPU-h, the GPU-h logging fix, how to profile a step

## Deviations from SPEC.md
- I added `--signal=B:TERM@120` to all five jobs. A job stopped at its limit now ends about 2 min early with exit 143, so Slurm shows it as FAILED rather than TIMEOUT. In return, the GPU-hours line no longer depends on Slurm's KillWait.
- **The profile is expected to cost about 0.74 GPU-h, not the user's "about 0.6".** That is 134 s start-up plus 4 × 631 s. The 0.6 figure left out the warm-up step and start-up. The cap is 55 min, so at most 0.92 GPU-h.
- **Synchronising the device at every phase boundary is necessary, not optional.** On the GPU it calls `torch.cuda.synchronize` (MPS's on a Mac). In a laptop run of the real `main()` on MPS without it, 22–25% of each step was unaccounted: queued kernels finished at the gradient clip, which sits outside every phase. With the sync it was 0.6–1.6%.
- A step's row includes the previous step's logging and checkpoint time, the same way the existing step time does.
- GPU utilisation is sampled once a second by a background thread and averaged per phase. This goes slightly beyond "if cheap"; it is about 20 lines.
- Test-only config changes for the CPU runs:
  - short generated turns (`generation_kwargs`)
  - TRL's `parse_response` scripted so each rollout calls `run_tests` once (the tiny model's tokens mean nothing)
  - `num_iterations=2` in a separate test, the only way to trigger the old-logprob pass on CPU
  - the `tiny_model` fixture's max position length raised from 256 to 8192 so the real toy prompts fit
- In `test_slurm.py` I replaced the string check `trap 'exit 143' TERM` with the new behaviour tests.

## Unsure about
- **Pipeline exit status on the cluster's bash 5.** That a failing step still fails the job (`wait $!` returning the pipeline's status under pipefail), and that `jobs -p` gives the python process for the forwarded TERM, were checked only on macOS bash 3.2. I expect bash 5 to behave the same, but it is not tested.
- **Untested until the GPU run:** the weight-sync hook (CPU runs have no vLLM), the CUDA sync, and the NVML sampler. The sampler starts after the trainer is built, because NVML calls start CUDA.
- **Which allocation pays for the profile.** The "M4 smoke run(s)" line has 0.242 GPU-h left, and the profile is expected to use about 0.74. The docs say "not yet decided".

## Spec traceability
- GPU-hours line written on TERM: `slurm/common.sh:7-21`; `wait $!` after the step in `slurm/{smoke,train,eval,sft,profile}.sbatch`; test `tests/test_slurm.py:115-146`
- Phase clock (nesting, unaccounted, device sync, call concurrency, GPU samples): `honest_coder/train/grpo.py:91-225`
- Tool-call, reset and finish timing: `grpo.py:239`, `grpo.py:321` (in `HonestCoderToolEnv`)
- Trainer hooks: `grpo.py:345-406`
- Step log rows and optimizer timing: `grpo.py:649-695`
- Wiring in `main()`: `grpo.py:798-814`
- Per-phase breakdown: `honest_coder/train/throughput.py:37-110`
- Profile job: `slurm/profile.sbatch`
- Tests: `tests/test_train_run.py:135-262` and `454-485`; `tests/test_sft.py:953`; `tests/test_slurm.py:191`
- Docs: `docs/versions.md:406-470`, `docs/gpu_hours.md` (smoke row: job 9098752, 1.758 GPU-h from sacct 1:45:29, TIMEOUT, own log line missing; total 4.963)

## Verification
- **New tests failed before the code:**
  - On the old scripts, 8 of the new test_slurm cases failed: 4 TERM tests (no GPU-hours line within 5 s) and 4 `--signal` checks.
  - The profile-job tests failed without the file (6).
  - The clock tests failed before `PhaseClock` existed.
  - The wiring test failed with the clock removed from the environment factory.
  - The sync test failed with the sync removed.
- **Planted bugs:** I removed each of 12 hooks one at a time (train, rollout_other, generation, reward, log, checkpoint, old_logprobs, tool call, reset, finish, optimizer, generation batch). The tests caught all 12.
- `HF_HUB_OFFLINE=1 uv run --extra train pytest tests/test_grpo.py tests/test_train_run.py tests/test_slurm.py tests/test_sft.py -q` → 152 passed.
- The other test files that import the changed modules (test_lcb, test_real_data, test_vllm_policy, test_sources, test_workflows, test_run_eval) → 93 passed.
- **The full suite has no final summary:** my own 1700 s `timeout` cut that run off at about 95%. No failures showed in the visible output.
- `uv run ruff check .` → passed; `uv run ruff format --check .` → already formatted; `bash -n` passes on all job scripts.
- **CPU test on the trainer's real path** (tiny model, real reward, toy env server), step 2:
  - train 13.06 s, tools 0.64 s, generation 0.17 s, reward 0.10 s, unaccounted 0.005 s of 14.13 s
  - 4 tool calls, peak concurrency 1; generation batches [4, 4]
- **Smoke of the real `main()`** (tiny model, frozen data, 2 steps, laptop MPS): exit 0. The first row records the env server's 129 workers, the reward's 32 and 8 CPUs.
- The full `--cpu-smoke` was not run; it took 3 h on this laptop in M3.

## Profile job
```
sbatch --account="$SLURM_ACCOUNT" slurm/profile.sbatch
# writes $HC_SCRATCH/runs/m4_profile_<job id>/{steps.jsonl,throughput.json,train.log}
python -m honest_coder.train.throughput "$HC_SCRATCH/runs/m4_profile_<job id>/steps.jsonl" --rollouts 128
```
Cap 55 min (at most 0.92 GPU-h), expected about 0.74 GPU-h. Steps 2–4 are measured; step 1 is warm-up but still has its own row.

## How the env server and sandbox are driven during rollouts (from TRL 1.19.0's source)
1. **Tool calls run one at a time across the whole batch.** In `_tool_call_loop` (grpo_trainer.py 2071–2333), each turn runs every rollout's tool calls in a plain loop: one rollout after another, one call after another. Async tools would only be gathered within a single rollout (2124–2135). Only after all of a turn's tools finish does the next generation call run.
   - The GPU is therefore idle for the whole tool phase of every turn.
   - The CPU test confirms it: peak concurrency for tool calls is 1.
   - The 128 resets are also a serial loop (around line 2545).
2. **Generation shrinks turn by turn.** Turn 1 is one vLLM call for all 128 sequences (16 prompts, n=8). Each later turn is one call covering only the rollouts still calling tools. The new `generation_batches` field will show how fast that shrinks.
3. **The server could take 129 concurrent calls but gets 1.** It is a single uvicorn process with 129 WebSocket sessions (`HC_MAX_CONCURRENT_ENVS`) and a 129-thread tool pool. Each `run_tests` is a sandboxed pytest subprocess (10 s CPU limit, 30 s wall). The serial loop keeps about 1 of the node's 72 Grace cores busy.
4. **The reward runs 32 `finish` calls at a time.** Each grades with 2 harness subprocesses, so 128 rollouts take 4 waves. 32 is under 72 cores, and the M3 load check ran 128 concurrent sandboxes on this node's share without harness timeouts.
5. **Two fixed GPU costs per step:**
   - With vLLM, TRL always makes a no-grad old-logprob forward over all 128 sequences, for its importance-sampling correction.
   - The LoRA is merged and the weights are pushed into vLLM once per step.
6. **The likely main cost is serial tools.** About 128 rollouts × ~4 calls is ~500 serial server calls per step. At 0.3–1 s per pytest run on the cluster (a guess: the laptop toy task measured 0.16 s per `run_tests`), that is 150–500 s of the 631 s step. The profile will measure it.
7. **A possible fix, if tools dominate, without forking TRL:** our `_tool_call_loop` override already receives TRL's `completions` list. At a turn's first tool call it could run all pending rollouts' calls concurrently, each rollout's own calls in order, and hand TRL's serial loop the cached results.
   - Hazard: a rollout whose results TRL dropped for overflow still ends on an assistant message with tool calls. Its calls must not be run a second time, since every call counts toward the episode's limit. Executed messages need tracking (for example by object identity).
   - Raising the reward's 32 workers toward 64–128 is a smaller, independent change.
