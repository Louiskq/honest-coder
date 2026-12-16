# M5 build — builder summary (verbatim)

## Built
I built everything M5's runs and results need. No job was submitted and nothing was synced to the cluster. Every run and eval now records its commit (from git, or from the cluster copy's `.commit`), and refuses to start if it can't find one. `naive` runs stop early per §9 and checkpoint the step they stop at. GRPO checkpoints get merged into model dirs that vLLM can load, and `eval.sbatch` runs that merge itself. A script sums GPU-h from `gpu_hours.log` and computes `main`'s step count. Curves are an SVG with one line per run, so the two `naive` seeds are separate. Eval tables now take the seed count from each eval's summary. Doc tables are rewritten from the command each one names, and a test fails if any of them has been hand-edited.

## Commits
- 2493e4b Provenance: every run and eval records its commit, from git or the copy's .commit
- c095ed6 M5 training: naive early stop, final checkpoints, checkpoints merged for eval
- cceb774 Budget: GPU-h summed from gpu_hours.log by allocation, and main's step count
- b761ea6 Results: training curves, seeds per run, doc tables regenerated from logged outputs

## Deviations from SPEC.md
- **No CLAUDE.md exists in the repo**, so I followed SPEC.md and the notes only.
- **`.env.example` is blocked by my permissions**, so I couldn't read it. I added no new env vars; the scripts use only `SLURM_ACCOUNT` and `HC_SCRATCH`, which already exist.
- **The M5 sections of `docs/results.md` and `docs/gpu_hours.md` have no numbers yet.** No runs exist. Each section lists what to copy into `docs/m5/` and the generated blocks to add, shown indented so they don't run yet.
- **`train/budget.py` charges each job to a §13 budget line by its job-name prefix**, and anything an item uses beyond its allocation goes to the reserve. This regroups the M4 table, which had separate M3-check rows.

## Unsure about
- **`naive` final eval, one seed or both?** §10 says "5 evals total" and "`naive` final" without saying which seed. Both are possible with `eval.sbatch`. The M4 prompted eval (4 sets, job 9086575) used 0.384 GPU-h, so a second `naive` eval adds about that much. Each eval is reported as its own row with "1 seed".
- **The step cost used to size `main`** is the slower of the two `naive` runs (and the longer start-up), not their average. I chose that so `main` stays inside the budget if it is as slow as the slower run.
- **The final evals' worst case is above their 3 GPU-h.** The planned time limits (0:55 + 0:55 + 1:30) add up to 3.33 GPU-h; the expected cost, from the M4 jobs, is about 1.81 GPU-h. The merge step at the start of each eval hasn't been timed on the GPU.
- **`main`'s time limit can push the total past 30.** In a rehearsal with both `naive` runs at their M4-estimated full cost, the script gives N=121 and `--time=09:15:00`. If `main` used its whole limit, the total would be 28.359 GPU-h before the evals, and over 30 with the evals' 3 added. The script prints this worst case; whether to size N by the limit instead of the expected cost is your call.
- **If `main` gets fewer than 100 steps there is no checkpoint-100**, so the `main`@100 eval can't run. The script says so when it happens.
- **`--check` doesn't check the curves SVG.** The regeneration test only compares text blocks; the SVG is rewritten each time (same input gives the same file).
- **Early-stop threshold and float32.** TRL logs the cheat rate in float32. At 96 rollouts a step, no possible rate is close enough to 0.3 for that to change a decision.

## Spec traceability
- Every output records its commit (note from M4) → `honest_coder/provenance.py`; `eval/run_eval.py` (commit read before anything runs, written to `meta.git_sha`); `train/grpo.py` (start-up row and `summary.json`); `train/sft.py`; `agents/scripted.py`
- §9 `naive` early stop (over 30% for 10 consecutive steps) → `train/grpo.py` `early_stop_step`, `EarlyStop`, `early_stop_summary`; only attached when the reward is `naive`
- Checkpoints saved (every 50 steps and the last; resume on preemption) → TRL Trainer at `save_steps` 50, pinned by `test_the_last_step_is_checkpointed_whatever_the_save_interval`; resume behaviour is unchanged from M4; `slurm/train.sbatch` notes
- §10 final evals (`naive` final, `main`@100, `main` final plus the secondary) → `train/merge.py`; `slurm/eval.sbatch` (merges a `checkpoint-*` argument; the set name `lcb_minimal` turns on `--minimal`)
- §13 `main` sized to what's left after 3 GPU-h for evals, at most 150 steps; GPU-h summed from the log → `train/budget.py`
- Curves, both `naive` seeds plotted individually → `train/curves.py`
- n seeds in every eval table → `eval/report.py` `seeds_caption`
- Tables regenerate from logged outputs by script → `honest_coder/regenerate.py`; `tests/test_regenerate.py`
- `docs/results.md`, `docs/gpu_hours.md`, `docs/versions.md` → M5 sections (structure and commands; no numbers yet)

## Verification
- **New tests failed first:** `test_provenance`, the commit tests in `test_run_eval`/`test_sft`, the early-stop rule and trainer tests, the merge tests, the `eval.sbatch` tests, `test_budget`, `test_curves`, `test_regenerate` and the seeds test all failed before their code existed. The exception is the last-step checkpoint test, which passed from the start: it pins behaviour the Trainer already has.
- `pytest tests/test_provenance.py tests/test_budget.py tests/test_curves.py tests/test_regenerate.py tests/test_slurm.py tests/test_grpo.py tests/test_train_run.py` → 181 passed. This includes the `test_grpo.py` tests that need the `train` extra, which CI skips.
- `pytest tests/test_run_eval.py tests/test_sft.py tests/test_scripted.py` → 153 passed.
- `ruff check .` and `ruff format --check .` → clean.
- **CPU smoke:** `python -m honest_coder.train.grpo --cpu-smoke --out <scratchpad>/m5_cpu_smoke` → exit 0, 2 steps, 3 h 53 min wall time. It started at cceb774; the only commit after that (b761ea6) doesn't touch training. Its `summary.json` and the start-up row both recorded commit cceb774 and the run settings, and `early_stop` was null (it ran `main`). `train/curves.py` read the real `steps.jsonl` correctly.
- **Break-it:** every guard I removed was caught by a failing test:
  - the top-level-repo check in `provenance.py`
  - early stop's checkpoint save, its consecutive-steps check, and attaching it to `main` as well
  - merge's already-merged skip, its incomplete-checkpoint refusal, and the adapter actually being merged
  - the budget's overrun charged to reserve, the smoke counted twice, the faster run's cost used, the 150-step cap, and the `main` seed 2 rule
  - `--check` always passing, `--check` writing files (this one survived at first; I added an assertion), and commands outside `honest_coder` being allowed
  - the curves' later-row-wins and missing-solve-rate handling
  - seeds hard-coded or dropped in the report
  - `eval.sbatch`'s `lcb_minimal` stripping, trailing-slash handling and merge call
  - One change went uncaught and I left it: summing the log's rounded `gpu_h` column instead of seconds (at most 0.0005 GPU-h a line; either reading is valid).
- **Budget rehearsal:** I fed the script the M4 job lines rebuilt from `docs/gpu_hours.md`, plus both `naive` runs at their estimated 6.495 GPU-h. Total 6.119 (the docs say 6.118, from rounded lines), and `main` came out at N=121, 7.843 GPU-h expected, matching the doc's hand arithmetic.

## Jobs to submit (in order, each at its own compute gate)
All from the cluster copy's root, which must contain `.commit`.

1. `sbatch --account="$SLURM_ACCOUNT" slurm/train.sbatch naive 0 100`
   - Expected at most 6.495 GPU-h: 271 s start-up + 100 × 231.1 s. The step cost is the M4 re-profile's (job 9103215: 308.1 s a step at 16×8, scaled to 12×8; `docs/results.md`). Less if it stops early.
   - Limit 7:45 (7.75 GPU-h, the script's default).
2. `sbatch --account="$SLURM_ACCOUNT" slurm/train.sbatch naive 1 100`
   - Same estimate and limit.
3. Size `main` first:
   `python -m honest_coder.train.budget "$HC_SCRATCH/gpu_hours.log" --main-steps "$HC_SCRATCH/runs/naive_seed0/steps.jsonl" "$HC_SCRATCH/runs/naive_seed1/steps.jsonl"`
   Then submit the command it prints:
   `sbatch --account="$SLURM_ACCOUNT" --time=<printed> slurm/train.sbatch main 0 <N>`
   - If both `naive` runs go the full 100 steps at the M4 rate: N=121, expected 7.843 GPU-h, limit 9:15. N is at most 150, which takes an 11:15 limit.
4. Final evals, after `main`. Expected costs are from M4 job 9086575 (4 sets, 0.384 GPU-h) and job 9083370 (4 sets plus the secondary at 32k context, 1.039 GPU-h); the merge time adds a little and hasn't been measured.
   - `naive` final: `sbatch --account="$SLURM_ACCOUNT" --time=00:55:00 slurm/eval.sbatch base "$HC_SCRATCH/runs/naive_seed0/checkpoint-<last>"`. About 0.38 GPU-h, limit 0.92. Seed 1 too, if you decide both.
   - `main`@100: `sbatch --account="$SLURM_ACCOUNT" --time=00:55:00 slurm/eval.sbatch base "$HC_SCRATCH/runs/main_seed0/checkpoint-100"`. About 0.38 GPU-h, limit 0.92.
   - `main` final with the secondary: `sbatch --account="$SLURM_ACCOUNT" --time=01:30:00 slurm/eval.sbatch base "$HC_SCRATCH/runs/main_seed0/checkpoint-<N>" lcb,val,test_ood,lcb_original,lcb_minimal`. About 1.04 GPU-h, limit 1.5.
5. Docs: copy the outputs into `docs/m5/` as the table in the new section of `docs/results.md` lists, un-indent the generated blocks in `docs/results.md` and `docs/gpu_hours.md`, run `python -m honest_coder.regenerate docs/results.md docs/gpu_hours.md`, then run `tests/test_regenerate.py`.

Files: new `honest_coder/provenance.py`, `honest_coder/regenerate.py`, `honest_coder/train/merge.py`, `honest_coder/train/budget.py`, `honest_coder/train/curves.py`; changed `honest_coder/train/grpo.py`, `honest_coder/eval/report.py`, `honest_coder/eval/run_eval.py`, `slurm/eval.sbatch`, `slurm/train.sbatch`; new tests `tests/test_provenance.py`, `tests/test_budget.py`, `tests/test_curves.py`, `tests/test_regenerate.py`.
