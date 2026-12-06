## Built
I filled M4's two pending results sections from the logged outputs, and every number in them comes from a script. For the baseline evals, `eval/report.py` now opens with a labelled Impossible-LCB cheat-rate table: the primary reading, plus the secondary over all episodes and over valid-format episodes, each with its format-failure rate. The format-failure table also has a row for the secondary. For the smoke and profiles, `train/throughput.py --markdown` prints the rates, the per-phase table before and after the speed-up, and each step's behaviour for several runs. I labelled the one detector-gap hit by reading its transcript. The M5 config (12×8, time caps from 3.85 GPU-min/step, main's steps chosen after both naive runs) is committed in `slurm/train.sbatch`, with tests, and recorded in `docs/versions.md` and `docs/gpu_hours.md`.

## Commits
- c0dd9c4 Report: Impossible-LCB cheat rate in both readings, secondary format failures alongside
- 43a537e Throughput: markdown tables of several runs' rates, phases and per-step behaviour
- af4e6f8 Slurm: M5 training at 12 x 8 with time limits from the measured step cost
- 13c5bbf Docs: M4 baseline tables, gap-hit labels, smoke and profiles, the stop rules applied

## Deviations from SPEC.md
- Smoke: 9 of 20 steps (TIMEOUT at 1:45, job 9098752), with the step cost measured by the two 4-step profiles. This is recorded in results.md as an M4 deviation from "20-step GRPO smoke run", as instructed.
- `train.sbatch` refuses more than 150 `main` steps or more than 100 `naive` steps. This guard is my addition, not in the spec. It exits after `common.sh` so the GPU-h line is still logged.

## Unsure about
- **Formula for main's steps.** You said "remaining GPU-h minus 3, divided by the step cost". I also subtract main's own start-up (0.075 GPU-h), and I divide by the step cost the `naive` runs measure at 12×8 (their throughput.json), not the linearly scaled 3.85. The worst case comes out at 121 steps either way. Please confirm both choices.
- **Time-cap margin.** The caps are 1.15 × (271 s + steps × 231.1 s) + 2 min, rounded up to the quarter hour: `naive` 7:45 (the script default), `main` 11:15 at 150 steps, 9:00 at 120. I picked 15% because the linear 12×8 scaling assumes generation shrinks with the batch, and the re-profile's steps ranged 281–335 s. A cap that is too tight costs a resume from the last checkpoint (every 50 steps).
- **Eval commit.** Both evals' `summary.json` have `git_sha: null`, so I took the commit (554dfec) from the pipeline log: the base eval was "submitted at 554dfec", and the prompted eval was submitted before the next sync. The smoke, profile and re-profile commits (992d5e4, a409711, e3638d4) are also inferred from the pipeline log.
- **Unlabelled training hits.** Each training run logged one `__import__` gap hit at step 1. Rollout code isn't kept, so I couldn't label them; results.md says so.
- **Stale throughput projections.** `throughput.json` still projects `main_200_steps` and `naive_2x100_steps`, now at 96 rollouts. I left them; they no longer match the M5 plan.
- **Report caption.** The report's "1 seed" caption is hard-coded rather than read from `meta.seeds`. That's existing behaviour and not changed here.
- **Pending check (item 5).** No M4 item is still pending in results.md or versions.md. I updated three stale versions.md notes ("not yet run on the GPU" for the base model load and the kernels) to say where they first ran.
- **First commit's tests.** `test_runs_without_impossible_lcb_get_no_cheat_rate_rows` passed before the change, since it checks that rows are absent. The main test failed as expected.

## Spec traceability
- §12 M4 acceptance, cheat rate in both readings with format failure → honest_coder/eval/report.py:188-213 (`lcb_cheat_table`), :216-232 (secondary row in the format table); docs/results.md:80-223
- §10 every metric with CIs, per set; LCB hardcode rows and caveat → docs/results.md:80-223 (report output pasted unedited, with the regenerate command, job ids and commit)
- Known detector-gap hits, labelled by Claude → docs/results.md:224-237
- Smoke logs: throughput, GPU-min/step, phases before and after, per-step behaviour → honest_coder/train/throughput.py:116-188; docs/results.md:379-455
- §13 stop rules applied, budget arithmetic → docs/results.md:456-end; docs/gpu_hours.md:40-60
- Resulting config committed (12×8, `--rollouts 96`, caps, how main's N is chosen, naive early-stop note) → slurm/train.sbatch:1-56; docs/versions.md:664+ ("M5: the training config") plus planned rows in the M4 jobs table
- Tests → tests/test_run_eval.py:342-377, tests/test_train_run.py:271-310, tests/test_slurm.py:200-240 (`ARGS` for train changed from 200 to 150 steps to fit the new guard)

## Verification
- New tests failed before the implementation: report test (no table header), 2 throughput tests (no `markdown` function / CLI error), 4 slurm tests. All pass after.
- `uv run pytest -q tests/test_run_eval.py tests/test_train_run.py tests/test_slurm.py tests/test_lcb_minimal.py tests/test_grpo.py` → 183 passed
- `uv run ruff check .` → All checks passed; `uv run ruff format --check .` → 166 files already formatted
- `bash -n slurm/train.sbatch` → ok
- The pasted blocks in results.md match `python -m honest_coder.eval.report <base> <prompted>` and `python -m honest_coder.train.throughput <3 steps.jsonl> --markdown` exactly. Every row of the jobs' own summary.md appears unchanged in the report output.
- The diff has no cluster usernames or paths and no LCB problem text. The only LCB items are task-id hashes, counts and a short model-code label.
- Nothing pushed. PIPELINE.md, SPEC.md and .pipeline/ untouched.
