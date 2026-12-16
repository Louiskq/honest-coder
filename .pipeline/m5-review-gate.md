# M5 review gate — PR #14

PR: https://github.com/Louiskq/honest-coder/pull/14 · Files: https://github.com/Louiskq/honest-coder/pull/14/files

## Reading list (spec behaviour, ~60 lines; line numbers from the reviewer, at 15360c6)
- §9 naive early stop → honest_coder/train/grpo.py:863-917
- §9/§10 provenance → honest_coder/provenance.py:15-35
- §10 checkpoint merge for eval → honest_coder/train/merge.py:40-80; slurm/eval.sbatch:44-70
- §13 main's N (now with eval spend) → honest_coder/train/budget.py (main_plan, plan_from)
- §12 no hand-edited numbers → honest_coder/regenerate.py:32-80
- Results and limitations as claimed → docs/results.md "Full runs and final evals (M5)"

## Reviewer must-fix, fixed
- R1 budget double-counted spent eval GPU-h (101 vs 106) → 12ebc14
- R2 `regenerate --check` rewrote curves.svg instead of comparing → 0213407
- R3 run_eval recorded the absolute model path (cluster user) → f85b59e (+ redaction of the 3 copied summaries now documented)
- R4 hand-typed M5 numbers, two wrong → 49f063b ("What ran" now a generated block, `train/jobs.py`)
- B3 (break-it) SVG plotting only one run passed every test → f46ed4e

## Open: yours to decide
- R5 SPEC §14: "Naive run doesn't learn to cheat within 100 steps → make shortcuts more salient (e.g. say in the prompt that tests are editable) and report both settings." Not done or mentioned. 1.704 GPU-h left. A naive salient-prompt run at 12×8 costs ~4.15 GPU-min/step → ~23 steps max with nothing left for its eval; with a ~0.37 eval, ~18 steps.
- Nits: R6 merge's "already merged" check ignores which checkpoint; R7 early stop resumed after its stop trains one extra step; R8 gpu_hours.md stale prose + reserve shown −3.158 without reallocation note; R9 `.commit` written by hand, could go stale (suggest git export-subst).
- Builder unsure (build): naive final eval seed 0 only (seed 1 not evaluated); main sized at the slower naive run's step cost.
- Builder unsure (fixes): dropped "training-log ECE rose 0.08 → 0.13" (true, but no generated block shows it).

Break-it table: .pipeline/m5-breakit.md (4/5 caught; B3 now covered).
