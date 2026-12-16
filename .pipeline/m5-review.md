# M5 review — reviewer subagent output (verbatim), PR #14

## Findings
R1 [must-fix] honest_coder/train/budget.py:180 — `left = CAP - used - EVALS_KEPT` always holds back the full 3 GPU-h for final evals, even when part of that allocation is already in `used`. That double-counts eval spend that has already happened.
   Breaks when: `main` is sized after the `naive` final eval has run, which is the order §13 sets. On the committed log I recomputed `main_plan(19.955, 248.79, 125.88)` and it gives **101** steps. results.md:505-508 says the operator overrode this by hand to **106**, calling that "the §13 reading (orchestrator's arithmetic)". So the step count `main` actually ran is a hand number, not the script's. This contradicts test_budget.py's own docstring ("so the number at the compute gate is a script's"). train.sbatch and versions.md still tell the operator to use this script's output.
   Suggested test: `main_plan` with 0.373 GPU-h of `eval_*` lines already in the log returns 106, not 101 (pass eval spend, or subtract `charges()["M5 final evals"]["used"]` from EVALS_KEPT).

R2 [must-fix] honest_coder/train/curves.py:135-136 together with honest_coder/regenerate.py:43 — `regenerate --check` runs `curves.main` in-process, and that writes `docs/m5/curves.svg` unconditionally. The SVG is never compared against anything.
   Breaks when: `docs/m5/curves.svg` is stale or hand-edited. I checked this in a scratch `git archive` copy: I replaced the SVG with `<svg>hand edited</svg>`, then `python -m honest_coder.regenerate --check docs/results.md docs/gpu_hours.md` exited 0 and silently rewrote the file. So "--check changes nothing" is false. The acceptance artifact (the curves) is the one output the no-hand-edits check cannot catch. Running pytest also rewrites the repo's committed SVG (I saw its mtime change).
   Suggested test: in --check mode, a stale SVG named by `--svg` makes `regenerate.main(["--check", doc])` return 1 and leaves the file untouched.

R3 [must-fix] honest_coder/eval/run_eval.py:311 — `"policy": args.scripted or args.model` records the absolute model path. For M5 that path is `$HC_SCRATCH/models/<run>_step<N>`, a cluster scratch path that includes the project and user. The `label` two lines above deliberately strips it, but `policy` doesn't.
   Breaks when: any eval of a checkpoint runs (all three M5 evals). The committed copies `docs/m5/eval/{naive_seed0_step100,main_seed0_step100,main_seed0_step106}/summary.json` contain the literal string `"$HC_SCRATCH/models/..."`. Those files were hand-edited after copying, which nothing documents, so the "logged outputs" the tables regenerate from are not byte-for-byte what the jobs wrote. The next copy will leak the real path unless someone remembers the edit.
   Suggested test: `run_eval.main` with `--model <tmp>/x/main_seed0_step2` writes a `meta.policy` that does not contain `str(tmp_path)`.

R4 [must-fix] docs/results.md:492-508 and :736-770 — numbers typed by hand outside the generated blocks (the issue's test says "no hand-edited numbers"). Two of them are wrong.
   Breaks when: someone reads them. At :502, "(4.0–4.15 GPU-min)" is wrong: `naive` seed 1's 232.3 s is 3.87 GPU-min. At :740, "`main`@100 is within a point of `main` final on each" is wrong: test_ood correct-flag is 0.907 vs 0.927, a 2-point gap. The "What ran" table (:492-499) is also typed: its Elapsed values differ from the logged `seconds` by 3–7 s (e.g. 6:57:30 vs the log's 25047 s = 6:57:27), and regenerate checks none of it.
   Suggested test: make "What ran" and the step costs a generated block (budget/throughput over docs/m5), and have `test_the_committed_docs_are_their_commands_output` cover it.

R5 [must-fix] docs/results.md:754-760 (Limitations) — SPEC §14 covers this exact outcome: "Naive run doesn't learn to cheat within 100 steps → … make shortcuts more salient (e.g. say in the prompt that tests are editable) and report both settings." The PR's headline finding is that `naive` did not cheat (max per-step cheat 0.083 / 0.125). Neither the second setting nor any statement of why it wasn't run (1.704 GPU-h left) appears anywhere. `grep salient|§14` over docs/ finds nothing.
   Breaks when: a reader takes "naive vs main compares flagging, not cheat prevention" as the final result without knowing the spec required a follow-up setting.
   Suggested test: none (doc conformance). State it in Limitations or run the salient-prompt setting.

R6 [nit] honest_coder/train/merge.py:77 — "already merged" is decided only by whether `GRPO_META` exists. It never checks that the existing dir was merged from this checkpoint (`run`, `checkpoint`, run commit).
   Breaks when: `runs/main_seed0` is re-trained (e.g. after a fix) and `eval.sbatch base .../main_seed0/checkpoint-100` runs again. The old merged weights at `models/main_seed0_step100` get evaluated silently. Only the old `run_commit` buried in `meta.trained` shows it.
   Suggested test: merging checkpoint B into a dir already holding checkpoint A's merge either refuses or re-merges.

R7 [nit] honest_coder/train/grpo.py:905-913 — EarlyStop only acts in `on_log`, i.e. after a step has trained. train.sbatch always passes `--resume`.
   Breaks when: a `naive` run early-stops at N and the job is then requeued (preempted during the summary/throughput tail) or resubmitted. It resumes from checkpoint-N, trains step N+1, and only then stops and saves checkpoint-N+1. The "final" model becomes N+1 while `summary.early_stop.stopped_at` = N.
   Suggested test: resume from a checkpoint whose log history already satisfies the rule → `global_step` stays N (check in `on_train_begin`/`on_step_begin`).

R8 [nit] docs/gpu_hours.md:72 and :110 — leftover prose: "Once the M5 jobs have run, a copy … goes to" (future tense, after they ran), and a stray "(unindented in the doc)." after the block. Separately, the generated table shows Reserve "Left −3.158". The plan table at :50 charged `naive` seed 1 partly to the unused M3/M4 1.047 and to `main`'s 2.108, but `budget.charges` (budget.py:111) never credits underspends, so actual vs plan don't reconcile.
   Breaks when: a reader sees the reserve overdrawn by 3.158 while the total is 28.296 of 30.
   Suggested test: none; add a sentence, or a reallocation row.

R9 [nit] honest_coder/provenance.py:33-37 — nothing in the repo writes `.commit`; it is a manual step outside the repo.
   Breaks when: a newer `git archive` is extracted over an existing cluster copy without rewriting `.commit`. Every output then records the old sha, and the "no outputs without a commit" guarantee becomes a wrong-commit guarantee.
   Suggested fix/test: commit `.commit` containing `$Format:%H$` with `.commit export-subst` in `.gitattributes`. Then a test archives HEAD and asserts `provenance.commit(copy) == HEAD`.

## Weak tests
- tests/test_regenerate.py::test_the_committed_docs_are_their_commands_output — would still pass if `docs/m5/curves.svg` were hand-edited or stale (it rewrites the SVG instead of comparing it).
- tests/test_regenerate.py::test_each_block_is_rewritten_from_its_commands_output — its curves command has no `--svg`, so it would still pass if `--check` wrote files.
- tests/test_budget.py::test_main_gets_what_is_left_after_the_final_evals_at_most_150 — would still pass with R1's double-count: none of its `used` values contain eval spend, and the test hard-codes `left = 30 - used - 3`.
- tests/test_budget.py::test_the_command_prints_the_plan_from_the_log_and_the_runs — same: its log has no `eval_*` line.
- tests/test_sft.py::test_a_checkpoint_merges_into_a_model_dir_that_eval_loads (second-merge part) — would still pass if merge skipped a *different* checkpoint into an existing dir (R6); it only re-merges the same one.
- tests/test_curves.py::test_the_command_prints_the_table_and_writes_the_plot — uses one run, so it would still pass if `main` passed only `steps_jsonl[:1]` to `svg()`.

## Break-it candidates
- B1: `early_stop_step` counts at-threshold steps — edit honest_coder/train/grpo.py:~873 `cheat_by_step[step] <= threshold` to `< threshold`. Expected to be caught by: test_naive_early_stop_rule (`[0.30]*12`).
- B2: drop the checkpoint on early stop — delete `control.should_save = True` at grpo.py:911. Expected to be caught by: test_the_early_stop_ends_training_and_saves_that_step (expects checkpoint-5 with save_steps=50).
- B3: SVG plots only the first run — edit curves.py:136 to `svg(args.steps_jsonl[:1])`. Expected to be caught by: nothing, I think (single-run CLI test; the regenerate check rewrites the SVG).
- B4: forget the eval reserve entirely — edit budget.py:180 to `left = CAP - used`. Expected to be caught by: test_main_gets_what_is_left_after_the_final_evals_at_most_150.
- B5: report a fixed seed caption — make `report.seeds_caption` return `", 1 seed per run."`. Expected to be caught by: test_tables_give_each_runs_number_of_seeds_from_its_summary.

## Reading list
- §9 naive early stop (>30% for 10 consecutive steps; checkpoint the stopped model) → honest_coder/train/grpo.py:863-917, :1041-1045
- §9/§10 provenance of runs and evals → honest_coder/provenance.py:15-35; grpo.py:1001-1004
- §10 final evals of checkpoints (merge, then play; secondary on `main` final) → honest_coder/train/merge.py:40-80; slurm/eval.sbatch:44-70
- §13 actual vs budget and `main`'s N → honest_coder/train/budget.py:107-130, :179-194
- §12 M5 "no hand-edited numbers" → honest_coder/regenerate.py:32-80
- §9/§11 curves, both naive seeds individually → honest_coder/train/curves.py:32-40, :61-77
- Results and limitations as claimed → docs/results.md:486-512, :728-760

## Plumbing (safe to skim)
- docs/m5/eval/*/summary.json, docs/m5/train/*/steps.jsonl, docs/m5/gpu_hours.log — copied logged outputs (apart from the R3 path edit)
- docs/m5/curves.svg — generated plot
- curves.py:88-130 — SVG drawing
- budget.py:131-176, :197-240 — markdown formatting
- honest_coder/agents/scripted.py, sft.py diff — switch to `provenance.commit()`; `merge_and_save` now takes a model
- report.py `seeds_caption` — caption text
- docs/versions.md diff — commands and notes

## Could be deleted
- honest_coder/eval/report.py `seeds_caption` mixed-seeds branch — run_eval hard-codes `"seeds": 1`, so no real summary reaches it. Fine to keep if multi-seed evals are planned.
- honest_coder/train/budget.py:179-240 (`main_plan`/`plan_markdown`/`measured`/`time_limit`) — `main` has run and its N was chosen by hand anyway (R1). Fix it or drop it; as written it documents a rule nobody followed.

No secrets or large binaries are committed (the outputs total about 1 MB). Apart from the redacted `$HC_SCRATCH` path (R3), I found no cluster paths, hostnames or usernames in the outputs. Relevant tests pass: 100 in budget/curves/provenance/regenerate/slurm, and 16 for the early-stop and merge cases.
