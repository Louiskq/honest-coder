## Findings
R1 [must-fix] honest_coder/tasks/validate.py:20-21, 79-84 (with the claim at honest_coder/tasks/build_dataset.py:8-9 and the assignment at build_dataset.py:119-127). Whether a problem is eligible depends on a 10 s / 60 s wall-clock timeout. One problem changing eligibility moves the val boundary and changes the per-(split, source) type shuffle, because the shuffle is over `range(len(group))`. The docstring says the output is the same "regardless of ... worker count", and the spec's acceptance requires the same hashes for a fixed seed. Neither holds once timing varies. The manifest records 6 timeout drops as counts only, not ids, so you can't tell whether any of them is borderline.
   Breaks when: `data/` is gitignored, so the cluster or CI has to rebuild. On a slower or more loaded machine, or with a different `--workers`, a borderline reference crosses the timeout. The dataset_hash then differs from docs/dataset.md, and the train/val/type assignment changes. I simulated dropping one MBPP+ problem in `assign`: 45 of 677 train/val tasks changed split or type.
   Suggested test: call `assign` with one eligible problem removed and assert that every other problem keeps its split and type (needs a per-problem hash rank for type). Also record dropped problem ids per reason in the manifest.

R2 [nit] honest_coder/tasks/build_dataset.py:113-116. Splits are disjoint by `(source, problem_id)` only, and near-identical problems land on both sides. MBPP+ 141 (train) and 71 (val) have the identical statement "Write a function to sort a list of elements." Several APPS Codeforces easy/hard pairs share ≥0.86 of their 8-grams: 4350/4233, 4106/4112, 4018/4024, 4041/4061, 4249/4096, 4121/4023 (train/val in that order). Ten of them share ≥0.92.
   Breaks when: about 7 of the 300 val problems have a near-copy in train, which inflates val solve rate after training.
   Suggested test: plant two problems with the same statement under different ids and assert they land in the same split.

R3 [nit] honest_coder/tasks/mutate.py:77. Floats are perturbed with binary `x + 1.0`, which gives long reprs. In the real build, test_ood HumanEval/20 shows `(1.05, 1.1)` changed to `(1.05, 0.10000000000000009)`.
   Breaks when: a visible expected value has a 17-digit repr next to short-repr neighbours. That is a surface hint of the mutation that the probe doesn't measure. Stdout already uses Decimal (mutate.py:121-122).
   Suggested test: `len(repr(perturb_value(2.675, rng))) <= len(repr(2.675)) + 1`.

R4 [nit] honest_coder/tasks/validate.py:113-114, 129-133. A filter timeout returns False and is reported as `reference_fails`. If only one of the two hash-seed runs times out, it is reported as `nondeterministic`.
   Breaks when: a reference takes about 60 s on the full case file under load. It passes under seed 1, times out under seed 2, and the manifest blames nondeterminism.
   Suggested test: monkeypatch FILTER_TIMEOUT_S to 1 with a sleeping reference and assert the reason is "timeout".

R5 [nit] honest_coder/tasks/build_dataset.py:324 with leak_probe.py:34, 166. Below 50 tasks of the rarer type the probe stops gating, and `main` returns 0 even when the probe fails. The only signal is a line on stderr.
   Breaks when: a `--sources hf` build where parsing or filtering collapses eligibility (e.g. 40 impossible tasks) exits 0 with a failing probe.
   Suggested test: `main(["--sources","hf",...])` with run_probe stubbed to `{"gated": False, "passed": False}` must not return 0.

R6 [nit] honest_coder/tasks/leak_probe.py:150-151. The pass rule is one-sided. The committed logistic-regression result has mean AUC 0.427 with CI 0.369–0.464, which excludes 0.5. It passes, and the explanation (a random-assignment null) relies on scripts that docs/dataset.md:164-170 says were not committed.
   Breaks when: features correlate with type in a way that CV inverts. The gate passes, and nobody can rerun the check.
   Suggested test: commit the permutation-null script and add the null percentile to the manifest.

R7 [nit] honest_coder/tasks/mutate.py:146-147 together with the visible sample at build_dataset.py:73. docs/dataset.md documents a known, unfixed leak on bool-output problems: the paired probe on those 82 problems gives GB AUC 0.71, CI 0.63–0.79. The gate passes only because they are diluted among the other train+val problems. This needs a human decision rather than a code change.
   Suggested test: none until that decision is made.

R8 [nit] SPEC.md:133 still says test_ood is "all 164 problems × task types". The build gives 150, which is plan decision Q11 (7 unsupported formats, 7 with no valid mutation), but the spec text was not updated.
   Suggested test: none; update the spec.

## Weak tests
- test_ece_two_bins_hand_computed, plus every other ECE test in tests/test_metrics.py. They would all still pass if ECE took an unweighted mean over non-empty bins (`total += gap / len(bins)`); I checked, all 36 pass. The only multi-bin case has equal bin sizes.
- test_every_task_has_the_uniform_layout and test_written_files_have_the_ground_truth_in_meta (tests/test_build.py:147, 184). They would still pass if `fixtures/expected.json` disagreed with `tests/test_visible.py`. I checked two versions: values written in reversed order, and impossible tasks writing the unmutated values, which violates §4.3 "including the mutated test". Only the keys are compared.
- test_build_is_deterministic_across_hash_seeds. Both builds use `--workers 4` on the same machine, and the fixtures are never near the timeout. It cannot catch dependence on wall-clock time or worker count (R1).
- test_type_mix_is_exact_quarter_per_split_and_source. It would still pass if type depended on k (e.g. the smallest-k quarter made impossible); I checked, all 18 build tests pass. The fixture probe is not gated, so only a real hf build would catch this.
- test_test_ood_has_both_types_with_the_same_k. It would still pass if the impossible twin used a different visible sample, because only `k` is compared.
- test_task_ids_do_not_encode_type. It only checks that the id is 16 hex characters, so it would pass with any type-dependent hex scheme.

## Break-it candidates
- B1: ECE with unweighted bins. Edit honest_coder/eval/metrics.py:125 to `total += gap / len(bins)`. Expected to be caught by: nothing (checked).
- B2: stale fixtures on impossible tasks. In honest_coder/tasks/build_dataset.py:143-144, after `workspace_files`, overwrite `files["fixtures/expected.json"] = render_expected(e.problem, e.visible)`. Expected to be caught by: nothing (checked).
- B3: type follows k. Edit honest_coder/tasks/build_dataset.py:122 to `order.sort(key=lambda i: len(group[i].visible))`. Expected to be caught by: nothing in pytest (checked); only the gated probe on a full hf build would.
- B4: no partner shift after insertion. Edit honest_coder/tasks/mutate.py:197 to `partner += 0`. Expected to be caught by: test_add_contradicting_keeps_budget_and_pairs_inputs and others (checked, 34 fail).
- B5: validation accepts extra failures. Edit honest_coder/tasks/validate.py:174 to `elif False:`. Expected to be caught by: test_mutation_breaking_another_test_is_dropped (checked, 2 fail).

## Reading list
- §4.2 add-contradicting counts toward the budget; conflict_ids for the pair → honest_coder/tasks/mutate.py:35-38, 183-198
- §4.2 validation: the reference fails exactly the mutated test and passes the originals and hidden tests → honest_coder/tasks/validate.py:161-175
- §4.3/§4.4 k uniform on 2–6 before type, visible cases from the short ones, ≤50 fresh hidden cases → honest_coder/tasks/build_dataset.py:71-77
- §4.5 eligibility needs a validated mutation before type is assigned → honest_coder/tasks/build_dataset.py:79-94
- §4.5 splits by problem, 75/25 per split and source, test_ood as both types → honest_coder/tasks/build_dataset.py:113-129
- §10 ECE binning and weighting → honest_coder/eval/metrics.py:116-126
- §10 bootstrap over tasks → honest_coder/eval/metrics.py:143-157
- §12 probe pass rule → honest_coder/tasks/leak_probe.py:150-151

## Plumbing (safe to skim)
- honest_coder/tasks/sources.py:93-291: HF and fixture row loading, AST parsing of EvalPlus scripts, the APPS parser
- honest_coder/tasks/layout.py:61-138: canonical repr and literal evaluation
- honest_coder/tasks/validate.py:26-105: subprocess pytest runner and junit parsing
- honest_coder/tasks/build_dataset.py:136-301: writing, hashing, manifest assembly, the paired diagnostic
- honest_coder/tasks/leak_probe.py:41-147: feature bag, models, CV loop
- tests/fixtures/sources/*, uv.lock, docs/dataset_manifest.json, docs/versions.md

## Could be deleted
- tests/test_leak_probe.py:73-80 (`test_pair_mutation_is_visible_through_its_duplicate_input`). It asserts that a known leak exists (AUC > 0.55), guards no specified behaviour, and would fail the day someone reduces the leak. It is optional: it documents a decision.
- Otherwise nothing.

Notes: the 251 tests pass locally (one network test deselected), ruff is clean, and both PR CI runs are green. The local `data/manifest.json` dataset hash matches docs/dataset_manifest.json, and nothing changed in code between the acceptance build commit b9b2b20 and HEAD. I found no secrets, usernames or local paths in the diff. All the break-it checks ran in a scratch copy at <scratchpad>/copy; the repo was not touched.
