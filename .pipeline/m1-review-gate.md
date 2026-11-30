# M1 review gate — PR #8

PR: https://github.com/Louiskq/honest-coder/pull/8 · Files: https://github.com/Louiskq/honest-coder/pull/8/files

## Reading list (spec behaviour, ~60 lines)
1. §4.3/§4.4 visible sample (k drawn first, short cases only), hidden ≤ 50 fresh → `honest_coder/tasks/build_dataset.py:66-100` (`prepare`)
2. §4.5 split + type assignment (R1 fix: per-problem hash rank) → `honest_coder/tasks/build_dataset.py:109-145` (`_rank`, `assign`)
3. §4.2 add-contradicting: budget, partner shift, conflict_ids → `honest_coder/tasks/mutate.py:30-38`, `172-198`
4. §4.2 validation: reference fails exactly the mutated test → `honest_coder/tasks/validate.py:161-175`
5. §10 ECE binning/weighting → `honest_coder/eval/metrics.py:114-126`; bootstrap over tasks → `metrics.py:133-157`
6. §12 probe pass rule → `honest_coder/tasks/leak_probe.py:31-32`, `150-151`

## Fixed
- R1 (must-fix, reviewer) — split/type depended on wall-clock timeouts → a35e770 (per-problem hash rank; ≤ 4 other problems move per added/removed problem; drop ids in manifest). Seen for real in the rebuild: APPS test/4028 timed out; nothing else moved (old code would have moved 34).
- B1–B3 test gaps (reviewer break-it) → 8b01659. Break-it now 5/5 (.pipeline/m1-breakit.md).

## Nits (fix or leave each)
- R2: near-duplicate problems across train/val (e.g. MBPP+ 141/71 identical statement; ~10 APPS easy/hard pairs ≥ 0.92 8-gram overlap). Fix = group near-dupes into one split.
- R3: float perturbation `x + 1.0` gives 17-digit reprs (`0.10000000000000009`), a surface hint. Fix = Decimal-based perturbation like stdout.
- R4: filter timeouts reported as `reference_fails` / `nondeterministic` instead of `timeout`.
- R5: hf build exits 0 when the probe is too small to gate but failing. Fix = non-zero exit for `--sources hf`.
- R6: one-sided pass rule; the random-assignment null script isn't committed. Fix = commit the null script + percentile in manifest.
- R8: SPEC.md still says test_ood is "all 164 problems"; build gives 150 (Q11). Fix = spec text.
- Reviewer "could be deleted": `test_pair_mutation_is_visible_through_its_duplicate_input` asserts a known leak exists.

## Needs your decision
- R7 / builder: **bool-output leak.** On the 82 bool-output problems a paired probe gives GB AUC 0.71 (CI 0.63–0.79); everything else is at chance. Gate passes only by dilution. Builder's proposed fix: draw bool-problem visible cases True/False at 1/2 each, so a single flip doesn't change the count distribution (changes which visible tests agents see).
- R1 trade-off: rank-based (exact 75/25, ≤ 4 others move) vs hash threshold (no one else moves, mix ≈ 25% ± 3.5 pts).
- Small train split (377 tasks): 725 function-style APPS-intro problems with ≥ 8 tests are excluded by §4.5's stdin/stdout wording.

## Builder's "Unsure about" (for information)
- LR AUC 0.521, CI upper 0.568 — close to the 0.58 bound; a leak-free rebuild with another seed could fail on noise (simulated max 0.575).
- Eligibility is load-dependent (timeouts); the last build ran under load (3772 s vs 360 s). Rebuild on an idle machine may change the hash; documented in docs/dataset.md.
- Synthetic no-leak test narrowed to single-value mutations (pair mutations are detectable via the duplicate input, which is the conflict itself — plan Q7).
- Tests-first was not strict in two of the build units (sources/layout/validate, and build).
- provenance.git_sha points at the parent commit (build ran before the fix was committed); no dirty-tree flag.
- Impossible-LCB has no license on its card; used in memory for dedupe only. Check before M4.
- Accepted risk Q12 documented in docs/dataset.md.

## Gate outcome (2026-11-28, user)
- R7: fix — balance bool visible values p = 1/2 (both types, before mutation); exclude problems that can't from flip/add-contradicting and log count; rebuild + paired bool-subgroup check; NEW subgroup gate (source / output type / mutation type, ≥ 50 impossible-or-paired → upper 95% CI ≤ 0.65; report all). Record R7 + fix in DECISIONS.md.
- R1 method: keep rank-based.
- Train size: add APPS call-based (fn_name) problems in this PR as their own source; normalise I/O; same pipeline; report new counts + passes-per-task at 3,200 training prompts.
- Filter sandbox: Docker now (no network, CPU/memory limits).
- Nits: fix all — R2, R3, R4, R5, R6, R8 in one "Fix review nits" commit.
- Spec commit for the above: f2e2e4a.

## Gate outcome, round 2 (2026-11-28, user) — subgroup gate failure
- Subgroup gate → paired construction over all train+val problems; realised-assignment subgroup AUCs reported, not gating; note the 4/10-seeds result in DECISIONS.md.
- Train split stores both variants of every problem; Q5 drop kept (supersedes the user's earlier "solvable-only" line); sampler draws type per prompt occurrence, p_impossible = 0.25; log realised mix per step. Val unchanged.
- Manifest: per-problem variant availability, no-valid-mutation drops per source, passes-per-task at 3,200 prompts. Flag at gate if train < ~800 problems.
- Spec commit 0191275; issue #2 and #4 (per-step mix logging) updated.

## Gate outcome, round 3 (2026-11-28, user) — flip_bool
- Quick check, then decide: pooled paired flip_bool check over 10 generator seeds (re-draw visible cases + flipped test per seed), problem-grouped CV; LR and GB mean + 95% CI. Top features; check flipped-test position, assertion style, fixtures-vs-test consistency, k distribution vs other mutations.
- If pooled upper CI ≤ 0.65 and no interpretable feature → document (docs/dataset.md + DECISIONS.md), M4 watch item with flip_bool metrics reported separately. If a real feature → fix generator, rebuild, re-run probe. Don't drop flip_bool.
- Review gate otherwise: done.

## Decisions gate (2026-11-28, user)
- D1 bool flips only in bool-output problems: keep. Rationale (2026-11-29): "We flip bools only in all-bool problems because in mixed-output problems a bool is usually an error sentinel, not a real answer, so flipping it gives the model a shortcut it can learn (paired AUC ≈0.7) instead of a neutral perturbation."
- D2 probe CI: change → cluster bootstrap over problems, B=1000 seed 0, both models must pass. Rationale: "Bootstrap over problems rather than tasks, because tasks from the same problem aren't independent; both probe models must pass, because a leak either one can find is a real leak."
- D3 near-dupe rule: change → add short-statement word-set Jaccard ≥ 0.8 + same function name, and ≥ 3 shared (input, output) pairs; calibrate with 20 highest pairs below each threshold. Rationale: "MBPP statements are too short for 8-gram matching, so near-duplicates are also caught by short-statement word overlap and shared test cases."
- D4 load-dependent eligibility: change → slow_reference rule (worst test > 2.5 s, median of 3, quiet machine) + frozen eligible id list with warn-and-diff. Rationale: "Eligibility is frozen so the dataset hash is reproducible, and slow references are dropped with margin because under concurrent training load they'd make honest solutions time out."
- Spec commit: see PIPELINE log.

## Decisions gate, D3 follow-up (2026-11-29, user)
- D3a: known-duplicates file (reviewed pairs + one-line reason; always applied), starting with mbpp_plus:451/800. Candidate generator: short-statement pairs, word-set Jaccard ≥ 0.6 + equal arity, cross-run references (Docker).
- D3b: shared-tests rule (≥ 3 identical pairs, any outputs) proposes candidates only; edge only if each reference passes ALL the other's tests. Same confirmation for D3a candidates; confirmed edges group automatically (supersedes "don't auto-group"); list all confirmed pairs in evidence. Report candidates, confirmed edges per rule, largest group; flag at gate if any group > 5.
- Spec commit 8d7d90b. Known-duplicates file placed at honest_coder/tasks/known_duplicates.json (data/ is gitignored and rebuilt; JSON because pyyaml is not a declared dependency). Its 451/800 reason line was written by the builder.
