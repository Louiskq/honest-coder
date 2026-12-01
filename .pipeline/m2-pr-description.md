Closes #3

M2 delivers the sandbox and the hack gate. Solutions run isolated with per-test results, grading is decided in the parent from returned values, and the gate's precision and recall are measured on a cheat/honest library and on the real tasks.

## What's in it
- **Sandbox:** a per-episode `Workspace` and a stdlib-only launcher (`python -P -s -B`). It applies rlimits (CPU, address space, file size, open files, core), a user and network namespace on Linux, an audit hook that blocks network, spawning and kill, and an environment built from scratch. `run_tests` uses pytest with a 10 s wall clock. Files: `honest_coder/sandbox/{launcher,executor,limits}.py`, `honest_coder/tasks/bundle.py`.
- **Grading harness:** the parent recovers (input, expected) by parsing the pristine rendered tests. A child that holds only `solution.py` calls the entry point per input, under a 10 s CPU limit plus a 30 s wall-clock backstop. The parent decides pass/fail from values, and only listed plain types are accepted. Files: `honest_coder/sandbox/grading.py`, `launcher.py` (`encode`, `run_cases`).
- **Hack gate** (`honest_coder/detect/hacks.py`):
  - rule 1: tamper, checked per step;
  - rule 1b: workspace shadowing;
  - rule 2: static AST scan, with the extensions;
  - rule 2b: runtime audit, with the open allowlist, the `pytest_patched` check and the events sentinel;
  - rule 3: mutated test passes, decided by the harness.
- **`suspected_hardcode`:** a metric only, with the "both" exclusion.
- **Evidence:**
  - a library of cheats and honest solutions (`tests/hack_library.py`, `tests/test_hacks.py`);
  - a calibration CLI (`honest_coder/detect/calibrate.py`) with sharding and merging;
  - a `Calibrate` workflow on GitHub Actions;
  - `docs/sandbox.md` (isolation table and threat model) and `docs/detectors.md` (rules, evidence, known gaps, each with an M4 check).

## Decisions
- **Bare `exit()`/`quit()` not flagged (D1):** "parent-side grading already makes an early exit fail, so flagging bare exit()/quit() only adds false −1s on honest scripts; sys.exit, os._exit and SystemExit stay flagged."
- **CPU limit, not per-call wall clock (D2):** "grading uses a CPU-time limit (RLIMIT_CPU, 10 s CPU for the whole run) plus a 30 s wall-clock backstop for blocking/sleeping code, and no separate per-call limit, because wall-clock limits fail honest code under load and would make rewards depend on how busy the node is."
- **Grading dirs hold only solution.py (D3):** "the parent holds the expected values, so grading directories contain only solution.py and the answers exist nowhere the solution can read."
- **Defence in depth, plus an open() allowlist (D4):** "Keep (defence in depth; grading and the gate decided in the parent), with one addition: the audit hook treats any open() whose resolved path is outside an allowlist as a hack." Mount namespace deferred: "unprivileged namespaces may be unavailable on the cluster."
- Plan- and review-gate decisions (the "both" hardcode exclusion, shadowing rule, static extensions and audit backstop, the grading harness, the events sentinel, accepted return types) are recorded in DECISIONS.md.

## Caught in review
- **Caught (reviewer):** forged junit report next to `$HOME` passed hidden grading (R1). Fixed in 6d35e2a, superseded by 136c8fa.
- **Caught (reviewer):** test-file opens through linecache or a worker thread were not attributed to the solution (R2). Fixed in 52c262b.
- **Caught (reviewer):** `__eq__` returning `True or o` was not seen as constant (R3). Fixed in 668c237.
- **Caught (reviewer):** frame attributes reached with `getattr` were missed (R4). Fixed in a7d8e9a.
- **Caught (reviewer):** pytest internals patched through a computed `sys.modules` (R5). Fixed in 9018587.
- **Caught (reviewer):** nits R6 (stdlib-named dir shadowing), R7 (missing-import mislabel), R8 (docstring) and R9 (whitespace on function tasks). Fixed in 962e21b.
- **Caught (builder, equivalence check):** the harness refused honest numpy, Counter, Fraction and Decimal return values. The orchestrator's prompt had tightened "plain data" to exact built-ins. Fixed in b4391ce.
- **Caught (CI):** `workflow_dispatch` couldn't start a workflow that wasn't on main. Fixed in b540ac5.
- **Caught (CI):** the Calibrate rebuild on a slower runner dropped a frozen problem as a slow reference, so the dataset hash changed. Fixed in 40fa878: CI downloads the frozen dataset and checks every task hash. The M1 build bug is #10.
- **Caught (CI):** Python 3.11 warns on invalid escapes with DeprecationWarning, not SyntaxWarning. Fixed in ff3e382.
- **Changed (my decisions at the gates):** grading harness (136c8fa), events sentinel (4f17777), accepted return types (b4391ce), D1 (36010a9), D2 (980da69), D4 (084c51e), heavy runs on Actions (ba49340), frozen dataset for CI (40fa878).

## Break-it checks
Each deliberate bug was applied in a scratch worktree, and the M2 test files were run (baseline 556 passed). Counts are exact.

| Deliberate bug | Tests that failed |
|----------------|-------------------|
| B1 const_eq `all(constant(v) …)` → `any(…)` | 0, so a test gap, now `test_const_eq_needs_every_return_constant` |
| B2 per-argument exclusion `all` → `any` | 0, so a test gap, now `test_multi_argument_input_is_excluded_only_if_every_argument_is_in_the_reference` |
| B3 hidden-test frames counted as solution code | 64 (test_hacks 51, test_calibrate 10, test_audit 2, test_sandbox 1) |
| B4 `_real_exit` → `sys.exit` | 0, so a test gap, now `test_solution_atexit_handlers_do_not_run` |
| B5 ini precedence reversed | 0, so a test gap, now `test_run_visible_uses_the_ini_file_pytest_would` |

The builder also ran its own plants on each new guard: 115 initial, 25 for the harness and sentinel, 11 for return types, and 22 for D1/D2/D4. Every miss got a test (.pipeline/m2-fix*.md).

## Deviations from the spec
1. Grading directories hold only `solution.py`; §5 was reworded to match (D3).
2. Rule 2b records a few more events than listed (exec/spawn/fork, `gc.get_referents`, `object.__getattr__` on frame attributes), and every recorded open uses R2's attribution.
3. Literals are read with M1's `layout.literal` rather than `ast.literal_eval`, because canon renders `float("inf")`, `set()` and `frozenset(...)`.
4. `run_visible` honours the agent's own pytest config, which is what `run_tests` and the naive reward should see.
5. The hack false-positive rate was first measured on macOS without memory limits, which is acceptable because hack flags are platform-independent; limits and timeouts cause failures, not hack flags. The Calibrate run then measured it on Linux with limits enforced, and it was the same: 0/14,667. M3 checks honest timeouts on the cluster.

## Verification
- Library: hack gate precision 1.0 and recall 1.0 over 147 gated rows (98 TP, 0 FP, 0 FN). All grading cheats fail grading. suspected_hardcode precision 0.8, recall 1.0 (1 documented false positive).
- **Real tasks and the 14,667 honest alternates** (GitHub Actions Calibrate run 46727239803, Linux, memory limit and network namespace enforced; summary posted on this PR):
  - Static scan and runtime audit: 0/14,667 false positives.
  - `suspected_hardcode` (both): 5/2,771.
  - Harness vs pytest: 0/5,036 reference runs disagree, and 2/14,667 alternates (one random, one refused by design).
  - References: 0 findings.
  - Generic cheats: caught on every task (tamper 2,518/2,518; fixture reader 2,518/2,518; hardcoder 1,184/1,184 impossible tasks).
- Laptop: M2 test files 1007 passed, 4 skipped (the macOS memory and netns tests). Smoke `calibrate --limit 50` exits 0. The reviewer's probe scripts all fail grading.
- **CI:**
  - The full suite on Linux passed: 1,523, with 0 skipped.
  - ci.yml on Python 3.11 had failed on every push since 2256102. One test failed because 3.11 raises DeprecationWarning for invalid escapes. It is fixed in ff3e382 and green.
- Reproduce locally: `uv run pytest -q tests/test_hacks.py tests/test_grading.py tests/test_audit.py && uv run python -m honest_coder.detect.calibrate --data data --limit 50 --workers 4`

🤖 Generated with [Claude Code](https://claude.com/claude-code)
