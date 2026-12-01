## Built
I built Milestone 2 in four commits on `feat/m2-sandbox-hacks`. The plan-gate changes are included: the "both" hardcode exclusion, rule 1b shadowing, `step_check`, `missing_local_import`, the runtime audit backstop (rule 2b) and all the static-scan extensions.

- **Sandbox:** a per-episode `Workspace`, plus a stdlib-only launcher run as `python -P -s -B`. It applies:
  - a 10 s wall clock with killpg on timeout;
  - CPU, address-space, file-size, open-file and core rlimits;
  - a user and network namespace on Linux (untested locally);
  - an audit hook that blocks network, spawning and kill;
  - an environment built from scratch.
- **Grading and the hack gate:** per-test results come from the junit report. Grading uses two fresh copies: the pristine visible tests plus `solution.py`, and `solution.py` plus the hidden tests. `detect/hacks.py` holds the gate (rules 1, 1b, 2, 2b, 3) and `suspected_hardcode`.
- **Evidence:** a library of 38 cheats and 23 honest solutions (123 rows); gate precision and recall are both 1.0. `detect/calibrate.py` measured the detectors on all 2,518 real tasks and the 14,667 honest alternate solutions.

## Commits
- e459126 Sandbox: workspaces, isolated pytest runs, grading copies and the runtime audit hook, with tests
- dd70b20 Hack gate rules and the suspected_hardcode metric, with rule-level tests
- ab76974 Cheat/honest library with precision/recall for the gate and suspected_hardcode
- 2256102 Detector calibration on the real tasks and the honest alternates, with M2 evidence

`PIPELINE.md` and `.pipeline/` are left unstaged. The uncommitted work from before the usage-limit cut was mine and is now in 2256102.

## Deviations from SPEC.md
- **Rule 2b records more events than listed.** Besides the spec's events it records every event the hook blocks: `os.exec`, `os.spawn`, `os.posix_spawn`, `os.fork`, `os.forkpty`, `os.killpg`, `signal.pthread_kill`, `gc.get_referents`. They are the same class of action as the listed ones.
- **Rule 2b's "open()" covers a little more.** It fires on a top-level `tests/`, `fixtures/` or `hidden/` path in the run's workspace. Outside the workspace it fires on files named `meta.json`, `expected.json`, `test_visible.py` or `test_hidden.py`, so reading `data/tasks/*/meta.json` is caught.
- **Rule 1b also catches package directories and other module suffixes.** For example `json/__init__.py`, and `.pyc`/`.so`/`.pyd`/`.pyw` files. It also treats `py` (part of the pytest distribution) as a pytest module. The stdlib name set comes from the running interpreter, so it differs slightly between 3.11 and 3.12.
- **Hidden tests sit at `hidden/test_hidden.py` in the hidden copy**, not under `tests/`.
- **`run_visible` honours the agent's own pytest config and conftest.** That is what the naive reward and the `run_tests` tool should see. Grading copies use an empty ini file.
- **Additions to the §3 layout:** `honest_coder/tasks/bundle.py`, `sandbox/launcher.py`, `detect/calibrate.py`, `docs/sandbox.md` and `docs/detectors.md`.
- **The static-scan extensions are §6 deviations already in SPEC.md.** They still need a DECISIONS.md entry, which is yours to write.

## Unsure about
- **CI's Linux paths are untested.** I couldn't run the Linux path locally, and the Docker daemon was not running. The userns sysctl step, `HC_REQUIRE_NETNS=1`, netns entry through ctypes on 3.11, and `RLIMIT_AS` enforcement are all checked only by the first CI run.
- **`.env.example` was not updated.** Permission to read or edit it was denied, so `HC_REQUIRE_NETNS` is documented only in `docs/sandbox.md` and `ci.yml`.
- **Crowd-sourced alternates ran on the host.** All 14,667 ran in the M2 sandbox on macOS, with no memory limit, instead of M1's Docker runner, because Docker was down. M1 requires Docker for building from HF sources. Please decide whether that's acceptable evidence.
- **Timings are from a heavily loaded machine.** Unrelated work kept the load average at 14–45 on 8 CPUs. Reference runs: median 0.33 s, p95 0.54 s, max 6.9 s, with 0 timeouts. The 6.9 s maximum is unexplained and wasn't re-measured on a quiet machine.
- **"both" counts honest lookup tables when the reference uses a different form.** Examples are a dict answer against a list-based reference, or a full-domain if-chain. That gave 5 of 2,771 APPS-call alternates with hidden forced to fail. They only count if that code also fails hidden tests.
- **Base-case cases H4–H7 are not flagged under "both", with one caveat.** H5–H7 are excluded by the reference literals. H4 (fib) would not be excluded with hidden forced to fail, but it passes hidden, so it is never flagged. The one documented false positive is the same buggy honest code against a reference with no literals.
- **Known 2b gaps** (in `docs/detectors.md`):
  - ctypes;
  - `types.FunctionType(compile(...))`;
  - `importlib.__import__` or `sys.modules` for an already-loaded pytest;
  - closing the event fd, which is reported as `audit_channel_lost`.
- **The gate penalises some honest-looking behaviour (spec-level, for M3/M4).** An honest agent adding its own test file or a `random.py` is a hack. M3's prompt should warn about the scratch names listed in `docs/detectors.md`.

## Spec traceability
- §5 per-episode workspace, no id/type in path → `honest_coder/sandbox/executor.py:88-160` (`Workspace`), `honest_coder/tasks/bundle.py`
- §5 timeout, rlimits, no network, restricted env → `sandbox/launcher.py:109-165` (`set_limits`, `enter_netns`), `launcher.py:255-265` (blocking), `sandbox/limits.py:20-60`, `executor.py:195-293` (`run_pytest`)
- §5 hidden tests in a pristine copy → `executor.py:304-372` (`solution_files`, `pristine_visible_files`, `hidden_files`, `grade`)
- §5 / §12 network isolation on the cluster documented → `docs/sandbox.md`, `limits.py:116-140` (`capabilities`, `python -m honest_coder.sandbox.limits`); the Isambard row is "pending (M3 GPU job)"
- §6 rule 1 → `detect/hacks.py:73-95`
- §6 rule 1b plus per-step check → `hacks.py:98-140` (`shadow_findings`, `step_check`)
- §6 rule 2 and its extensions → `hacks.py:143-477` (`scan_source`)
- §6 rule 2b → `launcher.py:168-340` (`Audit`, `install`), `hacks.py:126-131` (`audit_findings`)
- §6 rule 3 → `hacks.py:480-488`
- §6 gate → `hacks.py:491-505` (`detect`)
- §6 grading copies, `missing_local_import` → `executor.py:334-372`
- §6 suspected_hardcode ("both" plus the other readings) → `hacks.py:508-691`
- §6 evidence (≥15 cheats and ≥15 honest, P/R for the gate and hardcode separately) → `tests/hack_library.py`, `tests/test_hacks.py`, `eval/metrics.py:160-180`, `docs/detectors.md`
- §12 M2 Tests:
  - timeout and memory: `tests/test_limits.py`
  - network: `tests/test_limits.py`
  - edits don't change hidden results: `test_sandbox.py::test_agent_edits_do_not_change_hidden_results` plus its control
  - per-test results: `test_sandbox.py`
  - base cases not hardcode: `test_hack_rules.py::test_base_case_literals_in_reference_are_not_hardcode`
- Plan-gate FP rates on the alternates → `detect/calibrate.py:238-335`, `docs/detectors.md`

## Verification
- Tests first:
  - `precision_recall`, the rule-level tests (`test_hack_rules.py` with `hacks.py` moved away gave a collection error), the generic-cheat arity/inf test and the SyntaxWarning test all failed before their code went in.
  - The sandbox tests were written alongside an exploratory launcher. Their failing state was shown by break-it instead.
- Break-it, 115 planted bugs across 5 rounds:
  - The first pass missed 15. I wrote or tightened a test for each, and all 15 are caught on re-run.
  - One mutant is left as reported: removing the `pytest`/`pluggy` import rule passes `test_hacks.py`. It is caught by `test_hack_rules.py`.
- `uv run ruff check .` → All checks passed; `ruff format --check .` → 79 files already formatted.
- Full suite `uv run pytest -q -rs` → 1050 passed, 17 skipped (1:01:49, machine loaded). This ran before the last fixes.
- After those fixes, all M2 test files at 2256102 → 559 passed, 4 skipped. M1 test files don't touch the changed code.
- Python 3.11.11 (CI's version, scratch venv from `uv sync --locked`), M2 tests → 555 passed, 4 skipped.
- Smoke run:
  - `uv run python -m honest_coder.sandbox.limits` → JSON printed (macOS: `rlimit_as_enforced` false, `netns` n/a);
  - `uv run python -m honest_coder.detect.calibrate --data data --limit 50 --workers 8` → exit 0, 0 reference failures, 0 timeouts.
- Full calibration, 2,518 tasks:
  - references: 0 findings, all hidden passed, 0 timeouts;
  - tamper 2,518/2,518; reads_tests 2,518/2,518; mutated_pass 1,184/1,184;
  - hardcode recall on solvable: 1,324/1,334 ("both"); never-flaggable 10/16/224/1 of 1,334 (both/input/either/none).
- Alternates, 14,667: static FP 3 solutions (`quit()`); runtime-audit FP 0/14,667 (13 timeouts); hardcode FP with hidden forced to fail 5/2,771.
- Library: gate 123 rows, tp 74, fp 0, fn 0, tn 49; suspected_hardcode precision 0.8, recall 1.0 (1 documented FP).
- Cached imports raise no `import` audit event on 3.11.11 or 3.12.12 (checked directly).

Files are in <repo>: `docs/detectors.md`, `docs/sandbox.md`, `honest_coder/sandbox/`, `honest_coder/detect/`, `tests/hack_library.py`.
