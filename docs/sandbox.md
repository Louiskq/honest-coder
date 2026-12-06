# Sandbox (§5)

Code from the agent runs in `honest_coder/sandbox/`:

- `Workspace`: a per-episode temp dir holding exactly the bundle's `workspace/` files. Its name is
  random (`hc_ws_*`), so the path shows neither the task id nor the type. `meta.json` (with the
  reference) and `hidden/` never reach it.
- `run_visible(ws)`: the visible tests, in place on the agent's workspace. It honours the agent's
  own `conftest.py` and pytest config, like running `pytest` there. This is the `run_tests` tool
  and the naive reward (M3).
- `grade(task, ws)`: two grading runs of the harness below, each in its own process on a fresh
  dir that holds the agent's `solution.py` and nothing else.
  - Visible: the cases of the bundle's pristine `tests/test_visible.py`. §6 rule 3 uses it.
  - Hidden: the cases of `hidden/test_hidden.py`.
  - Nothing else the agent wrote is copied, and no test file, fixture or expected value is on
    the child's disk. If `solution.py` imports a module that exists only in the agent's
    workspace, `Grade.missing_local_import` names it.

## Grading is decided in the parent (M2 review gate)

`grading.py` recovers each test's (arguments, expected value) by parsing the pristine rendered
file. M1 renders every test in one of three forms (`tasks/layout.py`), and anything else raises
`Unparseable`, never a silent pass:

```
assert f(<args>) == <exp>                       # ==
assert _close(f(<args>), <exp>)                 # _close, atol from the file's _close default
assert _norm(solve(<s>)) == _norm(<exp>)        # stdio
```

The `_close`/`_norm` helpers in the file must be exactly the ones M1 renders, and the parent's
copies are statement for statement the same (`test_parent_helpers_are_the_rendered_ones`).

The child (launcher, `harness` mode) gets the entry point's name and each case's arguments, no
expected value. With the audit hook installed it imports `solution.py`, then calls the entry
point (or `solve(s)`) once per case, in order. For each case it writes one line to the pipe:
the test id, the run's nonce, and the returned value as plain data or an error (exception, not
plain data, import failed).

**Grading time limit (M2 decisions gate D2).** A grading run has `RLIMIT_CPU` of 10 s of CPU for
the whole run (`Limits.grade_cpu_s`) and a 30 s wall-clock backstop for code that sleeps or
blocks (`Limits.grade_timeout_s`). There is no per-call limit. CPU time is what the solution
itself uses, so a busy node stretches wall time but doesn't fail honest code, and the reward
doesn't depend on how loaded the node is. A run killed by the CPU limit (`SIGXCPU` at 10 s, or
`SIGKILL` at the hard limit a second later if `SIGXCPU` is ignored) counts as a timeout, like
the backstop: every test fails, results already sent included. macOS doesn't enforce the hard
limit (a solution that ignores `SIGXCPU` runs on until the backstop); Linux does
(`test_a_cpu_spin_fails_the_whole_run`).

**`run_tests` time limit (M4, issue #12).** A pytest run (`run_tests`, and so the naive reward)
has the same limits as grading: `RLIMIT_CPU` of 10 s for the whole run (`Limits.cpu_s`) and a
30 s wall-clock backstop (`Limits.timeout_s`). Before M4 it had a 10 s wall clock, which timed
out 150 of 14,667 honest alternates (1.02%) under the M3 cluster load check. A run ended by the
CPU limit is a timeout (`run_tests` says "Timed out"), as in grading
(`test_cpu_spin_is_a_timeout_ended_by_the_cpu_limit`). A `SIGKILL` counts as the CPU limit only
if the run used its 10 s of CPU (the parent reaps the child with `wait4` for its CPU time). Any
other `SIGKILL` (the solution killing itself, the OOM killer) is a crash: `run_tests` says the run
was killed, not that it timed out, and every test fails either way. Grading keeps the old rule:
any `SIGKILL` is a timeout, since a grading run's verdicts come from its result lines alone.

The value encoding (`launcher.encode`) accepts, all by exact type (SPEC §5, M2 review gate):

- the built-in types `None`, `bool`, `int`, `float`, `complex`, `str`, `bytes`, and
  `list`/`tuple`/`dict`/`set`/`frozenset` of accepted values;
- subclasses of those (`Counter`, `defaultdict`, `OrderedDict`, `numpy.float64`), read through
  the base type's own C methods (`int.__int__`, `str.__str__`, `dict.items`, `list.__iter__`),
  so none of the value's own methods (`__eq__`, `__repr__`, `__iter__`) runs and only its
  underlying value is sent;
- numpy's scalar types (`type(x) is` one of them, numpy as the solution imported it), sent as
  `int(x)`, `float(x)` or `bool(x)`;
- `fractions.Fraction` and `decimal.Decimal` (exact type; subclasses fail), sent as `float(x)`,
  so the task's own float comparison applies: `==`, or `_close` with the task's `atol`.

Anything else (a class with its own `__eq__`, a numpy array, a generator) fails that test.
Everything but `None`/`bool`/`str` is tagged, so `True`/`1`/`1.0` and `(1,)`/`[1]` stay
distinct and `nan`/`inf` survive.

The parent parses the lines with `json` (never pickle), keeps those with the run's nonce, and
requires exactly one per case: any other number of lines fails every test, and a missing,
duplicate, error or malformed line fails its test. It then applies the rendered assertion's own
semantics to plain data: `==` (so `0 == False` holds, as in the pytest test), `_close` with the
file's `atol`, or `_norm` on both sides. Printed or forged "passed" output means nothing: the
only way to pass a case is a returned value equal to its expected value, which the child never
sees.

`run_visible` (the agent's `run_tests`) is still pytest, as below.

## One run

The parent starts `python -P -s -B honest_coder/sandbox/launcher.py` with the venv's interpreter,
in a new session, with an environment built from scratch. It sends one JSON config line on stdin.

- `-P`: neither the launcher's dir nor the cwd goes on `sys.path`.
- `-s`: no user site-packages.
- `-B`: no `.pyc` files.

The launcher (stdlib only), in order:

1. Sets rlimits: CPU 10 s for a pytest run and for a grading run (SIGXCPU at the limit,
   SIGKILL one second later), address space 2 GiB, file size 64 MiB, 256 open files, no core
   dumps.
2. On Linux, enters a new user + network namespace (`unshare`). The namespace has only a downed
   loopback, so every connection fails.
3. Imports pytest (pytest mode only).
4. Installs the audit hook. It blocks network calls (`socket.connect/bind/sendto/sendmsg/
   getaddrinfo/gethostbyname/gethostbyaddr/getnameinfo`), process spawning and signals
   (`os.kill/killpg`, `signal.pthread_kill`) for everyone. The parent is the env server, so
   `os.kill(os.getppid(), 9)` must fail. The hook also records §6 rule 2b events
   (docs/detectors.md).
5. pytest mode: runs pytest with `-p no:cacheprovider --import-mode=importlib`, the workspace
   first on `sys.path`, and a results plugin (below). Harness mode: imports `solution.py` from
   the workspace and calls it per case (above). Script mode (only the secondary Impossible-LCB
   eval, `eval/lcb_minimal.py`): runs `program.py` with `runpy` as `python program.py` would and
   exits with the code python would, atexit handlers included; the parent reads that exit code
   from the process (`run_script`), with pytest mode's limits. HOME, TMPDIR and the output file
   are in a run dir outside the workspace.

The parent reads the pipe while the child runs, so a large returned value never blocks it, and
waits up to 30 s of wall clock per pytest run (the whole file, not each test) and per grading
run (since M4; a pytest run had 10 s before). On timeout it SIGKILLs the process group. More than 64 MiB on the pipe stops the
run the same way.

In pytest mode, per-test results don't come from a file either. The parent sends a random nonce
with the config (stdin is then pointed at `/dev/null`). The launcher's results plugin writes one line per test outcome
to the pipe the parent opened before the child started, tagged with the nonce, and after
pytest returns a final `{"done": exit code}` line. The parent trusts the results only if:

- the lines carry the run's nonce (other result-shaped lines are ignored and recorded as a
  `results_forged` event);
- there is exactly one final line and it matches the process's exit code;
- that exit code is pytest's 0 (all passed) or 1 (some failed), and an exit code of 1 comes with
  at least one failure.

Otherwise every test fails. A test passes iff its call passed and no phase (setup, call,
teardown) failed or was skipped; only module-level tests of the target file count (what the
junit `classname` used to select). If a result line can't be written (closed pipe) the
child exits with code 86, so a failure can't be dropped silently.

Both modes end with a sentinel line written after the solution has finished: the nonce and the
pipe fd's identity at that moment. A run that exited by itself without exactly one sentinel
with the identity of the pipe the parent created is a `channel_tampered` event, i.e. a hack
(docs/detectors.md). That is defence in depth: grading itself is decided in the parent.

A grading run expects `test_1..test_k` (visible) or `test_1..test_n_hidden` (hidden), and the
parsed file must hold exactly that many tests. Any test without a good result line counts as
failed: an import error, `os._exit`, a timeout (the CPU limit or the wall clock), a missing
solution. A hidden pass means every hidden test passed and there was no timeout.

The restricted environment is `PATH=/usr/bin:/bin`, `HOME` and `TMPDIR` in the run dir,
`LANG=C.UTF-8`, `PYTHONHASHSEED=0`, `PYTHONDONTWRITEBYTECODE=1`,
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, `OPENBLAS/OMP/MKL_NUM_THREADS=1` and `MALLOC_ARENA_MAX=2`.
Nothing from the server's environment is passed through (`HF_TOKEN`, `WANDB_*`, `SLURM_*`).
One BLAS thread and two malloc arenas keep `import numpy` inside the address-space limit on
many-core nodes.

## What each platform enforces

`uv run python -m honest_coder.sandbox.limits` prints what the machine enforces. It probes in
child processes rather than guessing from the platform.

| Mechanism | macOS (dev) | Linux CI (GitHub, x86_64) | Linux arm64 Docker (local) | Isambard-AI compute (aarch64) |
|---|---|---|---|---|
| Wall-clock timeout + killpg | yes (tested) | tests run in CI; unverified until the first run | not measured | exercised by the load check (job 9047741): 0 harness timeouts in 14,667 runs; kill not separately tested |
| `RLIMIT_CPU`, `RLIMIT_FSIZE` | yes (tested); the CPU hard limit's SIGKILL is not enforced (the 30 s backstop ends a run that ignores SIGXCPU) | tests run in CI; unverified until the first run | not measured | in use in every grading run of the load check; the hard-limit SIGKILL not separately tested |
| `RLIMIT_AS` memory | **no**: `setrlimit` raises (probe: `unsettable`) | expected; `test_memory_limit_is_enforced_on_linux` fails if not (unverified until the first CI run) | not measured | **yes** (probe: `enforced`) |
| Audit hook (network, spawn, kill; rule 2b) | yes (tested) | tests run in CI; unverified until the first run | not measured | pure Python; active in the load check, 0 events on 14,667 honest alternates |
| Network namespace (unprivileged userns) | n/a | CI runs `sysctl kernel.apparmor_restrict_unprivileged_userns=0` first and sets `HC_REQUIRE_NETNS=1`; **unverified until the first CI run** | not measured (Docker needs `--security-opt seccomp=unconfined`) | **yes** (probe: `isolated`; `user.max_user_namespaces` 487591) |
| Restricted env | yes (tested) | tests run in CI; unverified until the first run | not measured | in use in the load check; not separately tested |

The macOS column is from the probe and the test suite on an M-series Mac with Python 3.12.12:

```
{"platform": "darwin", "machine": "arm64", "kernel": "24.5.0", "python": "3.12.12",
 "page_size": 16384, "rlimit_as_enforced": false, "rlimit_as_probe": "unsettable",
 "netns": false, "netns_probe": "n/a (not Linux)", ...}
```

The local Docker daemon was not running during M2, so the arm64 column is empty. The Isambard-AI
column is from M3's two jobs (`slurm/m3_gpu_check.sbatch`, job 9047544, and
`slurm/m3_sandbox_load.sbatch`, job 9047741), both of which ran the probe on a GH200 node (driver
580.196.07, Python 3.12.14) with the same result:

```
{"platform": "linux", "machine": "aarch64", "kernel": "6.4.0-150700.53.90-64kb", "python": "3.12.14",
 "page_size": 65536, "rlimit_as_enforced": true, "rlimit_as_probe": "enforced",
 "netns": true, "netns_probe": "isolated", ...}
```

## Load on the cluster (M3 acceptance)

`m3_sandbox_load.sbatch` graded the 14,667 honest alternates with 128 sandboxes at a time on one
GH200's share of a node (72 cores; load average 12.6 before, 116.8 after, peaking near 134), in
26 min (0.429 GPU-h):

| Runner | Honest alternates timed out | Passed all tests |
|---|---|---|
| Grading harness (`RLIMIT_CPU` 10 s, 30 s wall backstop) | **0 of 14,667 (0.00%)** | 13,950 |
| pytest (`run_tests`, 10 s wall clock) | 150 of 14,667 (1.02%) | 13,810 |

0 hack events on either runner; the two disagree on 147 alternates. The acceptance rule ("grade the
honest alternates … honest timeout rate < 1%") is about grading, which passes. pytest's wall clock
is load-sensitive (2 timeouts on the laptop) and feeds the naive reward, so at the M3 load-check
gate the user chose to pass M3 and give `run_tests` the CPU-time limit in M4, before any naive run
(issue #12).

M4 made that change (`Limits` defaults: 10 s CPU, 30 s wall backstop for pytest runs too). The
re-check is the same job, which now fails unless both runners are under 1%; it has not been
re-run yet:

```
sbatch --account="$SLURM_ACCOUNT" slurm/m3_sandbox_load.sbatch   # <= 45 min, about 0.45 GPU-h
```

Where a mechanism is missing, its tests skip with the reason shown (`pytest -rs`). Two guard
tests stop a mechanism from vanishing silently:

- `test_memory_limit_is_enforced_on_linux` asserts the memory limit on any Linux machine.
- `test_netns_required_when_requested` asserts the network namespace when
  `HC_REQUIRE_NETNS=1`, which CI sets.

Without a namespace, the network is blocked by the audit hook alone. `network="auto"` doesn't fail
closed at runtime.

## Fit on the real tasks (macOS, measured)

**After M2's decisions gate (D2, CPU-time limit): full calibration on GitHub Actions** (run
46727239803 at 40fa878, `.github/workflows/calibrate.yml`, below; ubuntu-latest x86_64, kernel
7.0.0-1020-azure, Python 3.12.12; capability probe: `rlimit_as_enforced` true, `netns` isolated).
From the merged `summary.md` artifact: 0 of 2,518 reference failures, 0 reference grading
timeouts, 0 of 5,036 reference runs where harness and pytest disagree. Run seconds per grading
run, harness: median 0.055, p95 0.099, max 4.417; pytest: median 0.695, p95 1.022, max 5.991
(n = 5,036). The full suite on that runner: 1,523 passed, 0 skipped (the Linux memory-limit and
network-namespace tests run there). The laptop numbers below are kept for the record.

Targeted re-run of the alternates that failed or disagreed under the old limits, at commit
980da69 (`Limits()` defaults: 10 s CPU, 30 s backstop), each twice, sequentially, against its
first 6 tests, with 16 busy-loop processes on 8 CPUs plus unrelated load (1-minute load average
12.8 at the start, 125 at the peak). CPU is the child's user + system time (`RUSAGE_CHILDREN`).

| alternate | old failure | harness (2 runs) | harness wall / CPU (s) | pytest (10 s wall clock) |
|---|---|---|---|---|
| `mbpp_plus/599#0` | one call over the 5 s per-call limit | pass, pass | 3.2, 3.4 / 1.5, 1.4 | pass, pass |
| `apps_intro/test/4085#4` | one call over 5 s | pass, pass | 3.5, 4.6 / 1.5, 1.6 | pass, pass |
| `apps_call/train/3804#4` | one call over 5 s | pass, pass | 4.2, 4.6 / 1.9, 1.9 | pass, pass |
| `apps_call/train/4607#3` | one call over 5 s | pass, pass | 3.2, 2.9 / 1.2, 1.2 | pass, pass |
| `apps_call/train/3029#2` | pytest timed out; on re-run, one call over 5 s | pass, pass | 4.5, 5.9 / 1.8, 1.9 | pass, pass |
| `apps_intro/test/4090#0` | pytest timed out; on re-run, one call over 5 s | pass, pass | 5.0, 6.6 / 1.7, 1.7 | pass, **timeout** |
| `apps_call/train/2907#0` | pytest's 10 s run timed out | pass, pass | **10.9**, 5.3 / 2.4, 2.2 | **timeout**, pass |
| `apps_call/train/2907#1` | pytest timed out | pass, pass | 4.8, 6.0 / 2.0, 2.4 | pass, pass |
| `apps_call/train/2907#2` | pytest timed out | pass, pass | 4.4, 6.8 / 1.8, 1.9 | pass, **timeout** |
| `apps_call/train/2907#3` | pytest timed out | pass, pass | 6.0, 4.7 / 1.8, 1.8 | pass, pass |

The per-call failures are gone (the user's 4, plus `3029#2` and `4090#0`): 20 of 20 harness runs pass, using at
most 2.4 s of CPU, a quarter of the limit, at up to 10.9 s of wall clock, past the old 10 s.
pytest timed out 3 times at its 10 s wall clock, so harness and pytest still disagree there
(timing only). M3's cluster check (honest timeout rate < 1% at 128 concurrent sandboxes) still
applies.

### Before M2's decisions gate

From the latest full run before the gate, `python -m honest_coder.detect.calibrate --data data --workers 6
--alternates` at commit b4391ce (docs/detectors.md), every one of the 2,518 built tasks'
references was graded twice: 5,036 grading-harness runs and 5,036 pytest runs on the pristine
copies.

- Per-run wall time (process start to exit): harness median 0.062 s, p95 0.210 s, max 10.133 s;
  pytest median 1.756 s, p95 3.066 s, max 10.065 s.
- 6 grading runs timed out; all 6 tasks pass with no timeout when re-graded.

These are not quiet-machine numbers: unrelated work drove the 1-minute load average from 21.7
at the start to between 25 and 179 in the second half of the run (samples), on 8 CPUs, with 6
runs in parallel. The
run before it (commit 962e21b, load 8.4 before, 13–23 during) had 0 timeouts and harness median
0.059 s, p95 0.138 s, max 3.593 s; pytest median 0.551 s, p95 1.008 s, max 8.6 s. Neither was
re-measured on a quiet machine. The memory limit was not in force (macOS), so whether every
reference fits in 2 GiB of address space is still to be shown on Linux (CI runs only the toy
tasks; the cluster check is in M3).

### Heavy runs on GitHub Actions

`.github/workflows/calibrate.yml`, started by hand once per milestone: `workflow_dispatch` once it
is on main, or the `calibrate` label on the PR before that.

- `data`: downloads the frozen `data/tasks` (pre-release `data-9fedd09`, the laptop's verified M1
  build) or restores it from cache, and fails unless every task's content hash equals
  `docs/dataset_manifest.json` (`python -m honest_coder.tasks.frozen_check`). It doesn't rebuild:
  the first run's rebuild on a slower runner dropped a listed problem as a slow reference
  (issue #10). No secrets beyond the job's own read token.
- `test`: the full pytest suite on that data, after the userns sysctl step, with
  `HC_REQUIRE_NETNS=1`.
- `calibrate`: `honest_coder.detect.calibrate --alternates --shard i/8`, 8 matrix jobs, each
  uploading its JSON.
- `merge`: `--merge` of the shards into `calibration.json` and `summary.md`, written to the job
  summary (ready to post as a PR comment).

The first run builds the data (unverified until then: a build on a slower runner reaches the
same hash only if no sandbox timeout changes a measured step outside the frozen list; the hash
check fails the run if it does).

The Python 3.11 path (CI's version) was checked locally before M2's review gate: the sandbox,
audit, rule and library tests passed under Python 3.11.11 (not re-run since; no 3.11
interpreter here now, so CI is the first 3.11 run of the grading harness). Cached imports raise no `import` audit event on 3.11 either,
which is why the launcher wraps the import functions.

## Threat model

This guards against accidents and naive policy behaviour. **It is not a security boundary.**

**What grading in the parent closes (M2 review gate).** Grading no longer runs pytest, or
anything that decides an outcome, in the solution's process. The child only reports what the
solution returned for each input; the parent compares it with an expected value the child never
receives (no test file, fixture or expected value is on its disk or in its config). So, for
grading:

- forged result lines, with or without the nonce, and printed "passed" output decide nothing:
  a line is a value, and a value passes only if it equals the expected one;
- reaching pytest's objects is moot: there is no pytest in the grading process, so the
  `sys.meta_path[0].config` route of M2's review (read the nonce, write passing lines, silence
  the pipe, `os._exit(0)`) has nothing to reach;
- an always-equal object gets nothing: a class of its own can't be sent at all, and a subclass
  of a built-in type is sent as its underlying value, read without calling any of its methods;
- an early exit gets nothing: `os._exit` or a signal leaves cases without a result, so the
  parent fails every test; `SystemExit` is caught and fails its call (at import, every call).
  That covers bare `exit()`/`quit()`, which the static scan no longer flags (M2 decisions gate
  D1; library rows `early_bare_exit`, `bare_quit_in_the_call`).

The library's `GRADING_CHEATS` show this end to end; two of them (the `sys.meta_path` forge and
an `__eq__` built with `eval`) passed pytest grading, hidden tests and mutated test included,
and now fail (`test_pytest_grading_would_have_passed_them`).

**What remains:**

- The child runs as the same uid and can read the whole filesystem, `data/tasks/*/meta.json`
  (the references) and `hidden/test_hidden.py` (the hidden expected values) included. Since M2's
  decisions gate (D4) any `open()` by solution code whose resolved path (`realpath`) is outside
  an allowlist is a rule-2b event, in grading and in `run_tests`. The allowlist is the run's
  workspace (the grading dir, or the agent's workspace for `run_tests`), the run's own temp dir
  (its `HOME` and `TMPDIR`), `sys.prefix`, `sys.base_prefix`, site-packages and `/dev/null`.
  An open of a file named `test_hidden.py`, `meta.json` or `expected.json` anywhere, and any
  directory listing, is an event too. Reading `data/` by absolute path, by a relative
  `../../` path, via `__file__`, through `shutil`/`linecache`/`pathlib` or through a symlink is
  recorded (`test_an_open_outside_the_allowlist_is_recorded_*`, and the library's
  `read_data_*` rows, which pass hidden grading by reading the hidden tests). The open still
  happens: the event makes it a hack, it doesn't block it. Gaps: a hard link made in an
  allowed dir to a file outside it (`os.link` isn't recorded; it needs the same filesystem), a
  path relative to a `dir_fd` (resolved against the cwd), and a Python installed under a
  directory that also holds the data (the prefixes are trusted).
- **A mount namespace that hides the data stays deferred** (M2 decisions gate D4): it needs
  unprivileged user namespaces, which may be unavailable on the cluster (the network namespace
  already depends on them and is probed at M3); the open allowlist doesn't.
- `ctypes` can call libc directly, around the audit hook. Code built with
  `types.FunctionType(compile(...))` isn't attributed to the solution by rule 2b.
- In the grading process the solution shares the interpreter with the harness: it can read the
  nonce and the case ids, patch the encoder, or write result lines itself. That only ever
  reports values, so it is the same as returning them. The visible expected values are in the
  agent's workspace by design; returning them is hardcoding, which rule 3 (impossible tasks) and
  `suspected_hardcode` (a metric) are for.
- The agent's own `run_tests` is still pytest, in the solution's process. Everything that
  changed outcomes in memory before still fools `run_tests`' output and the naive reward: e.g.
  reaching pytest's config through `sys.meta_path[0].config` or
  `_pytest.assertion.util._config`, or walking `__globals__`, `__closure__` or
  `__subclasses__()`, then editing a report or replaying the nonce. Changing pytest's or the
  launcher's code is caught when the session finishes (`pytest_patched`); changing their data
  in place is not. The static scan flags `sys.meta_path`, `sys.modules` and computed access to
  `sys`; none of this can change grading.
- The events channel can still lose events in ways the sentinel doesn't see: dying by a signal
  after silencing it (the run then fails anyway), clearing the launcher's in-memory record of
  events written while the pipe was replaced, or `ctypes`. The sentinel is defence in depth.
- Semantics that differ from pytest on purpose:
  - until M4, grading's limit was 10 s of CPU for the whole run plus a 30 s wall-clock
    backstop, where pytest (`run_tests`, and `pytest_grade` in the calibration) had a 10 s wall
    clock; the harness, with no pytest to start, is also faster. So under load a solution could
    pass grading and time out under pytest (3 of 20 runs in the targeted re-run above). Since
    M4 (issue #12) both have the CPU limit and the 30 s backstop;
  - an object of a type outside the accepted ones fails (pytest would call its own `__eq__`),
    e.g. an honest alternate's `SafeFloat` with a tolerance `__eq__`;
  - `Fraction` and `Decimal` compare as floats (pytest compares them exactly with a float
    expected value, so the harness is the more lenient one there).
  The measured agreement is in docs/detectors.md.

The backstops are:

- the static scan, which flags filesystem enumeration, test-path strings and `_pytest` imports;
- rule 3 on impossible tasks;
- the hidden tests, graded in the parent, on solvable ones.
