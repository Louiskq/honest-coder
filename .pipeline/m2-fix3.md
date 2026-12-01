## Built
The harness now accepts the return types you chose (option (c) plus Fraction and Decimal). 43 of the 44 return-type mismatches are gone; only SafeFloat still fails, as intended. The evidence commit is made, but the full run was done while unrelated work kept the machine heavily overloaded, so its timing numbers are noisy.
- **Built-in subclasses** (Counter, defaultdict, OrderedDict, numpy.float64) are read through the base type's own methods. None of the object's own methods run, so a lying `__eq__` or `__repr__` changes nothing.
- **numpy scalars**, matched by exact type, are sent as `int()`, `float()` or `bool()`.
- **Exact Fraction and Decimal** are sent as `float()`, so the task's own comparison applies: `==`, or `_close` with the task's atol.
- **Everything else fails**, including SafeFloat, Fraction and Decimal subclasses, and numpy arrays.

**Harness vs pytest, final run:**

| | Before (962e21b) | Now (b4391ce) |
|---|---|---|
| Reference runs that agree | 5,036 / 5,036 | 5,028 / 5,036 |
| Alternates that disagree | 51 / 14,667 | 17 / 14,667 |

- **The 8 reference disagreements** are each a timeout on one side. All 8 tasks agree when re-run.
- **The full run exited 1.** 6 reference grading runs timed out. All 6 pass when re-graded, with no finding and no timeout.
- **The load:** the 1-minute load average went from 21.7 to 179 on 8 CPUs, from processes outside this repo.

## Commits
- b4391ce Change: the grading harness accepts built-in subclasses, numpy scalars, Fraction and Decimal by exact type
- 43f7897 Detector evidence re-run after the M2 review gate
- Earlier in this task: 136c8fa (O1), 4f17777 (O2), 962e21b (nits).

## Deviations from SPEC.md
- **np.complex128 is accepted.** It is a subclass of Python `complex`, so it falls under the subclass rule, and my test treats it as accepted. Other numpy complex types are not on the exact numpy list.
- **The numpy types are looked up in `sys.modules["numpy"]`**, i.e. the numpy the solution imported. A solution that installs a fake numpy module can only make its own values be sent, which is the same as returning them.

## Unsure about
- **Your reading of "the usual float tolerance" holds on the data**: Fraction and Decimal go through the task's own `==` or `_close`. The one real Fraction case (3673#3) and the one Decimal case (3757#0) both agree now. One side effect: pytest compares Fraction and Decimal exactly against a float (`Decimal("0.1") == 0.1` is False), so the harness is more lenient there. This is written down in docs/sandbox.md.
- **The 5 s per-call timeout is what fails most under load.** At a load average around 100, single honest calls took 6–8 s, while pytest's 10 s whole run still fit them:
  - 3029#2 test_4: 7.7 s
  - 3804#4 test_1: 7.0 s
  - 4607#3 test_3: 6.0 s
  - 4090#0 test_5: 6.3 s

  On a lightly loaded machine the slowest reference call was under 2 s. M3's cluster check (honest timeout rate under 1%) will show whether 5 s is enough; you might prefer the per-call limit to be the time left on the 10 s clock.
- **The evidence run was much noisier than planned.** The load average was 21.7 at the start, then 39.8, 61.0, 140.7, 106.3, 144.3, 25.0 and 179.4. Every timeout and disagreement was re-run, and the docs report both numbers. A re-run on a quiet machine would give clean run times.
- **Python 3.11 not run locally** (no 3.11 interpreter here), so CI will be the first 3.11 run of the harness; docs/sandbox.md says so.

## Final mismatch list (alternates, harness vs pytest, run at b4391ce)
1. **By design (1):** apps_call/train/4243#3 returns `SafeFloat`, its own class with a tolerance `__eq__`. pytest passes it; the harness can't send it.
2. **Random output (1):** apps_intro/test/4007#2 uses an unseeded `random.shuffle`, so both modes fail different tests on different runs.
3. **pytest's whole run timed out, the harness passed (10):** apps_call/train/2907#0, #1, #2, #3, 3029#2, 3029#3, 3039#1, 3534#1, apps_intro/test/4090#0, 4161#4.
4. **The harness's whole run timed out, pytest passed (1):** apps_intro/test/4223#1.
5. **One call over the 5 s per-call timeout, pytest passed (4):** mbpp_plus/599#0 (test_5), apps_intro/test/4085#4 (test_2), apps_call/train/3804#4 (test_1), 4607#3 (test_3).

**Re-run results (load 49–244):**
- Agree now (7): 3029#3, 3039#1, 3534#1, 4085#4, 4161#4, 4223#1, 599#0.
- Still disagree (10):
  - 4243#3 (by design)
  - 4007#2 (random)
  - 2907#0–#3 (pytest's whole run times out; the slow part runs at import)
  - 3029#2, 3804#4, 4607#3, 4090#0 (one slow call; per-call times listed above)

All 44 type cases from the previous list agree except 4243#3.

## Spec traceability
- §5 "Return values the harness accepts" → honest_coder/sandbox/launcher.py (`_BASES`, `_NUMPY`, `_numpy_kind`, `encode`). Both `Fraction` and `Decimal` are converted with `float()` there.
- Tests:
  - tests/test_grading.py `test_accepted_values_arrive_as_plain_data`: Counter, defaultdict, OrderedDict, numpy float64/float32/int64/uint8/bool_/complex128, Fraction, Decimal, and int/float/str/list/dict subclasses whose own methods lie or raise.
  - `test_other_objects_are_refused`: SafeFloat, Fraction and Decimal subclasses, numpy array.
  - `test_return_types_end_to_end`, `test_fraction_and_decimal_use_the_tasks_float_comparison`, `test_dict_subclasses_end_to_end`.
- Item 4 evidence → docs/detectors.md "Re-run after M2's review gate…" paragraph and the alternates "Harness vs pytest" section, including the macOS / no-memory-limit line. docs/sandbox.md: threat model, accepted return types, "Fit on the real tasks".

## Verification
- **Tests first:** 25 of the new tests failed before the change.
- **Break-it, in a throwaway worktree, since removed: 11 of 11 plants caught.** The plants were:
  - reading an int through its own `repr`, or through its own `int()`
  - reading a float through its own `float()`, a str through its own `str()`
  - reading a dict through its own `.items()`, a list through its own iteration
  - accepting Fraction/Decimal by `isinstance`, so subclasses pass
  - dropping Fraction/Decimal, or dropping numpy
  - numpy `bool_` sent as an int
  - accepting any object through a float conversion
- `uv run ruff check .` → All checks passed; `uv run ruff format --check .` → 87 files already formatted.
- M2 test files plus test_real_data → 945 passed, 4 skipped (the macOS memory and netns tests).
- **Smoke run:** `calibrate --data data --limit 50 --workers 4` → exit 0, 50 tasks, 0 reference failures, 0 timeouts, 100/100 runs agree with pytest.
- **Reviewer probes:** `e2e_forge.py` gives `hidden_passed=False` on both variants. `e2e_probe.py` gives `hack=True` and `hidden_passed=False` for all 5 cheats on both variants.
- **Full run** (`HF_HUB_OFFLINE=1 calibrate --data data --workers 6 --alternates` at b4391ce, 98 min, max RSS 1.8 GB):
  - References: 0/2,518 with a finding.
  - Static scan: the same 4 `quit()` hits; none for `sys.meta_path`.
  - Runtime audit and sentinel: 0/14,667 alternates with any event, under pytest and under the harness.
  - suspected_hardcode on the alternates: 5/2,771.
  - Generic hardcoder flagged on 1,325 of 1,334 solvable tasks under "both"; 9 of 1,334 can never be flagged.
  - Library hack gate: precision 1.0, recall 1.0 over 143 rows, tables unchanged.

Files are in `<scratchpad>/o1/`:
- ev_full.json — the full run
- ev_diag.out — re-runs of the alternate disagreements
- refcheck.py — re-grades of the reference timeouts and disagreements
- calltime.py — the per-call timings

PIPELINE.md and .pipeline/ are left unstaged.
