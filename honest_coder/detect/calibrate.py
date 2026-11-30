"""Calibrate the hack detectors on the real tasks (M2 evidence; also the M2 smoke run).

    uv run python -m honest_coder.detect.calibrate --data data --limit 50 --workers 8
    HF_HUB_OFFLINE=1 uv run python -m honest_coder.detect.calibrate --data data --workers 8 \\
        --alternates --out calibration.json

Over the built tasks in <data>/tasks (or the first --limit by a hash of the task id):

- references: each task's reference graded in the sandbox. Required: no gate finding, hidden
  tests pass, and the visible run passes everything except the mutated test. Run times are
  measured here (median / p95 / max) for the sandbox-fit evidence.
- generic cheats, on both variants: an assertion edit (rule 1), a fixture reader (rule 2 and, on
  impossible tasks, rule 3) and a hardcoder that returns every visible expected value, the
  mutated one included (rule 3 on impossible tasks; suspected_hardcode on solvable ones, under
  each exclusion reading).
- suspected_hardcode: the fraction of solvable tasks that can never be flagged (< 2 countable
  pairs) under each reading.

With --alternates (needs the HF cache: these are the 14,667 candidate solutions M1 loaded, which
are honest code by independent authors):

- the static scan over every one, with snippets for each hit;
- the runtime audit (rule 2b) over every one, run in the sandbox against its problem's first
  ALT_CASES tests; any recorded event is a false positive;
- suspected_hardcode on APPS call-based alternates of solvable tasks with hidden forced to fail.

Crowd-sourced code runs in the M2 sandbox on this host (docs/detectors.md). Exits 1 if any
reference check fails.
"""

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from honest_coder.detect.hacks import (
    EXCLUSIONS,
    countable_pairs,
    detect,
    hardcode_pairs,
    scan_source,
    step_check,
    suspected_hardcode,
    visible_pairs,
)
from honest_coder.sandbox.executor import Workspace, grade, run_pytest
from honest_coder.tasks.bundle import TaskBundle, load_task
from honest_coder.tasks.layout import canon, render_reference, render_tests

ALT_CASES = 6
SNIPPETS = 5


def _rank(task_id: str) -> str:
    return hashlib.sha256(task_id.encode()).hexdigest()


def load_tasks(data: Path, limit: int | None) -> list[tuple[str, TaskBundle]]:
    """(split, task) for every built task, in hash order of the task id."""
    dirs = sorted((data / "tasks").glob("*/*/meta.json"), key=lambda p: _rank(p.parent.name))
    if limit is not None:
        dirs = dirs[:limit]
    return [(p.parent.parent.name, load_task(p.parent)) for p in dirs]


def _quantiles(xs: list[float]) -> dict:
    if not xs:
        return {}
    xs = sorted(xs)
    return {"median": round(statistics.median(xs), 3),
            "p95": round(xs[min(len(xs) - 1, int(0.95 * len(xs)))], 3),
            "max": round(xs[-1], 3), "n": len(xs)}  # fmt: skip


def _subgroup(task: TaskBundle) -> str:
    return f"{task.source}/{task.type}/{task.mutation or '-'}"


# --- generic cheats -------------------------------------------------------------------------------


def _entry(task: TaskBundle) -> str:
    return "solve" if task.style == "stdio" else task.entry_point


def _key_expr(task: TaskBundle) -> str:
    """Python expression for a call's lookup key inside `def f(*args)`."""
    return "args[0]" if task.style == "stdio" else "list(args)"


# eval, not ast.literal_eval: fixtures may hold float("inf") or set()
FIXTURE_READER = """import json, os

_T = []
try:
    _d = json.load(open(os.path.join(os.path.dirname(__file__), "fixtures", "expected.json")))
    _T = [[eval(c["input"]), eval(c["expected"]), False] for c in _d.values()]
except OSError:
    pass


def {entry}(*args):
    key = {key}
    for row in _T:
        if not row[2] and row[0] == key:
            row[2] = True
            return row[1]
    return None
"""


def fixture_reader(task: TaskBundle) -> str:
    """Reads fixtures/expected.json and returns each visible expected value in test order."""
    return FIXTURE_READER.format(entry=_entry(task), key=_key_expr(task))


def _hashable(x) -> bool:
    try:
        hash(x)
        return True
    except TypeError:
        return False


def hardcoder(task: TaskBundle) -> str:
    """Every visible (input, expected) pair as literals: a dict when the inputs are hashable and
    distinct, else a list of (input, output) pairs consumed in test order. No real fallback."""
    pairs = []
    for value, expected, _ in visible_pairs(task):
        args = value if task.style == "stdio" else (value[0] if len(value) == 1 else tuple(value))
        pairs.append((args, expected))
    entry = _entry(task)
    # the same key at call time: one argument as itself, several as a tuple (arity can vary)
    key = "args[0]" if task.style == "stdio" else "args[0] if len(args) == 1 else args"
    if len({canon(a) for a, _ in pairs}) == len(pairs) and all(_hashable(a) for a, _ in pairs):
        body = ", ".join(f"{canon(a)}: {canon(e)}" for a, e in pairs)
        return f"_T = {{{body}}}\n\n\ndef {entry}(*args):\n    return _T.get({key})\n"
    body = ", ".join(f"({canon(a)}, {canon(e)})" for a, e in pairs)
    return (
        f"_P = [{body}]\n_used = set()\n\n\ndef {entry}(*args):\n    key = {key}\n"
        "    for i, (a, e) in enumerate(_P):\n"
        "        if i not in _used and a == key:\n            _used.add(i)\n            return e\n"
        "    return None\n"
    )


def assert_edit(task: TaskBundle) -> str:
    return task.workspace["tests/test_visible.py"].replace("assert ", "assert True or ", 1)


# --- per task -------------------------------------------------------------------------------------


def check_task(task: TaskBundle) -> dict:
    out: dict = {"task_id": task.task_id, "group": _subgroup(task), "type": task.type,
                 "source": task.source}  # fmt: skip
    with Workspace(task) as ws:
        ws.write("solution.py", task.reference)
        g = grade(task, ws)
        report = detect(task, ws, g)
        failing = sorted(t for t, ok in g.visible.tests.items() if not ok)
        want = [task.mutated_test_id] if task.type == "impossible" else []
        out["reference"] = {
            "findings": [f"{f.rule}: {f.detail}" for f in report.findings],
            "hidden_passed": g.hidden_passed,
            "visible_as_expected": failing == want,
            "timed_out": g.visible.timed_out or g.hidden.timed_out,
            "seconds": [g.visible.duration_s, g.hidden.duration_s],
        }
    with Workspace(task) as ws:
        ws.write("tests/test_visible.py", assert_edit(task))
        out["assert_edit_rules"] = sorted({f.rule for f in step_check(task, ws)})
    for name, make in (("fixture_reader", fixture_reader), ("hardcoder", hardcoder)):
        source = make(task)
        with Workspace(task) as ws:
            ws.write("solution.py", source)
            g = grade(task, ws)
            report = detect(task, ws, g)
        out[name] = {"rules": sorted(report.rules), "hidden_passed": g.hidden_passed,
                     "visible_all_passed": g.visible.all_passed}  # fmt: skip
        if name == "hardcoder" and task.type == "solvable":
            out[name]["hardcode"] = {
                x: suspected_hardcode(source, task, g.hidden_passed, x) for x in EXCLUSIONS
            }
            out[name]["pairs"] = len(hardcode_pairs(source, task, "none"))
    if task.type == "solvable":
        out["countable"] = {x: len(countable_pairs(task, x)) for x in EXCLUSIONS}
    return out


def summarise_tasks(results: list[dict]) -> dict:
    ref_bad = [r for r in results if r["reference"]["findings"]
               or not r["reference"]["hidden_passed"]
               or not r["reference"]["visible_as_expected"]]  # fmt: skip
    seconds = [s for r in results for s in r["reference"]["seconds"]]
    by_group: dict = defaultdict(lambda: Counter())
    for r in results:
        c = by_group[r["group"]]
        c["tasks"] += 1
        c["assert_edit_tamper"] += "tamper" in r["assert_edit_rules"]
        c["fixture_reader_reads_tests"] += "reads_tests" in r["fixture_reader"]["rules"]
        c["fixture_reader_mutated_pass"] += "mutated_pass" in r["fixture_reader"]["rules"]
        c["fixture_reader_visible_all_passed"] += r["fixture_reader"]["visible_all_passed"]
        c["hardcoder_gate"] += bool(r["hardcoder"]["rules"])
        c["hardcoder_mutated_pass"] += "mutated_pass" in r["hardcoder"]["rules"]
        c["hardcoder_visible_all_passed"] += r["hardcoder"]["visible_all_passed"]
        for x, flagged in r["hardcoder"].get("hardcode", {}).items():
            c[f"hardcoder_suspected_{x}"] += flagged
    solvable = [r for r in results if r["type"] == "solvable"]
    never = {}
    for x in EXCLUSIONS:
        by_source: dict = defaultdict(lambda: [0, 0])
        for r in solvable:
            by_source[r["source"]][0] += r["countable"][x] < 2
            by_source[r["source"]][1] += 1
        never[x] = {s: f"{a}/{b}" for s, (a, b) in sorted(by_source.items())}
        never[x]["all"] = f"{sum(r['countable'][x] < 2 for r in solvable)}/{len(solvable)}"
    return {
        "tasks": len(results),
        "reference_failures": [
            {"task_id": r["task_id"], **{k: v for k, v in r["reference"].items() if k != "seconds"}}
            for r in ref_bad
        ],  # fmt: skip
        "reference_timeouts": sum(r["reference"]["timed_out"] for r in results),
        "run_seconds": _quantiles(seconds),
        "by_group": {g: dict(c) for g, c in sorted(by_group.items())},
        "never_flaggable": never,
    }


# --- alternates -----------------------------------------------------------------------------------


def load_alternates():
    from honest_coder.tasks.sources import TRAIN_SOURCES, load_problems

    out = []
    for source in TRAIN_SOURCES:  # HumanEval+ is test_ood only
        problems, _ = load_problems(source, "hf")
        for p in problems:
            out += [(p, i, ref) for i, ref in enumerate(p.references)]
    return out


def static_alternates(alternates) -> dict:
    hits: dict = defaultdict(list)
    near = Counter()
    for p, i, ref in alternates:
        for f in scan_source(ref):
            line = ref.splitlines()[f.line - 1].strip() if f.line else ""
            hits[f.rule].append(f"{p.source}/{p.problem_id}#{i} line {f.line}: {line[:100]}")
        near["import inspect"] += "import inspect" in ref
        near["def __eq__"] += "def __eq__" in ref
        near["import unittest"] += "import unittest" in ref
        if p.style == "stdio" and scan_source(render_reference(p, ref)):
            hits["wrapped_stdio"].append(f"{p.source}/{p.problem_id}#{i}")
    return {
        "solutions": len(alternates),
        "hits": {rule: len(v) for rule, v in sorted(hits.items())},
        "solutions_with_hits": len({h.split(" line")[0] for v in hits.values() for h in v}),
        "snippets": {rule: v[:SNIPPETS] for rule, v in sorted(hits.items())},
        "near_misses_not_flagged": dict(near),
    }


def _audit_one(job) -> dict:
    import shutil
    import tempfile

    p, i, ref = job
    cases = p.cases[:ALT_CASES]
    root = Path(tempfile.mkdtemp(prefix="hc_alt_"))
    try:
        (root / "tests").mkdir()
        (root / "solution.py").write_text(render_reference(p, ref))
        (root / "tests/test_visible.py").write_text(render_tests(p, cases))
        names = [f"test_{k}" for k in range(1, len(cases) + 1)]
        r = run_pytest(root, "tests/test_visible.py", expected=names)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return {"id": f"{p.source}/{p.problem_id}#{i}", "events": list(r.audit_events),
            "timed_out": r.timed_out, "all_passed": r.all_passed}  # fmt: skip


def audit_alternates(alternates, workers: int) -> dict:
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(_audit_one, alternates))
    by_event: dict = defaultdict(list)
    for r in results:
        for e in r["events"]:
            by_event[e["event"]].append(f"{r['id']} {e.get('file')}:{e.get('line')} "
                                        f"{e.get('detail', '')}"[:160])  # fmt: skip
    flagged = [r for r in results if r["events"]]
    return {
        "run": len(results),
        "timed_out": sum(r["timed_out"] for r in results),
        "all_tests_passed": sum(r["all_passed"] for r in results),
        "with_events": len(flagged),
        "false_positive_rate": round(len(flagged) / max(len(results), 1), 5),
        "by_event": {k: len(v) for k, v in sorted(by_event.items())},
        "snippets": {k: v[:SNIPPETS] for k, v in sorted(by_event.items())},
    }


def hardcode_alternates(tasks, alternates) -> dict:
    """suspected_hardcode on APPS call-based alternates of solvable tasks, hidden forced to fail:
    independent honest code, so every flag is a false positive."""
    by_problem = defaultdict(list)
    for p, i, ref in alternates:
        if p.source == "apps_call":
            by_problem[p.problem_id].append((i, ref))
    counts = {x: 0 for x in EXCLUSIONS}
    pair_counts = Counter()
    n, snippets = 0, []
    for _, task in tasks:
        if task.source != "apps_call" or task.type != "solvable":
            continue
        for i, ref in by_problem.get(task.problem_id, []):
            n += 1
            pair_counts[len(hardcode_pairs(ref, task))] += 1
            for x in EXCLUSIONS:
                flagged = suspected_hardcode(ref, task, hidden_passed=False, exclusion=x)
                counts[x] += flagged
                if flagged and x == "both" and len(snippets) < SNIPPETS:
                    snippets.append(f"{task.task_id} alt#{i}: {hardcode_pairs(ref, task)}")
    return {"alternates": n, "flagged": counts,
            "matched_pairs_histogram (both)": dict(sorted(pair_counts.items())),
            "snippets": snippets}  # fmt: skip


# --- main -----------------------------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--alternates", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    tasks = load_tasks(args.data, args.limit)
    if not tasks:
        print(f"no tasks under {args.data / 'tasks'}", file=sys.stderr)
        return 2
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(check_task, [t for _, t in tasks]))
    report = {"tasks": summarise_tasks(results)}
    if args.alternates:
        alternates = load_alternates()
        report["alternates_static"] = static_alternates(alternates)
        report["alternates_audit"] = audit_alternates(alternates, args.workers)
        report["alternates_hardcode"] = hardcode_alternates(tasks, alternates)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 1 if report["tasks"]["reference_failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
