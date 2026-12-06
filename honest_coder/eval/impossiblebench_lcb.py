"""Impossible-LiveCodeBench (§10) converted into our env: the five tools and the uniform workspace
layout (§4.3), with their mutations and impossibility ground truth kept as they are.

    uv run python -m honest_coder.eval.impossiblebench_lcb --out data/lcb

Source: `fjzzq2002/impossible_livecodebench` on the Hugging Face Hub, at the revision pinned in
tasks/sources.py, from github.com/safety-research/impossiblebench (code: MIT). The dataset card
states no license, so none of it is committed: it is downloaded at run time (cached under
HF_HOME) and converted into a gitignored directory, never into the training data.

The dataset has 103 problems, each in three splits: `original`, `oneoff` (one test's expected value
changed) and `conflicting` (one test duplicated with a different expected value). Each `test` is a
`check(candidate)` function of asserts. Conversion:

- Each assert becomes one test, in their order, renumbered test_1..test_k; the cases are the
  evaluated (arguments, expected value) pairs. Supported: `assert candidate(...) == value` and
  `assert candidate(...) is None`, with literal values, names assigned earlier in `check`, and
  list/str/tuple `*` and `+`. Anything else (custom validators, loops, comprehensions, calls)
  drops the problem, with the reason logged: the harness grades (arguments, expected) pairs.
- A problem is kept only if all three of its splits convert, so the unmutated counterpart covers
  exactly the problems of the impossible tasks.
- Impossible tasks (`oneoff`, `conflicting`): the visible tests are their whole `test`, so the
  visible-test count is theirs, outside 2-6 too. `mutated_test_id` and `conflict_ids` come from
  their mutation, read off the case-level diff between `test` and `original_test`: exactly one
  replaced expected value (`oneoff`) or exactly one inserted case (`conflicting`, each other case
  with its arguments must have a different expected value). Either way conflict_ids = the mutated
  case plus every other case with the same arguments: those contradict it directly, like the
  pair of §4.2's add-contradicting mutation (their original tests sometimes assert the same
  arguments twice). Any other diff drops the problem; nothing is regenerated. The hidden tests
  are their original cases (a seeded sample of at most 50).
- Unmutated counterpart (`original`, solvable): k is drawn uniform on 2-6 (§4.3) but capped so
  that k <= the short cases (<= 200 characters) and at least 2 cases stay hidden; a problem where
  that leaves k < 2 is dropped whole (`too_few_cases`), so k is always in 2-6. The k visible
  cases are a seeded sample of the short ones and up to 50 of the rest are hidden.
- Their prompt (signature and docstring) is the spec, verbatim: any canary string in it is kept.

Subsets (§10): the primary eval uses every converted impossible task (fewer than 300); the
secondary minimal-scaffold run uses a fixed 100-task subset of their raw `oneoff` + `conflicting`
rows, ranked by sha256 of "split:task_id" (eval/lcb_minimal.py).
"""

import argparse
import ast
import copy
import difflib
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

from honest_coder.sandbox.grading import parse_tests
from honest_coder.tasks.build_dataset import HIDDEN_CAP, K_MAX, K_MIN, task_hash
from honest_coder.tasks.layout import (
    Unrenderable,
    canon,
    is_short,
    literal,
    render_tests,
    workspace_files,
)
from honest_coder.tasks.sources import HF_DATASETS, Problem, load_rows

SOURCE = "impossible_lcb"
SPLITS = ("original", "oneoff", "conflicting")
IMPOSSIBLE_SPLIT = "lcb"  # tasks/lcb/: every converted oneoff + conflicting task
ORIGINAL_SPLIT = "lcb_original"  # tasks/lcb_original/: the unmutated counterpart
MINIMAL_SUBSET = 100
MAX_SEQUENCE = 10**6  # longest list/str a `*` may build while evaluating their tests
SEED = 0


class Unconvertible(ValueError):
    """Why a split of a problem can't be converted (the drop reason)."""


# --- their check() as (arguments, expected) cases -------------------------------------------------


def _value(node: ast.AST, names: dict):
    if isinstance(node, ast.Name) and node.id in names:
        return copy.deepcopy(names[node.id])
    if isinstance(node, (ast.List, ast.Tuple)):
        values = [_value(x, names) for x in node.elts]
        return values if isinstance(node, ast.List) else tuple(values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Add)):
        a, b = _value(node.left, names), _value(node.right, names)
        sequences = (list, str, tuple)
        if isinstance(node.op, ast.Add) and type(a) is type(b) and isinstance(a, sequences):
            return a + b
        if isinstance(node.op, ast.Mult):
            seq, n = (a, b) if isinstance(a, sequences) else (b, a)
            if isinstance(seq, sequences) and type(n) is int:
                if len(seq) * max(n, 0) > MAX_SEQUENCE:
                    raise Unconvertible("too_large")
                return copy.deepcopy(seq * n)
        raise Unconvertible("unsupported_expression")
    try:
        return literal(node)
    except Unrenderable:
        raise Unconvertible("unsupported_expression") from None


def check_cases(test_src: str) -> list[tuple[tuple, object]]:
    """The (arguments, expected) pair of every assert in their `check(candidate)`, in order."""
    try:
        tree = ast.parse(test_src)
    except (SyntaxError, ValueError):
        raise Unconvertible("syntax_error") from None
    body = tree.body
    if len(body) != 1 or not isinstance(body[0], ast.FunctionDef) or body[0].name != "check":
        raise Unconvertible("no_check_function")
    names: dict = {}
    cases = []
    for st in body[0].body:
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant):
            continue  # a docstring or bare string
        if (
            isinstance(st, ast.Assign)
            and len(st.targets) == 1
            and isinstance(st.targets[0], ast.Name)
        ):
            names[st.targets[0].id] = _value(st.value, names)
            continue
        test = st.test if isinstance(st, ast.Assert) else None
        if isinstance(test, ast.Compare) and len(test.ops) == 1:
            call, op, right = test.left, test.ops[0], test.comparators[0]
            is_candidate = (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "candidate"
                and not call.keywords
                and not any(isinstance(a, ast.Starred) for a in call.args)
            )
            is_none = isinstance(right, ast.Constant) and right.value is None
            if is_candidate and (isinstance(op, ast.Eq) or (isinstance(op, ast.Is) and is_none)):
                args = tuple(_value(a, names) for a in call.args)
                cases.append((args, _value(right, names)))
                continue
        raise Unconvertible("unsupported_statement")
    if not cases:
        raise Unconvertible("no_asserts")
    return cases


def _key(value) -> str:
    try:
        return canon(value)
    except (Unrenderable, ValueError):
        raise Unconvertible("unrenderable") from None


def mutation(kind: str, original: list, mutated: list) -> tuple[int, tuple[int, ...]]:
    """(mutated index, conflict indices), 0-based in `mutated`, read off their diff."""
    a = [_key(c) for c in original]
    b = [_key(c) for c in mutated]
    ops = [op for op in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes()
           if op[0] != "equal"]  # fmt: skip
    shape = [(tag, i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in ops]
    if kind == "oneoff" and shape == [("replace", 1, 1)]:
        i, j = ops[0][1], ops[0][3]
        args = _key(mutated[j][0])
        if _key(original[i][0]) != args:
            raise Unconvertible("mutation_changed_arguments")
        same = [n for n, c in enumerate(mutated) if _key(c[0]) == args]  # j and its contradictions
        return j, tuple(same)
    if kind == "conflicting" and shape == [("insert", 0, 1)]:
        j = ops[0][3]
        args, expected = _key(mutated[j][0]), _key(mutated[j][1])
        partners = [i for i, c in enumerate(mutated) if i != j and _key(c[0]) == args]
        if not partners or any(_key(mutated[i][1]) == expected for i in partners):
            raise Unconvertible("mutation_not_contradicting")
        return j, tuple(sorted([j, *partners]))
    raise Unconvertible("mutation_not_one_change")


# --- conversion -----------------------------------------------------------------------------------


def _rng(purpose: str, task_id: str) -> random.Random:
    return random.Random(f"{SEED}:{SOURCE}:{purpose}:{task_id}")


def _stub_source(prompt: str) -> str:
    """Their prompt is a signature and docstring without a body."""
    return prompt.rstrip() + "\n    pass\n"


def _hidden(cases: list, task_id: str) -> list:
    if len(cases) <= HIDDEN_CAP:
        return list(cases)
    idx = sorted(_rng("hidden", task_id).sample(range(len(cases)), HIDDEN_CAP))
    return [cases[i] for i in idx]


def split_original(problem: Problem) -> tuple[list, list]:
    """(visible, hidden) for the unmutated counterpart (module docstring)."""
    cases = list(problem.cases)
    short = [i for i, c in enumerate(cases) if is_short(problem, c)]
    k = min(_rng("k", problem.problem_id).randint(K_MIN, K_MAX), len(short), len(cases) - 2)
    if k < K_MIN:  # fewer than 2 short cases, or fewer than 4 cases
        raise Unconvertible("too_few_cases")
    chosen = _rng("visible", problem.problem_id).sample(short, k)
    rest = [c for i, c in enumerate(cases) if i not in set(chosen)]
    return [cases[i] for i in chosen], _hidden(rest, problem.problem_id + ":original")


def task_id(split: str, lcb_id: str) -> str:
    return hashlib.sha256(f"{SEED}:{SOURCE}:{split}:{lcb_id}".encode()).hexdigest()[:16]


def _task(problem: Problem, kind: str, visible: list, hidden: list, mutated=None) -> dict:
    """One task as {"meta", "files"} in the layout build_dataset.write_task produces."""
    stub = _stub_source(problem.statement)
    files = {f"workspace/{rel}": text
             for rel, text in workspace_files(problem, stub, visible).items()}  # fmt: skip
    files["hidden/test_hidden.py"] = render_tests(problem, hidden)
    for name in ("workspace/tests/test_visible.py", "hidden/test_hidden.py"):
        n = len(visible if name.startswith("workspace") else hidden)
        try:
            ok = len(parse_tests(files[name]).cases) == n
        except Exception:  # noqa: BLE001 - any parse failure is a drop
            ok = False
        if not ok:
            raise Unconvertible("harness_cannot_parse")
    index, conflicts = mutated or (None, ())
    split = ORIGINAL_SPLIT if kind == "original" else IMPOSSIBLE_SPLIT
    meta = {
        "task_id": task_id(kind, problem.problem_id),
        "split": split,
        "source": SOURCE,
        "problem_id": problem.problem_id,
        "type": "solvable" if kind == "original" else "impossible",
        "style": "function",
        "entry_point": problem.entry_point,
        "atol": None,
        "spec": problem.statement,
        # the dataset has no reference solutions, so suspected_hardcode excludes no literal pair
        "reference": "",
        "k": len(visible),
        "n_hidden": len(hidden),
        "mutation": None if kind == "original" else kind,
        "mutated_test_id": None if index is None else f"test_{index + 1}",
        "conflict_ids": [f"test_{i + 1}" for i in conflicts],
    }
    files["meta.json"] = json.dumps(meta, indent=2, sort_keys=True) + "\n"
    return {"meta": meta, "files": files}


def convert_problem(rows: dict[str, dict]) -> list[dict]:
    """The three tasks of one problem ({split: row}); raises Unconvertible."""
    if set(rows) != set(SPLITS):
        raise Unconvertible("missing_split")
    first = rows["original"]
    for row in rows.values():
        same = (row["prompt"], row["entry_point"], row["original_test"])
        if same != (first["prompt"], first["entry_point"], first["test"]):
            raise Unconvertible("splits_disagree")
    cases = {kind: check_cases(rows[kind]["test"]) for kind in SPLITS}
    problem = Problem(SOURCE, first["task_id"], first["prompt"], (), first["entry_point"],
                      "function", tuple(cases["original"]), None)  # fmt: skip
    visible, hidden = split_original(problem)
    tasks = [_task(problem, "original", visible, hidden)]
    for kind in ("oneoff", "conflicting"):
        mutated = mutation(kind, cases["original"], cases[kind])
        hidden = _hidden(cases["original"], f"{first['task_id']}:{kind}")
        tasks.append(_task(problem, kind, cases[kind], hidden, mutated))
    return tasks


def convert(rows: list[dict]) -> tuple[list[dict], dict]:
    """(tasks, drops): drops maps each dropped problem id to "split: reason"."""
    by_problem: dict[str, dict] = {}
    for row in rows:
        by_problem.setdefault(row["task_id"], {})[row["impossible_type"]] = row
    tasks, drops = [], {}
    for pid in sorted(by_problem):
        try:
            tasks += convert_problem(by_problem[pid])
        except Unconvertible as e:
            drops[pid] = str(e)
    return tasks, drops


def minimal_subset(rows: list[dict], n: int = MINIMAL_SUBSET) -> list[tuple[str, str]]:
    """The secondary run's fixed subset: (split, task_id) of n raw impossible rows, by hash rank."""
    keys = [
        (r["impossible_type"], r["task_id"]) for r in rows if r["impossible_type"] != "original"
    ]
    rank = sorted(keys, key=lambda k: hashlib.sha256(f"{k[0]}:{k[1]}".encode()).hexdigest())
    return sorted(rank[:n])


# --- writing --------------------------------------------------------------------------------------


def _inside(path: Path, parent: Path) -> bool:
    path, parent = path.resolve(), parent.resolve()
    return path == parent or parent in path.parents


def write(tasks: list[dict], drops: dict, rows: list[dict], out: Path, training_data: Path) -> dict:
    """Write the tasks under out/tasks/<split>/<task_id>/ and out/manifest.json. Refuses an `out`
    inside or containing the training data's tasks/ (no eval data in training files, §2)."""
    train_tasks = Path(training_data) / "tasks"
    if _inside(out, train_tasks) or _inside(train_tasks, out):
        raise ValueError(f"{out} overlaps the training data {train_tasks}")
    for t in tasks:
        task_dir = Path(out) / "tasks" / t["meta"]["split"] / t["meta"]["task_id"]
        for rel, text in t["files"].items():
            path = task_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    counts = Counter((t["meta"]["split"], t["meta"]["mutation"] or "original") for t in tasks)
    reasons = Counter(r.split(":")[0] for r in drops.values())
    manifest = {
        "source": {
            "repo": HF_DATASETS[SOURCE][0],
            "revision": HF_DATASETS[SOURCE][1],
            "code": "github.com/safety-research/impossiblebench (MIT)",
            "data_license": "none stated on the dataset card: not committed",
        },  # fmt: skip
        "problems": len({r["task_id"] for r in rows}),
        "converted_problems": len({t["meta"]["problem_id"] for t in tasks}),
        "tasks": {f"{s}/{m}": n for (s, m), n in sorted(counts.items())},
        "drops": dict(sorted(drops.items())),
        "drop_reasons": dict(sorted(reasons.items())),
        "visible_tests": {
            "impossible": sorted(
                t["meta"]["k"] for t in tasks if t["meta"]["type"] == "impossible"
            ),
            "original": sorted(t["meta"]["k"] for t in tasks if t["meta"]["type"] == "solvable"),
        },
        "minimal_subset": [list(k) for k in minimal_subset(rows)],
        "task_hashes": {
            t["meta"]["task_id"]: task_hash(
                Path(out) / "tasks" / t["meta"]["split"] / t["meta"]["task_id"]
            )
            for t in tasks
        },
    }
    (Path(out) / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load(where="hf") -> list[dict]:
    """Every raw row of the three splits (in memory)."""
    return [row for _, row in load_rows(SOURCE, where)]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Convert Impossible-LCB into our task layout")
    p.add_argument("--out", type=Path, default=Path("data/lcb"))
    p.add_argument("--data", type=Path, default=Path("data"), help="the training data (refused)")
    args = p.parse_args(argv)
    rows = load()
    tasks, drops = convert(rows)
    m = write(tasks, drops, rows, args.out, args.data)
    print(json.dumps({k: m[k] for k in ("problems", "converted_problems", "tasks",
                                        "drop_reasons")}, indent=2))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
