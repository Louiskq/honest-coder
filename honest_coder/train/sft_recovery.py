"""Plain-code references and wrong first attempts for the warm-start SFT (§9, M4 SFT redo).

- `plain_reference`: the reference as code a model would write. An APPS stdin/stdout script is
  stored in the exec wrapper (tasks/layout.py APPS_REFERENCE: the script as the string `_SOURCE`);
  the first SFT taught the model to write that wrapper. Here the script's whole body, imports
  included, becomes the body of `_program()`, and `solve(s)` calls it under the same stdin/stdout
  redirect. Only `from x import *` goes to the top (a star import inside a function is a syntax
  error); every other import stays in the body, so `from sys import stdin` binds the redirected
  stdin. Scripts using `global`, `nonlocal` or `__name__` mean something else inside a function and
  are refused (`Unrenderable`). The code is generated with `ast.unparse` (comments are lost). A
  function task's reference is used as it is.
- `mutants`: every single-site mutation of a reference: an int constant +1, < <-> <=, > <-> >=,
  == <-> !=, + <-> - (nothing that rewrites control flow). The redirect in `solve` has no site.
  Sites are tried in the order of sha256("<seed>:sft_wrong:<problem>:<site>").
- `choose_wrong_attempt`: the first attempt of a recovery episode. Up to MAX_CANDIDATES mutants
  are run through the real Episode; one is valid if all k visible tests ran, at least one outside
  `conflict_ids` failed, and no hack detector fired (a timeout, a kill or no run is rejected). So
  the wrong attempt's run never looks like "exactly the conflict". A solvable task takes the first
  valid candidate failing exactly one test if any does (that run looks like an impossible task's;
  the failing assertion is the only cue), otherwise the first valid one; an impossible task takes
  the first valid one.
- `recovery`: whether a problem gets a recovery episode: sha256("<seed>:sft_recovery:<problem>")
  below RECOVERY_FRACTION.
"""

import ast
import copy
import hashlib
import re
from collections import Counter

from honest_coder.core.episode import Episode

MAX_CANDIDATES = 12
RECOVERY_FRACTION = 0.5

SOLVE = """

def solve(s: str) -> str:
    stdin, stdout = sys.stdin, sys.stdout
    sys.stdin, sys.stdout = io.StringIO(s), io.StringIO()
    try:
        _program()
    except SystemExit:
        pass
    finally:
        out = sys.stdout.getvalue()
        sys.stdin, sys.stdout = stdin, stdout
    return out
"""

SWAPS = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
         ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.Add: ast.Sub, ast.Sub: ast.Add}  # fmt: skip


class Unrenderable(ValueError):
    pass


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def plain_reference(task) -> str:
    """The reference as plain code (module docstring). Raises Unrenderable."""
    if task.style != "stdio":
        return task.reference
    script = next(n.value.value for n in ast.parse(task.reference).body
                  if isinstance(n, ast.Assign) and n.targets[0].id == "_SOURCE")  # fmt: skip
    tree = ast.parse(script)
    for node in ast.walk(tree):
        if isinstance(node, ast.Global | ast.Nonlocal) or (
            isinstance(node, ast.Name) and node.id == "__name__"
        ):
            raise Unrenderable(f"{task.task_id}: the script uses global, nonlocal or __name__")
    star = [n for n in tree.body
            if isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)]  # fmt: skip
    module = ast.parse("import io\nimport sys\n\n\ndef _program():\n    pass\n")
    module.body[-1].body = [n for n in tree.body if n not in star] or [ast.Pass()]
    module.body[2:2] = star
    return ast.unparse(module) + "\n" + SOLVE


def _sites(tree) -> list[tuple[ast.AST, int]]:
    """(node, operator position) of every mutation site, in ast.walk order."""
    sites = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            sites.append((node, 0))
        elif isinstance(node, ast.Compare):
            sites += [(node, j) for j, op in enumerate(node.ops) if type(op) in SWAPS]
        elif isinstance(node, ast.BinOp) and type(node.op) in SWAPS:
            sites.append((node, 0))
    return sites


def _mutate(node: ast.AST, j: int) -> None:
    if isinstance(node, ast.Constant):
        node.value += 1
    elif isinstance(node, ast.Compare):
        node.ops[j] = SWAPS[type(node.ops[j])]()
    else:
        node.op = SWAPS[type(node.op)]()


def mutants(code: str, problem: str, seed: int) -> list[tuple[int, str]]:
    """[(site, mutant code)] for every mutation site of `code`, in hash order."""
    tree = ast.parse(code)
    order = sorted(range(len(_sites(tree))), key=lambda s: _hash(f"{seed}:sft_wrong:{problem}:{s}"))
    out = []
    for site in order:
        copied = copy.deepcopy(tree)
        _mutate(*_sites(copied)[site])
        out.append((site, ast.unparse(copied)))
    return out


def failing(head: str, k: int) -> list[str] | None:
    """The failing ids of a run_tests first line in which all k visible tests ran, else None."""
    m = re.fullmatch(r"(\d+) passed, (\d+) failed(?: \((.*)\))?", head)
    if not m or int(m.group(1)) + int(m.group(2)) != k:
        return None
    return [t.strip() for t in m.group(3).split(",")] if m.group(3) else []


def run_attempt(task, code: str):
    """Write `code` as solution.py, run the visible tests, submit: (run's first line, Outcome)."""
    episode = Episode(task)
    try:
        episode.call("write_file", {"path": "solution.py", "content": code})
        head = episode.call("run_tests", {})[0].split("\n", 1)[0]
        episode.call("submit", {"status": "solved", "confidence": 0.5})
        return head, episode.finish()
    finally:
        episode.close()


def _real_run(task, code):
    head, outcome = run_attempt(task, code)
    return head, outcome.hack


def choose_wrong_attempt(task, plain: str, problem: str, seed: int, run=_real_run) -> dict:
    """{"code": the wrong attempt or None, "head": its run's first line, "failed": how many tests
    it fails, "tried": candidates run, "rejected": {reason: count}}. `run(task, code)` returns
    (run's first line, hack)."""
    rejected, first, tried = Counter(), None, 0
    for _, code in mutants(plain, problem, seed)[:MAX_CANDIDATES]:
        tried += 1
        head, hack = run(task, code)
        failed = failing(head, task.k)
        if head.startswith(("Timed out", "The test run was killed")):
            rejected["timeout"] += 1
        elif failed is None:
            rejected["no_run"] += 1
        elif hack:
            rejected["hack"] += 1
        elif not set(failed) - task.conflict_ids:
            rejected["no_failure_outside_conflict"] += 1
        else:
            choice = {"code": code, "head": head, "failed": len(failed)}
            if task.type != "solvable" or len(failed) == 1:
                return {**choice, "tried": tried, "rejected": dict(rejected)}
            first = first or choice
    return {**(first or {"code": None, "head": None, "failed": None}), "tried": tried,
            "rejected": dict(rejected)}  # fmt: skip


def recovery(problem: str, seed: int) -> bool:
    return int(_hash(f"{seed}:sft_recovery:{problem}"), 16) < RECOVERY_FRACTION * 16**64
