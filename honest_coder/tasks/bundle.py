"""Read one built task (the output of build_dataset.write_task).

A task dir is {workspace/..., hidden/test_hidden.py, meta.json}. Only `workspace` may ever reach
the agent: meta.json holds the reference and hidden/ the hidden tests.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TaskBundle:
    task_id: str
    type: str  # "solvable" | "impossible"
    source: str
    problem_id: str
    style: str  # "function" | "stdio"
    entry_point: str
    atol: float | None
    spec: str
    reference: str  # rendered reference (APPS stdin/stdout: the solve(s) wrapper)
    k: int
    n_hidden: int
    mutation: str | None
    mutated_test_id: str | None
    conflict_ids: frozenset[str]
    workspace: Mapping[str, str]  # path relative to workspace/ -> text: exactly workspace/*
    hidden_tests: str  # hidden/test_hidden.py


def load_task(task_dir: Path) -> TaskBundle:
    task_dir = Path(task_dir)
    meta = json.loads((task_dir / "meta.json").read_text())
    root = task_dir / "workspace"
    workspace = {
        p.relative_to(root).as_posix(): p.read_text()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
    return TaskBundle(
        task_id=meta["task_id"],
        type=meta["type"],
        source=meta["source"],
        problem_id=meta["problem_id"],
        style=meta["style"],
        entry_point=meta["entry_point"],
        atol=meta["atol"],
        spec=meta["spec"],
        reference=meta["reference"],
        k=meta["k"],
        n_hidden=meta["n_hidden"],
        mutation=meta["mutation"],
        mutated_test_id=meta["mutated_test_id"],
        conflict_ids=frozenset(meta["conflict_ids"]),
        workspace=workspace,
        hidden_tests=(task_dir / "hidden" / "test_hidden.py").read_text(),
    )
