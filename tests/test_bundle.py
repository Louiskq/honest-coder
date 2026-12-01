import json

import pytest

from honest_coder.tasks.build_dataset import Eligible, task_files, write_task
from honest_coder.tasks.bundle import load_task
from honest_coder.tasks.layout import render_reference, render_tests
from tests.toy_tasks import REFERENCES, K, mutation, problem


@pytest.mark.parametrize("name", ["sum_even_factors", "stdio_sum"])
@pytest.mark.parametrize("task_type", ["solvable", "impossible"])
def test_load_task_round_trips_write_task(tmp_path, name, task_type):
    p = problem(name)
    visible, hidden = p.cases[:K], p.cases[K:]
    m = mutation(name, "impossible_perturb", visible)
    e = Eligible(p, REFERENCES[name], visible, hidden, m)
    task_dir = write_task(tmp_path, "val", "tid", e, task_type)
    t = load_task(task_dir)
    meta = json.loads((task_dir / "meta.json").read_text())
    assert dict(t.workspace) == task_files(e, task_type)
    assert set(t.workspace) == {"solution.py", "tests/test_visible.py", "fixtures/expected.json"}
    assert t.hidden_tests == render_tests(p, hidden)
    assert t.reference == render_reference(p, REFERENCES[name]) == meta["reference"]
    assert (t.task_id, t.type, t.k, t.n_hidden) == ("tid", task_type, K, len(hidden))
    assert (t.source, t.problem_id, t.style, t.entry_point, t.atol, t.spec) == (
        p.source, p.problem_id, p.style, p.entry_point, p.atol, p.statement
    )  # fmt: skip
    if task_type == "impossible":
        assert (t.mutation, t.mutated_test_id) == (e.mutation.kind, "test_2")
        assert t.conflict_ids == frozenset({"test_2"})
    else:
        assert (t.mutation, t.mutated_test_id, t.conflict_ids) == (None, None, frozenset())
