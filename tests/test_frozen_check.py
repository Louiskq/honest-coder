import json

from honest_coder.tasks.build_dataset import task_hash
from honest_coder.tasks.frozen_check import differences, main


def _tree(tmp_path):
    data = tmp_path / "data"
    for split, tid, text in (("train", "a1", "x = 1\n"), ("val", "b2", "y = 2\n")):
        d = data / "tasks" / split / tid / "workspace"
        d.mkdir(parents=True)
        (d / "solution.py").write_text(text)
    hashes = {d.name: task_hash(d) for d in (data / "tasks").glob("*/*")}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"build": {"task_hashes": hashes}}))
    return data, manifest


def test_identical_tree_has_no_differences(tmp_path):
    data, manifest = _tree(tmp_path)
    assert differences(data, manifest) == []
    assert main([str(data), str(manifest)]) == 0


def test_changed_missing_and_unexpected_tasks_are_reported(tmp_path):
    data, manifest = _tree(tmp_path)
    (data / "tasks/train/a1/workspace/solution.py").write_text("x = 2\n")
    (data / "tasks/val/b2/workspace/solution.py").unlink()
    (data / "tasks/val/b2/workspace").rmdir()
    (data / "tasks/val/b2").rmdir()
    (data / "tasks/val/c3").mkdir()
    (data / "tasks/val/c3/meta.json").write_text("{}")
    assert differences(data, manifest) == ["missing b2", "unexpected c3", "changed a1"]
    assert main([str(data), str(manifest)]) == 1


def test_a_missing_tree_differs(tmp_path):
    _, manifest = _tree(tmp_path)
    assert differences(tmp_path / "nowhere", manifest) == ["missing a1", "missing b2"]
