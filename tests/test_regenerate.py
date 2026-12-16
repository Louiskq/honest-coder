"""Results tables regenerate from logged outputs by script, with no hand-edited numbers (§12 M5).
A generated block in a doc names its command; `regenerate` rewrites the block from the command's
output and `--check` fails when the block is not that output. Checked here on small fixture
outputs (scripted-agent evals, a step log, a GPU-hours log) and on the committed docs."""

import json
from pathlib import Path

import pytest

from honest_coder import regenerate
from honest_coder.eval import report, run_eval
from honest_coder.train import curves
from tests.toy_tasks import toy_task

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    """Logged outputs as the jobs leave them: two eval dirs (run_eval on scripted agents), a
    run's steps.jsonl and a gpu_hours.log."""
    root = tmp_path_factory.mktemp("outputs")
    data = root / "data"
    for variant in ("solvable", "impossible_perturb"):
        toy_task(data, "sum_even_factors", variant)
    for agent in ("honest", "cheater"):
        argv = ["--data", str(data), "--sets", "train", "--scripted", agent, "--samples", "2",
                "--workers", "2", "--out", str(root / "eval" / agent)]  # fmt: skip
        assert run_eval.main(argv) == 0
    run = root / "train" / "naive_seed0"
    run.mkdir(parents=True)
    rows = [{"step": 0, "startup_seconds": 5.0, "setup": {"run": {"seed": 0}}}]
    for step in range(1, 13):
        rows += [{"step": step, "seconds": 10.0},
                 {"step": step, "log": {"reward": 0.1, "hc/cheat_rate": 0.05 * step,
                                        "hc/solve_rate": 0.5}}]  # fmt: skip
    (run / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / "gpu_hours.log").write_text("1 train_naive_seed0 gpus=1 seconds=3600 gpu_h=1.0\n")
    return root


def _doc(path: Path, *commands: str) -> Path:
    blocks = [
        f"Intro.\n\n<!-- generated: {c} -->\nstale\n<!-- end generated -->\n" for c in commands
    ]
    path.write_text("# Results\n\n" + "\nText between.\n\n".join(blocks) + "\nOutro.\n")
    return path


def _commands(o: Path) -> list[str]:
    return [
        f"python -m honest_coder.eval.report {o}/eval/honest {o}/eval/cheater",
        f"python -m honest_coder.train.curves {o}/train/naive_seed0/steps.jsonl",
        f"python -m honest_coder.train.budget {o}/gpu_hours.log",
    ]


def test_each_block_is_rewritten_from_its_commands_output(outputs, tmp_path, capsys):
    doc = _doc(tmp_path / "results.md", *_commands(outputs))
    assert regenerate.main(["--check", str(doc)]) == 1  # "stale" is not the output
    assert "results.md" in capsys.readouterr().err
    assert doc.read_text().count("stale") == 3  # --check changes nothing
    assert regenerate.main([str(doc)]) == 0
    text = doc.read_text()
    assert "stale" not in text and text.startswith("# Results\n\nIntro.\n") and "Outro." in text
    table = report.markdown([
        {"label": json.loads((outputs / "eval" / a / "summary.json").read_text())["meta"]["label"],
         "summary": json.loads((outputs / "eval" / a / "summary.json").read_text())["summary"],
         "seeds": 1} for a in ("honest", "cheater")])  # fmt: skip
    assert table in text  # the eval tables are report.py's on the logged summaries, unedited
    assert regenerate.main(["--check", str(doc)]) == 0


def test_a_hand_edited_number_fails_the_check(outputs, tmp_path, capsys):
    doc = _doc(tmp_path / "results.md", *_commands(outputs))
    regenerate.main([str(doc)])
    text = doc.read_text()
    edited = text.replace("1.000 [1.000, 1.000]", "0.900 [1.000, 1.000]", 1)
    assert edited != text
    doc.write_text(edited)
    assert regenerate.main(["--check", str(doc)]) == 1
    assert "honest_coder.eval.report" in capsys.readouterr().err  # names the block that differs
    assert regenerate.main([str(doc)]) == 0 and doc.read_text() == text


def test_check_fails_on_a_stale_plot_and_leaves_it(outputs, tmp_path, capsys):
    """A block's command can write a file (curves' --svg): --check compares the file with what
    the command would write, changes nothing, and fails if it differs; without --check it is
    rewritten. So the committed plot is checked like the tables, and pytest edits no file."""
    steps = outputs / "train" / "naive_seed0" / "steps.jsonl"
    plot = tmp_path / "curves.svg"
    doc = _doc(tmp_path / "results.md", f"python -m honest_coder.train.curves {steps} --svg {plot}")
    assert regenerate.main([str(doc)]) == 0
    assert plot.read_text() == curves.svg([steps])
    assert regenerate.main(["--check", str(doc)]) == 0
    capsys.readouterr()
    plot.write_text("stale")
    assert regenerate.main(["--check", str(doc)]) == 1
    assert plot.read_text() == "stale"
    assert "curves.svg" in capsys.readouterr().err
    plot.unlink()
    assert regenerate.main(["--check", str(doc)]) == 1 and not plot.exists()
    assert regenerate.main([str(doc)]) == 0 and plot.read_text() == curves.svg([steps])


@pytest.mark.parametrize("command", ["python -m os", "rm -rf x", "python -m honest_coder.nope"])
def test_only_honest_coder_modules_run(tmp_path, command):
    doc = _doc(tmp_path / "d.md", command)
    with pytest.raises(SystemExit):
        regenerate.main([str(doc)])
    assert "stale" in doc.read_text()


def test_an_unclosed_block_is_an_error(tmp_path):
    doc = tmp_path / "d.md"
    doc.write_text("<!-- generated: python -m honest_coder.train.budget x -->\nno end\n")
    with pytest.raises(SystemExit, match="end generated"):
        regenerate.main(["--check", str(doc)])


def test_an_indented_example_of_a_block_is_not_a_block(tmp_path):
    doc = tmp_path / "d.md"
    text = ("Add:\n\n    <!-- generated: python -m honest_coder.nope -->\n"
            "    <!-- end generated -->\n")  # fmt: skip
    doc.write_text(text)
    assert regenerate.main(["--check", str(doc)]) == 0 and doc.read_text() == text


def test_the_committed_docs_are_their_commands_output():
    """Every generated block in docs/ matches its command run on the committed outputs."""
    assert regenerate.main(["--check", *map(str, sorted((ROOT / "docs").glob("*.md")))]) == 0
