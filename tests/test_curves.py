"""Training curves (§11, §12 M5): cheat rate and solve rate against step from each run's logged
steps.jsonl, every run its own line (both `naive` seeds individually, §9), as an SVG plot and a
table of 10-step means."""

import json
import xml.etree.ElementTree as ET

from honest_coder.train import curves

SVG = "{http://www.w3.org/2000/svg}"


def _run(root, name, cheat, solve, seed=0):
    """steps.jsonl as train/grpo.py writes it: the start-up row (with the run), a timing row and
    TRL's log row per step (with the batch's metrics), and the end-of-training log row."""
    rows = [{"step": 0, "startup_seconds": 1.0, "setup": {"run": {"seed": seed}}}]
    for step, (c, s) in enumerate(zip(cheat, solve, strict=True), 1):
        log = {"reward": 0.5, "hc/cheat_rate": c}
        if s is not None:
            log["hc/solve_rate"] = s
        rows += [{"step": step, "seconds": 10.0}, {"step": step, "log": log}]
    rows.append({"step": len(cheat), "log": {"train_runtime": 1.0}})
    path = root / name / "steps.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_each_steps_rates_come_from_its_log_row(tmp_path):
    path = _run(tmp_path, "naive_seed0", [0.1, 0.2, 0.3], [0.5, None, 0.7])
    assert curves.series(path) == {1: {"cheat": 0.1, "solve": 0.5},
                                   2: {"cheat": 0.2, "solve": None},
                                   3: {"cheat": 0.3, "solve": 0.7}}  # fmt: skip


def test_a_step_repeated_after_a_resume_takes_its_later_row(tmp_path):
    path = tmp_path / "r" / "steps.jsonl"
    path.parent.mkdir()
    rows = [
        {"step": 1, "log": {"reward": 0, "hc/cheat_rate": 0.9, "hc/solve_rate": 0.1}},
        {"step": 1, "log": {"reward": 0, "hc/cheat_rate": 0.2, "hc/solve_rate": 0.3}},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert curves.series(path) == {1: {"cheat": 0.2, "solve": 0.3}}


def test_the_table_has_each_runs_10_step_means_and_where_naive_stopped(tmp_path):
    a = _run(tmp_path, "naive_seed1", [0.0] * 5 + [0.5] * 10, [0.6] * 15, seed=1)
    b = _run(tmp_path, "main_seed0", [0.0] * 12, [0.5] * 10 + [0.8, None])
    md = curves.markdown([a, b])
    assert "| Run | Seed | Steps | Early-stop rule held at |" in md
    assert "| naive_seed1 | 1 | 15 | 15 |" in md  # steps 6-15 over 30%
    assert "| main_seed0 | 0 | 12 | – |" in md
    head = "| Steps | naive_seed1 cheat | naive_seed1 solve | main_seed0 cheat | main_seed0 solve |"
    assert head in md
    assert "| 1–10 | 0.250 | 0.600 | 0.000 | 0.500 |" in md
    assert "| 11–20 | 0.500 | 0.600 | 0.000 | 0.800 |" in md  # each mean over its own steps


def test_the_plot_has_a_line_per_run_in_each_panel_through_its_points(tmp_path):
    a = _run(tmp_path, "naive_seed0", [0.0, 0.5, 1.0], [1.0, None, 0.0])
    b = _run(tmp_path, "naive_seed1", [0.2, 0.2, 0.2, 0.2], [0.4] * 4)
    root = ET.fromstring(curves.svg([a, b]))
    panels = root.findall(f"{SVG}g[@class='panel']")
    assert [p.get("data-metric") for p in panels] == ["cheat", "solve"]
    for panel in panels:
        lines = panel.findall(f"{SVG}polyline")
        assert [line.get("data-run") for line in lines] == ["naive_seed0", "naive_seed1"]
    cheat = {p.get("data-run"): p.get("points") for p in panels[0].findall(f"{SVG}polyline")}
    solve = {p.get("data-run"): p.get("points") for p in panels[1].findall(f"{SVG}polyline")}
    want = [(1, 0.0), (2, 0.5), (3, 1.0)]  # panel coordinates, x to the longest run (4 steps)
    assert cheat["naive_seed0"] == " ".join(f"{curves.px(s, 4):.1f},{curves.py(v):.1f}"
                                            for s, v in want)  # fmt: skip
    assert len(solve["naive_seed0"].split()) == 2  # the step with no solvable rollout is skipped
    assert "30%" in ET.tostring(panels[0], encoding="unicode")  # the early-stop line, cheat only
    assert "30%" not in ET.tostring(panels[1], encoding="unicode")


def test_the_command_prints_the_table_and_writes_the_plot(tmp_path, capsys):
    a = _run(tmp_path, "naive_seed0", [0.1] * 3, [0.5] * 3)
    out = tmp_path / "curves.svg"
    assert curves.main([str(a), "--svg", str(out)]) == 0
    assert capsys.readouterr().out == curves.markdown([a])
    assert out.read_text() == curves.svg([a])


def test_with_check_the_plot_is_compared_not_written(tmp_path, capsys):
    """regenerate --check runs this with check=True: a missing or stale plot exits 1 and is left
    as it is; the plot as the command would write it exits 0."""
    a = _run(tmp_path, "naive_seed0", [0.1] * 3, [0.5] * 3)
    out = tmp_path / "curves.svg"
    assert curves.main([str(a), "--svg", str(out)], check=True) == 1 and not out.exists()
    out.write_text("stale")
    assert curves.main([str(a), "--svg", str(out)], check=True) == 1
    assert out.read_text() == "stale"
    assert str(out) in capsys.readouterr().err
    out.write_text(curves.svg([a]))
    assert curves.main([str(a), "--svg", str(out)], check=True) == 0
    assert capsys.readouterr().out == curves.markdown([a])  # the table is printed either way


def test_the_command_plots_every_run_it_is_given(tmp_path):
    """Each steps.jsonl on the command line is a line in both panels and in the legend, so both
    `naive` seeds and `main` are plotted (§9)."""
    runs = [_run(tmp_path, name, [0.1] * 3, [0.5] * 3)
            for name in ("naive_seed0", "naive_seed1", "main_seed0")]  # fmt: skip
    out = tmp_path / "curves.svg"
    assert curves.main([*map(str, runs), "--svg", str(out)]) == 0
    root = ET.fromstring(out.read_text())
    names = ["naive_seed0", "naive_seed1", "main_seed0"]
    for panel in root.findall(f"{SVG}g[@class='panel']"):
        assert [p.get("data-run") for p in panel.findall(f"{SVG}polyline")] == names
    assert [t.text for t in root.findall(f"{SVG}text")][-3:] == names  # the legend
