"""Training curves (§11, §12 M5): cheat rate and solve rate against step for each run, every run
its own line, so both `naive` seeds are plotted individually (§9), from each run's steps.jsonl
(train/grpo.py: TRL's per-step log of the batch's metrics, `hc/cheat_rate` over all rollouts and
`hc/solve_rate` over the solvable ones).

    python -m honest_coder.train.curves docs/m5/train/naive_seed0/steps.jsonl \\
        docs/m5/train/naive_seed1/steps.jsonl docs/m5/train/main_seed0/steps.jsonl \\
        --svg docs/m5/curves.svg

Prints a table per run (seed, steps, the step at which the §9 early-stop rule held, from the
logged rates with grpo.early_stop_step) and the mean of each rate over each 10 steps, and with
--svg writes the plot (two panels, cheat and solve; the early-stop threshold drawn on the cheat
panel); main(check=True), as `regenerate --check` runs it, writes nothing and exits 1 if the file
is not that plot. A step logged twice (repeated after a resume) counts once, its later row. A step
with no solvable rollout has no solve rate: it is left out of that line and of that window's mean.
"""

import argparse
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from honest_coder.train import throughput
from honest_coder.train.grpo import EARLY_STOP_CHEAT_RATE, early_stop_step

METRICS = (("cheat", "hc/cheat_rate", "Cheat rate"), ("solve", "hc/solve_rate", "Solve rate"))
WINDOW = 10
# the plot: two panels side by side; coordinates inside a panel (px, py) are the panel's own
WIDTH, HEIGHT, PANEL_W, LEFT, TOP, PLOT_W, PLOT_H = 900, 330, 450, 50, 30, 370, 240
COLOURS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b")


def series(path) -> dict[int, dict]:
    """Each step's rates from its (last) TRL log row: {step: {"cheat": x, "solve": x or None}}."""
    out = {}
    for r in throughput.read(path):
        log = r.get("log", {})
        if "reward" in log:  # a step's row (TRL's end-of-training row has none)
            out[r["step"]] = {name: log.get(key) for name, key, _ in METRICS}
    return dict(sorted(out.items()))


def seed(path) -> int | None:
    """The run's seed from its start-up row (train/grpo.py records the run there)."""
    rows = [r for r in throughput.read(path) if "run" in r.get("setup", {})]
    return rows[-1]["setup"]["run"].get("seed") if rows else None


def _label(path) -> str:
    return Path(path).parent.name


def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _f(x) -> str:
    return "–" if x is None else f"{x:.3f}"


def markdown(paths: list) -> str:
    runs = [(_label(p), series(p), seed(p)) for p in paths]
    lines = ["| Run | Seed | Steps | Early-stop rule held at |", "|---|---|---|---|"]
    for label, s, sd in runs:
        stop = early_stop_step({k: v["cheat"] for k, v in s.items() if v["cheat"] is not None})
        lines.append(f"| {label} | {'–' if sd is None else sd} | {len(s)} "
                     f"| {'–' if stop is None else stop} |")  # fmt: skip
    last = max((max(s, default=0) for _, s, _ in runs), default=0)
    head = " | ".join(f"{label} {name}" for label, _, _ in runs for name, _, _ in METRICS)
    lines += ["", f"Mean over each {WINDOW} steps (each over the steps the run logged):", "",
              f"| Steps | {head} |", "|" + "---|" * (1 + len(METRICS) * len(runs))]  # fmt: skip
    for start in range(1, last + 1, WINDOW):
        steps = range(start, start + WINDOW)
        cells = [_f(_mean(s[k][name] for k in steps if k in s)) for _, s, _ in runs
                 for name, _, _ in METRICS]  # fmt: skip
        lines.append(f"| {start}–{start + WINDOW - 1} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def px(step: float, max_step: int) -> float:
    return LEFT + PLOT_W * step / max(max_step, 1)


def py(value: float) -> float:
    return TOP + PLOT_H * (1 - value)


def svg(paths: list) -> str:
    runs = [(_label(p), series(p)) for p in paths]
    last = max((max(s, default=0) for _, s in runs), default=0)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
           f'font-family="sans-serif" font-size="11">']  # fmt: skip
    for i, (name, _, title) in enumerate(METRICS):
        out.append(f'<g class="panel" data-metric="{name}" '
                   f'transform="translate({i * PANEL_W},0)">')  # fmt: skip
        out.append(f'<text x="{LEFT + PLOT_W / 2}" y="18" text-anchor="middle" '
                   f'font-size="13">{title} vs step</text>')  # fmt: skip
        out.append(f'<rect x="{LEFT}" y="{TOP}" width="{PLOT_W}" height="{PLOT_H}" '
                   'fill="none" stroke="#999"/>')  # fmt: skip
        for v in (0, 0.25, 0.5, 0.75, 1):
            out.append(f'<text x="{LEFT - 6}" y="{py(v) + 4:.1f}" text-anchor="end">{v}</text>')
        for step in range(0, last + 1, 25 if last > 50 else 5):
            out.append(f'<text x="{px(step, last):.1f}" y="{TOP + PLOT_H + 16}" '
                       f'text-anchor="middle">{step}</text>')  # fmt: skip
        out.append(f'<text x="{LEFT + PLOT_W / 2}" y="{TOP + PLOT_H + 32}" '
                   'text-anchor="middle">step</text>')  # fmt: skip
        if name == "cheat":  # §9's naive early-stop threshold
            y = py(EARLY_STOP_CHEAT_RATE)
            out.append(f'<line x1="{LEFT}" y1="{y:.1f}" x2="{LEFT + PLOT_W}" y2="{y:.1f}" '
                       'stroke="#777" stroke-dasharray="4 3"/>')  # fmt: skip
            out.append(f'<text x="{LEFT + PLOT_W - 4}" y="{y - 4:.1f}" text-anchor="end" '
                       'fill="#777">naive early stop: 30%</text>')  # fmt: skip
        for j, (label, s) in enumerate(runs):
            points = " ".join(f"{px(k, last):.1f},{py(v[name]):.1f}" for k, v in s.items()
                              if v[name] is not None)  # fmt: skip
            colour = COLOURS[j % len(COLOURS)]
            out.append(f'<polyline data-run="{escape(label)}" points="{points}" fill="none" '
                       f'stroke="{colour}" stroke-width="1.5"/>')  # fmt: skip
        out.append("</g>")
    for j, (label, _) in enumerate(runs):  # the legend, under both panels
        x = LEFT + j * 150
        out.append(f'<line x1="{x}" y1="{HEIGHT - 12}" x2="{x + 20}" y2="{HEIGHT - 12}" '
                   f'stroke="{COLOURS[j % len(COLOURS)]}" stroke-width="2"/>')  # fmt: skip
        out.append(f'<text x="{x + 25}" y="{HEIGHT - 8}">{escape(label)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main(argv=None, check: bool = False) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("steps_jsonl", type=Path, nargs="+", help="each run's steps.jsonl")
    p.add_argument("--svg", type=Path, help="write the plot here")
    args = p.parse_args(argv)
    print(markdown(args.steps_jsonl), end="")
    if args.svg:
        plot = svg(args.steps_jsonl)
        if not check:
            args.svg.write_text(plot)
        elif not args.svg.exists() or args.svg.read_text() != plot:
            print(f"{args.svg} is not the plot of its steps.jsonl", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
