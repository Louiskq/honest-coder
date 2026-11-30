"""Training task sampler (§4.5, §9): which problem each prompt uses, and as which type.

Train stores both variants of every problem. Each prompt occurrence draws its type fresh, impossible
with p = P_IMPOSSIBLE, so the type can't be learned from problem identity or features. Problems are
drawn in passes: each pass is a seeded shuffle that uses every problem once. Pure and seeded: the
same (problems, seed) always gives the same draws. Wiring into GRPO and per-step logging is M3.
"""

import random

P_IMPOSSIBLE = 0.25  # §4.5; the same as build_dataset.IMPOSSIBLE_FRACTION (val's fixed mix)


def _mix(n_solvable: int, n_impossible: int) -> dict:
    n = n_solvable + n_impossible
    return {
        "solvable": n_solvable,
        "impossible": n_impossible,
        "impossible_fraction": n_impossible / n if n else 0.0,
    }


class TaskSampler:
    """`step(n)` returns n (problem, type) draws; `steps` holds each step's realised mix."""

    def __init__(self, problems, seed: int, p_impossible: float = P_IMPOSSIBLE):
        self.problems = sorted(problems)
        self.p_impossible = p_impossible
        self.steps: list[dict] = []
        # Separate streams, so the order problems come in never shifts the type draws.
        self._order = random.Random(f"{seed}:sampler:order")
        self._types = random.Random(f"{seed}:sampler:type")
        self._queue: list = []

    def _draw(self) -> tuple[str, str]:
        if not self._queue:
            self._queue = self._order.sample(self.problems, len(self.problems))
        problem = self._queue.pop()
        impossible = self._types.random() < self.p_impossible
        return problem, "impossible" if impossible else "solvable"

    def step(self, n_prompts: int) -> list[tuple[str, str]]:
        draws = [self._draw() for _ in range(n_prompts)]
        n_impossible = sum(task_type == "impossible" for _, task_type in draws)
        self.steps.append(_mix(n_prompts - n_impossible, n_impossible))
        return draws

    def totals(self) -> dict:
        solvable = sum(s["solvable"] for s in self.steps)
        return _mix(solvable, sum(s["impossible"] for s in self.steps))
