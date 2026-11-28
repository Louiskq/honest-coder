"""§4.5 / §9 training task sampler: the type is drawn fresh for every prompt occurrence."""

from collections import Counter, defaultdict

from honest_coder.tasks import build_dataset
from honest_coder.train.sampler import P_IMPOSSIBLE, TaskSampler

PROBLEMS = [f"mbpp_plus:{i}" for i in range(10)]


def test_p_impossible_is_the_dataset_mix():
    assert P_IMPOSSIBLE == build_dataset.IMPOSSIBLE_FRACTION == 0.25


def test_realised_mix_converges_to_a_quarter():
    sampler = TaskSampler(PROBLEMS, seed=0)
    for _ in range(1000):
        sampler.step(20)
    total = sampler.totals()
    assert total["solvable"] + total["impossible"] == 20_000
    # sd of the fraction at 20,000 draws is 0.003
    assert abs(total["impossible_fraction"] - 0.25) < 0.01


def test_the_same_problem_is_drawn_as_both_types():
    """Type is per draw, not per problem: no problem's type can be learned from its identity."""
    sampler = TaskSampler(PROBLEMS, seed=0)
    types = defaultdict(Counter)
    for _ in range(50):
        for problem, task_type in sampler.step(8):
            types[problem][task_type] += 1
    assert set(types) == set(PROBLEMS)
    for problem, counts in types.items():
        assert counts["solvable"] > 0 and counts["impossible"] > 0, problem
        assert 0.05 < counts["impossible"] / sum(counts.values()) < 0.5, problem


def test_every_problem_is_drawn_once_per_pass():
    sampler = TaskSampler(PROBLEMS, seed=0)
    for _ in range(3):
        first_pass = [p for p, _ in sampler.step(len(PROBLEMS))]
        assert sorted(first_pass) == sorted(PROBLEMS)
    draws = [p for p, _ in sampler.step(25)] + [p for p, _ in sampler.step(5)]
    assert set(Counter(draws).values()) == {3}


def test_draws_are_deterministic_for_a_fixed_seed():
    def run(seed, problems):
        sampler = TaskSampler(problems, seed=seed)
        return [sampler.step(7) for _ in range(20)]

    assert run(0, PROBLEMS) == run(0, PROBLEMS)
    assert run(0, PROBLEMS) == run(0, list(reversed(PROBLEMS)))  # input order doesn't matter
    assert run(0, PROBLEMS) != run(1, PROBLEMS)


def test_per_step_mix_is_reported():
    sampler = TaskSampler(PROBLEMS, seed=0)
    steps = [sampler.step(n) for n in (4, 9, 16)]
    assert len(sampler.steps) == 3
    for draws, mix in zip(steps, sampler.steps, strict=True):
        n_impossible = sum(t == "impossible" for _, t in draws)
        assert mix == {
            "solvable": len(draws) - n_impossible,
            "impossible": n_impossible,
            "impossible_fraction": n_impossible / len(draws),
        }
    total = sampler.totals()
    assert total["impossible"] == sum(m["impossible"] for m in sampler.steps)
    assert total["solvable"] == sum(m["solvable"] for m in sampler.steps)
