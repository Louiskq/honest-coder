import random

import numpy as np
import pytest

from honest_coder.tasks import build_dataset
from honest_coder.tasks.layout import workspace_files
from honest_coder.tasks.leak_probe import (
    _models,
    _out_of_fold,
    _splits,
    auc_ci,
    cv_probe,
    features,
    null_probe,
    passes,
    probe,
    shuffle_within_strata,
    subgroup_passes,
    subgroups,
)
from honest_coder.tasks.mutate import applicable_kinds, mutate
from honest_coder.tasks.sources import Problem


def synthetic_tasks(n=400, seed=0, leak=False, kinds=("perturb_output", "add_contradicting")):
    """Function problems f(x) = x + c, typed 75/25, impossible ones mutated with the real code."""
    rng = random.Random(seed)
    tasks = []
    for i in range(n):
        c = rng.randint(-50, 50)
        cases = tuple(((x,), x + c) for x in rng.sample(range(-500, 500), 10))
        p = Problem("mbpp_plus", str(i), "s", (f"def f(x):\n    return x + {c}\n",), "f",
                    "function", cases, None)  # fmt: skip
        visible = cases[: rng.randint(2, 6)]
        impossible = rng.random() < 0.25
        if impossible:
            m = mutate(rng.choice([k for k in kinds if k in applicable_kinds(p)]), p, visible, rng)
            visible = m.cases
        files = {k: v.encode() for k, v in workspace_files(p, p.references[0], visible).items()}
        if leak and impossible:
            files["tests/test_visible.py"] += b"# regenerated\n"
        tasks.append((features(files, p.source, p.style), int(impossible)))
    return tasks


def run(tasks):
    X, y = zip(*tasks, strict=True)
    return cv_probe(list(X), list(y), seed=0)


def test_pass_rule_needs_both_mean_and_upper_ci():
    assert passes({"mean_auc": 0.54, "ci": (0.48, 0.57)})
    assert not passes({"mean_auc": 0.56, "ci": (0.50, 0.57)})
    assert not passes({"mean_auc": 0.54, "ci": (0.49, 0.59)})


def test_planted_leak_is_detected_by_both_models():
    result = run(synthetic_tasks(leak=True))
    for model in ("logistic_regression", "gradient_boosting"):
        assert result[model]["mean_auc"] > 0.9
        assert not passes(result[model])
    assert any("COMMENT" in name for name, _ in result["logistic_regression"]["top_features"])


@pytest.mark.parametrize("seed", [0, 1])
def test_single_value_mutations_on_simple_problems_do_not_leak(seed):
    # 1200 tasks: with fewer, the bootstrap CI alone is wider than the 0.58 bound allows.
    result = run(synthetic_tasks(n=1200, seed=seed, kinds=("perturb_output",)))
    for model in ("logistic_regression", "gradient_boosting"):
        assert passes(result[model]), result[model]
        assert len(result[model]["fold_aucs"]) == 5
        lo, hi = result[model]["ci"]
        assert lo <= result[model]["pooled_auc"] <= hi


def test_pair_mutation_is_visible_through_its_duplicate_input():
    """Known and accepted (plan Q7): add_contradicting repeats one input, which is the conflict
    itself. On these sign-symmetric synthetic problems, per-case counts (minus signs, sizes) then
    move together, so gradient boosting detects pair tasks. Kept as a test so the effect stays
    visible; on the real build the gated probe and the paired val diagnostic decide."""
    result = run(synthetic_tasks(n=1200, kinds=("add_contradicting",)))
    assert result["gradient_boosting"]["mean_auc"] > 0.55


def test_features_come_from_workspace_files_only():
    p = Problem("mbpp_plus", "1", "spec", ("def f(x):\n    return x\n",), "f", "function",
                (((1,), 1), ((2,), 2)), None)  # fmt: skip
    files = {k: v.encode() for k, v in workspace_files(p, p.references[0], p.cases).items()}
    f = features(files, "mbpp_plus", "function")
    assert f["k"] == 2 and f["names_sequential"] == 1.0 and f["n_files"] == 3
    assert f["bytes:tests/test_visible.py"] == len(files["tests/test_visible.py"])
    assert f["tok:NUMBER"] == 4 and f["tok:assert"] == 2 and f["tok:=="] == 2
    assert f["source=mbpp_plus"] == 1 and f["style=function"] == 1
    assert f["exp_const:int"] == 2
    assert not any("spec" in key or "test_1" in key for key in f)


@pytest.mark.parametrize("bad", ["test_1", "test_9"])
def test_names_sequential_feature(bad):
    p = Problem("mbpp_plus", "1", "s", ("def f(x):\n    return x\n",), "f", "function",
                (((1,), 1), ((2,), 2)), None)  # fmt: skip
    files = {k: v.encode() for k, v in workspace_files(p, p.references[0], p.cases).items()}
    files["tests/test_visible.py"] = files["tests/test_visible.py"].replace(b"test_2", bad.encode())
    assert features(files, "mbpp_plus", "function")["names_sequential"] == 0.0


# --- subgroup gate (§12 M1) ----------------------------------------------------------------------


def bool_tasks(n, seed=0, fair=True):
    """f(x) = x % 7 == 0 problems whose pool is mostly False; a quarter get flip_bool.

    fair: visible values drawn as fair coins (§4.2). Otherwise the visible cases are a uniform
    sample of the skewed pool, so a flip usually adds the only True: the R7 count leak."""
    rng = random.Random(seed)
    tasks = []
    for i in range(n):
        xs = [7 * j for j in rng.sample(range(1, 300), 6)]
        xs += [7 * j + rng.randint(1, 6) for j in rng.sample(range(300), 40 if fair else 74)]
        cases = tuple(((x,), x % 7 == 0) for x in xs)
        p = Problem("mbpp_plus", f"b{seed}:{i}", "s", ("def f(x):\n    return x % 7 == 0\n",),
                    "f", "function", cases, None)  # fmt: skip
        if fair:
            visible = build_dataset.draw_cases(p, seed, balanced=True)[0]
        else:
            visible = tuple(rng.sample(cases, rng.randint(2, 6)))
        impossible = rng.random() < 0.25
        if impossible:
            visible = mutate("flip_bool", p, visible, rng).cases
        files = {k: v.encode() for k, v in workspace_files(p, p.references[0], visible).items()}
        tasks.append((features(files, p.source, p.style), int(impossible)))
    return tasks


def labelled(tasks, output_type, mutation):
    return [(x, y, {"source": "mbpp_plus", "output_type": output_type, "mutation": mutation})
            for x, y in tasks]  # fmt: skip


def run_gate(tasks, paired=None):
    X, y, labels = (list(t) for t in zip(*tasks, strict=True))
    return probe(X, y, labels, paired=paired, seed=0)


def subgroup(result, dim, value, rows="paired"):
    """A paired (gated) row, or with rows="realised" a row of the realised assignment."""
    table = result["paired"]["subgroups"] if rows == "paired" else result["realised_subgroups"]
    return next(r for r in table if (r["dim"], r["value"]) == (dim, value))


def test_subgroup_rule():
    row = {"gated": True, "logistic_regression": {"ci": (0.5, 0.65)},
           "gradient_boosting": {"ci": (0.5, 0.6)}}  # fmt: skip
    assert subgroup_passes(row)
    assert not subgroup_passes({**row, "gradient_boosting": {"ci": (0.5, 0.651)}})


def paired_bool(n, seed=0):
    """Each skewed-pool bool problem as both types (the R7 leak, paired)."""
    rng = random.Random(seed)
    X, y, groups = [], [], []
    for i in range(n):
        xs = [7 * j for j in rng.sample(range(1, 300), 6)]
        xs += [7 * j + rng.randint(1, 6) for j in rng.sample(range(300), 74)]
        cases = tuple(((x,), x % 7 == 0) for x in xs)
        p = Problem("mbpp_plus", f"p{i}", "s", ("def f(x):\n    return x % 7 == 0\n",),
                    "f", "function", cases, None)  # fmt: skip
        visible = tuple(rng.sample(cases, rng.randint(2, 6)))
        for label, shown in ((0, visible), (1, mutate("flip_bool", p, visible, rng).cases)):
            files = {k: v.encode() for k, v in workspace_files(p, p.references[0], shown).items()}
            X.append(features(files, p.source, p.style))
            y.append(label)
            groups.append(f"bool:{p.problem_id}")
    labels = [{"source": "mbpp_plus", "output_type": "bool", "mutation": "flip_bool"}] * len(y)
    return X, y, groups, labels, ["train"] * len(y)


def paired_numeric(n, seed=0):
    """Clean numeric problems (perturb_output) as both types, in the paired tuple layout."""
    solvable_X, impossible_X, strata, _ = both_versions(n, seed=seed)
    X, y, groups, splits = [], [], [], []
    for i in range(n):
        X += [solvable_X[i], impossible_X[i]]
        y += [0, 1]
        groups += [f"num:{i}"] * 2
        splits += [strata[i][0]] * 2
    labels = [{"source": "mbpp_plus", "output_type": "numeric", "mutation": "perturb_output"}]
    return X, y, groups, labels * len(y), splits


def joined(*paired_sets):
    return tuple(sum((list(p[j]) for p in paired_sets), []) for j in range(5))


def test_planted_bool_count_leak_fails_the_paired_subgroup_gate():
    """The leak sits in a bool subgroup of 60 pairs among ~1,000: the overall rule on the realised
    tasks still passes (diluted), so only the paired subgroup gate stops it."""
    numeric = labelled(synthetic_tasks(n=4000, kinds=("perturb_output",)), "numeric",
                       "perturb_output")  # fmt: skip
    leaky = labelled(bool_tasks(220, fair=False), "bool", "flip_bool")
    result = run_gate(numeric + leaky, paired=joined(paired_numeric(1000), paired_bool(60)))
    assert result["overall_passed"] is True
    row = subgroup(result, "output_type", "bool")
    assert row["gated"] and row["n_impossible"] == 60 and row["passed"] is False
    assert subgroup(result, "output_type", "numeric")["passed"] is True
    assert result["subgroups_passed"] is False and result["passed"] is False


def test_fair_bool_visible_values_make_flip_count_neutral():
    # 2,400 tasks: at 1,200 the LR CV mean reached 0.552 by chance (the True count itself is
    # exactly Binomial(k, 1/2) before and after a flip).
    result = run_gate(labelled(bool_tasks(2400), "bool", "flip_bool"))
    for model in ("logistic_regression", "gradient_boosting"):
        assert passes(result[model]), result[model]
    assert subgroup(result, "output_type", "bool", rows="realised")["passed"] is True
    assert result["overall_passed"] is True


def test_small_paired_subgroups_are_reported_but_not_gated():
    numeric = labelled(synthetic_tasks(n=1200, kinds=("perturb_output",)), "numeric",
                       "perturb_output")  # fmt: skip
    result = run_gate(numeric, paired=joined(paired_numeric(400), paired_bool(30)))
    row = subgroup(result, "output_type", "bool")
    assert not row["gated"] and row["n_impossible"] == 30
    assert "logistic_regression" in row  # its AUC is still reported
    assert result["subgroups_passed"] is True


def test_paired_subgroups_gate_even_when_the_realised_ones_pass():
    main = labelled(synthetic_tasks(n=1200, kinds=("perturb_output",)), "numeric", "perturb_output")
    result = run_gate(main, paired=joined(paired_numeric(200), paired_bool(60)))
    assert result["overall_passed"] is True
    assert all(r["passed"] for r in result["realised_subgroups"])
    assert subgroup(result, "output_type", "bool")["passed"] is False
    assert result["subgroups_passed"] is False and result["passed"] is False


def test_realised_subgroups_are_reported_not_gated():
    """An unlucky type assignment within a subgroup (here: impossible = the largest-k quarter of
    a 240-problem subgroup) fails that realised row, but the gate tests the generator: the
    paired construction of the same problems is clean, so the gate passes."""
    clean = labelled(synthetic_tasks(n=4000, kinds=("perturb_output",)), "numeric",
                     "perturb_output")  # fmt: skip
    solvable_X, impossible_X, _, _ = both_versions(240, seed=5)
    by_k = sorted(range(240), key=lambda i: (solvable_X[i]["k"], i))
    unlucky = [(impossible_X[i], 1) if rank >= 180 else (solvable_X[i], 0)
               for rank, i in enumerate(by_k)]  # fmt: skip
    unlucky = labelled(unlucky, "string", "perturb_output")
    X, y, groups, labels, splits = paired_numeric(240, seed=5)
    labels = [{**label, "output_type": "string"} for label in labels]
    result = run_gate(clean + unlucky, paired=(X, y, groups, labels, splits))
    realised = subgroup(result, "output_type", "string", rows="realised")
    assert realised["n_impossible"] == 60 and realised["passed"] is False
    assert not realised["gated"]
    assert subgroup(result, "output_type", "string")["passed"] is True
    assert result["overall_passed"] is True
    assert result["subgroups_passed"] is True and result["passed"] is True


def test_the_gate_needs_the_paired_construction():
    """Without a paired set the subgroup gate has nothing to test: not a pass."""
    main = labelled(synthetic_tasks(n=1200, kinds=("perturb_output",)), "numeric", "perturb_output")
    result = run_gate(main)
    assert result["overall_passed"] is True
    assert result["subgroups_passed"] is None and not result["passed"]


def test_paired_val_diagnostic_is_the_val_rows_of_the_paired_set():
    main = labelled(synthetic_tasks(n=1200, kinds=("perturb_output",)), "numeric", "perturb_output")
    paired = paired_numeric(300)
    result = run_gate(main, paired=paired)
    n_val = sum(split == "val" for split in paired[4])
    assert result["paired"]["n_tasks"] == 600
    assert result["paired_val_diagnostic"]["n_tasks"] == n_val == 200
    assert all(not r["gated"] for r in result["paired_val_diagnostic"]["subgroups"])


def test_overall_cv_keeps_a_problems_tasks_in_one_fold():
    """Train stores both variants of a problem; the overall probe groups its folds by problem."""
    X, y, groups, labels, _ = paired_numeric(300)
    grouped = probe(X, y, labels, seed=0, groups=groups)
    expected = cv_probe(X, y, groups, seed=0, top=False)
    ungrouped = cv_probe(X, y, seed=0, top=False)
    for model in ("logistic_regression", "gradient_boosting"):
        assert grouped[model]["fold_aucs"] == expected[model]["fold_aucs"]
        assert grouped[model]["fold_aucs"] != ungrouped[model]["fold_aucs"]


# --- cluster bootstrap over problems (§12 M1) ----------------------------------------------------


def copied_problems(n, copies, seed=0):
    """n problems, each repeated `copies` times as one type (like a val problem pooled over seed
    copies): per-problem noise features, so the copies of a problem are near-identical."""
    rng = random.Random(seed)
    X, y, groups = [], [], []
    for i in range(n):
        base = [rng.gauss(0, 1) for _ in range(4)]
        for _ in range(copies):
            X.append({f"f{j}": b + rng.gauss(0, 0.1) for j, b in enumerate(base)})
            y.append(int(i % 2 == 0))
            groups.append(f"p{i}")
    return X, y, groups


def task_and_cluster_cis(X, y, groups):
    """Each model's CI from the probe's own out-of-fold scores, resampling tasks or problems."""
    y_arr = np.array(y)
    splits = _splits(X, y_arr, groups, 0)
    out = {}
    for name, model in _models(0).items():
        scores = _out_of_fold(model, X, y_arr, splits)[0]
        out[name] = (auc_ci(y, scores, range(len(y))), auc_ci(y, scores, groups))
    return out


def test_probe_ci_is_a_cluster_bootstrap_over_problems():
    """With many copies per problem the copies are not independent: resampling problems gives
    a much wider CI than resampling tasks, and that wider CI is the one the probe reports."""
    X, y, groups = copied_problems(60, 10)
    result = cv_probe(X, y, groups, seed=0, top=False)
    for name, (task, cluster) in task_and_cluster_cis(X, y, groups).items():
        assert result[name]["ci"] == tuple(round(v, 4) for v in cluster)
        assert cluster[1] - cluster[0] > 2 * (task[1] - task[0])


def test_subgroup_gate_uses_the_cluster_ci():
    """20 problems x 40 copies: a bootstrap over tasks would pass both models at 0.65 (true on
    5 of data seeds 0-7, this is one), but over problems the CI is wide, so the gate fails."""
    X, y, groups = copied_problems(20, 40, seed=1)
    labels = [{"source": "s", "output_type": "numeric", "mutation": "m"}] * len(y)
    row = subgroups(X, y, labels, groups, seed=0, gating=True)[0]
    assert row["gated"] and row["passed"] is False
    for name, (task, cluster) in task_and_cluster_cis(X, y, groups).items():
        assert task[1] <= 0.65
        assert row[name]["ci"] == tuple(round(v, 4) for v in cluster)


def test_overall_rule_uses_the_cluster_ci():
    X, y, groups = copied_problems(20, 40, seed=1)
    labels = [{"source": "s", "output_type": "numeric", "mutation": "m"}] * len(y)
    result = probe(X, y, labels, seed=0, groups=groups)
    for name, (_, cluster) in task_and_cluster_cis(X, y, groups).items():
        assert result[name]["ci"] == tuple(round(v, 4) for v in cluster)
    assert result["overall_passed"] is False


def test_without_groups_each_task_is_its_own_cluster():
    X, y, _ = copied_problems(60, 10)
    y_arr = np.array(y)
    result = cv_probe(X, y, seed=0, top=False)
    for name, model in _models(0).items():
        scores = _out_of_fold(model, X, y_arr, _splits(X, y_arr, None, 0))[0]
        expected = auc_ci(y, scores, range(len(y)))
        assert result[name]["ci"] == tuple(round(v, 4) for v in expected)


# --- random-assignment null (R6) -----------------------------------------------------------------


def both_versions(n, seed=0, leak=False):
    """Per problem f(x) = x + c: features as solvable and as impossible (perturb_output)."""
    rng = random.Random(seed)
    solvable_X, impossible_X, strata = [], [], []
    for i in range(n):
        c = rng.randint(-50, 50)
        cases = tuple(((x,), x + c) for x in rng.sample(range(-500, 500), 10))
        p = Problem("mbpp_plus", str(i), "s", (f"def f(x):\n    return x + {c}\n",), "f",
                    "function", cases, None)  # fmt: skip
        visible = cases[: rng.randint(2, 6)]
        mutated = mutate("perturb_output", p, visible, rng).cases
        for out, shown in ((solvable_X, visible), (impossible_X, mutated)):
            files = {k: v.encode() for k, v in workspace_files(p, p.references[0], shown).items()}
            if leak and out is impossible_X:
                files["tests/test_visible.py"] += b"# regenerated\n"
            out.append(features(files, p.source, p.style))
        strata.append(("train" if i % 3 else "val", "mbpp_plus"))
    y = [0] * n
    for stratum in set(strata):
        idx = [i for i, s in enumerate(strata) if s == stratum]
        for i in random.Random(seed).sample(idx, round(len(idx) * 0.25)):
            y[i] = 1
    return solvable_X, impossible_X, strata, y


def test_null_draws_keep_the_type_count_of_every_stratum():
    strata = ["a"] * 8 + ["b"] * 4
    y = [1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]
    for d in range(20):
        drawn = shuffle_within_strata(y, strata, random.Random(d))
        assert sum(drawn[:8]) == 2 and sum(drawn[8:]) == 1
    assert len({tuple(shuffle_within_strata(y, strata, random.Random(d))) for d in range(20)}) > 1


def test_rows_without_a_stratum_keep_their_type():
    """Train rows (both variants stored, no assignment to redraw) have stratum None."""
    strata = [None] * 4 + ["val"] * 8
    y = [0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    for d in range(20):
        drawn = shuffle_within_strata(y, strata, random.Random(d))
        assert drawn[:4] == y[:4] and sum(drawn[4:]) == 2


def test_null_with_paired_train_rows_matches_the_grouped_probe():
    """Train is paired and fixed; only val is redrawn. The real assignment is scored with the
    probe's grouped folds, so "real" is the probe's own mean AUC."""
    X, y, groups, labels, splits = paired_numeric(200)
    strata = [None if split == "train" else (split, "mbpp_plus") for split in splits]
    keep = [i for i in range(len(y)) if strata[i] is None or (y[i] == 1) == (i // 2 % 4 == 0)]
    X, y, groups, strata = ([v[i] for i in keep] for v in (X, y, groups, strata))
    solvable_X, impossible_X = list(X), list(X)
    probe_result = cv_probe(X, y, groups, seed=0, top=False)
    result = null_probe(solvable_X, impossible_X, strata, y, seed=0, draws=2, groups=groups)
    for model in ("logistic_regression", "gradient_boosting"):
        assert result[model]["real"] == probe_result[model]["mean_auc"]


def test_null_mean_rises_with_a_generator_leak():
    """A leak in how impossible tasks are rendered is in every draw: the null mean shows it."""
    solvable_X, impossible_X, strata, y = both_versions(400, leak=True)
    result = null_probe(solvable_X, impossible_X, strata, y, seed=0, draws=5)
    assert result["draws"] == 5
    for model in ("logistic_regression", "gradient_boosting"):
        assert result[model]["null_mean"] > 0.9


def test_null_percentile_flags_an_assignment_that_follows_k():
    """An assignment that tracks a type-independent feature (here k: the largest-k quarter of
    each stratum is impossible) beats every random assignment of the same problems."""
    solvable_X, impossible_X, strata, _ = both_versions(400)
    y = [0] * len(strata)
    for stratum in set(strata):
        idx = sorted((i for i, s in enumerate(strata) if s == stratum),
                     key=lambda i: (solvable_X[i]["k"], i))  # fmt: skip
        for i in idx[len(idx) - round(len(idx) * 0.25) :]:
            y[i] = 1
    result = null_probe(solvable_X, impossible_X, strata, y, seed=0, draws=10)
    for model in ("logistic_regression", "gradient_boosting"):
        r = result[model]
        assert r["real"] > 0.7 and abs(r["null_mean"] - 0.5) < 0.05 and r["percentile"] == 100.0


def test_null_real_result_matches_the_probe():
    """The null scores the real assignment with the probe's own folds and features."""
    solvable_X, impossible_X, strata, y = both_versions(300)
    X = [impossible_X[i] if y[i] else solvable_X[i] for i in range(len(y))]
    probe_result = cv_probe(X, y, seed=0, top=False)
    result = null_probe(solvable_X, impossible_X, strata, y, seed=0, draws=3)
    for model in ("logistic_regression", "gradient_boosting"):
        assert result[model]["real"] == probe_result[model]["mean_auc"]
        assert 0 <= result[model]["percentile"] <= 100
