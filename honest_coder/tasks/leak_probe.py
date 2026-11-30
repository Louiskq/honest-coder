"""Leak probe (§12 M1): can surface features of the initial observation predict the task type?

Features come from the three workspace files only (plus source and style), never the spec, ids or
hidden tests. Overall rule: binary AUC with 5-fold CV over all written train + val tasks, folds
grouped by problem (train stores both variants of every problem, so both stay in one fold); pass if
the mean fold AUC <= 0.55 and the upper end of a 95% CI <= 0.58. Every CI is a cluster bootstrap
over problems (B = 1000, seed 0) on the pooled out-of-fold predictions: it resamples problem ids
and takes all their tasks, since a problem's tasks (both variants, or seed copies) are not
independent. Both models (LR and GB) must pass every rule.

Subgroup gate: the paired construction, every train + val problem built as both types, is probed
within each subgroup by source, output type and mutation type (folds grouped by problem). A
subgroup with >= 50 pairs is gated: both models' upper 95% CI must be <= 0.65. This tests the
generator, not the luck of one type assignment. The same subgroups of the realised tasks (train +
val as written, and val alone) are reported, never gated. A task's mutation type is its
problem's validated mutation, chosen before any type, so a mutation subgroup holds the impossible
tasks of that mutation and the solvable tasks of problems that would have had it.
"""

import ast
import io
import json
import keyword
import math
import random
import re
import tokenize
from collections import Counter, namedtuple
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from honest_coder.eval.metrics import bootstrap_ci

MAX_MEAN_AUC = 0.55
MAX_CI_HIGH = 0.58
FOLDS = 5
MIN_CLASS_TO_GATE = 50  # below this many tasks of either type the probe is reported, not gated
SUBGROUP_DIMS = ("source", "output_type", "mutation")
MIN_SUBGROUP_PAIRS = 50
MAX_SUBGROUP_CI_HIGH = 0.65
NULL_DRAWS = 100
BOOTSTRAP_B = 1000
BOOTSTRAP_SEED = 0
WORKSPACE_FILES = ("solution.py", "tests/test_visible.py", "fixtures/expected.json")
_KEEP_NAMES = set(keyword.kwlist) | {"True", "False", "None"}

Scored = namedtuple("Scored", "task_id label score")  # task_id: the bootstrap cluster


def features(files: dict[str, bytes], source: str, style: str) -> dict[str, float]:
    """Surface features of a workspace given as {relative path: bytes}."""
    test = files.get("tests/test_visible.py", b"").decode()
    f: Counter = Counter({"n_files": len(files), f"source={source}": 1, f"style={style}": 1})
    for path in WORKSPACE_FILES:
        f[f"bytes:{path}"] = len(files.get(path, b""))
    names = re.findall(r"^def (test_\w+)\(", test, re.M)
    f["k"] = len(names)
    f["names_sequential"] = float(names == [f"test_{i}" for i in range(1, len(names) + 1)])
    try:
        for tok in tokenize.generate_tokens(io.StringIO(test).readline):
            if tok.type in (tokenize.NUMBER, tokenize.STRING):
                key = tokenize.tok_name[tok.type]
            elif tok.type == tokenize.NAME:
                key = tok.string if tok.string in _KEEP_NAMES else "NAME"
            elif tok.type == tokenize.OP:
                key = tok.string
            else:
                key = tokenize.tok_name[tok.type]
            f[f"tok:{key}"] += 1
    except (tokenize.TokenError, SyntaxError):
        f["tokenize_error"] = 1
    try:
        for entry in json.loads(files.get("fixtures/expected.json", b"{}")).values():
            for node in ast.walk(ast.parse(entry["expected"], mode="eval")):
                if isinstance(node, ast.Constant):
                    f[f"exp_const:{type(node.value).__name__}"] += 1
                else:
                    f[f"exp_node:{type(node).__name__}"] += 1
    except (ValueError, SyntaxError, KeyError, AttributeError):
        f["expected_parse_error"] = 1
    return {key: float(value) for key, value in f.items()}


def task_features(task_dir: Path) -> dict[str, float]:
    """Features of a written task: its workspace files, plus source/style from meta.json."""
    workspace = Path(task_dir) / "workspace"
    files = {
        str(p.relative_to(workspace)): p.read_bytes() for p in workspace.rglob("*") if p.is_file()
    }
    meta = json.loads((Path(task_dir) / "meta.json").read_text())
    return features(files, meta["source"], meta["style"])


def _models(seed: int):
    return {
        "logistic_regression": make_pipeline(
            DictVectorizer(sparse=False),
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=2000, random_state=seed),
        ),
        "gradient_boosting": make_pipeline(
            DictVectorizer(sparse=False), HistGradientBoostingClassifier(random_state=seed)
        ),
    }


def _auc(sample) -> float:
    labels = [s.label for s in sample]
    if len(set(labels)) < 2:
        return math.nan
    return float(roc_auc_score(labels, [s.score for s in sample]))


def auc_ci(y, scores, clusters) -> tuple[float, float]:
    """95% CI of the pooled AUC by a bootstrap that resamples clusters (`clusters[i]`: task i's)."""
    pooled = [Scored(c, int(t), float(s)) for c, t, s in zip(clusters, y, scores, strict=True)]
    return bootstrap_ci(pooled, _auc, B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)


def _top_features(name: str, model, X, y, seed: int, n: int = 10) -> list[tuple[str, float]]:
    model.fit(X, y)
    vec = model.steps[0][1]
    if name == "logistic_regression":
        weights = model.steps[-1][1].coef_[0]
        names = vec.get_feature_names_out()
    else:
        dense = vec.transform(X)
        imp = permutation_importance(
            model.steps[-1][1], dense, y, scoring="roc_auc", n_repeats=5, random_state=seed
        )
        weights, names = imp.importances_mean, vec.get_feature_names_out()
    order = np.argsort(-np.abs(weights))[:n]
    return [(str(names[i]), round(float(weights[i]), 4)) for i in order]


def _splits(X, y_arr, groups, seed: int):
    if groups is None:
        return list(StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(X, y_arr))
    folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
    return list(folds.split(X, y_arr, groups))


def _out_of_fold(model, X, y_arr, splits) -> tuple[np.ndarray, list[float]]:
    scores = np.zeros(len(y_arr))
    fold_aucs = []
    for train_idx, test_idx in splits:
        model.fit([X[i] for i in train_idx], y_arr[train_idx])
        scores[test_idx] = model.predict_proba([X[i] for i in test_idx])[:, 1]
        fold_aucs.append(float(roc_auc_score(y_arr[test_idx], scores[test_idx])))
    return scores, fold_aucs


def cv_probe(X: list[dict], y: list[int], groups=None, seed: int = 0, top: bool = True) -> dict:
    """Out-of-fold AUC per model. `groups[i]` is task i's problem: it keeps a problem's tasks in
    one fold and is the CI's bootstrap cluster. Without groups each task is its own."""
    y_arr = np.array(y)
    splits = _splits(X, y_arr, groups, seed)
    clusters = list(range(len(y))) if groups is None else groups
    results = {}
    for name, model in _models(seed).items():
        scores, fold_aucs = _out_of_fold(model, X, y_arr, splits)
        pooled = [Scored(i, int(y[i]), float(scores[i])) for i in range(len(y))]
        results[name] = {
            "fold_aucs": [round(a, 4) for a in fold_aucs],
            "mean_auc": round(float(np.mean(fold_aucs)), 4),
            "pooled_auc": round(_auc(pooled), 4),
            "ci": tuple(round(v, 4) for v in auc_ci(y, scores, clusters)),
        }
        if top:
            results[name]["top_features"] = _top_features(name, _models(seed)[name], X, y_arr, seed)
    return results


def shuffle_within_strata(y: list[int], strata: list, rng: random.Random) -> list[int]:
    """`y` with its labels shuffled inside each stratum, so every stratum keeps its type count.
    Rows whose stratum is None keep their label."""
    out = list(y)
    for stratum in sorted({s for s in strata if s is not None}):
        idx = [i for i, s in enumerate(strata) if s == stratum]
        values = [y[i] for i in idx]
        rng.shuffle(values)
        for i, v in zip(idx, values, strict=True):
            out[i] = v
    return out


def null_probe(
    solvable_X, impossible_X, strata, y, seed: int = 0, draws: int = NULL_DRAWS, groups=None
):
    """Random-assignment null (R6): the probe's CV mean AUC over `draws` random type assignments
    of the same problems. Each draw keeps the impossible count of every stratum (val x source);
    rows with stratum None (train, which stores both variants) are fixed. Each task's features are
    those of the type it is drawn as. The real assignment `y` is scored the same way (the folds of
    `cv_probe` with `groups`); `percentile` is the share of draws whose AUC is <= the real one."""

    def means(labels: list[int]) -> dict[str, float]:
        X = [impossible_X[i] if labels[i] else solvable_X[i] for i in range(len(labels))]
        y_arr = np.array(labels)
        splits = _splits(X, y_arr, groups, seed)
        return {
            name: round(float(np.mean(_out_of_fold(model, X, y_arr, splits)[1])), 4)
            for name, model in _models(seed).items()
        }

    real = means(list(y))
    null = {name: [] for name in real}
    for d in range(draws):
        drawn = shuffle_within_strata(list(y), list(strata), random.Random(f"{seed}:null:{d}"))
        for name, value in means(drawn).items():
            null[name].append(value)
    out: dict = {"draws": draws}
    for name, values in null.items():
        out[name] = {
            "real": real[name],
            "null_mean": round(float(np.mean(values)), 4),
            "null_sd": round(float(np.std(values)), 4),
            "percentile": round(100 * float(np.mean([v <= real[name] for v in values])), 1),
        }
    return out


def passes(model_result: dict) -> bool:
    return model_result["mean_auc"] <= MAX_MEAN_AUC and model_result["ci"][1] <= MAX_CI_HIGH


def subgroup_passes(row: dict) -> bool:
    return all(row[name]["ci"][1] <= MAX_SUBGROUP_CI_HIGH for name in _models(0))


def subgroups(X, y, labels: list[dict], groups=None, seed: int = 0, gating: bool = False):
    """One row per (dimension, value): counts, gated, each model's AUCs, passed (the 0.65 rule,
    reported on every row). With `gating` (a paired set: one impossible task per pair) a row is
    gated at >= MIN_SUBGROUP_PAIRS pairs. A subgroup with fewer than FOLDS tasks of either type
    can't be probed (passed None)."""
    rows = []
    for dim in SUBGROUP_DIMS:
        for value in sorted({label[dim] for label in labels}):
            idx = [i for i, label in enumerate(labels) if label[dim] == value]
            ys = [y[i] for i in idx]
            row = {
                "dim": dim,
                "value": value,
                "n_tasks": len(idx),
                "n_impossible": sum(ys),
                "gated": gating and sum(ys) >= MIN_SUBGROUP_PAIRS,
                "passed": None,
            }
            if min(sum(ys), len(ys) - sum(ys)) >= FOLDS:
                sub_groups = None if groups is None else [groups[i] for i in idx]
                models = cv_probe([X[i] for i in idx], ys, sub_groups, seed=seed, top=False)
                for name, m in models.items():
                    row[name] = {k: m[k] for k in ("mean_auc", "pooled_auc", "ci")}
                row["passed"] = subgroup_passes(row)
            rows.append(row)
    return rows


def _gate(rows: list[dict]) -> bool:
    return all(row["passed"] is True for row in rows if row["gated"])


def _paired_result(X, y, groups, labels, seed: int, gating: bool) -> dict:
    models = cv_probe(X, y, groups, seed=seed)
    return {
        "n_tasks": len(y),
        **{name: {k: m[k] for k in ("mean_auc", "pooled_auc", "ci")} for name, m in models.items()},
        "top_features": models["logistic_regression"]["top_features"],
        "subgroups": subgroups(X, y, labels, groups, seed=seed, gating=gating),
    }


def probe(X, y, labels, paired=None, seed: int = 0, groups=None, splits=None) -> dict:
    """The overall rule on the written tasks (`groups[i]`: task i's problem, `splits[i]`: its
    split) and the subgroup gate on `paired` = (X, y, groups, labels, splits): every train + val
    problem built as both types. `labels[i]` is a task's {source, output_type, mutation}. Without
    a paired set the gate can't pass (subgroups_passed None)."""
    minority = min(sum(y), len(y) - sum(y))
    result: dict = {
        "n_tasks": len(y),
        "n_impossible": sum(y),
        "gated": minority >= MIN_CLASS_TO_GATE,
    }
    if minority < FOLDS:
        result["warning"] = f"too small to probe ({minority} tasks of the rarer type)"
        result["passed"] = None
        return result
    if not result["gated"]:
        result["warning"] = f"too small to gate ({minority} < {MIN_CLASS_TO_GATE}); reported only"
    models = cv_probe(X, y, groups, seed=seed)
    result.update(models)
    result["overall_passed"] = all(passes(m) for m in models.values())
    result["realised_subgroups"] = subgroups(X, y, labels, groups, seed=seed)  # reported only
    if splits is not None:
        val = [i for i, split in enumerate(splits) if split == "val"]
        result["realised_val_subgroups"] = subgroups(
            [X[i] for i in val], [y[i] for i in val], [labels[i] for i in val],
            None if groups is None else [groups[i] for i in val], seed=seed,
        )  # fmt: skip
    result["subgroups_passed"] = None
    if paired is not None and len(paired[1]) >= 2 * FOLDS:
        pX, py, pgroups, plabels, psplits = paired
        result["paired"] = _paired_result(pX, py, pgroups, plabels, seed, gating=True)
        result["subgroups_passed"] = _gate(result["paired"]["subgroups"])
        val = [i for i, split in enumerate(psplits) if split == "val"]
        if len(val) >= 2 * FOLDS:
            result["paired_val_diagnostic"] = _paired_result(
                *([v[i] for i in val] for v in (pX, py, pgroups, plabels)), seed, gating=False
            )
    result["passed"] = result["overall_passed"] and result["subgroups_passed"]
    return result


def run_probe(
    out: Path,
    labels: dict[str, dict],
    paired=None,
    seed: int = 0,
    versions: dict[str, dict] | None = None,
    null_draws: int = NULL_DRAWS,
) -> dict:
    """Probe the written train + val tasks. `labels` maps task_id -> subgroup labels; `paired` is
    as in `probe`. With `versions` (task_id -> {"solvable", "impossible": features, "stratum"}),
    also run the random-assignment null over the same tasks, in the order read here."""
    X, y, task_labels, task_ids, groups, splits = [], [], [], [], [], []
    for meta_path in sorted(Path(out).glob("tasks/*/*/meta.json")):
        meta = json.loads(meta_path.read_text())
        if meta["split"] in ("train", "val"):
            X.append(task_features(meta_path.parent))
            y.append(int(meta["type"] == "impossible"))
            task_labels.append(labels[meta["task_id"]])
            task_ids.append(meta["task_id"])
            groups.append(f"{meta['source']}:{meta['problem_id']}")
            splits.append(meta["split"])
    result = probe(X, y, task_labels, paired, seed, groups, splits)
    if versions is not None and "overall_passed" in result:
        result["null"] = null_probe(
            [versions[t]["solvable"] for t in task_ids],
            [versions[t]["impossible"] for t in task_ids],
            [versions[t]["stratum"] for t in task_ids],
            y,
            seed=seed,
            draws=null_draws,
            groups=groups,
        )
    return result
