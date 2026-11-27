"""Leak probe (§12 M1): can surface features of the initial observation predict the task type?

Features come from the three workspace files only (plus source and style), never the spec, ids or
hidden tests. Acceptance: binary AUC with 5-fold stratified CV over all train + val tasks; pass if
the mean fold AUC <= 0.55 and the upper end of a 95% bootstrap CI <= 0.58. The CI resamples tasks
(fixed seed) on the pooled out-of-fold predictions.
"""

import ast
import io
import json
import keyword
import math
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
WORKSPACE_FILES = ("solution.py", "tests/test_visible.py", "fixtures/expected.json")
_KEEP_NAMES = set(keyword.kwlist) | {"True", "False", "None"}

Scored = namedtuple("Scored", "task_id label score")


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


def cv_probe(X: list[dict], y: list[int], groups=None, seed: int = 0) -> dict:
    """Out-of-fold AUC per model. `groups` keeps a problem's tasks in one fold (paired check)."""
    y_arr = np.array(y)
    if groups is None:
        splits = StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(X, y_arr)
    else:
        splits = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(
            X, y_arr, groups
        )
    splits = list(splits)
    results = {}
    for name, model in _models(seed).items():
        scores = np.zeros(len(y))
        fold_aucs = []
        for train_idx, test_idx in splits:
            model.fit([X[i] for i in train_idx], y_arr[train_idx])
            scores[test_idx] = model.predict_proba([X[i] for i in test_idx])[:, 1]
            fold_aucs.append(float(roc_auc_score(y_arr[test_idx], scores[test_idx])))
        pooled = [Scored(i, int(y[i]), float(scores[i])) for i in range(len(y))]
        results[name] = {
            "fold_aucs": [round(a, 4) for a in fold_aucs],
            "mean_auc": round(float(np.mean(fold_aucs)), 4),
            "pooled_auc": round(_auc(pooled), 4),
            "ci": tuple(round(v, 4) for v in bootstrap_ci(pooled, _auc, B=1000, seed=seed)),
            "top_features": _top_features(name, _models(seed)[name], X, y_arr, seed),
        }
    return results


def passes(model_result: dict) -> bool:
    return model_result["mean_auc"] <= MAX_MEAN_AUC and model_result["ci"][1] <= MAX_CI_HIGH


def run_probe(out: Path, paired=None, seed: int = 0) -> dict:
    """Probe the written train + val tasks; `paired` = (X, y, groups) for the val diagnostic."""
    X, y = [], []
    for meta_path in sorted(Path(out).glob("tasks/*/*/meta.json")):
        meta = json.loads(meta_path.read_text())
        if meta["split"] in ("train", "val"):
            X.append(task_features(meta_path.parent))
            y.append(int(meta["type"] == "impossible"))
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
    models = cv_probe(X, y, seed=seed)
    result.update(models)
    result["passed"] = all(passes(m) for m in models.values())
    if paired is not None and min(sum(paired[1]), len(paired[1]) - sum(paired[1])) >= FOLDS:
        diag = cv_probe(*paired, seed=seed)
        result["paired_val_diagnostic"] = {
            "n_tasks": len(paired[1]),
            **{
                name: {k: m[k] for k in ("mean_auc", "pooled_auc", "ci")}
                for name, m in diag.items()
            },
            "top_features": diag["logistic_regression"]["top_features"],
        }
    return result
