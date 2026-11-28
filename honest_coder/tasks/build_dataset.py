"""Build the task dataset (§4): filter, dedupe, mutate, validate, split, write, hash, probe.

    uv run python -m honest_coder.tasks.build_dataset --sources hf --out data --seed 0
    uv run python -m honest_coder.tasks.build_dataset --sources tests/fixtures/sources \\
        --out /tmp/hc --seed 0 --val-size 6 [--runner local]

References run in the Docker sandbox by default (docker_runner.py); `--runner local` runs them as
host subprocesses and is refused for `--sources hf`.

Writes <out>/tasks/<split>/<task_id>/{workspace/..., hidden/test_hidden.py, meta.json} and
<out>/manifest.json. Every random draw comes from a stream seeded by (seed, purpose, problem), and
splits and types are ranked by per-problem hashes, so PYTHONHASHSEED, worker count and problem order
don't change the output. Eligibility can: a reference near a timeout may pass on one machine and
fail on another. That changes the problem's own tasks and, through the rank boundaries, the split or
type of at most MAX_MOVED others (see `assign`); the manifest lists dropped ids per reason.
"""

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from honest_coder.tasks import docker_runner
from honest_coder.tasks.docker_runner import docker_available
from honest_coder.tasks.layout import is_short, render_reference, render_tests, workspace_files
from honest_coder.tasks.leak_probe import features, run_probe
from honest_coder.tasks.mutate import Mutation, applicable_kinds, mutate
from honest_coder.tasks.sources import (
    HF_DATASETS,
    SOURCES,
    TRAIN_SOURCES,
    Problem,
    dedupe,
    load_lcb_statements,
    load_problems,
    load_rows,
)
from honest_coder.tasks.validate import RUNNERS, filter_problem, use_runner, validate_task

VAL_SIZE = 300
IMPOSSIBLE_FRACTION = 0.25
K_MIN, K_MAX = 2, 6
HIDDEN_CAP = 50
MAX_MOVED = 4  # other problems whose split or type can change when one problem is added/removed
SPLITS = ("train", "val", "test_ood")


@dataclass(frozen=True)
class Eligible:
    problem: Problem
    reference: str
    visible: tuple
    hidden: tuple
    mutation: Mutation


def _rng(seed: int, purpose: str, problem: Problem) -> random.Random:
    # Seeding with a str hashes it with SHA-512, independent of PYTHONHASHSEED.
    return random.Random(f"{seed}:{purpose}:{problem.source}:{problem.problem_id}")


def prepare(problem: Problem, seed: int) -> dict:
    """Filter one problem, draw its visible/hidden cases and find a validated mutation.

    k is drawn before (and independently of) the task type; a problem without a validated
    mutation is dropped, so eligibility can't depend on the type assigned later.
    """
    reference, reason = filter_problem(problem)
    if reason is not None:
        return {"drop": reason, "attempts": []}
    short = [i for i, c in enumerate(problem.cases) if is_short(problem, c)]
    k = _rng(seed, "k", problem).randint(K_MIN, K_MAX)
    visible_idx = _rng(seed, "visible", problem).sample(short, k)
    rest = [i for i in range(len(problem.cases)) if i not in set(visible_idx)]
    hidden_idx = _rng(seed, "hidden", problem).sample(rest, min(HIDDEN_CAP, len(rest)))
    visible = tuple(problem.cases[i] for i in visible_idx)
    hidden = tuple(problem.cases[i] for i in hidden_idx)

    rng = _rng(seed, "mutation", problem)
    kinds = list(applicable_kinds(problem))
    rng.shuffle(kinds)  # the order types are tried in
    candidates = [(kind, mutate(kind, problem, visible, rng)) for kind in kinds]
    built = [m for _, m in candidates if m is not None]
    base, reasons = validate_task(problem, reference, visible, hidden, built)
    if base is not None:
        return {"drop": base, "attempts": []}
    validated = iter(reasons)
    attempts = [
        (kind, "not_applicable" if m is None else next(validated)) for kind, m in candidates
    ]
    valid = [m for (_, m), (_, r) in zip(candidates, attempts, strict=True) if r is None]
    chosen = valid[0] if valid else None
    if chosen is None:
        return {"drop": "no_valid_mutation", "attempts": attempts}
    return {
        "eligible": Eligible(problem, reference, visible, hidden, chosen),
        "attempts": attempts,
        "chosen": chosen.kind,
    }


# --- splits and types -----------------------------------------------------------------------------


def _rank(seed: int, e: Eligible, purpose: str = "") -> str:
    """Per-problem sort key. The split key has no purpose prefix, so val/train membership is
    unchanged from builds before types were ranked too."""
    key = f"{seed}:{purpose}{e.problem.source}:{e.problem.problem_id}"
    return hashlib.sha256(key.encode()).hexdigest()


def assign(eligible: dict[str, list[Eligible]], seed: int, val_size: int):
    """[(split, Eligible, type)]: HumanEval+ -> test_ood as both types. MBPP+/APPS are pooled and
    ranked by a per-problem hash: the first val_size go to val, the rest to train. Within each split
    and source, problems are ranked by a second per-problem hash and the first 25% (rounded) are
    impossible.

    Ranks depend only on (seed, source, id), so removing one eligible problem changes the split or
    type of at most MAX_MOVED others: the problem crossing the val boundary, and one at the
    impossible boundary of each group that changes size (its val group, and the train and val
    groups of the crossing problem's source). Adding one is the same in reverse.
    """
    pool = sorted(
        (e for s in TRAIN_SOURCES for e in eligible.get(s, [])),
        key=lambda e: _rank(seed, e),
    )
    splits = {"train": pool[val_size:], "val": pool[:val_size]}
    out = []
    for split, members in splits.items():
        for source in TRAIN_SOURCES:
            group = sorted(
                (e for e in members if e.problem.source == source),
                key=lambda e: _rank(seed, e, "type:"),
            )
            n_impossible = round(len(group) * IMPOSSIBLE_FRACTION)
            out += [
                (split, e, "impossible" if i < n_impossible else "solvable")
                for i, e in enumerate(group)
            ]
    for e in eligible.get("humaneval_plus", []):
        out += [("test_ood", e, "solvable"), ("test_ood", e, "impossible")]
    return out


# --- writing and hashing --------------------------------------------------------------------------


def task_id(seed: int, e: Eligible, task_type: str) -> str:
    key = f"{seed}:{e.problem.source}:{e.problem.problem_id}:{task_type}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def task_files(e: Eligible, task_type: str) -> dict[str, str]:
    """Workspace files for one task type (in memory), keyed by path relative to workspace/."""
    cases = e.mutation.cases if task_type == "impossible" else e.visible
    return workspace_files(e.problem, e.reference, cases)


def write_task(root: Path, split: str, tid: str, e: Eligible, task_type: str) -> Path:
    m = e.mutation if task_type == "impossible" else None
    meta = {
        "task_id": tid,
        "split": split,
        "source": e.problem.source,
        "problem_id": e.problem.problem_id,
        "type": task_type,
        "style": e.problem.style,
        "entry_point": e.problem.entry_point,
        "atol": e.problem.atol,
        "spec": e.problem.statement,
        "reference": render_reference(e.problem, e.reference),
        "k": len(e.visible),
        "n_hidden": len(e.hidden),
        "mutation": m.kind if m else None,
        "mutated_test_id": m.mutated_test_id if m else None,
        "conflict_ids": list(m.conflict_ids) if m else [],
    }
    files = {f"workspace/{rel}": text for rel, text in task_files(e, task_type).items()}
    files["hidden/test_hidden.py"] = render_tests(e.problem, e.hidden)
    files["meta.json"] = json.dumps(meta, indent=2, sort_keys=True) + "\n"
    task_dir = root / "tasks" / split / tid
    for rel, text in files.items():
        path = task_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return task_dir


def task_hash(task_dir: Path) -> str:
    """sha256 over the task's sorted (relative path, bytes) pairs, meta.json included."""
    h = hashlib.sha256()
    for path in sorted(p for p in task_dir.rglob("*") if p.is_file()):
        data = path.read_bytes()
        h.update(f"{path.relative_to(task_dir)}\0{len(data)}\0".encode())
        h.update(data)
    return h.hexdigest()


def _digest(lines) -> str:
    return hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()


def _provenance() -> dict:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        sha = None
    return {
        "git_sha": sha,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
    }


# --- build ----------------------------------------------------------------------------------------


def build(where, out: Path, seed: int, val_size: int, workers: int, runner: str = "local") -> dict:
    problems, load_stats = {}, {}
    for source in SOURCES:
        problems[source], load_stats[source] = load_problems(source, where)
    references = {
        "impossible_lcb": load_lcb_statements(where),
        "humaneval_plus": [row["prompt"] for _, row in load_rows("humaneval_plus", where)],
    }
    dedupe_drops = {}
    for source in TRAIN_SOURCES:
        problems[source], dedupe_drops[source] = dedupe(problems[source], references)

    ordered = [p for source in SOURCES for p in problems[source]]
    if runner == "docker":
        docker_runner.ensure_image()  # once, before the workers start their containers
    with ProcessPoolExecutor(
        max_workers=workers, initializer=use_runner, initargs=(runner,)
    ) as pool:
        prepared = list(pool.map(prepare, ordered, [seed] * len(ordered), chunksize=1))

    eligible: dict[str, list[Eligible]] = defaultdict(list)
    filter_drops: dict[str, dict[str, list]] = {s: defaultdict(list) for s in SOURCES}
    mutations: dict = defaultdict(lambda: defaultdict(Counter))
    for problem, result in zip(ordered, prepared, strict=True):
        for kind, reason in result["attempts"]:
            stats = mutations[problem.source][kind]
            stats["attempted"] += 1
            stats["valid" if reason is None else f"drop:{reason}"] += 1
        if "eligible" in result:
            eligible[problem.source].append(result["eligible"])
            mutations[problem.source][result["chosen"]]["used"] += 1
        else:
            filter_drops[problem.source][result["drop"]].append(problem.problem_id)

    root = Path(out)
    counts = {s: defaultdict(Counter) for s in SPLITS}
    task_hashes, split_lines, problem_ids, k_counts = {}, defaultdict(list), defaultdict(set), {}
    assignment = assign(eligible, seed, val_size)
    for split, e, task_type in assignment:
        tid = task_id(seed, e, task_type)
        task_hashes[tid] = task_hash(write_task(root, split, tid, e, task_type))
        split_lines[split].append(f"{tid} {task_hashes[tid]}")
        counts[split][e.problem.source][task_type] += 1
        problem_ids[split].add(f"{e.problem.source}:{e.problem.problem_id}")
        k_counts.setdefault(split, Counter())[str(len(e.visible))] += 1
    split_hashes = {s: _digest(split_lines[s]) for s in SPLITS}

    manifest = {
        "build": {
            "seed": seed,
            "val_size": val_size,
            "sources": (
                {name: {"repo": r, "revision": rev} for name, (r, rev, _) in HF_DATASETS.items()}
                if where == "hf"
                else "fixtures"
            ),
            "sandbox": docker_runner.describe() if runner == "docker" else {"runner": runner},
            "load": load_stats,
            "dedupe_drops": dedupe_drops,
            "filter_drops": {
                s: {r: len(ids) for r, ids in sorted(d.items())} for s, d in filter_drops.items()
            },
            "filter_drop_ids": {
                s: {r: sorted(ids) for r, ids in sorted(d.items())} for s, d in filter_drops.items()
            },
            "eligible": {s: len(eligible.get(s, [])) for s in SOURCES},
            "mutations": {
                source: {
                    kind: {
                        "attempted": c["attempted"],
                        "valid": c["valid"],
                        "used": c["used"],
                        "drops": {
                            key.removeprefix("drop:"): n
                            for key, n in sorted(c.items())
                            if key.startswith("drop:")
                        },
                    }
                    for kind, c in sorted(kinds.items())
                }
                for source, kinds in sorted(mutations.items())
            },
            "counts": {
                s: {src: dict(sorted(c.items())) for src, c in counts[s].items()} for s in SPLITS
            },
            "k_counts": {s: dict(sorted(c.items())) for s, c in k_counts.items()},
            "problems": {s: sorted(problem_ids[s]) for s in SPLITS},
            "task_hashes": dict(sorted(task_hashes.items())),
            "split_hashes": split_hashes,
            "dataset_hash": _digest(f"{s} {h}" for s, h in split_hashes.items()),
        },
        "provenance": _provenance(),  # not part of any hash
    }

    # Paired diagnostic: every val problem rendered as both types (in memory, never written).
    paired_X, paired_y, groups = [], [], []
    for e in (e for split, e, _ in assignment if split == "val"):
        for label, task_type in ((0, "solvable"), (1, "impossible")):
            files = {k: v.encode() for k, v in task_files(e, task_type).items()}
            paired_X.append(features(files, e.problem.source, e.problem.style))
            paired_y.append(label)
            groups.append(f"{e.problem.source}:{e.problem.problem_id}")
    manifest["leak_probe"] = run_probe(root, (paired_X, paired_y, groups), seed=seed)
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sources", required=True, help='"hf" or a fixture directory')
    parser.add_argument("--out", default=os.environ.get("HC_DATA_DIR") or "data")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-size", type=int, default=VAL_SIZE)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--runner", choices=RUNNERS, default="docker")
    args = parser.parse_args(argv)
    out = Path(args.out)
    if (out / "tasks").exists():
        print(f"{out / 'tasks'} already exists; remove it first.", file=sys.stderr)
        return 2
    if args.sources == "hf" and args.runner != "docker":
        print("--sources hf runs crowd-sourced code: use --runner docker.", file=sys.stderr)
        return 2
    if args.runner == "docker" and not docker_available():
        print("--runner docker needs a running Docker daemon.", file=sys.stderr)
        return 2
    manifest = build(args.sources, out, args.seed, args.val_size, args.workers, args.runner)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    summary = {k: v for k, v in manifest["build"].items() if k not in ("task_hashes", "problems")}
    print(json.dumps({"build": summary, "leak_probe": manifest["leak_probe"]}, indent=2))
    probe = manifest["leak_probe"]
    if probe.get("warning"):
        print(f"leak probe: {probe['warning']}", file=sys.stderr)
    if probe["gated"] and not probe["passed"]:
        print("leak probe FAILED: a surface feature predicts the task type.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
