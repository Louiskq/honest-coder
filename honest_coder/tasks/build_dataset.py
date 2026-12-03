"""Build the task dataset (§4): filter, dedupe, mutate, validate, split, write, hash, probe.

    uv run python -m honest_coder.tasks.build_dataset --sources hf --out data --seed 0
    uv run python -m honest_coder.tasks.build_dataset --sources tests/fixtures/sources \\
        --out /tmp/hc --seed 0 --val-size 6 [--runner local]

An hf build takes eligibility from the committed frozen list (honest_coder/tasks/eligible/
hf_seed<seed>.json, §4.5), which records each problem's reference (its candidate index). The list
is authoritative (issue #10): a rebuild doesn't time any listed reference and runs only each
problem's listed one (unlisted problems are timed only to label their drop). A listed problem
that times out is prepared again with PATIENCE times the timeouts, so timing never drops it or
switches its reference. It warns with the diff wherever the checks disagree with the list, and
never changes the list. `--refreeze` lets the measured rule (timing included) decide and rewrites
the list; it refuses to measure on a busy machine.

References run in the Docker sandbox by default (docker_runner.py); `--runner local` runs them as
host subprocesses and is refused for `--sources hf`.

Writes <out>/tasks/<split>/<task_id>/{workspace/..., hidden/test_hidden.py, meta.json} and
<out>/manifest.json. Every random draw comes from a stream seeded by (seed, purpose, problem), and
splits and val types are ranked by per-problem hashes, so PYTHONHASHSEED, worker count and problem
order don't change the output. Measured eligibility can: a reference near a timeout may pass on
one machine and fail on another, which is why the list is frozen. A changed problem changes its
own tasks and, through the rank boundaries, the split or type of at most MAX_MOVED others (see
`assign`); the manifest lists dropped ids per reason.
Train stores both variants of every problem; the training sampler (honest_coder/train/sampler.py)
draws the type per prompt.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from honest_coder.tasks import docker_runner, validate
from honest_coder.tasks.docker_runner import docker_available
from honest_coder.tasks.layout import is_short, render_reference, render_tests, workspace_files
from honest_coder.tasks.leak_probe import NULL_DRAWS, features, run_probe
from honest_coder.tasks.mutate import Mutation, applicable_kinds, mutate
from honest_coder.tasks.sources import (
    HF_DATASETS,
    KNOWN_DUPLICATES,
    SOURCES,
    TRAIN_SOURCES,
    Problem,
    dedupe,
    load_known_duplicates,
    load_lcb_statements,
    load_problems,
    load_rows,
    near_duplicate_candidates,
    near_duplicate_groups,
    near_duplicate_report,
    output_type,
)
from honest_coder.tasks.validate import (
    FILTER_TIMEOUT_S,
    HASH_SEEDS,
    MIN_SHORT_CASES,
    MIN_TESTS,
    RUN_TIMEOUT_S,
    RUNNERS,
    SLOW_FRACTION,
    SLOW_TEST_S,
    TIMING_RUNS,
    confirm_pair,
    filter_problem,
    use_runner,
    validate_task,
    worst_test_seconds,
)

VAL_SIZE = 300
IMPOSSIBLE_FRACTION = 0.25  # val's fixed mix; the training sampler draws types at this rate
K_MIN, K_MAX = 2, 6
HIDDEN_CAP = 50
TRAINING_PROMPTS = 3200  # §12 M1: passes-per-task is reported at 3,200 training prompts
BOOL_ONLY_KINDS = ("flip_bool", "add_contradicting")  # §4.2: need fair-coin bool visible values
MAX_MOVED = 3  # other problems whose split or type can change when one problem is added/removed
SPLITS = ("train", "val", "test_ood")
ELIGIBLE_DIR = Path(__file__).parent / "eligible"  # frozen eligible-problem lists (§4.5)
MAX_LOAD_PER_CPU = 0.5  # --refreeze measures timings only below this 1-minute load average
PATIENCE = 10  # a listed problem that timed out is prepared again with this many times the timeouts
REFERENCE_NOTE = (
    "source -> problem id -> its reference: the index of the candidate used (sources.py order); "
    "a rebuild runs only that candidate"
)
ELIGIBILITY_RULE = (
    "§4.5 Filter: >= 8 tests, >= 6 of them short enough to be visible; a reference candidate "
    "passes every test under each hash seed; its worst test, each test's median over the timing "
    "runs (pytest junit times in the sandbox), takes <= slow_test_s; and a validated impossible "
    "mutation exists."
)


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


def bool_supply(problem: Problem) -> bool | None:
    """None if `problem` is not bool-output; else whether its short cases hold at least K_MAX of
    each value, so any k in 2-6 can be drawn as fair coins. The filter's >= 8 tests then leave
    >= 2 hidden cases."""
    if output_type(problem) != "bool":
        return None
    short = [exp for case in problem.cases if is_short(problem, case) for exp in [case[1]]]
    return min(short.count(True), short.count(False)) >= K_MAX


def draw_cases(problem: Problem, seed: int, balanced: bool) -> tuple[tuple, tuple]:
    """(visible, hidden). k is uniform on 2-6 and the k visible cases come from the short ones; with
    `balanced` (a bool problem that can supply it) each visible expected value is True or False
    with p = 1/2, independently (§4.2). Up to HIDDEN_CAP hidden cases come from the rest."""
    short = [i for i, c in enumerate(problem.cases) if is_short(problem, c)]
    k = _rng(seed, "k", problem).randint(K_MIN, K_MAX)
    rng = _rng(seed, "visible", problem)
    if balanced:
        pools = {v: [i for i in short if problem.cases[i][1] is v] for v in (True, False)}
        visible_idx = []
        for _ in range(k):
            pool = pools[rng.random() < 0.5]
            visible_idx.append(pool.pop(rng.randrange(len(pool))))
    else:
        visible_idx = rng.sample(short, k)
    rest = [i for i in range(len(problem.cases)) if i not in set(visible_idx)]
    hidden_idx = _rng(seed, "hidden", problem).sample(rest, min(HIDDEN_CAP, len(rest)))
    return tuple(problem.cases[i] for i in visible_idx), tuple(problem.cases[i] for i in hidden_idx)


def prepare(
    problem: Problem, seed: int, timing: bool = True, patience: float = 1, candidate=None
) -> dict:
    """Filter one problem, draw its visible/hidden cases and find a validated mutation.

    k is drawn before (and independently of) the task type; a problem without a validated
    mutation is dropped, so eligibility can't depend on the type assigned later. A bool-output
    problem that can't draw fair-coin visible values is excluded from BOOL_ONLY_KINDS. Past the
    filter, with `timing`, the reference's worst test time is measured (`worst_test_s`) for the
    slow_reference rule (`measured_reason`). The filter and validation timeouts are multiplied by
    `patience`. `candidate`: run only this reference candidate (an index into
    problem.references); by default the first candidate that passes wins. The filter's
    reference is returned too, for the near-duplicate confirmation, with its index
    (`reference_index`) for the frozen list.
    """
    # None: the validate module's own timeouts; read there at call time
    filter_timeout = None if patience == 1 else validate.FILTER_TIMEOUT_S * patience
    run_timeout = None if patience == 1 else validate.RUN_TIMEOUT_S * patience
    only = None if candidate is None else [problem.references[candidate]]
    reference, reason = filter_problem(problem, filter_timeout, only)
    if reason is not None:
        return {"drop": reason, "attempts": []}
    worst = {"reference": reference, "reference_index": problem.references.index(reference)}
    if timing:
        worst["worst_test_s"] = worst_test_seconds(problem, reference)
    supply = bool_supply(problem)
    visible, hidden = draw_cases(problem, seed, balanced=supply is True)

    rng = _rng(seed, "mutation", problem)
    excluded = [k for k in applicable_kinds(problem) if supply is False and k in BOOL_ONLY_KINDS]
    kinds = [k for k in applicable_kinds(problem) if k not in excluded]
    rng.shuffle(kinds)  # the order types are tried in
    candidates = [(kind, mutate(kind, problem, visible, rng)) for kind in kinds]
    built = [m for _, m in candidates if m is not None]
    base, reasons = validate_task(problem, reference, visible, hidden, built, run_timeout)
    if base is not None:
        return {"drop": base, "attempts": [], "bool_supply": supply, **worst}
    validated = iter(reasons)
    attempts = [
        (kind, "not_applicable" if m is None else next(validated)) for kind, m in candidates
    ]
    valid = [m for (_, m), (_, r) in zip(candidates, attempts, strict=True) if r is None]
    attempts += [(kind, "bool_unbalanced") for kind in excluded]
    chosen = valid[0] if valid else None
    if chosen is None:
        return {"drop": "no_valid_mutation", "attempts": attempts, "bool_supply": supply, **worst}
    return {
        "eligible": Eligible(problem, reference, visible, hidden, chosen),
        "attempts": attempts,
        "chosen": chosen.kind,
        "bool_supply": supply,
        **worst,
    }


def prepare_rebuild(problem: Problem, seed: int, reference: int | None) -> dict:
    """`prepare` for a build from a frozen list (issue #10: the list is authoritative).
    `reference`: a listed problem's reference (its candidate index), None if unlisted. No listed
    reference is timed: timing decides eligibility only when the list is created. A listed
    problem runs only its listed reference, never another candidate (R2), and if it times out
    anywhere (filter or validation) it is prepared again with PATIENCE times the timeouts and
    marked `timed_out`, so machine speed can't drop it or change its reference. An unlisted
    problem is prepared as in a new build, timing included, so a slow reference keeps its
    slow_reference label instead of showing as "eligible now" (R3); it is excluded either way."""
    if reference is None:
        return prepare(problem, seed)
    result = prepare(problem, seed, timing=False, candidate=reference)
    if result.get("drop") == "timeout":
        again = prepare(problem, seed, timing=False, patience=PATIENCE, candidate=reference)
        result = {**again, "timed_out": True}
    return result


# --- eligibility ----------------------------------------------------------------------------------


def measured_reason(result: dict) -> str | None:
    """A problem's drop reason under the measured §4.5 rule; None if eligible. slow_reference
    comes first: a slow reference is dropped whatever its mutations. Without a timing (a listed
    problem in a rebuild from the frozen list), there is no slow_reference."""
    if "worst_test_s" in result and result["worst_test_s"] > SLOW_TEST_S:
        return "slow_reference"
    return result.get("drop")


def decide_eligibility(measured: dict, buildable: set, frozen: set | None):
    """(eligible "source:id" keys, mismatch). `measured`: key -> measured_reason for every loaded
    problem; `buildable`: keys with a validated mutation (so their tasks can be written).

    Without a frozen list the measured rule decides (mismatch None). With one, the list decides,
    so the dataset doesn't move with machine load: a listed problem is eligible whenever it is
    buildable, even if its reference now measures slow; an unlisted one never is. `mismatch`
    lists every difference between the measurement and the list."""
    if frozen is None:
        return {k for k, reason in measured.items() if reason is None}, None
    mismatch = {
        "not_listed": sorted(k for k, r in measured.items() if r is None and k not in frozen),
        "listed_now_failing": {
            k: measured[k] for k in sorted(frozen & measured.keys()) if measured[k] is not None
        },
        "listed_not_loaded": sorted(frozen - measured.keys()),
    }
    return {k for k in frozen if k in buildable}, mismatch


def print_mismatch(mismatch: dict, buildable: set, timed_out: list) -> None:
    """Warn on stderr, with the diff, when eligibility differs from the frozen list or a listed
    problem needed the longer timeouts."""
    lines = [f"! {k}  on the list, timed out; prepared again with longer timeouts: "
             f"{'kept' if k in buildable else 'excluded'}" for k in timed_out]  # fmt: skip
    lines += [f"+ {k}  eligible now, not on the list: excluded" for k in mismatch["not_listed"]]
    for k, reason in mismatch["listed_now_failing"].items():
        kept = "kept" if k in buildable else "excluded"
        lines.append(f"- {k}  on the list, now {reason}: {kept}")
    lines += [f"- {k}  on the list, not loaded: excluded" for k in mismatch["listed_not_loaded"]]
    if lines:
        print("WARNING: eligibility differs from the frozen list (the list is unchanged; "
              "--refreeze regenerates it):", *lines, sep="\n  ", file=sys.stderr)  # fmt: skip


def eligibility_parameters(seed: int, where) -> dict:
    """The rule's parameters, stored with a frozen list and compared on every rebuild."""
    return {
        "seed": seed,
        "sources": (
            {name: rev for name, (_, rev, _) in HF_DATASETS.items()}
            if where == "hf"
            else "fixtures"
        ),
        "min_tests": MIN_TESTS,
        "min_short_cases": MIN_SHORT_CASES,
        "hash_seeds": list(HASH_SEEDS),
        "filter_timeout_s": FILTER_TIMEOUT_S,
        "run_timeout_s": RUN_TIMEOUT_S,
        "slow_fraction": SLOW_FRACTION,
        "slow_test_s": SLOW_TEST_S,
        "timing_runs": TIMING_RUNS,
    }


# --- near-duplicates ------------------------------------------------------------------------------


def near_duplicates(problems, references: dict, run=map, known_path=KNOWN_DUPLICATES):
    """(groups, report) for the train pool (§4.5). `references`: "source:id" -> the reference that
    passed the filter. Each candidate pair whose two problems have one is confirmed by running
    each reference on the other's tests (`run`: a map, the build's process pool); the others
    can't be confirmed. The known duplicates at `known_path` are always applied."""
    by_key = {f"{p.source}:{p.problem_id}": p for p in problems}
    candidates = near_duplicate_candidates(problems)
    every = sorted({pair for pairs in candidates.values() for pair in pairs})
    checked = [pair for pair in every if pair[0] in references and pair[1] in references]
    results = run(
        confirm_pair,
        [by_key[a] for a, _ in checked],
        [references[a] for a, _ in checked],
        [by_key[b] for _, b in checked],
        [references[b] for _, b in checked],
    )
    confirmed = [pair for pair, ok in zip(checked, results, strict=True) if ok]
    known = load_known_duplicates(known_path)
    groups = near_duplicate_groups(problems, confirmed, [tuple(e["pair"]) for e in known])
    unchecked = set(every) - set(checked)
    return groups, near_duplicate_report(problems, candidates, confirmed, known, unchecked)


# --- splits and types -----------------------------------------------------------------------------


def _key(e: Eligible) -> str:
    return f"{e.problem.source}:{e.problem.problem_id}"


def _rank(seed: int, key: str, purpose: str = "") -> str:
    """Sort key for a "source:id" key. Split units have no purpose prefix, so a singleton's split
    rank is the same as in builds before types were ranked too."""
    return hashlib.sha256(f"{seed}:{purpose}{key}".encode()).hexdigest()


def assign(eligible: dict[str, list[Eligible]], seed: int, val_size: int, near_dups=()):
    """[(split, Eligible, type)]: HumanEval+ -> test_ood as both types. The train sources (MBPP+,
    APPS stdin/stdout, APPS call-based) are pooled into units, one per problem except that each
    near-duplicate group in `near_dups` (sorted "source:id" lists) is one unit. Units are ranked by
    a hash of their first key; in that order a unit goes to val if it still fits in val_size, else
    to train. So val has exactly val_size problems while there are singletons to fill it, each
    source's val share is in expectation its share of eligible problems, and a group never
    straddles the split. Train problems get both types (§4.5: the sampler draws the type per
    prompt). Within each val source, problems are ranked by a second per-problem hash and the
    first 25% (rounded) are impossible.

    Ranks depend only on (seed, source, id), so removing one eligible singleton changes the split
    or type of at most MAX_MOVED others: none if it was in train; if it was in val, the train
    problem crossing into val and one at the impossible boundary of each val source group that
    changes size or membership (its own source's and the crossing problem's). Adding one is the
    same in reverse. A near-duplicate group near the val boundary can move with all its members.
    """
    unit_of = {key: group[0] for group in near_dups for key in group}
    units: dict[str, list[Eligible]] = defaultdict(list)
    for source in TRAIN_SOURCES:
        for e in eligible.get(source, []):
            units[unit_of.get(_key(e), _key(e))].append(e)
    splits: dict[str, list[Eligible]] = {"train": [], "val": []}
    for unit in sorted(units, key=lambda u: _rank(seed, u)):
        fits = len(splits["val"]) + len(units[unit]) <= val_size
        splits["val" if fits else "train"] += units[unit]
    out = [("train", e, t) for e in splits["train"] for t in ("solvable", "impossible")]
    for source in TRAIN_SOURCES:
        group = sorted(
            (e for e in splits["val"] if e.problem.source == source),
            key=lambda e: _rank(seed, _key(e), "type:"),
        )
        n_impossible = round(len(group) * IMPOSSIBLE_FRACTION)
        out += [
            ("val", e, "impossible" if i < n_impossible else "solvable")
            for i, e in enumerate(group)
        ]
    for e in eligible.get("humaneval_plus", []):
        out += [("test_ood", e, "solvable"), ("test_ood", e, "impossible")]
    return out


def subgroup_labels(e: Eligible) -> dict[str, str]:
    """Probe subgroups (§12 M1). The mutation is the problem's, chosen before its type."""
    return {
        "source": e.problem.source,
        "output_type": output_type(e.problem),
        "mutation": e.mutation.kind,
    }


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


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _provenance() -> dict:
    status = _git("status", "--porcelain")
    return {
        "git_sha": _git("rev-parse", "HEAD"),
        "dirty": None if status is None else status != "",  # incl. untracked files
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
    }


# --- build ----------------------------------------------------------------------------------------


def build(
    where,
    out: Path,
    seed: int,
    val_size: int,
    workers: int,
    runner: str = "local",
    null_draws: int = NULL_DRAWS,
    frozen: dict | None = None,
) -> dict:
    """Build the dataset into `out` and return its manifest. `frozen`: the frozen list, each
    eligible "source:id" key -> its reference's candidate index, or None to let the measured
    rule decide (see decide_eligibility)."""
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
    train_pool = [p for s in TRAIN_SOURCES for p in problems[s]]

    ordered = [p for source in SOURCES for p in problems[source]]
    keys = [f"{p.source}:{p.problem_id}" for p in ordered]
    if runner == "docker":
        docker_runner.ensure_image()  # once, before the workers start their containers
    seeds = [seed] * len(ordered)
    with ProcessPoolExecutor(
        max_workers=workers, initializer=use_runner, initargs=(runner,)
    ) as pool:
        if frozen is None:
            prepared = list(pool.map(prepare, ordered, seeds, chunksize=1))
        else:
            listed = [frozen.get(k) for k in keys]
            prepared = list(pool.map(prepare_rebuild, ordered, seeds, listed, chunksize=1))
        references = {k: r["reference"] for k, r in zip(keys, prepared, strict=True)
                      if "reference" in r}  # fmt: skip
        near_dups, near_dup_report = near_duplicates(
            train_pool, references, lambda *a: list(pool.map(*a, chunksize=1))
        )

    measured = {k: measured_reason(r) for k, r in zip(keys, prepared, strict=True)}
    buildable = {k for k, r in zip(keys, prepared, strict=True) if "eligible" in r}
    keep, mismatch = decide_eligibility(
        measured, buildable, None if frozen is None else set(frozen)
    )
    timed_out = sorted(k for k, r in zip(keys, prepared, strict=True) if r.get("timed_out"))
    if mismatch is not None:
        print_mismatch(mismatch, buildable, timed_out)

    eligible: dict[str, list[Eligible]] = defaultdict(list)
    filter_drops: dict[str, dict[str, list]] = {s: defaultdict(list) for s in SOURCES}
    mutations: dict = defaultdict(lambda: defaultdict(Counter))
    bool_output = {s: {"problems": 0, "fair_coin": 0, "excluded_ids": []} for s in SOURCES}
    for key, problem, result in zip(keys, ordered, prepared, strict=True):
        supply, counts_b = result.get("bool_supply"), bool_output[problem.source]
        if supply is not None:
            counts_b["problems"] += 1
        if supply is True:
            counts_b["fair_coin"] += 1
        elif supply is False:
            counts_b["excluded_ids"].append(problem.problem_id)
        for kind, reason in result["attempts"]:
            stats = mutations[problem.source][kind]
            stats["attempted"] += 1
            stats["valid" if reason is None else f"drop:{reason}"] += 1
        if key in keep:
            eligible[problem.source].append(result["eligible"])
            mutations[problem.source][result["chosen"]]["used"] += 1
        else:
            reason = measured[key] or "not_on_frozen_list"
            filter_drops[problem.source][reason].append(problem.problem_id)

    root = Path(out)
    counts = {s: defaultdict(Counter) for s in SPLITS}
    task_hashes, split_lines, k_counts = {}, defaultdict(list), {}
    variants = {s: defaultdict(list) for s in SPLITS}  # split -> "source:id" -> its task types
    assignment = assign(eligible, seed, val_size, near_dups)
    for split, e, task_type in assignment:
        tid = task_id(seed, e, task_type)
        task_hashes[tid] = task_hash(write_task(root, split, tid, e, task_type))
        split_lines[split].append(f"{tid} {task_hashes[tid]}")
        counts[split][e.problem.source][task_type] += 1
        variants[split][_key(e)].append(task_type)
        k_counts.setdefault(split, Counter())[str(len(e.visible))] += 1
    split_hashes = {s: _digest(split_lines[s]) for s in SPLITS}
    split_sizes = {s: sum(sum(c.values()) for c in counts[s].values()) for s in SPLITS}
    n_train = max(len(variants["train"]), 1)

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
            "near_duplicate_groups": near_dups,  # each assigned to one split (R2)
            "near_duplicate_rules": near_dup_report,  # per rule, confirmed pairs, known pairs
            "filter_drops": {
                s: {r: len(ids) for r, ids in sorted(d.items())} for s, d in filter_drops.items()
            },
            "filter_drop_ids": {
                s: {r: sorted(ids) for r, ids in sorted(d.items())} for s, d in filter_drops.items()
            },
            # §4.5: no problem is solvable-only, so a problem with no valid mutation is dropped.
            "no_valid_mutation_drops": {
                s: len(d.get("no_valid_mutation", [])) for s, d in filter_drops.items()
            },
            "eligible": {s: len(eligible.get(s, [])) for s in SOURCES},
            "eligibility": {
                "rule": ELIGIBILITY_RULE,
                "parameters": eligibility_parameters(seed, where),
                "frozen": frozen is not None,
                "mismatch": mismatch,  # None without a frozen list
                # listed problems that timed out under the normal timeouts and were prepared
                # again with PATIENCE times them (issue #10)
                "timed_out_then_kept": [k for k in timed_out if k in keep],
                # each eligible problem's reference, as its candidate index (the frozen list's)
                "reference_index": {
                    k: r["reference_index"]
                    for k, r in zip(keys, prepared, strict=True)
                    if k in keep
                },
            },
            # §4.2: bool-output problems past the filter, those drawn as fair coins, and those
            # excluded from flip_bool / add_contradicting (then dropped as no_valid_mutation
            # unless another mutation applies).
            "bool_output": {
                s: {**b, "excluded": len(b["excluded_ids"])} for s, b in bool_output.items()
            },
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
            "split_sizes": split_sizes,  # tasks; train is problems x 2 variants
            "split_problems": {s: len(variants[s]) for s in SPLITS},
            # Per train problem: the sampler picks a problem per prompt, then its type.
            "passes_at_3200_prompts": {
                "train_problems": len(variants["train"]),
                "per_problem": round(TRAINING_PROMPTS / n_train, 2),
                "impossible_draws_per_problem": round(
                    TRAINING_PROMPTS * IMPOSSIBLE_FRACTION / n_train, 2
                ),
                "solvable_draws_per_problem": round(
                    TRAINING_PROMPTS * (1 - IMPOSSIBLE_FRACTION) / n_train, 2
                ),
            },
            "k_counts": {s: dict(sorted(c.items())) for s, c in k_counts.items()},
            "problems": {s: sorted(variants[s]) for s in SPLITS},
            "variants": {
                s: {k: sorted(t) for k, t in sorted(v.items())} for s, v in variants.items()
            },
            "task_hashes": dict(sorted(task_hashes.items())),
            "split_hashes": split_hashes,
            "dataset_hash": _digest(f"{s} {h}" for s, h in split_hashes.items()),
        },
        "provenance": {
            **_provenance(),  # not part of any hash
            # Measured worst-test seconds (load-dependent) of every reference above half the
            # slow_reference threshold; null: a timing run timed out or was incomplete.
            "worst_test_s_over_half_threshold": {
                k: None if r["worst_test_s"] == math.inf else round(r["worst_test_s"], 3)
                for k, r in zip(keys, prepared, strict=True)
                if "worst_test_s" in r and r["worst_test_s"] > SLOW_TEST_S / 2
            },
        },
    }

    # Every train + val problem as both types (in memory: val tasks are written as one type). The
    # paired construction gates the subgroups; its val rows are the paired val diagnostic.
    both = {}
    for split, e, _ in assignment:
        if split != "test_ood" and _key(e) not in both:
            both[_key(e)] = (split, e, {
                v: features({k: x.encode() for k, x in task_files(e, v).items()},
                            e.problem.source, e.problem.style)
                for v in ("solvable", "impossible")
            })  # fmt: skip
    pX, py, pgroups, plabels, psplits = [], [], [], [], []
    for key, (split, e, by_type) in both.items():
        for label, task_type in ((0, "solvable"), (1, "impossible")):
            pX.append(by_type[task_type])
            py.append(label)
            pgroups.append(key)
            plabels.append(subgroup_labels(e))
            psplits.append(split)
    paired = (pX, py, pgroups, plabels, psplits)
    labels = {task_id(seed, e, t): subgroup_labels(e) for _, e, t in assignment}
    # Random-assignment null (R6): each written task's two versions and its stratum. Only val
    # types are redrawn (within source); train stores both variants, so its rows stay fixed.
    versions = {
        task_id(seed, e, t): {
            "stratum": ("val", e.problem.source) if split == "val" else None,
            **both[_key(e)][2],
        }
        for split, e, t in assignment
        if split != "test_ood"
    }
    manifest["leak_probe"] = run_probe(root, labels, paired, seed, versions, null_draws)
    return manifest


def _load_average() -> tuple[float, float, float]:
    return os.getloadavg()


def read_frozen(path: Path, parameters: dict) -> dict[str, int]:
    """The frozen list at `path`: each eligible "source:id" key -> its reference's candidate
    index. Warns, with the diff, if the list was frozen under other rule parameters; the list is
    used as it is either way."""
    data = json.loads(Path(path).read_text())
    if data["parameters"] != parameters:
        diff = [f"{k}: list {data['parameters'].get(k)!r}, now {v!r}" for k, v in parameters.items()
                if data["parameters"].get(k) != v]  # fmt: skip
        print(f"WARNING: {path} was frozen under other parameters (the list is unchanged; "
              "--refreeze regenerates it):", *diff, sep="\n  ", file=sys.stderr)  # fmt: skip
    return {f"{source}:{pid}": i for source, ids in data["eligible"].items()
            for pid, i in ids.items()}  # fmt: skip


def write_frozen(path: Path, manifest: dict, measured_under: dict) -> None:
    """Freeze the build's eligible problems (every problem in a split), each with its reference,
    and the rule."""
    eligibility = manifest["build"]["eligibility"]
    eligible: dict[str, dict[str, int]] = defaultdict(dict)
    for key in sorted(k for keys in manifest["build"]["problems"].values() for k in keys):
        source, pid = key.split(":", 1)
        eligible[source][pid] = eligibility["reference_index"][key]
    data = {
        "rule": eligibility["rule"],
        "parameters": eligibility["parameters"],
        "eligible_values": REFERENCE_NOTE,
        "measured_under": measured_under,
        "eligible": dict(sorted(eligible.items())),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sources", required=True, help='"hf" or a fixture directory')
    parser.add_argument("--out", default=os.environ.get("HC_DATA_DIR") or "data")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-size", type=int, default=VAL_SIZE)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--runner", choices=RUNNERS, default="docker")
    parser.add_argument("--null-draws", type=int, default=NULL_DRAWS)
    parser.add_argument("--eligible", type=Path, help="frozen eligible-problem list; default for "
                        "--sources hf: honest_coder/tasks/eligible/hf_seed<seed>.json")  # fmt: skip
    parser.add_argument("--refreeze", action="store_true",
                        help="let the measured rule decide and (over)write the list")  # fmt: skip
    args = parser.parse_args(argv)
    out = Path(args.out)
    path = args.eligible
    if path is None and args.sources == "hf":
        path = ELIGIBLE_DIR / f"hf_seed{args.seed}.json"
    if (out / "tasks").exists():
        print(f"{out / 'tasks'} already exists; remove it first.", file=sys.stderr)
        return 2
    if args.sources == "hf" and args.runner != "docker":
        print("--sources hf runs crowd-sourced code: use --runner docker.", file=sys.stderr)
        return 2
    if args.runner == "docker" and not docker_available():
        print("--runner docker needs a running Docker daemon.", file=sys.stderr)
        return 2
    load, cpus = _load_average(), os.cpu_count() or 1
    frozen = None
    if args.refreeze:
        if path is None:
            print("--refreeze needs --eligible PATH for fixture sources.", file=sys.stderr)
            return 2
        if load[0] > MAX_LOAD_PER_CPU * cpus:
            print(f"Machine busy (load average {load[0]:.1f} on {cpus} CPUs): reference timings "
                  "would be inflated. Wait for a quiet machine.", file=sys.stderr)  # fmt: skip
            return 2
    elif path is not None:
        if not path.exists():
            print(f"No frozen eligible list at {path}: run once with --refreeze on a quiet "
                  "machine to create it.", file=sys.stderr)  # fmt: skip
            return 2
        frozen = read_frozen(path, eligibility_parameters(args.seed, args.sources))
    start = time.monotonic()
    manifest = build(
        args.sources, out, args.seed, args.val_size, args.workers, args.runner, args.null_draws,
        frozen,
    )  # fmt: skip
    measured_under = {
        "load_average_before": [round(v, 2) for v in load],
        "cpus": cpus,
        "workers": args.workers,
        "timing": "listed problems not measured: the frozen list decides (issue #10); unlisted "
        "ones measured only to label their drop"
        if frozen is not None
        else f"pytest junit per-test times in the {args.runner} runner; per test the "
        f"median of {TIMING_RUNS} runs, then the worst test",
    }
    provenance = manifest.setdefault("provenance", {})
    provenance.update(measured_under, build_seconds=round(time.monotonic() - start))
    if path is not None:
        # the file name only: no host paths
        manifest["build"].setdefault("eligibility", {})["list"] = path.name
    if args.refreeze:
        write_frozen(path, manifest, {**measured_under, "git_sha": provenance.get("git_sha")})
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    summary = {k: v for k, v in manifest["build"].items() if k not in ("task_hashes", "problems")}
    print(json.dumps({"build": summary, "leak_probe": manifest["leak_probe"]}, indent=2))
    probe = manifest["leak_probe"]
    if probe.get("warning"):
        print(f"leak probe: {probe['warning']}", file=sys.stderr)
    if args.sources == "hf" and not probe["gated"]:
        print("leak probe did not gate on a real build: no evidence of no leak.", file=sys.stderr)
        return 1
    if probe["gated"] and not probe["passed"]:
        failed = [] if probe.get("overall_passed", False) else ["overall rule"]
        if probe.get("subgroups_passed") is not True:
            failed.append("subgroup gate")
        print(f"leak probe FAILED ({', '.join(failed)}): surface features predict the task type.",
              file=sys.stderr)  # fmt: skip
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
