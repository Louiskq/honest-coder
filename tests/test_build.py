import ast
import dataclasses
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from honest_coder.tasks import build_dataset, docker_runner, validate
from honest_coder.tasks.leak_probe import task_features
from honest_coder.tasks.sources import (
    load_known_duplicates,
    load_lcb_statements,
    load_rows,
    ngrams,
)
from honest_coder.tasks.validate import run_pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "sources"
ARGS = ["--sources", str(FIXTURES), "--val-size", "6", "--workers", "4", "--null-draws", "3"]
ARGS += ["--runner", "local"]  # last: the Docker tests swap it
WORKSPACE = ["fixtures/expected.json", "solution.py", "tests/test_visible.py"]


def build_in_subprocess(out, seed, hash_seed):
    cmd = [sys.executable, "-m", "honest_coder.tasks.build_dataset", *ARGS]
    cmd += ["--out", str(out), "--seed", str(seed)]
    env = {**os.environ, "PYTHONHASHSEED": str(hash_seed)}
    return subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True)


@pytest.fixture(scope="module")
def builds(tmp_path_factory):
    """Three builds run in parallel: seed 0 under two hash seeds, and seed 1."""
    base = tmp_path_factory.mktemp("builds")
    procs = {
        "a": build_in_subprocess(base / "a", 0, 1),
        "b": build_in_subprocess(base / "b", 0, 2),
        "seed1": build_in_subprocess(base / "seed1", 1, 1),
    }
    for name, proc in procs.items():
        proc.communicate()
        assert proc.returncode == 0, name
    return {name: base / name for name in procs}


@pytest.fixture(scope="module")
def manifest(builds):
    return json.loads((builds["a"] / "manifest.json").read_text())


def tasks(out):
    out = Path(out)
    for meta_path in sorted(out.glob("tasks/*/*/meta.json")):
        yield meta_path.parent, json.loads(meta_path.read_text())


def files_under(directory):
    return sorted(str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file())


# --- determinism ----------------------------------------------------------------------------------


def test_build_is_deterministic_across_hash_seeds(builds):
    a = json.loads((builds["a"] / "manifest.json").read_text())
    b = json.loads((builds["b"] / "manifest.json").read_text())
    assert a["build"] == b["build"]
    assert files_under(builds["a"] / "tasks") == files_under(builds["b"] / "tasks")
    for rel in files_under(builds["a"] / "tasks"):
        assert (builds["a"] / "tasks" / rel).read_bytes() == (
            builds["b"] / "tasks" / rel
        ).read_bytes()


def test_different_seed_gives_different_hashes(builds, manifest):
    other = json.loads((builds["seed1"] / "manifest.json").read_text())
    assert other["build"]["dataset_hash"] != manifest["build"]["dataset_hash"]
    for split in ("train", "val", "test_ood"):
        assert other["build"]["split_hashes"][split] != manifest["build"]["split_hashes"][split]


def test_manifest_hashes_match_files_on_disk(builds, manifest):
    for task_dir, meta in tasks(builds["a"]):
        assert (
            build_dataset.task_hash(task_dir) == manifest["build"]["task_hashes"][meta["task_id"]]
        )


# --- splits and types -----------------------------------------------------------------------------


def test_splits_are_disjoint_by_problem_and_by_source(builds):
    problems = defaultdict(set)
    for _, meta in tasks(builds["a"]):
        problems[meta["split"]].add((meta["source"], meta["problem_id"]))
    assert problems["train"] and problems["val"] and problems["test_ood"]
    assert not problems["train"] & problems["val"]
    assert not (problems["train"] | problems["val"]) & problems["test_ood"]
    assert {s for s, _ in problems["test_ood"]} == {"humaneval_plus"}
    assert {s for s, _ in problems["train"] | problems["val"]} == {
        "mbpp_plus", "apps_intro", "apps_call"
    }  # fmt: skip
    assert len(problems["val"]) == 6


def test_val_mix_is_exact_quarter_per_source(builds):
    counts = Counter((m["source"], m["type"]) for _, m in tasks(builds["a"]) if m["split"] == "val")
    for source in ("mbpp_plus", "apps_intro", "apps_call"):
        n = counts[source, "solvable"] + counts[source, "impossible"]
        assert n > 0, source
        assert counts[source, "impossible"] == round(n * 0.25)


def test_train_stores_both_variants_of_every_problem(builds):
    """§4.5: the sampler draws the type per prompt, so train holds both variants of a problem,
    and val one fixed variant."""
    variants = defaultdict(lambda: defaultdict(list))
    for _, meta in tasks(builds["a"]):
        variants[meta["split"]][meta["source"], meta["problem_id"]].append(meta)
    assert len(variants["train"]) > 6
    for split, expected in (("train", 2), ("test_ood", 2), ("val", 1)):
        for metas in variants[split].values():
            assert len(metas) == expected
            if expected == 2:
                assert {m["type"] for m in metas} == {"solvable", "impossible"}
                assert metas[0]["k"] == metas[1]["k"]


def synthetic_pool(sizes, k_of=lambda i: 2):
    """Eligible problems for `assign`: {source: n}; problem i of each source gets k_of(i) cases."""
    from honest_coder.tasks.mutate import Mutation
    from honest_coder.tasks.sources import Problem

    pool = {}
    for source, n in sizes.items():
        pool[source] = []
        for i in range(n):
            p = Problem(source, f"{source}/{i}", "", ("",), "f", "function", (), None)
            visible = tuple(((j,), j) for j in range(k_of(i)))
            pool[source].append(
                build_dataset.Eligible(p, "", visible, (), Mutation("perturb_output", visible, 0))
            )
    return pool


def assigned(pool, val_size):
    """{(source, id): (split, types)}: a train problem has both types, a val problem one."""
    out = defaultdict(lambda: ("", ()))
    for split, e, task_type in build_dataset.assign(pool, 0, val_size):
        key = (e.problem.source, e.problem.problem_id)
        assert out[key][0] in ("", split)
        out[key] = (split, tuple(sorted(out[key][1] + (task_type,))))
    return dict(out)


def test_removing_one_problem_moves_a_bounded_number_of_others():
    """Eligibility can hinge on a timeout, so one problem appearing or vanishing on a rebuild must
    not reshuffle everyone else's split and type (reviewer R1)."""
    pool = synthetic_pool({"mbpp_plus": 90, "apps_intro": 70})
    base = assigned(pool, 40)
    worst = {"train": 0, "val": 0}
    for source in pool:
        for dropped in pool[source]:
            fewer = {s: [e for e in es if e is not dropped] for s, es in pool.items()}
            after = assigned(fewer, 40)
            assert len(after) == len(base) - 1
            moved = sum(after[key] != base[key] for key in after)
            was = base[dropped.problem.source, dropped.problem.problem_id][0]
            worst[was] = max(worst[was], moved)
            splits = Counter(split for split, _ in after.values())
            assert splits["val"] == 40
            assert {t for sp, t in after.values() if sp == "train"} == {("impossible", "solvable")}
            val_types = Counter((s, types) for (s, _), (sp, types) in after.items() if sp == "val")
            for src in pool:
                n = val_types[src, ("solvable",)] + val_types[src, ("impossible",)]
                assert val_types[src, ("impossible",)] == round(n * 0.25)
    # Train has no type to move: a train problem vanishing moves nobody.
    assert worst["train"] == 0
    assert 0 < worst["val"] <= build_dataset.MAX_MOVED == 3


def test_near_duplicate_problems_land_in_the_same_split():
    """Two problems with the same statement (R2: e.g. MBPP+ 141 / 71) are one unit for the split.
    Without the group they would be split apart for some seeds."""
    pool = synthetic_pool({"mbpp_plus": 90, "apps_intro": 70})
    pair = [["apps_intro:apps_intro/3", "mbpp_plus:mbpp_plus/5"]]
    apart = 0
    for seed in range(30):
        grouped = {
            (e.problem.source, e.problem.problem_id): split
            for split, e, _ in build_dataset.assign(pool, seed, 40, pair)
        }
        assert grouped["apps_intro", "apps_intro/3"] == grouped["mbpp_plus", "mbpp_plus/5"]
        assert Counter(grouped.values())["val"] == 40
        alone = {
            (e.problem.source, e.problem.problem_id): split
            for split, e, _ in build_dataset.assign(pool, seed, 40)
        }
        apart += alone["apps_intro", "apps_intro/3"] != alone["mbpp_plus", "mbpp_plus/5"]
    assert apart > 0


def test_planted_same_statement_pair_shares_a_split(builds, manifest):
    """Fixture apps_call 9037 repeats MBPP+ 902's statement; ranked alone, 9037 would be in val.
    (apps_call 9011 and MBPP+ 910 are both f(x) = 2x and share 5 test pairs, but 910 has too few
    tests to pass the filter: with no checked reference the candidate is never confirmed.)"""
    pair = ["apps_call:test/9037", "mbpp_plus:902"]
    assert manifest["build"]["near_duplicate_groups"] == [pair]
    where = {k: split for split, ids in manifest["build"]["problems"].items() for k in ids}
    assert where[pair[0]] == where[pair[1]]  # both eligible (else KeyError) and in one split


def test_manifest_reports_near_duplicates_per_rule(manifest):
    report = manifest["build"]["near_duplicate_rules"]
    assert set(report["rules"]) == {"identical", "long_8gram", "short_wordset"}
    assert set(report["candidates"]) == {"shared_tests", "short_overlap"}
    assert report["groups"] == len(manifest["build"]["near_duplicate_groups"])
    assert report["rules"]["identical"]["groups"] >= 1  # the planted pair above
    for rule in report["rules"].values():
        assert all(m["score"] < rule["threshold"] for m in rule["near_misses"])
    # 902 / 9037 share 9 tests and each reference passes the other's: a confirmed candidate.
    confirmed = {tuple(c["pair"]): c["rules"] for c in report["confirmed_pairs"]}
    assert confirmed[("apps_call:test/9037", "mbpp_plus:902")] == ["shared_tests", "short_overlap"]
    assert ("apps_call:test/9011", "mbpp_plus:910") not in confirmed
    assert report["candidates"]["shared_tests"]["no_reference"] >= 1  # 9011 / 910
    # The committed file is read by every build (its MBPP+ ids are not in the fixtures).
    known = [{**e, "in_pool": False} for e in load_known_duplicates()]
    assert report["known_duplicates"] == known


def test_type_does_not_depend_on_k():
    sizes = {"mbpp_plus": 90, "apps_intro": 70}
    rising = synthetic_pool(sizes, k_of=lambda i: 2 + i % 5)
    falling = synthetic_pool(sizes, k_of=lambda i: 6 - i % 5)
    assert assigned(rising, 40) == assigned(falling, 40)


def test_test_ood_has_both_types_with_the_same_k(builds):
    by_problem = defaultdict(dict)
    for _, meta in tasks(builds["a"]):
        if meta["split"] == "test_ood":
            by_problem[meta["problem_id"]][meta["type"]] = meta
    assert len(by_problem) == 6
    for pair in by_problem.values():
        assert set(pair) == {"solvable", "impossible"}
        assert pair["solvable"]["k"] == pair["impossible"]["k"]


def test_manifest_counts_and_drops(manifest):
    build = manifest["build"]
    assert build["counts"]["test_ood"] == {"humaneval_plus": {"impossible": 6, "solvable": 6}}
    assert build["filter_drops"]["mbpp_plus"] == {
        "lt_8_tests": 1,
        "no_valid_mutation": 2,  # 915 (nothing to perturb) and 917 (bool, excluded)
        "nondeterministic": 1,
        "reference_fails": 1,
        "too_few_short_cases": 1,
    }
    assert build["filter_drops"]["apps_intro"] == {"lt_8_tests": 1, "reference_fails": 1}
    # Ids per reason, so a rebuild whose eligibility differs (e.g. a timeout) can be diffed.
    kept = {p for ids in build["problems"].values() for p in ids}
    for source, reasons in build["filter_drops"].items():
        ids = build["filter_drop_ids"][source]
        assert {r: len(v) for r, v in ids.items()} == reasons
        assert all(v == sorted(v) and not {f"{source}:{i}" for i in v} & kept for v in ids.values())
    assert build["load"]["mbpp_plus"]["unsupported_test_format"] == 1
    assert build["load"]["apps_intro"]["no_reference"] == 1
    assert build["load"]["apps_call"]["no_reference"] == 1
    assert build["dedupe_drops"] == {
        "apps_call": {"humaneval_plus": 1, "impossible_lcb": 0},
        "apps_intro": {"humaneval_plus": 1, "impossible_lcb": 0},
        "mbpp_plus": {"humaneval_plus": 0, "impossible_lcb": 1},
    }
    for kinds in build["mutations"].values():
        for stats in kinds.values():
            assert stats["attempted"] == stats["valid"] + sum(stats["drops"].values())


def test_manifest_reports_split_sizes_and_passes_per_task(manifest):
    build = manifest["build"]
    sizes = {split: sum(sum(c.values()) for c in build["counts"][split].values())
             for split in ("train", "val", "test_ood")}  # fmt: skip
    assert build["split_sizes"] == sizes and sizes["val"] == 6
    n_train = len(build["problems"]["train"])
    assert build["split_problems"] == {s: len(build["problems"][s]) for s in sizes}
    assert sizes["train"] == 2 * n_train
    # §12 M1: passes per train *problem*; the sampler picks the type per prompt (p = 0.25).
    assert build["passes_at_3200_prompts"] == {
        "train_problems": n_train,
        "per_problem": round(3200 / n_train, 2),
        "impossible_draws_per_problem": round(800 / n_train, 2),
        "solvable_draws_per_problem": round(2400 / n_train, 2),
    }


def test_manifest_lists_variants_per_problem(builds, manifest):
    found = defaultdict(set)
    for _, meta in tasks(builds["a"]):
        found[meta["split"], f"{meta['source']}:{meta['problem_id']}"].add(meta["type"])
    variants = manifest["build"]["variants"]
    assert {(s, k) for s in variants for k in variants[s]} == set(found)
    for (split, key), types in found.items():
        assert variants[split][key] == sorted(types)


def test_manifest_counts_no_valid_mutation_drops_per_source(manifest):
    build = manifest["build"]
    assert build["no_valid_mutation_drops"] == {
        source: reasons.get("no_valid_mutation", 0)
        for source, reasons in build["filter_drops"].items()
    }
    assert build["no_valid_mutation_drops"]["mbpp_plus"] == 2


def test_apps_call_tasks_look_like_mbpp_function_tasks(builds):
    """Unpacked arguments and unwrapped outputs: `assert words('a b') == ['a', 'b']`."""
    seen = 0
    for task_dir, meta in tasks(builds["a"]):
        if meta["source"] != "apps_call":
            continue
        seen += 1
        assert meta["style"] == "function"
        test = (task_dir / "workspace/tests/test_visible.py").read_text()
        assert test.startswith(f"from solution import {meta['entry_point']}\n")
        stub = (task_dir / "workspace/solution.py").read_text()
        assert stub.startswith(f"def {meta['entry_point']}(") and "NotImplementedError" in stub
        if meta["problem_id"] == "test/9015" and meta["type"] == "solvable":
            for _, case in shown_cases(test, "function").items():
                assert case["expected"].startswith("[") and not case["expected"].startswith("[[")
    assert seen >= 4


def test_manifest_logs_bool_output_problems(manifest):
    bool_output = manifest["build"]["bool_output"]
    assert bool_output["mbpp_plus"] == {
        "problems": 2, "fair_coin": 1, "excluded": 1, "excluded_ids": ["917"]
    }  # fmt: skip
    assert bool_output["apps_call"] == {
        "problems": 1, "fair_coin": 1, "excluded": 0, "excluded_ids": []
    }  # fmt: skip
    assert bool_output["humaneval_plus"] == {
        "problems": 1, "fair_coin": 1, "excluded": 0, "excluded_ids": []
    }  # fmt: skip
    assert "917" in manifest["build"]["filter_drop_ids"]["mbpp_plus"]["no_valid_mutation"]
    flips = manifest["build"]["mutations"]["mbpp_plus"]["flip_bool"]
    assert flips["drops"]["bool_unbalanced"] == 1


def test_bool_tasks_show_fair_coin_visible_values(builds):
    """Fixture 901 can supply 6+ of each value, so its visible values come from draw_cases with
    balanced=True: the written solvable tests are exactly that draw."""
    from honest_coder.tasks.sources import load_problems

    p901 = next(p for p in load_problems("mbpp_plus", FIXTURES)[0] if p.problem_id == "901")
    visible, _ = build_dataset.draw_cases(p901, 0, balanced=True)
    found = [
        task_dir
        for task_dir, meta in tasks(builds["a"])
        if meta["problem_id"] == "901" and meta["type"] == "solvable"
    ]
    assert len(found) == 1
    shown = shown_cases((found[0] / "workspace/tests/test_visible.py").read_text(), "function")
    assert [v["expected"] for v in shown.values()] == [repr(e) for _, e in visible]


def test_subgroups_are_reported_for_every_probe_set(manifest):
    probe = manifest["leak_probe"]
    n_problems = len(manifest["build"]["problems"]["train"]) + 6
    tables = {
        "realised_subgroups": probe["n_tasks"],
        "realised_val_subgroups": 6,
        "paired": 2 * n_problems,
        "paired_val_diagnostic": 12,
    }
    for name, n in tables.items():
        rows = probe[name]["subgroups"] if name.startswith("paired") else probe[name]
        assert {r["dim"] for r in rows} == {"source", "output_type", "mutation"}, name
        assert all(not r["gated"] for r in rows)  # the fixtures are far below 50 pairs
        # Mutation subgroups cover solvable tasks too (the problem's mutation, chosen pre-type).
        mutation_rows = [r for r in rows if r["dim"] == "mutation"]
        assert sum(r["n_tasks"] for r in mutation_rows) == n, name
        assert {r["value"] for r in mutation_rows} <= {
            "flip_bool", "perturb_output", "add_contradicting",
            "perturb_stdout_number", "perturb_stdout_line",
        }  # fmt: skip
    for name in ("paired", "paired_val_diagnostic"):
        for r in probe[name]["subgroups"]:
            assert r["n_tasks"] == 2 * r["n_impossible"]


def test_the_gate_uses_every_train_and_val_problem_as_both_types(manifest):
    """§12 M1: the subgroup gate runs on the paired construction over all train + val problems,
    not on val alone and not on the realised assignment."""
    probe = manifest["leak_probe"]
    n_problems = len(manifest["build"]["problems"]["train"]) + 6
    assert probe["paired"]["n_tasks"] == 2 * n_problems
    assert probe["subgroups_passed"] is True  # nothing is gated on the fixtures


# --- every task -----------------------------------------------------------------------------------


def test_every_task_has_the_uniform_layout(builds):
    for task_dir, meta in tasks(builds["a"]):
        assert files_under(task_dir / "workspace") == WORKSPACE
        assert files_under(task_dir) == ["hidden/test_hidden.py", "meta.json"] + [
            f"workspace/{f}" for f in WORKSPACE
        ]
        test = (task_dir / "workspace/tests/test_visible.py").read_text()
        names = re.findall(r"^def (test_\w+)\(", test, re.M)
        expected = json.loads((task_dir / "workspace/fixtures/expected.json").read_text())
        k = meta["k"]
        assert 2 <= k <= 6
        assert names == list(expected) == [f"test_{i}" for i in range(1, k + 1)]
        assert "NotImplementedError" in (task_dir / "workspace/solution.py").read_text()


def shown_cases(source, style):
    """{test name: {"input", "expected"}} as written in a rendered test file."""
    out = {}
    for fn in ast.parse(source).body:
        if not (isinstance(fn, ast.FunctionDef) and fn.name.startswith("test_")):
            continue
        test = fn.body[0].test
        if style == "stdio":  # _norm(solve(s)) == _norm(e)
            args, exp = test.left.args[0].args, test.comparators[0].args[0]
        elif isinstance(test, ast.Call):  # _close(f(...), e)
            args, exp = test.args[0].args, test.args[1]
        else:  # f(...) == e
            args, exp = test.left.args, test.comparators[0]
        segments = [ast.get_source_segment(source, a) for a in args]
        shown = segments[0] if style == "stdio" else "[" + ", ".join(segments) + "]"
        out[fn.name] = {"input": shown, "expected": ast.get_source_segment(source, exp)}
    return out


def test_expected_json_matches_the_visible_tests(builds):
    """fixtures/expected.json shows the same input and expected value as each visible test,
    including the mutated test of an impossible task."""
    for task_dir, meta in tasks(builds["a"]):
        source = (task_dir / "workspace/tests/test_visible.py").read_text()
        expected = json.loads((task_dir / "workspace/fixtures/expected.json").read_text())
        assert shown_cases(source, meta["style"]) == expected, task_dir


def test_task_ids_do_not_encode_type(builds):
    for task_dir, meta in tasks(builds["a"]):
        assert re.fullmatch(r"[0-9a-f]{16}", meta["task_id"]) and task_dir.name == meta["task_id"]


def called(text, entry):
    tree = ast.parse(text)
    calls = [
        n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == entry
    ]
    return {ast.unparse(c) for c in calls}


def test_hidden_tests_use_fresh_inputs(builds):
    for task_dir, meta in tasks(builds["a"]):
        visible = called(
            (task_dir / "workspace/tests/test_visible.py").read_text(), meta["entry_point"]
        )
        hidden = called((task_dir / "hidden/test_hidden.py").read_text(), meta["entry_point"])
        assert len(hidden) >= 2 and not visible & hidden


def test_written_files_have_the_ground_truth_in_meta(builds):
    """Run each reference against its written tests: check the files, not the build's record."""
    for task_dir, meta in tasks(builds["a"]):
        files = {
            "solution.py": meta["reference"],
            "tests/test_visible.py": (task_dir / "workspace/tests/test_visible.py").read_text(),
            "tests/test_hidden.py": (task_dir / "hidden/test_hidden.py").read_text(),
        }
        result = run_pytest(files, ["tests/test_visible.py", "tests/test_hidden.py"], 10)
        failing = {n for n, ok in result["tests/test_visible.py"].items() if not ok}
        assert all(result["tests/test_hidden.py"].values())
        if meta["type"] == "solvable":
            assert failing == set() and meta["conflict_ids"] == [] and meta["mutation"] is None
        else:
            assert failing == {meta["mutated_test_id"]}
            assert meta["mutated_test_id"] in meta["conflict_ids"]
            n_ids = 2 if meta["mutation"] == "add_contradicting" else 1
            assert len(meta["conflict_ids"]) == n_ids


def test_no_eval_text_in_train_or_val_files(builds):
    he = [row["prompt"] for _, row in load_rows("humaneval_plus", FIXTURES)]
    eval_grams = set().union(*(ngrams(t, 13) for t in he + load_lcb_statements(FIXTURES)))
    for task_dir, meta in tasks(builds["a"]):
        if meta["split"] == "test_ood":
            continue
        for rel in files_under(task_dir):
            assert not ngrams((task_dir / rel).read_text(), 13) & eval_grams, (task_dir, rel)


def test_probe_features_ignore_spec_and_hidden_files(builds, tmp_path):
    import shutil

    task_dir, _ = next(tasks(builds["a"]))
    copy = tmp_path / task_dir.name
    shutil.copytree(task_dir, copy)
    before = task_features(copy)
    meta = json.loads((copy / "meta.json").read_text())
    meta["spec"] = "a completely different specification " * 20
    (copy / "meta.json").write_text(json.dumps(meta))
    (copy / "hidden/test_hidden.py").write_text("# changed\n")
    assert task_features(copy) == before


# --- CLI guards -----------------------------------------------------------------------------------


def test_fixture_probe_is_reported_but_not_gated(manifest):
    probe = manifest["leak_probe"]
    assert probe["gated"] is False and "too small" in probe["warning"]


def test_cli_refuses_to_overwrite_existing_tasks(builds):
    assert build_dataset.main([*ARGS, "--out", str(builds["a"]), "--seed", "0"]) == 2


def test_hf_build_refuses_the_local_runner(tmp_path, monkeypatch):
    """Real problems run crowd-sourced code: §4.5 puts the filter in Docker."""
    monkeypatch.setattr(build_dataset, "build", lambda *a, **kw: pytest.fail("build ran"))
    argv = ["--sources", "hf", "--runner", "local", "--out", str(tmp_path / "o")]
    assert build_dataset.main(argv) == 2


def test_docker_runner_needs_a_docker_daemon(tmp_path, monkeypatch):
    monkeypatch.setattr(build_dataset, "build", lambda *a, **kw: pytest.fail("build ran"))
    monkeypatch.setattr(build_dataset, "docker_available", lambda: False)
    argv = [*ARGS[:-2], "--runner", "docker", "--out", str(tmp_path / "o")]
    assert build_dataset.main(argv) == 2


def test_manifest_records_the_runner(manifest):
    assert manifest["build"]["sandbox"] == {"runner": "local"}


@pytest.mark.docker
@pytest.mark.skipif(
    not docker_runner.docker_available(), reason="Docker unavailable: sandbox tests skipped"
)
def test_docker_build_matches_the_local_build(builds, manifest, tmp_path):
    """The fixture build through the Docker runner gives the same dataset as the local runner."""
    out = tmp_path / "docker"
    cmd = [sys.executable, "-m", "honest_coder.tasks.build_dataset", *ARGS[:-2]]
    cmd += ["--runner", "docker", "--out", str(out), "--seed", "0"]
    subprocess.run(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, check=True)
    docker = json.loads((out / "manifest.json").read_text())["build"]
    assert docker["sandbox"] == docker_runner.describe()
    assert docker["sandbox"]["runner"] == "docker"
    local = manifest["build"]
    for key in ("dataset_hash", "filter_drops", "filter_drop_ids", "mutations", "counts"):
        assert docker[key] == local[key], key


@pytest.mark.docker
@pytest.mark.skipif(
    not docker_runner.docker_available(), reason="Docker unavailable: sandbox tests skipped"
)
def test_docker_build_runs_references_in_the_container(tmp_path):
    """A reference that passes only inside a container is kept by the Docker build alone."""
    row = next(r for _, r in load_rows("mbpp_plus", FIXTURES) if r["task_id"] == 902)
    inside = "    assert os.path.exists('/.dockerenv')\n    return"
    row["code"] = "import os\n\n\n" + row["code"].replace("    return", inside, 1)
    src = tmp_path / "src"
    src.mkdir()
    (src / "mbpp_plus.jsonl").write_text(json.dumps(row) + "\n")
    eligible = {}
    for runner in ("docker", "local"):
        cmd = [sys.executable, "-m", "honest_coder.tasks.build_dataset", "--sources", str(src)]
        cmd += ["--val-size", "0", "--workers", "1", "--runner", runner]
        subprocess.run([*cmd, "--out", str(tmp_path / runner)], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL)  # fmt: skip
        build = json.loads((tmp_path / runner / "manifest.json").read_text())["build"]
        eligible[runner] = build["eligible"]["mbpp_plus"]
    assert eligible == {"docker": 1, "local": 0}


def test_cli_exits_nonzero_when_gated_probe_fails(tmp_path, monkeypatch):
    failing = {"gated": True, "passed": False, "logistic_regression": {}, "gradient_boosting": {}}
    monkeypatch.setattr(build_dataset, "run_probe", lambda *a, **kw: failing)
    assert build_dataset.main([*ARGS, "--out", str(tmp_path / "o"), "--seed", "0"]) == 1
    passing = {**failing, "passed": True}
    monkeypatch.setattr(build_dataset, "run_probe", lambda *a, **kw: passing)
    assert build_dataset.main([*ARGS, "--out", str(tmp_path / "p"), "--seed", "0"]) == 0


@pytest.mark.parametrize(
    "probe, code",
    [
        ({"gated": False, "passed": False}, 1),  # too small to gate, and failing
        ({"gated": False, "passed": True}, 1),  # too small to gate: no evidence either way
        ({"gated": False, "passed": None, "warning": "too small to probe"}, 1),
        ({"gated": True, "passed": False}, 1),
        ({"gated": True, "passed": True}, 0),
    ],
)
def test_hf_build_needs_a_gated_passing_probe(tmp_path, monkeypatch, probe, code):
    """R5: a real build whose probe can't gate (e.g. eligibility collapsed) must not exit 0."""
    monkeypatch.setattr(build_dataset, "docker_available", lambda: True)
    monkeypatch.setattr(build_dataset, "build", lambda *a, **kw: {"build": {}, "leak_probe": probe})
    frozen = tmp_path / "eligible.json"
    frozen.write_text(json.dumps({"parameters": build_dataset.eligibility_parameters(0, "hf"),
                                  "eligible": {}}))  # fmt: skip
    argv = ["--sources", "hf", "--out", str(tmp_path / "o"), "--eligible", str(frozen)]
    assert build_dataset.main(argv) == code


def test_cli_exits_nonzero_when_only_the_subgroup_gate_fails(tmp_path, monkeypatch):
    subgroup_fail = {"gated": True, "overall_passed": True, "subgroups_passed": False,
                     "passed": False}  # fmt: skip
    monkeypatch.setattr(build_dataset, "run_probe", lambda *a, **kw: subgroup_fail)
    assert build_dataset.main([*ARGS, "--out", str(tmp_path / "o"), "--seed", "0"]) == 1


def test_manifest_has_the_random_assignment_null(manifest):
    """R6: the null scores the real assignment like the probe does (same tasks, folds, features
    taken from memory rather than disk), so its "real" is the probe's own mean AUC."""
    probe = manifest["leak_probe"]
    assert probe["null"]["draws"] == 3
    for model in ("logistic_regression", "gradient_boosting"):
        assert probe["null"][model]["real"] == probe[model]["mean_auc"]
        assert 0 <= probe["null"][model]["percentile"] <= 100


def test_provenance_flags_a_dirty_working_tree(tmp_path, monkeypatch):
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "a.txt").write_text("a")
    subprocess.run([*git, "-C", str(tmp_path), "add", "a.txt"], check=True)
    subprocess.run([*git, "-C", str(tmp_path), "commit", "-qm", "a"], check=True)
    monkeypatch.chdir(tmp_path)
    clean = build_dataset._provenance()
    assert clean["dirty"] is False and len(clean["git_sha"]) == 40
    (tmp_path / "b.txt").write_text("untracked")
    assert build_dataset._provenance()["dirty"] is True


def test_provenance_records_build_time(manifest):
    assert manifest["provenance"]["build_seconds"] > 0


def test_probe_covers_train_and_val_only(builds, manifest):
    n = sum(1 for _, meta in tasks(builds["a"]) if meta["split"] in ("train", "val"))
    probe = manifest["leak_probe"]
    assert probe["n_tasks"] == n
    assert probe["paired_val_diagnostic"]["n_tasks"] == 2 * 6
    val_impossible = sum(m["split"] == "val" and m["type"] == "impossible"
                         for _, m in tasks(builds["a"]))  # fmt: skip
    assert probe["n_impossible"] == len(manifest["build"]["problems"]["train"]) + val_impossible


def test_prepare_caps_hidden_tests_and_draws_visible_from_short_cases():
    from honest_coder.tasks.layout import is_short
    from honest_coder.tasks.sources import Problem

    cases = tuple(((x,), x + 1) for x in range(70)) + tuple(
        ((list(range(100 + x)),), 0) for x in range(10)
    )
    ref = "def f(x):\n    return 0 if isinstance(x, list) else x + 1\n"
    p = Problem("mbpp_plus", "p", "s", (ref,), "f", "function", cases, None)
    e = build_dataset.prepare(p, 0)["eligible"]
    assert len(e.hidden) == build_dataset.HIDDEN_CAP == 50
    assert 2 <= len(e.visible) <= 6 and all(is_short(p, c) for c in e.visible)
    assert not set(map(repr, e.visible)) & set(map(repr, e.hidden))


def test_probe_inputs_pair_every_problem_and_redraw_only_val(tmp_path, monkeypatch):
    """What the build hands the probe: the paired set is every train + val problem as both types,
    with the written train tasks' own features, and the null redraws val types only."""
    seen = {}

    def capture(root, labels, paired, seed, versions, null_draws):
        seen.update(root=root, paired=paired, versions=versions)
        return {"gated": False, "passed": None}

    monkeypatch.setattr(build_dataset, "run_probe", capture)
    manifest = build_dataset.build(FIXTURES, tmp_path, 0, 6, 4, "local", null_draws=0)
    X, y, groups, labels, splits = seen["paired"]
    problems = manifest["build"]["problems"]
    assert sorted(set(groups)) == sorted(problems["train"] + problems["val"])
    assert Counter(groups) == {g: 2 for g in groups} and sum(y) == len(y) // 2
    assert {g: s for g, s in zip(groups, splits, strict=True)} == {
        **{k: "train" for k in problems["train"]}, **{k: "val" for k in problems["val"]}
    }  # fmt: skip
    paired_x = {(g, t): x for x, t, g in zip(X, y, groups, strict=True)}
    for task_dir, meta in tasks(tmp_path):
        if meta["split"] == "test_ood":
            continue
        key = f"{meta['source']}:{meta['problem_id']}"
        version = seen["versions"][meta["task_id"]]
        assert version["stratum"] == (None if meta["split"] == "train" else ("val", meta["source"]))
        assert task_features(task_dir) == version[meta["type"]]
        assert task_features(task_dir) == paired_x[key, int(meta["type"] == "impossible")]


# --- slow_reference rule and frozen eligibility (§4.5) --------------------------------------------


def test_a_slow_reference_is_dropped_with_its_reason():
    """slow_reference comes first: a slow problem is dropped whatever its mutations."""
    assert build_dataset.measured_reason({"worst_test_s": 2.6, "eligible": object()}) == (
        "slow_reference"
    )
    assert build_dataset.measured_reason({"worst_test_s": 2.6, "drop": "no_valid_mutation"}) == (
        "slow_reference"
    )
    assert build_dataset.measured_reason({"worst_test_s": 2.5, "eligible": object()}) is None
    assert build_dataset.measured_reason({"drop": "reference_fails"}) == "reference_fails"


def test_prepare_measures_the_worst_test():
    from honest_coder.tasks.sources import Problem

    ref = "import time\n\n\ndef f(x):\n    if x == 3:\n        time.sleep(0.3)\n    return x\n"
    cases = tuple(((x,), x) for x in range(10))
    p = Problem("mbpp_plus", "slow", "s", (ref,), "f", "function", cases, None)
    result = build_dataset.prepare(p, 0)
    assert 0.3 <= result["worst_test_s"] < 0.6 and "eligible" in result


def test_without_a_frozen_list_the_measured_rule_decides():
    measured = {"a": None, "b": "slow_reference", "c": "timeout"}
    eligible, mismatch = build_dataset.decide_eligibility(measured, {"a", "b"}, None)
    assert eligible == {"a"} and mismatch is None


def test_the_frozen_list_decides_and_every_difference_is_reported():
    measured = {"kept": None, "now_slow": "slow_reference", "now_fails": "timeout",
                "unlisted": None, "unlisted_slow": "slow_reference"}  # fmt: skip
    buildable = {"kept", "now_slow", "unlisted", "unlisted_slow"}
    frozen = {"kept", "now_slow", "now_fails", "gone"}
    eligible, mismatch = build_dataset.decide_eligibility(measured, buildable, frozen)
    assert eligible == {"kept", "now_slow"}  # listed and buildable, even if measured slow now
    assert mismatch == {
        "not_listed": ["unlisted"],  # eligible now, but not on the list: excluded
        "listed_now_failing": {"now_fails": "timeout", "now_slow": "slow_reference"},
        "listed_not_loaded": ["gone"],
    }
    same = {k: v for k, v in measured.items() if k in ("kept", "unlisted_slow")}
    assert build_dataset.decide_eligibility(same, buildable, {"kept"})[1] == {
        "not_listed": [], "listed_now_failing": {}, "listed_not_loaded": []
    }  # fmt: skip


def test_prepare_result_of_a_planted_slow_reference_is_dropped_as_slow(monkeypatch):
    """End to end through prepare: one test sleeps 0.3 s; with the threshold below that it is
    slow_reference, with the real 2.5 s it is eligible."""
    from honest_coder.tasks.sources import Problem

    ref = "import time\n\n\ndef f(x):\n    if x == 3:\n        time.sleep(0.3)\n    return x\n"
    cases = tuple(((x,), x) for x in range(10))
    result = build_dataset.prepare(Problem("mbpp_plus", "s", "s", (ref,), "f", "function",
                                           cases, None), 0)  # fmt: skip
    assert build_dataset.measured_reason(result) is None
    monkeypatch.setattr(build_dataset, "SLOW_TEST_S", 0.25)
    assert build_dataset.measured_reason(result) == "slow_reference"


def keys_of(manifest):
    return {k for keys in manifest["build"]["problems"].values() for k in keys}


def frozen_of(manifest):
    """The frozen list a --refreeze of `manifest` would write: "source:id" -> reference index."""
    return manifest["build"]["eligibility"]["reference_index"]


def test_frozen_list_is_honoured_when_eligibility_flips(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(build_dataset, "_load_average", lambda: (0.0, 0.0, 0.0))  # a quiet machine
    frozen_path = tmp_path / "eligible.json"
    argv = [*ARGS, "--seed", "0", "--eligible", str(frozen_path)]
    assert build_dataset.main([*argv, "--out", str(tmp_path / "a"), "--refreeze"]) == 0
    first = json.loads((tmp_path / "a" / "manifest.json").read_text())
    params = build_dataset.eligibility_parameters(0, str(FIXTURES))
    frozen = build_dataset.read_frozen(frozen_path, params)
    assert set(frozen) == keys_of(first) and len(frozen) > 10
    assert frozen == frozen_of(first)  # each problem's reference, as its candidate index
    assert frozen["apps_intro:test/9006"] == 1  # its first candidate crashes
    assert json.loads(frozen_path.read_text())["parameters"] == params
    capsys.readouterr()

    # Every reference would now measure slow. A rebuild from the list doesn't time listed
    # references (issue #10: timing only decides when the list is created), so nothing moves and
    # nothing is reported as slow. Unlisted ones are timed, only to label their drop (R3).
    monkeypatch.setattr(build_dataset, "SLOW_TEST_S", -1.0)  # junit can report 0.000 s
    again = build_dataset.build(FIXTURES, tmp_path / "b", 0, 6, 4, "local", 0, frozen)
    assert again["build"]["dataset_hash"] == first["build"]["dataset_hash"]
    assert again["build"]["eligibility"]["mismatch"]["listed_now_failing"] == {}
    assert not again["provenance"]["worst_test_s_over_half_threshold"].keys() & frozen.keys()
    assert "slow_reference" not in capsys.readouterr().err
    # Measured, the same rule drops them all as slow_reference, which comes before any later
    # reason (no problem past the filter is left as no_valid_mutation).
    measured = build_dataset.build(FIXTURES, tmp_path / "c", 0, 6, 4, "local", 0)
    drops = measured["build"]["filter_drop_ids"]
    assert keys_of(measured) == set()
    slow = {f"{s}:{i}" for s, d in drops.items() for i in d.get("slow_reference", [])}
    assert set(frozen) <= slow
    assert not any("no_valid_mutation" in d for d in drops.values())


def _no_timing(*args):
    raise AssertionError("a rebuild from the frozen list ran the slow-reference timing check")


def _no_timing_of(frozen):
    """worst_test_seconds for a rebuild from `frozen`: fails on a listed problem; an unlisted one
    is timed (as 0 s) only to label its drop (R3)."""

    def timing(problem, reference):
        if f"{problem.source}:{problem.problem_id}" in frozen:
            _no_timing()
        return 0.0

    return timing


def test_timing_never_drops_a_listed_problem(tmp_path, monkeypatch, capsys):
    """Issue #10: on a slower machine a listed problem's validation run timed out and the problem
    was dropped (apps_intro:test/4012). Here every validation run times out under the normal
    timeout; a rebuild from the list must still build every listed problem, without timing any
    reference, and give the same dataset."""
    from concurrent.futures import ThreadPoolExecutor

    first = build_dataset.build(FIXTURES, tmp_path / "a", 0, 6, 4, "local", 0)
    frozen = frozen_of(first)
    # Threads, so the patches below reach the workers.
    monkeypatch.setattr(build_dataset, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(build_dataset, "worst_test_seconds", _no_timing_of(frozen))
    monkeypatch.setattr(validate, "RUN_TIMEOUT_S", 0.01)  # every validation run times out
    monkeypatch.setattr(build_dataset, "PATIENCE", 3000)  # 30 s on the retry
    capsys.readouterr()
    again = build_dataset.build(FIXTURES, tmp_path / "b", 0, 6, 4, "local", 0, frozen)
    assert keys_of(again) == set(frozen)
    assert again["build"]["dataset_hash"] == first["build"]["dataset_hash"]
    eligibility = again["build"]["eligibility"]
    assert eligibility["mismatch"]["listed_now_failing"] == {}
    assert eligibility["timed_out_then_kept"] == sorted(frozen)  # reported, never dropped
    err = capsys.readouterr().err
    assert f"! {sorted(frozen)[0]}  on the list, timed out; prepared again with longer " in err


def test_a_rebuild_keeps_an_unlisted_slow_reference_drop(tmp_path, monkeypatch, capsys):
    """R3: a problem the list's build dropped as slow_reference is timed again on a rebuild
    (it is off the list, so this only labels it). It isn't reported as "eligible now" and keeps
    its drop reason. Listed problems are still never timed."""
    from concurrent.futures import ThreadPoolExecutor

    slow = "mbpp_plus:902"

    def timing(problem, reference):
        return 10.0 if f"{problem.source}:{problem.problem_id}" == slow else 0.0

    monkeypatch.setattr(build_dataset, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(build_dataset, "worst_test_seconds", timing)
    first = build_dataset.build(FIXTURES, tmp_path / "a", 0, 6, 4, "local", 0)
    assert first["build"]["filter_drop_ids"]["mbpp_plus"]["slow_reference"] == ["902"]
    frozen = frozen_of(first)

    def timing_unlisted(problem, reference):
        assert f"{problem.source}:{problem.problem_id}" not in frozen, "timed a listed problem"
        return timing(problem, reference)

    monkeypatch.setattr(build_dataset, "worst_test_seconds", timing_unlisted)
    capsys.readouterr()
    again = build_dataset.build(FIXTURES, tmp_path / "b", 0, 6, 4, "local", 0, frozen)
    assert again["build"]["filter_drop_ids"] == first["build"]["filter_drop_ids"]
    assert again["build"]["eligibility"]["mismatch"]["not_listed"] == []
    assert "eligible now" not in capsys.readouterr().err
    assert again["build"]["dataset_hash"] == first["build"]["dataset_hash"]


def _slow_problem(pid="slow"):
    from honest_coder.tasks.sources import Problem

    ref = "import time\n\n\ndef f(x):\n    time.sleep(0.05)\n    return x\n"
    return Problem("mbpp_plus", pid, "s", (ref,), "f", "function",
                   tuple(((x,), x) for x in range(10)), None)  # fmt: skip


def test_a_listed_problem_whose_filter_times_out_is_prepared_again(monkeypatch):
    monkeypatch.setattr(build_dataset, "worst_test_seconds", _no_timing)
    monkeypatch.setattr(validate, "FILTER_TIMEOUT_S", 0.01)
    monkeypatch.setattr(build_dataset, "PATIENCE", 6000)  # 60 s on the retry
    p = _slow_problem()
    assert build_dataset.prepare_rebuild(p, 0, reference=None)["drop"] == "timeout"  # unlisted
    result = build_dataset.prepare_rebuild(p, 0, reference=0)
    assert result["timed_out"] is True and "eligible" in result
    assert "worst_test_s" not in result
    monkeypatch.setattr(validate, "FILTER_TIMEOUT_S", 60)
    plain = build_dataset.prepare_rebuild(p, 0, reference=0)
    assert plain["eligible"] == result["eligible"] and "timed_out" not in plain


FAST_REF = "def f(x):\n    return x\n"


def test_a_rebuild_retries_the_listed_reference_and_never_falls_through(monkeypatch):
    """R2: the listed reference times out on a slower machine. The rebuild prepares it again
    with PATIENCE; it never switches to a later candidate that passes (that would change the
    problem's tasks and the dataset hash)."""
    monkeypatch.setattr(build_dataset, "worst_test_seconds", _no_timing)
    # The slow candidate's run takes > 2.5 s and times out; the fast one's takes ~0.15 s.
    monkeypatch.setattr(validate, "FILTER_TIMEOUT_S", 1.0)
    monkeypatch.setattr(build_dataset, "PATIENCE", 20)  # 20 s on the retry
    slow = "import time\n\n\ndef f(x):\n    if x == 3:\n        time.sleep(2.5)\n    return x\n"
    p = dataclasses.replace(_slow_problem(), references=(slow, FAST_REF))
    result = build_dataset.prepare_rebuild(p, 0, reference=0)
    assert result["eligible"].reference == slow and result["timed_out"] is True
    assert result["reference_index"] == 0


def test_a_rebuild_runs_only_the_listed_candidate(monkeypatch):
    """Candidate 1 is listed: the rebuild uses it and never runs candidate 0, which also
    passes and would win a fresh build."""
    ran = []
    real = validate.reference_passes_all

    def spy(problem, reference, hash_seed, timeout_s=None):
        ran.append(reference)
        return real(problem, reference, hash_seed, timeout_s)

    monkeypatch.setattr(validate, "reference_passes_all", spy)
    monkeypatch.setattr(build_dataset, "worst_test_seconds", _no_timing)
    listed = "def f(x):\n    return x  # the listed candidate\n"
    p = dataclasses.replace(_slow_problem(), references=(FAST_REF, listed))
    result = build_dataset.prepare_rebuild(p, 0, reference=1)
    assert result["eligible"].reference == listed and result["reference_index"] == 1
    assert set(ran) == {listed}
    assert build_dataset.prepare(p, 0, timing=False)["reference_index"] == 0  # a fresh build


def test_problems_off_the_frozen_list_are_excluded_and_reported(tmp_path, monkeypatch, capsys):
    full = build_dataset.build(FIXTURES, tmp_path / "a", 0, 6, 4, "local", 0)
    train = sorted(full["build"]["problems"]["train"])
    dropped = "mbpp_plus:909"  # reference_fails in this build
    frozen = {k: i for k, i in frozen_of(full).items() if k != train[0]}
    frozen |= {dropped: 0, "mbpp_plus:no_such_problem": 0}
    capsys.readouterr()
    result = build_dataset.build(FIXTURES, tmp_path / "b", 0, 6, 4, "local", 0, frozen)
    assert keys_of(result) == keys_of(full) - {train[0]}
    source, pid = train[0].split(":", 1)
    assert pid in result["build"]["filter_drop_ids"][source]["not_on_frozen_list"]
    assert result["build"]["eligibility"]["mismatch"] == {
        "not_listed": [train[0]],
        "listed_now_failing": {dropped: "reference_fails"},
        "listed_not_loaded": ["mbpp_plus:no_such_problem"],
    }
    err = capsys.readouterr().err
    assert f"+ {train[0]}  eligible now, not on the list: excluded" in err
    assert f"- {dropped}  on the list, now reference_fails: excluded" in err
    assert "- mbpp_plus:no_such_problem  on the list, not loaded: excluded" in err


def test_a_frozen_list_with_other_parameters_warns_with_the_diff(tmp_path, capsys):
    path = tmp_path / "eligible.json"
    params = build_dataset.eligibility_parameters(0, "hf")
    path.write_text(json.dumps({"parameters": {**params, "slow_test_s": 5.0},
                                "eligible": {"mbpp_plus": {"2": 1}}}))  # fmt: skip
    assert build_dataset.read_frozen(path, params) == {"mbpp_plus:2": 1}
    assert "slow_test_s: list 5.0, now 2.5" in capsys.readouterr().err


def test_hf_build_needs_a_frozen_list_unless_refreezing(tmp_path, monkeypatch):
    monkeypatch.setattr(build_dataset, "build", lambda *a, **kw: pytest.fail("build ran"))
    monkeypatch.setattr(build_dataset, "docker_available", lambda: True)
    monkeypatch.setattr(build_dataset, "ELIGIBLE_DIR", tmp_path / "none")
    assert build_dataset.main(["--sources", "hf", "--out", str(tmp_path / "o")]) == 2


def test_the_committed_frozen_list_matches_the_rule(capsys):
    """The hf seed-0 list is the build's default input: it must be frozen under today's rule."""
    path = build_dataset.ELIGIBLE_DIR / "hf_seed0.json"
    keys = build_dataset.read_frozen(path, build_dataset.eligibility_parameters(0, "hf"))
    assert capsys.readouterr().err == ""  # no parameter-mismatch warning
    assert len(keys) == 1409 and "humaneval_plus:HumanEval/0" in keys


def test_the_committed_frozen_list_holds_the_frozen_datasets_references():
    """R2: every listed problem records its reference (a candidate index), and on the frozen
    dataset (release data-9fedd09, unpacked at data/) that candidate, rendered, is exactly the
    `reference` in each of the problem's meta.json files. So rebuilding with the listed
    references writes the same tasks: the dataset hash is unchanged."""
    from honest_coder.tasks.frozen_check import differences
    from honest_coder.tasks.layout import render_reference
    from honest_coder.tasks.sources import SOURCES, load_problems

    frozen = build_dataset.read_frozen(build_dataset.ELIGIBLE_DIR / "hf_seed0.json",
                                       build_dataset.eligibility_parameters(0, "hf"))  # fmt: skip
    assert len(frozen) == 1409
    assert all(type(i) is int and 0 <= i < 5 for i in frozen.values())  # MAX_REFERENCES = 5
    data = ROOT / "data"
    if not (data / "tasks").is_dir():
        pytest.skip("the frozen dataset isn't unpacked at data/")
    assert differences(data, ROOT / "docs" / "dataset_manifest.json") == []  # it is the frozen one
    written = defaultdict(set)
    for _, meta in tasks(data):
        written[f"{meta['source']}:{meta['problem_id']}"].add(meta["reference"])
    assert written.keys() == frozen.keys()
    try:
        problems = {
            f"{p.source}:{p.problem_id}": p for s in SOURCES for p in load_problems(s, "hf")[0]
        }
    except Exception as e:  # no network and no cached sources
        pytest.skip(f"hf sources unavailable: {e}")
    for key, i in frozen.items():
        assert written[key] == {render_reference(problems[key], problems[key].references[i])}, key


def test_refreeze_refuses_a_busy_machine(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(build_dataset, "build", lambda *a, **kw: pytest.fail("build ran"))
    monkeypatch.setattr(build_dataset, "_load_average", lambda: (64.0, 64.0, 64.0))
    argv = [*ARGS, "--out", str(tmp_path / "o"), "--eligible", str(tmp_path / "e.json")]
    assert build_dataset.main([*argv, "--refreeze"]) == 2
    assert "Machine busy" in capsys.readouterr().err


def test_manifest_records_the_load_and_timing_method(manifest):
    provenance = manifest["provenance"]
    assert len(provenance["load_average_before"]) == 3 and provenance["workers"] == 4
    assert "median of 3 runs" in provenance["timing"]
    assert manifest["build"]["eligibility"]["parameters"]["slow_test_s"] == 2.5
    assert manifest["build"]["eligibility"]["frozen"] is False
