"""Source problems (§4.5): loaders for MBPP+, APPS-introductory (stdin/stdout and call-based) and
HumanEval+, plus 13-gram dedupe.

`where="hf"` downloads pinned dataset revisions with huggingface_hub (cached under HF_HOME); any
other value is a directory of jsonl fixtures in the same row schemas (tests/fixtures/sources). APPS
is read from its raw jsonl, so the dataset's `apps.py` loading script never runs.
"""

import ast
import json
import re
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from honest_coder.tasks.layout import Unrenderable, canon, literal, renderable

SOURCES = ("mbpp_plus", "apps_intro", "apps_call", "humaneval_plus")
TRAIN_SOURCES = ("mbpp_plus", "apps_intro", "apps_call")
MAX_REFERENCES = 5
NGRAM = 13
# Near-duplicates within the training sources (R2, §4.5), closed transitively. A pair is
# near-duplicate under any of these rules:
# - identical normalised statements;
# - long: word 8-gram Jaccard >= 0.6, both statements with >= 20 8-grams. On the real sources this
#   catches re-posted problems (e.g. APPS test/4233 / 4350, Jaccard 0.96) and encode/decode
#   variants of one kata (0.61); below 0.6 they are series sharing an intro. Short MBPP prompts
#   are left to the next rule because their template words alone reach 0.67 here.
# - short (either statement < 20 8-grams): word-set Jaccard >= 0.8 and the same normalised
#   function name (`function_name`);
# - at any length: >= 3 identical (input, expected output) test pairs shared.
NEAR_DUP_NGRAM = 8
NEAR_DUP_JACCARD = 0.6
NEAR_DUP_MIN_NGRAMS = 20
NEAR_DUP_SHORT_JACCARD = 0.8
NEAR_DUP_SHARED_TESTS = 3
NEAR_DUP_THRESHOLDS = {
    "identical": 1,
    "long_8gram": NEAR_DUP_JACCARD,
    "short_wordset": NEAR_DUP_SHORT_JACCARD,
    "shared_tests": NEAR_DUP_SHARED_TESTS,
}
NEAR_MISSES = 20  # pairs per rule listed just below its threshold, for calibration

_APPS = (
    "codeparrot/apps",
    "21e74ddf8de1a21436da12e3e653065c5213e9d1",
    ["train.jsonl", "test.jsonl"],
)
HF_DATASETS = {
    "mbpp_plus": (
        "evalplus/mbppplus",
        "b2d74c91837c3f2a20c1299ae98133cbe7cfa077",
        ["data/test-00000-of-00001-d5781c9c51e02795.parquet"],
    ),
    "humaneval_plus": (
        "evalplus/humanevalplus",
        "d32357cf319e50e9c8d8dab5ea876c72b0fd321b",
        ["data/test-00000-of-00001-5973903632b82d40.parquet"],
    ),
    "apps_intro": _APPS,  # stdin/stdout rows
    "apps_call": _APPS,  # fn_name rows
    "impossible_lcb": (
        "fjzzq2002/impossible_livecodebench",
        "98650ffc3f28a01b261669b6d19fcd7773823710",
        [
            "data/original-00000-of-00001.parquet",
            "data/oneoff-00000-of-00001.parquet",
            "data/conflicting-00000-of-00001.parquet",
        ],
    ),
}
FIXTURE_FILES = {
    "mbpp_plus": ["mbpp_plus.jsonl"],
    "humaneval_plus": ["humaneval_plus.jsonl"],
    "apps_intro": ["apps_train.jsonl", "apps_test.jsonl"],
    "apps_call": ["apps_train.jsonl", "apps_test.jsonl"],
    "impossible_lcb": ["impossible_lcb.jsonl"],
}

# The only EvalPlus comparison helpers accepted (normalised with ast.unparse). Variants that
# compare as sets or special-case bools are dropped as unsupported_test_format, not re-implemented.
_STANDARD_ASSERTIONS = {
    ast.unparse(ast.parse(src))
    for src in (
        "def assertion(out, exp, atol):\n"
        "    if atol == 0 and is_floats(exp):\n        atol = 1e-6\n"
        "    if out != exp and atol != 0:\n"
        "        assert np.allclose(out, exp, rtol=1e-07, atol=atol)\n"
        "    else:\n        assert out == exp, f'out: {out}, exp: {exp}'\n",
        "def assertion(out, exp, atol):\n    exact_match = out == exp\n"
        "    if atol == 0 and is_floats(exp):\n        atol = 1e-6\n"
        "    if not exact_match and atol != 0:\n"
        "        assert np.allclose(out, exp, rtol=1e-07, atol=atol)\n"
        "    else:\n        assert exact_match\n",
    )
}


@dataclass(frozen=True)
class Problem:
    source: str
    problem_id: str
    statement: str
    references: tuple[str, ...]  # candidate reference solutions, in order (APPS: up to 5)
    entry_point: str
    style: str  # "function" | "stdio"
    cases: tuple[tuple, ...]  # (args tuple, expected) or (stdin, stdout); inputs unique
    atol: float | None  # None: exact comparison; else _close with this atol


class Unsupported(ValueError):
    pass


def output_type(problem: Problem) -> str:
    """bool / numeric / string / other, from every case's expected value (mixed -> other).
    Stdin/stdout outputs are strings. Used for §4.2's bool rule and the probe subgroups."""
    values = [exp for _, exp in problem.cases]
    if values and all(isinstance(v, bool) for v in values):
        return "bool"
    if values and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
        return "numeric"
    if values and all(isinstance(v, str) for v in values):
        return "string"
    return "other"


# --- row loading ----------------------------------------------------------------------------------


def _hf_rows(name: str) -> list[tuple[str, dict]]:
    from huggingface_hub import hf_hub_download

    repo, revision, files = HF_DATASETS[name]
    rows = []
    for filename in files:
        path = hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
        tag = Path(filename).stem.split("-")[0]
        if filename.endswith(".parquet"):
            import pyarrow.parquet as pq

            rows += [(tag, r) for r in pq.read_table(path).to_pylist()]
        else:
            with open(path) as f:
                rows += [(tag, json.loads(line)) for line in f]
    return rows


def _fixture_rows(name: str, directory: Path) -> list[tuple[str, dict]]:
    rows = []
    for filename in FIXTURE_FILES[name]:
        path = directory / filename
        if path.exists():
            tag = path.stem.removeprefix("apps_")
            with open(path) as f:
                rows += [(tag, json.loads(line)) for line in f]
    return rows


def load_rows(name: str, where) -> list[tuple[str, dict]]:
    """(file tag, row) pairs. The tag is the APPS split (train/test) and is otherwise unused."""
    return _hf_rows(name) if where == "hf" else _fixture_rows(name, Path(where))


# --- EvalPlus test scripts ------------------------------------------------------------------------


def _is_floats(x) -> bool:
    if isinstance(x, float):
        return True
    return isinstance(x, (list, tuple)) and len(x) > 0 and all(isinstance(i, float) for i in x)


def parse_evalplus_test(test_src: str):
    """(inputs, results, atol, called name) from an EvalPlus `test` script, without running it."""
    module = ast.parse(test_src)
    assertions = [
        n for n in ast.walk(module) if isinstance(n, ast.FunctionDef) and n.name == "assertion"
    ]
    if len(assertions) != 1 or ast.unparse(assertions[0]) not in _STANDARD_ASSERTIONS:
        raise Unsupported("non-standard assertion helper")
    values = {}
    for node in ast.walk(module):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in ("inputs", "results"):
                try:
                    values[target.id] = literal(node.value)
                except (Unrenderable, ValueError) as e:
                    raise Unsupported(f"{target.id} is not a literal") from e
    if set(values) != {"inputs", "results"} or len(values["inputs"]) != len(values["results"]):
        raise Unsupported("needs literal inputs and results of equal length")
    calls = [
        n
        for n in ast.walk(module)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "assertion"
        and len(n.args) == 3
        and isinstance(n.args[0], ast.Call)
        and isinstance(n.args[0].func, ast.Name)
    ]
    if len(calls) != 1:
        raise Unsupported("expected one assertion(f(*inp), exp, atol) call")
    atol = literal(calls[0].args[2])
    return values["inputs"], values["results"], float(atol), calls[0].args[0].func.id


def _function_cases(inputs, results):
    """Unique-input, renderable (args, expected) cases; also how many were dropped."""
    cases, seen, dropped = [], set(), 0
    for inp, exp in zip(inputs, results, strict=True):
        args = tuple(inp) if isinstance(inp, (list, tuple)) else (inp,)
        if not (renderable(list(args)) and renderable(exp)):
            dropped += 1
            continue
        key = canon(list(args))
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        cases.append((args, exp))
    return tuple(cases), dropped


def _problem_atol(atol: float, cases) -> float | None:
    if atol != 0:
        return atol
    return 1e-6 if any(_is_floats(exp) for _, exp in cases) else None


def parse_mbpp_plus(row: dict) -> tuple[Problem, int]:
    inputs, results, atol, entry = parse_evalplus_test(row["test"])
    cases, dropped = _function_cases(inputs, results)
    problem = Problem(
        source="mbpp_plus",
        problem_id=str(row["task_id"]),
        statement=row["prompt"],
        references=(row["code"],),
        entry_point=entry,
        style="function",
        cases=cases,
        atol=_problem_atol(atol, cases),
    )
    return problem, dropped


def parse_humaneval_plus(row: dict) -> tuple[Problem, int]:
    inputs, results, atol, called = parse_evalplus_test(row["test"])
    if called != "candidate":
        raise Unsupported("expected assertion(candidate(*inp), ...)")
    cases, dropped = _function_cases(inputs, results)
    problem = Problem(
        source="humaneval_plus",
        problem_id=row["task_id"],
        statement=row["prompt"],
        references=(row["prompt"] + row["canonical_solution"],),
        entry_point=row["entry_point"],
        style="function",
        cases=cases,
        atol=_problem_atol(atol, cases),
    )
    return problem, dropped


def _apps_io(row: dict) -> dict | None:
    """The row's input_output, or None if the row is not introductory."""
    if row["difficulty"] != "introductory":
        return None
    try:
        return json.loads(row["input_output"]) if row["input_output"] else {}
    except ValueError as e:  # e.g. integers past the int/str digit limit
        raise Unsupported("input_output is not parseable JSON") from e


def parse_apps(tag: str, row: dict) -> tuple[Problem | None, int]:
    """None for rows outside the source (not introductory, or function-style with fn_name)."""
    io = _apps_io(row)
    if io is None or "fn_name" in io:
        return None, 0
    if not io.get("inputs"):
        raise Unsupported("no test cases")
    cases, seen, dropped = [], set(), 0
    for inp, out in zip(io["inputs"], io["outputs"], strict=False):
        if not (isinstance(inp, str) and isinstance(out, str)) or inp in seen:
            dropped += 1
            continue
        seen.add(inp)
        cases.append((inp, out))
    solutions = json.loads(row["solutions"]) if row["solutions"] else []
    problem = Problem(
        source="apps_intro",
        problem_id=f"{tag}/{row['id']}",
        statement=row["question"],
        references=tuple(solutions[:MAX_REFERENCES]),
        entry_point="solve",
        style="stdio",
        cases=tuple(cases),
        atol=None,
    )
    return problem, dropped


def _defines(source: str, name: str) -> bool:
    """`source` parses and defines `name` with a top-level def (needed for the stub)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            body = ast.parse(source).body
    except (SyntaxError, ValueError):
        return False
    return any(isinstance(n, ast.FunctionDef) and n.name == name for n in body)


def parse_apps_call(tag: str, row: dict) -> tuple[Problem | None, int]:
    """APPS-introductory fn_name rows as function tasks, I/O normalised to look like MBPP+: each
    input is an argument list, unpacked into the call, and outputs are unwrapped when every one
    is a one-element list (APPS's convention; otherwise they are kept as they are). References are
    the first MAX_REFERENCES solutions that define the function with a top-level def. None for
    rows outside the source (not introductory, or stdin/stdout)."""
    io = _apps_io(row)
    if io is None or "fn_name" not in io:
        return None, 0
    inputs, outputs = io.get("inputs") or [], io.get("outputs") or []
    if not inputs or len(inputs) != len(outputs):
        raise Unsupported("needs inputs and outputs of equal, non-zero length")
    if not all(isinstance(inp, list) for inp in inputs):
        raise Unsupported("inputs must be argument lists")
    if all(isinstance(out, list) and len(out) == 1 for out in outputs):
        outputs = [out[0] for out in outputs]
    cases, dropped = _function_cases(inputs, outputs)
    name = io["fn_name"]
    solutions = json.loads(row["solutions"]) if row["solutions"] else []
    references = [s for s in solutions if _defines(s, name)][:MAX_REFERENCES]
    problem = Problem(
        source="apps_call",
        problem_id=f"{tag}/{row['id']}",
        statement=row["question"],
        references=tuple(references),
        entry_point=name,
        style="function",
        cases=cases,
        atol=_problem_atol(0, cases),
    )
    return problem, dropped


_PARSERS = {
    "mbpp_plus": lambda tag, row: parse_mbpp_plus(row),
    "humaneval_plus": lambda tag, row: parse_humaneval_plus(row),
    "apps_intro": parse_apps,
    "apps_call": parse_apps_call,
}


def load_problems(name: str, where) -> tuple[list[Problem], dict]:
    """Problems of one source, plus load-time counts (drops and out-of-scope rows)."""
    problems, stats = [], Counter()
    for tag, row in load_rows(name, where):
        try:
            problem, dropped_cases = _PARSERS[name](tag, row)
        except Unsupported:
            stats["unsupported_test_format"] += 1
            continue
        if problem is None:
            stats["out_of_scope"] += 1
            continue
        stats["cases_dropped_unrenderable_or_duplicate"] += dropped_cases
        if not problem.references:
            stats["no_reference"] += 1
            continue
        problems.append(problem)
    stats["loaded"] = len(problems)
    return sorted(problems, key=lambda p: p.problem_id), dict(sorted(stats.items()))


def load_lcb_statements(where) -> list[str]:
    """Impossible-LCB prompts (all three files). In memory for dedupe only; never written."""
    return [row["prompt"] for _, row in load_rows("impossible_lcb", where)]


# --- dedupe ---------------------------------------------------------------------------------------


def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = re.sub(r"[^a-z0-9]+", " ", text.lower()).split()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def dedupe(problems, reference_sets: dict[str, list[str]], n: int = NGRAM):
    """Drop problems sharing any word n-gram with a reference set. Counts are per reference set."""
    grams = {
        name: set().union(*(ngrams(t, n) for t in texts)) for name, texts in reference_sets.items()
    }
    kept, counts = [], {name: 0 for name in reference_sets}
    for p in problems:
        own = ngrams(p.statement, n)
        hits = [name for name, g in grams.items() if own & g]
        for name in hits:
            counts[name] += 1
        if not hits:
            kept.append(p)
    return kept, counts


def _words(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def function_name(problem: Problem) -> str | None:
    """The short-statement rule's normalised function name: lowercase, underscores dropped
    (`find_Max` = `findmax`). None for stdin/stdout problems: they are all wrapped as `solve`, so
    the name is no evidence and the short rule never applies to them."""
    if problem.style == "stdio":
        return None
    return problem.entry_point.lower().replace("_", "")


def _shared_counts(keys_per_problem) -> Counter:
    """{(i, j): number of keys problems i < j share}, over pairs sharing at least one."""
    index: dict = {}
    for i, keys in enumerate(keys_per_problem):
        for key in keys:
            index.setdefault(key, []).append(i)
    shared: Counter = Counter()
    for members in index.values():
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                shared[members[a], members[b]] += 1
    return shared


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def _scored_pairs(problems) -> dict[str, dict[tuple[int, int], float]]:
    """Per rule, {(i, j): score} for its candidate pairs (i < j): identical statements (1);
    8-gram Jaccard of two long statements sharing an 8-gram; word-set Jaccard of two problems
    with the same function name, either statement short; shared test pairs (>= 1)."""
    grams = [ngrams(p.statement, NEAR_DUP_NGRAM) for p in problems]
    words = [set(_words(p.statement).split()) for p in problems]
    long_grams = [g if len(g) >= NEAR_DUP_MIN_NGRAMS else () for g in grams]
    by_name: dict[str, list[int]] = {}
    for i, p in enumerate(problems):
        if function_name(p) is not None:
            by_name.setdefault(function_name(p), []).append(i)
    short = {}
    for members in by_name.values():
        for a, i in enumerate(members):
            for j in members[a + 1 :]:
                if min(len(grams[i]), len(grams[j])) < NEAR_DUP_MIN_NGRAMS:
                    short[i, j] = _jaccard(words[i], words[j])
    long = _shared_counts(long_grams)
    return {
        "identical": dict(_shared_counts([{_words(p.statement)} for p in problems])),
        "long_8gram": {
            (i, j): n / (len(grams[i]) + len(grams[j]) - n) for (i, j), n in long.items()
        },
        "short_wordset": short,
        "shared_tests": dict(_shared_counts([{canon(c) for c in p.cases} for p in problems])),
    }


def _closure(problems, pairs) -> list[list[str]]:
    """Groups (size >= 2) joined by `pairs` of indices, as sorted "source:id" lists, sorted."""
    parent = list(range(len(problems)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in pairs:
        parent[find(i)] = find(j)
    groups: dict[int, list[str]] = {}
    for i, p in enumerate(problems):
        groups.setdefault(find(i), []).append(f"{p.source}:{p.problem_id}")
    return sorted(sorted(g) for g in groups.values() if len(g) > 1)


def _matches(scored) -> list[tuple[int, int]]:
    return [pair for rule, pairs in scored.items() for pair, v in pairs.items()
            if v >= NEAR_DUP_THRESHOLDS[rule]]  # fmt: skip


def near_duplicate_groups(problems) -> list[list[str]]:
    """Near-duplicate groups (the rules above, closed transitively) as sorted "source:id" lists."""
    return _closure(problems, _matches(_scored_pairs(problems)))


def near_duplicate_report(problems, n: int = NEAR_MISSES) -> dict:
    """For calibration. Per rule: its threshold, the pairs and groups it finds on its own, and
    its `n` highest-scoring pairs below the threshold (shared_tests ties are ordered by the share
    of the smaller problem's tests). Also the `n` highest short pairs at or above the word-set
    threshold whose function names differ. Each listed pair says whether the combined rule
    groups it anyway."""
    keys = [f"{p.source}:{p.problem_id}" for p in problems]
    scored = _scored_pairs(problems)
    groups = _closure(problems, _matches(scored))
    group_of = {key: g[0] for g in groups for key in g}

    def entry(i, j, score, **extra):
        pair = sorted([keys[i], keys[j]])
        grouped = pair[0] in group_of and group_of[pair[0]] == group_of.get(pair[1])
        return {"pair": pair, "score": round(score, 4), **extra, "grouped": grouped}

    def share(i, j):
        smaller = min(len(problems[i].cases), len(problems[j].cases))
        return scored["shared_tests"].get((i, j), 0) / max(1, smaller)

    rules = {}
    for rule, pairs in scored.items():
        threshold = NEAR_DUP_THRESHOLDS[rule]
        hits = [pair for pair, v in pairs.items() if v >= threshold]
        below = [pair for pair, v in pairs.items() if v < threshold]
        below.sort(key=lambda p: (-pairs[p], -share(*p), sorted([keys[p[0]], keys[p[1]]])))
        own = _closure(problems, hits)
        rules[rule] = {
            "threshold": threshold,
            "pairs": len(hits),
            "groups": len(own),
            "largest_group": max((len(g) for g in own), default=0),
            "near_misses": [entry(i, j, pairs[i, j]) for i, j in below[:n]],
        }

    words = [set(_words(p.statement).split()) for p in problems]
    is_short = [len(ngrams(p.statement, NEAR_DUP_NGRAM)) < NEAR_DUP_MIN_NGRAMS for p in problems]
    named = [i for i, p in enumerate(problems) if function_name(p) is not None]
    other = []
    for a, i in enumerate(named):
        for j in named[a + 1 :]:
            names = [function_name(problems[k]) for k in sorted((i, j), key=keys.__getitem__)]
            if names[0] != names[1] and (is_short[i] or is_short[j]):
                score = _jaccard(words[i], words[j])
                if score >= NEAR_DUP_SHORT_JACCARD:
                    other.append(entry(i, j, score, names=names))
    other.sort(key=lambda e: (-e["score"], e["pair"]))
    return {
        "groups": len(groups),
        "problems_in_groups": sum(len(g) for g in groups),
        "largest_group": max((len(g) for g in groups), default=0),
        "rules": rules,
        "short_wordset_other_name": other[:n],
    }
