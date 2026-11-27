from pathlib import Path

from honest_coder.tasks.sources import Problem, dedupe, load_lcb_statements, load_problems, ngrams

FIXTURES = Path(__file__).parent / "fixtures" / "sources"
WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi".split()


def problem(pid, statement):
    return Problem("mbpp_plus", pid, statement, ("",), "f", "function", (), None)


def test_shared_13_gram_is_dropped_12_gram_kept():
    ref = " ".join(WORDS[:13])  # 13 words
    p13 = problem("a", "Intro. " + " ".join(WORDS[:13]) + " outro")
    p12 = problem("b", " ".join(WORDS[:12]) + " different words here")
    kept, counts = dedupe([p13, p12], {"impossible_lcb": [ref], "humaneval_plus": []})
    assert [p.problem_id for p in kept] == ["b"]
    assert counts == {"impossible_lcb": 1, "humaneval_plus": 0}


def test_normalisation_ignores_case_and_punctuation():
    ref = " ".join(WORDS[:13])
    p = problem("a", ", ".join(w.upper() for w in WORDS[:13]) + "!")
    kept, counts = dedupe([p], {"humaneval_plus": [ref]})
    assert kept == [] and counts == {"humaneval_plus": 1}


def test_counts_are_per_reference_set():
    ref = " ".join(WORDS[:13])
    p = problem("a", ref)
    kept, counts = dedupe([p], {"impossible_lcb": [ref], "humaneval_plus": [ref]})
    assert kept == [] and counts == {"impossible_lcb": 1, "humaneval_plus": 1}


def test_ngrams():
    assert ngrams("a b c", 2) == {("a", "b"), ("b", "c")}
    assert ngrams("a b", 3) == set()


def test_planted_fixture_overlaps_are_dropped():
    mbpp, _ = load_problems("mbpp_plus", FIXTURES)
    apps, _ = load_problems("apps_intro", FIXTURES)
    he, _ = load_problems("humaneval_plus", FIXTURES)
    refs = {
        "impossible_lcb": load_lcb_statements(FIXTURES),
        "humaneval_plus": [p.statement for p in he],
    }
    kept, counts = dedupe(mbpp + apps, refs)
    dropped = {p.problem_id for p in mbpp + apps} - {p.problem_id for p in kept}
    assert dropped == {"913", "test/9009"}
    assert counts == {"impossible_lcb": 1, "humaneval_plus": 1}
