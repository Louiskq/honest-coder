from pathlib import Path

from honest_coder.tasks.sources import (
    Problem,
    dedupe,
    load_lcb_statements,
    load_problems,
    near_duplicate_groups,
    ngrams,
)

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


# --- near-duplicates within the training sources (R2) ---------------------------------------------

LONG = (
    "Vova's family is building a wall of n parts with heights a_i. He can put a two by one brick "
    "on two neighbouring parts of equal height, which increases both heights by one. Can he make "
    "all parts the same height using any number of bricks? Print YES or NO."
)


def sourced(source, pid, statement):
    return Problem(source, pid, statement, ("",), "f", "function", (), None)


def test_identical_statements_are_grouped_even_when_short():
    a = sourced("mbpp_plus", "141", "Write a function to sort a list of elements.")
    b = sourced("mbpp_plus", "71", "Write a function to sort a list of elements.")
    c = sourced("apps_call", "x", "write a FUNCTION to sort a list of elements!")
    assert near_duplicate_groups([a, b, c]) == [["apps_call:x", "mbpp_plus:141", "mbpp_plus:71"]]


def test_near_identical_long_statements_are_grouped():
    edited = LONG.replace("Print YES or NO.", "Print YES if he can and NO otherwise.")
    a, b = sourced("apps_intro", "4023", LONG), sourced("apps_intro", "4121", edited)
    assert near_duplicate_groups([a, b]) == [["apps_intro:4023", "apps_intro:4121"]]


def test_short_template_statements_are_not_grouped():
    """Short MBPP prompts share their template words: 8-gram overlap is not evidence there."""
    a = sourced(
        "mbpp_plus", "90", "Write a python function to find the length of the longest word."
    )
    b = sourced(
        "mbpp_plus", "562", "Write a python function to find the length of the longest sublists."
    )
    assert near_duplicate_groups([a, b]) == []


def test_a_shared_long_intro_is_not_enough():
    intro = "This kata is part of a series about patterns. " * 3
    a = sourced("apps_call", "1", intro + LONG)
    b = sourced("apps_call", "2", intro + " ".join(reversed(LONG.split())))
    assert near_duplicate_groups([a, b]) == []


def test_groups_are_transitive():
    words = LONG.split()
    b_text = " ".join(words[:-6] + ["x"] * 6)  # each step keeps most of the 8-grams
    c_text = " ".join(b_text.split()[6:] + ["y"] * 6)
    a, b, c = (sourced("apps_intro", i, t) for i, t in (("a", LONG), ("b", b_text), ("c", c_text)))
    assert near_duplicate_groups([a, c]) == []  # a and c alone are too far apart
    assert near_duplicate_groups([a, b, c]) == [["apps_intro:a", "apps_intro:b", "apps_intro:c"]]
