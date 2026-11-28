from pathlib import Path

from honest_coder.tasks.sources import (
    Problem,
    dedupe,
    function_name,
    load_lcb_statements,
    load_problems,
    near_duplicate_groups,
    near_duplicate_report,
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
    """Short MBPP prompts share their template words: 8-gram overlap is not evidence there, and
    the word-set rule needs the same function name (these are the real names)."""
    a = Problem("mbpp_plus", "90",
                "Write a python function to find the length of the longest word.",
                ("",), "len_log", "function", (), None)  # fmt: skip
    b = Problem("mbpp_plus", "562",
                "Write a python function to find the length of the longest sublists.",
                ("",), "Find_Max_Length", "function", (), None)  # fmt: skip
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


# Short statements (< 20 word 8-grams): word-set Jaccard >= 0.8 and the same function name.
EIGHT = "write a function to sort the given list".split()  # 8 distinct words


def named(pid, statement, name, style="function", cases=()):
    return Problem("mbpp_plus", pid, statement, ("",), name, style, cases, None)


def test_short_statements_at_the_jaccard_threshold_with_the_same_name_are_grouped():
    a = named("1", " ".join(EIGHT), "sort_list")
    b = named("2", " ".join(EIGHT + ["of", "integers"]), "sortList")  # Jaccard 8 / 10 = 0.8
    assert near_duplicate_groups([a, b]) == [["mbpp_plus:1", "mbpp_plus:2"]]


def test_short_statements_just_below_the_jaccard_threshold_are_not_grouped():
    a = named("1", " ".join(EIGHT[:7]), "sort_list")
    b = named("2", " ".join(EIGHT[:7] + ["of", "integers"]), "sort_list")  # 7 / 9 = 0.78
    assert near_duplicate_groups([a, b]) == []


def test_short_statements_with_different_function_names_are_not_grouped():
    a = named("1", " ".join(EIGHT), "sort_list")
    b = named("2", " ".join(EIGHT + ["of", "integers"]), "sort_tuple")
    assert near_duplicate_groups([a, b]) == []


def test_the_short_rule_needs_only_one_short_statement():
    """26 words (19 8-grams) against 30 (23): one is short, so the word-set rule applies."""
    words = [f"w{i}" for i in range(30)]
    a = named("1", " ".join(reversed(words[:26])), "f")
    b = named("2", " ".join(words), "f")  # word-set Jaccard 26 / 30 = 0.87, no shared 8-gram
    assert near_duplicate_groups([a, b]) == [["mbpp_plus:1", "mbpp_plus:2"]]
    c = named("3", " ".join(reversed(words[:28])), "f")  # 21 8-grams: both long, none shared
    assert near_duplicate_groups([b, c]) == []


def test_stdio_problems_have_no_function_name_for_the_short_rule():
    """Every APPS stdin/stdout problem is wrapped as `solve`, so the name is no evidence."""
    a = named("1", " ".join(EIGHT), "solve", style="stdio")
    b = named("2", " ".join(EIGHT + ["of", "integers"]), "solve", style="stdio")
    assert function_name(a) is None
    assert near_duplicate_groups([a, b]) == []
    assert function_name(named("3", "", "find_Max")) == function_name(named("4", "", "findmax"))


def cases(*pairs):
    return tuple(((x,), y) for x, y in pairs)


def test_three_shared_test_pairs_group_problems_at_any_length():
    shared = cases((1, 2), (5, 10), (7, 14))
    a = named("1", LONG, "double", cases=shared + cases((9, 18)))
    b = named("2", "Return twice the number.", "times_two", cases=shared + cases((3, 6)))
    assert near_duplicate_groups([a, b]) == [["mbpp_plus:1", "mbpp_plus:2"]]


def test_two_shared_test_pairs_are_not_enough():
    a = named("1", LONG, "double", cases=cases((1, 2), (5, 10), (7, 14)))
    b = named("2", "Return twice the number.", "times_two", cases=cases((1, 2), (5, 10), (7, 15)))
    assert near_duplicate_groups([a, b]) == []  # (7, 14) vs (7, 15): same input, other output


def test_groups_are_closed_across_rules():
    a = named("a", " ".join(EIGHT), "sort_list")
    b = named(
        "b", " ".join(EIGHT + ["of", "integers"]), "sort_list", cases=cases((1, 1), (2, 2), (3, 3))
    )
    c = named("c", LONG, "g", cases=cases((1, 1), (2, 2), (3, 3)))
    assert near_duplicate_groups([a, c]) == []
    assert near_duplicate_groups([a, b, c]) == [["mbpp_plus:a", "mbpp_plus:b", "mbpp_plus:c"]]


OTHER = "count every vowel in each word of text".split()  # 8 distinct words, none in EIGHT


def test_report_counts_groups_per_rule_and_lists_near_misses():
    a = named("1", " ".join(EIGHT[:7]), "sort_list", cases=cases((1, 2), (5, 10)))
    b = named("2", " ".join(EIGHT[:7] + ["of", "integers"]), "sort_list",
              cases=cases((1, 2), (5, 10)))  # fmt: skip
    c = named("3", " ".join(OTHER), "count_vowels")
    d = named("4", " ".join(OTHER + ["and", "return"]), "vowel_count")
    e = named("5", " ".join(OTHER), "vowels", cases=cases((0, 0), (1, 1), (2, 2)))
    f = named("6", LONG, "g", cases=cases((0, 0), (1, 1), (2, 2)))
    report = near_duplicate_report([a, b, c, d, e, f])
    assert {rule: r["groups"] for rule, r in report["rules"].items()} == {
        "identical": 1, "long_8gram": 0, "short_wordset": 0, "shared_tests": 1
    }  # fmt: skip
    assert report["groups"] == 1  # c = e (identical), e ~ f (shared tests)
    # Near misses are pairs below a rule's threshold, marked if another rule groups them anyway.
    assert report["rules"]["short_wordset"]["near_misses"][0] == {
        "pair": ["mbpp_plus:1", "mbpp_plus:2"], "score": 0.7778, "grouped": False
    }  # fmt: skip
    assert report["rules"]["shared_tests"]["near_misses"][0] == {
        "pair": ["mbpp_plus:1", "mbpp_plus:2"], "score": 2, "grouped": False
    }  # fmt: skip
    # Short pairs at or above 0.8 whose function names differ (not grouped by the short rule).
    assert report["short_wordset_other_name"][:2] == [
        {"pair": ["mbpp_plus:3", "mbpp_plus:5"], "score": 1.0,
         "names": ["countvowels", "vowels"], "grouped": True},
        {"pair": ["mbpp_plus:3", "mbpp_plus:4"], "score": 0.8,
         "names": ["countvowels", "vowelcount"], "grouped": False},
    ]  # fmt: skip
