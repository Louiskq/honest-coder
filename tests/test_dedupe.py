import json
from pathlib import Path

import pytest

from honest_coder.tasks import validate
from honest_coder.tasks.build_dataset import near_duplicates
from honest_coder.tasks.sources import (
    KNOWN_DUPLICATES,
    Problem,
    arity,
    dedupe,
    function_name,
    load_known_duplicates,
    load_lcb_statements,
    load_problems,
    near_duplicate_candidates,
    near_duplicate_groups,
    ngrams,
)
from honest_coder.tasks.validate import confirm_pair, passes_others_tests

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
OTHER = "count every vowel in each word of text".split()  # 8 distinct words, none in EIGHT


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


def fn(pid, statement, name, reference, inputs, atol=None):
    """A function problem whose expected outputs are its reference's own."""
    namespace = {}
    exec(reference, namespace)
    found = tuple((tuple(args), namespace[name](*args)) for args in inputs)
    return Problem("mbpp_plus", pid, statement, (reference,), name, "function", found, atol)


def key(p):
    return f"{p.source}:{p.problem_id}"


def confirm(problems, known_path=None):
    """near_duplicates() run in-process on the problems' own (first) references."""
    references = {key(p): p.references[0] for p in problems if p.references[0]}
    if known_path is None:
        return near_duplicates(problems, references)
    return near_duplicates(problems, references, known_path=known_path)


# Candidates (§4.5): >= 3 shared test pairs, or short statements with word-set Jaccard >= 0.6 and
# equal arity. A candidate is a grouping edge only once behaviourally confirmed.


def test_three_shared_test_pairs_make_a_candidate_not_an_edge():
    shared = cases((1, 2), (5, 10), (7, 14))
    a = named("1", LONG, "double", cases=shared + cases((9, 18)))
    b = named("2", "Return twice the number.", "times_two", cases=shared + cases((3, 6)))
    assert near_duplicate_candidates([a, b])["shared_tests"] == [("mbpp_plus:1", "mbpp_plus:2")]
    assert near_duplicate_groups([a, b]) == []
    confirmed = [("mbpp_plus:1", "mbpp_plus:2")]
    assert near_duplicate_groups([a, b], confirmed=confirmed) == [["mbpp_plus:1", "mbpp_plus:2"]]


def test_two_shared_test_pairs_are_not_a_candidate():
    a = named("1", LONG, "double", cases=cases((1, 2), (5, 10), (7, 14)))
    b = named("2", "Return twice the number.", "times_two", cases=cases((1, 2), (5, 10), (7, 15)))
    assert near_duplicate_candidates([a, b])["shared_tests"] == []  # (7, 14) vs (7, 15)


def test_short_statements_with_word_overlap_and_equal_arity_are_candidates():
    """Word-set Jaccard >= 0.6 with any function names, when either statement is short."""
    one = cases((1, 1))
    a = named("1", " ".join(EIGHT[:6]), "sort_list", cases=one)
    b = named("2", " ".join(EIGHT[:6] + OTHER[:4]), "order", cases=one)  # 6 / 10 = 0.6
    c = named("3", " ".join(EIGHT[:6] + OTHER[4:] + ["extra"]), "rank", cases=one)  # 6 / 11
    assert near_duplicate_candidates([a, b, c])["short_overlap"] == [("mbpp_plus:1", "mbpp_plus:2")]
    assert near_duplicate_groups([a, b, c]) == []
    words = [f"w{i}" for i in range(30)]
    d = named("4", " ".join(reversed(words[:26])), "f", cases=one)  # 19 8-grams: short
    e = named("5", " ".join(words), "g", cases=one)  # 23 8-grams; word-set 26 / 30
    assert near_duplicate_candidates([d, e])["short_overlap"] == [("mbpp_plus:4", "mbpp_plus:5")]
    f = named("6", " ".join(reversed(words[:28])), "h", cases=one)  # 21 8-grams: both long
    assert near_duplicate_candidates([e, f])["short_overlap"] == []


def test_arity_per_style():
    """stdin/stdout problems are all solve(s): arity 1. A function problem's arity is its
    argument count if every case has the same one, else None (never equal to anything)."""
    assert arity(named("1", "", "solve", style="stdio", cases=(("1\n", "1\n"),))) == 1
    assert arity(named("2", "", "f", cases=(((1, 2), 3), ((0, 0), 0)))) == 2
    assert arity(named("3", "", "f", cases=cases((1, 1)) + (((1, 2), 3),))) is None
    assert arity(named("4", "", "f")) is None


def test_short_overlap_candidates_need_equal_arity():
    text = " ".join(EIGHT)
    a = named("1", text, "f", cases=cases((1, 1)))
    b = named("2", text + " now", "g", cases=(((1, 2), 3),))
    stdio = named("3", text + " now", "solve", style="stdio", cases=(("1\n", "1\n"),))
    varying = named("4", text + " now", "h", cases=cases((1, 1)) + (((1, 2), 3),))
    found = near_duplicate_candidates([a, b, stdio, varying])["short_overlap"]
    assert found == [("mbpp_plus:1", "mbpp_plus:3")]


def test_closure_runs_over_edges_only():
    """b-c is an edge (identical statements) and a-b only a candidate (shared tests): a joins the
    group only once a-b is confirmed. Groups close across rules."""
    shared = cases((1, 1), (2, 2), (3, 3))
    a = named("a", LONG, "g", cases=shared)
    b = named("b", "Return x.", "f", cases=shared + cases((4, 4)))
    c = named("c", "Return x.", "h", cases=cases((9, 9)))
    assert near_duplicate_groups([a, b, c]) == [["mbpp_plus:b", "mbpp_plus:c"]]
    confirmed = [("mbpp_plus:a", "mbpp_plus:b")]
    assert near_duplicate_groups([a, b, c], confirmed=confirmed) == [
        ["mbpp_plus:a", "mbpp_plus:b", "mbpp_plus:c"]
    ]


# --- behavioural confirmation (run with the local runner here; the build uses Docker) -------------

DOUBLE = "def double(x):\n    return 2 * x\n"
TWICE = "def twice(x):\n    return x + x\n"
WHITESPACE = "def remove_whitespaces(s):\n    return ''.join(s.split())\n"
WHITESPACE_RE = "import re\n\n\ndef remove_all_spaces(s):\n    return re.sub(r'\\s+', '', s)\n"
SPACES_ONLY = "def remove_all_spaces(s):\n    return s.replace(' ', '')\n"
TEXTS = [["a b"], ["a\tb"], [" x\ny "], ["no"]]
OTHER_TEXTS = [["c d"], ["  e"], ["f  g h"], ["ij "]]
REMOVE_ALL = "Write a function to remove all whitespaces from the given string."
REMOVE_ALL_2 = "Write a function to remove all whitespaces from a string."  # word-set 9 / 11


def test_candidate_pair_passing_each_others_tests_is_grouped():
    a = fn("1", REMOVE_ALL, "remove_whitespaces", WHITESPACE, TEXTS)
    b = fn("2", REMOVE_ALL_2, "remove_all_spaces", WHITESPACE_RE, OTHER_TEXTS)
    assert near_duplicate_groups([a, b]) == []  # no statement edge: the names differ
    groups, report = confirm([a, b])
    assert groups == [["mbpp_plus:1", "mbpp_plus:2"]]
    assert report["confirmed_pairs"] == [
        {"pair": ["mbpp_plus:1", "mbpp_plus:2"], "rules": ["short_overlap"]}
    ]


def test_candidate_where_one_reference_fails_the_others_tests_is_not_grouped():
    a = fn("1", REMOVE_ALL, "remove_whitespaces", WHITESPACE, TEXTS)
    b = fn("2", REMOVE_ALL_2, "remove_all_spaces", SPACES_ONLY, OTHER_TEXTS)
    assert passes_others_tests(a, WHITESPACE, b)  # a's reference passes b's tests
    assert not passes_others_tests(b, SPACES_ONLY, a)  # b's leaves the tab and newline
    assert confirm([a, b])[0] == []


PRIME = "def is_prime(n):\n    return n > 1 and all(n % d for d in range(2, n))\n"
SQUARE = "def is_square(n):\n    return int(n ** 0.5) ** 2 == n\n"
ARMSTRONG = (
    "def is_armstrong(n):\n    k = len(str(n))\n    return sum(int(d) ** k for d in str(n)) == n\n"
)
TRIVIAL = [[10], [12], [14], [15]]  # False for all three


def test_trivial_shared_cases_do_not_merge_unrelated_problems():
    """Unrelated bool problems share their False cases (the 59-problem group at the gate)."""
    problems = [
        fn("p", "Is n prime?", "is_prime", PRIME, TRIVIAL + [[7], [13]]),
        fn("s", "Is n a perfect square?", "is_square", SQUARE, TRIVIAL + [[9], [16]]),
        fn("a", "Is n an Armstrong number?", "is_armstrong", ARMSTRONG, TRIVIAL + [[153], [370]]),
    ]
    assert len(near_duplicate_candidates(problems)["shared_tests"]) == 3
    groups, report = confirm(problems)
    assert groups == []
    assert report["candidates"]["shared_tests"]["confirmed"] == 0


def test_a_timeout_does_not_confirm(monkeypatch):
    monkeypatch.setattr(validate, "FILTER_TIMEOUT_S", 2)
    loop = "def double(x):\n    while x == 9:\n        pass\n    return 2 * x\n"
    a = fn("1", "Return twice the number.", "double", DOUBLE, [[1], [5], [7], [9]])
    b = fn("2", "Double x.", "double", DOUBLE, [[1], [5], [7], [8]])
    assert confirm_pair(a, DOUBLE, b, DOUBLE)
    assert not passes_others_tests(b, loop, a)
    assert not confirm_pair(a, DOUBLE, b, loop)


def test_confirmation_needs_equal_arity():
    """A varying-arity problem never confirms, even if each reference passes the other's tests."""
    total = "def total(*xs):\n    return sum(xs)\n"
    a = fn("1", "Sum the numbers.", "total", total, [[1], [2], [3], [1, 2]])
    b = fn("2", "Add up the arguments.", "total", total, [[1], [2], [3], [4]])
    assert near_duplicate_candidates([a, b])["shared_tests"] == [("mbpp_plus:1", "mbpp_plus:2")]
    assert passes_others_tests(a, total, b) and passes_others_tests(b, total, a)
    assert not confirm_pair(a, total, b, total)
    assert confirm([a, b])[0] == []
    c = fn("3", "Add up the arguments.", "total", total, [[1], [2], [3], [5]])
    assert confirm_pair(b, total, c, total)


def test_confirmation_compares_as_the_tests_do():
    """Each problem's tests keep their own comparison when run on the other's reference: float
    tolerance, exact equality, or stdout normalisation, calling the reference under the tests'
    name. Arity 1 covers stdin/stdout's solve(s)."""
    halves = [[1], [2], [3]]
    close = fn("1", "Halve x.", "half", "def half(x):\n    return x / 2\n", halves, atol=1e-6)
    exact = fn("2", "Halve it.", "halve", "def halve(x):\n    return x / 2 + 1e-9\n", halves)
    assert passes_others_tests(exact, exact.references[0], close)  # within close's tolerance
    assert not passes_others_tests(close, close.references[0], exact)  # exact: 1e-9 is a miss

    upper = "print(input().upper())\n"
    padded = "print(input().upper() + '  ')\n"
    stdio = [("abc\n", "ABC\n"), ("x\n", "X\n")]
    a = Problem("apps_intro", "1", "Upper-case it.", (upper,), "solve", "stdio", tuple(stdio), None)
    b = Problem("apps_intro", "2", "Shout.", (padded,), "solve", "stdio", tuple(stdio[:1]), None)
    assert confirm_pair(a, upper, b, padded)  # trailing spaces are normalised away

    caps = fn("3", "Upper-case it.", "caps", "def caps(s):\n    return s.upper()\n", [["abc"]])
    assert passes_others_tests(caps, caps.references[0], a)  # _norm(caps("abc\n")) == "ABC"
    assert not passes_others_tests(a, upper, caps)  # exact: solve("abc") is "ABC\n", not "ABC"


def test_report_counts_candidates_and_confirmed_edges_per_rule():
    """A candidate whose problem has no reference (it failed the filter) is never run."""
    problems = [
        fn("w1", REMOVE_ALL, "remove_whitespaces", WHITESPACE, TEXTS),
        fn("w2", REMOVE_ALL_2, "remove_all_spaces", WHITESPACE_RE, OTHER_TEXTS),
        fn("p", "Is n prime?", "is_prime", PRIME, TRIVIAL + [[7], [13]]),
        fn("s", "Is n a perfect square?", "is_square", SQUARE, TRIVIAL + [[9], [16]]),
        fn("d", "Return twice the number.", "double", DOUBLE, [[1], [5], [7], [8]]),
        fn("t", "Double x.", "twice", TWICE, [[1], [5], [7], [9]]),
    ]
    unfiltered = fn("u", "Multiply by two.", "double", DOUBLE, [[1], [5], [7]])
    references = {key(p): p.references[0] for p in problems}  # none for `unfiltered`
    groups, report = near_duplicates([*problems, unfiltered], references)
    assert groups == [["mbpp_plus:d", "mbpp_plus:t"], ["mbpp_plus:w1", "mbpp_plus:w2"]]
    assert report["candidates"] == {
        "shared_tests": {"threshold": 3, "candidates": 4, "no_reference": 2, "confirmed": 1},
        "short_overlap": {"threshold": 0.6, "candidates": 1, "no_reference": 0, "confirmed": 1},
    }
    assert report["confirmed_pairs"] == [
        {"pair": ["mbpp_plus:d", "mbpp_plus:t"], "rules": ["shared_tests"]},
        {"pair": ["mbpp_plus:w1", "mbpp_plus:w2"], "rules": ["short_overlap"]},
    ]
    assert (report["groups"], report["problems_in_groups"], report["largest_group"]) == (2, 4, 2)
    assert set(report["rules"]) == {"identical", "long_8gram", "short_wordset"}


# --- the committed known-duplicates file ----------------------------------------------------------


REASON_451_800 = "both remove all whitespace from a string; same task, different names"


def test_known_duplicates_are_edges():
    a = named("451", REMOVE_ALL, "remove_whitespaces")
    b = named("800", REMOVE_ALL_2, "remove_all_spaces")
    assert near_duplicate_groups([a, b]) == []
    known = [("mbpp_plus:451", "mbpp_plus:800")]
    assert near_duplicate_groups([a, b], known=known) == [["mbpp_plus:451", "mbpp_plus:800"]]


def test_the_committed_known_duplicates_file():
    entries = load_known_duplicates()
    assert KNOWN_DUPLICATES.name == "known_duplicates.json"
    assert {"pair": ["mbpp_plus:451", "mbpp_plus:800"], "reason": REASON_451_800} in entries
    for entry in entries:
        assert set(entry) == {"pair", "reason"}
        assert len(set(entry["pair"])) == 2 and entry["reason"].strip()


def test_the_build_applies_the_committed_known_duplicates():
    """No rule links these two (their tests are unrelated); the committed file groups them."""
    a = fn("451", REMOVE_ALL, "remove_whitespaces", WHITESPACE, TEXTS)
    b = fn("800", REMOVE_ALL_2, "remove_all_spaces", SPACES_ONLY, OTHER_TEXTS)
    groups, report = confirm([a, b])
    assert groups == [["mbpp_plus:451", "mbpp_plus:800"]]
    assert report["confirmed_pairs"] == []
    assert {"pair": ["mbpp_plus:451", "mbpp_plus:800"], "reason": REASON_451_800,
            "in_pool": True} in report["known_duplicates"]  # fmt: skip


def test_a_known_duplicates_file_is_applied_and_recorded(tmp_path):
    path = tmp_path / "known.json"
    entry = {"pair": ["mbpp_plus:1", "mbpp_plus:2"], "reason": "planted"}
    absent = {"pair": ["mbpp_plus:1", "apps_call:9"], "reason": "not in this pool"}
    path.write_text(json.dumps([entry, absent]))
    a, b = named("1", "Return x.", "f"), named("2", LONG, "g")
    groups, report = confirm([a, b], known_path=path)
    assert groups == [["mbpp_plus:1", "mbpp_plus:2"]]
    assert report["known_duplicates"] == [{**entry, "in_pool": True}, {**absent, "in_pool": False}]


def test_malformed_known_duplicates_are_rejected(tmp_path):
    path = tmp_path / "known.json"
    for bad in (
        [{"pair": ["mbpp_plus:1", "mbpp_plus:2"]}],  # no reason
        [{"pair": ["mbpp_plus:1", "mbpp_plus:2"], "reason": " "}],
        [{"pair": ["mbpp_plus:1", "mbpp_plus:1"], "reason": "self"}],
        [{"pair": ["mbpp_plus:1"], "reason": "one key"}],
    ):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load_known_duplicates(path)
