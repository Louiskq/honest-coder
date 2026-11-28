"""Regenerate the fake source fixtures: `uv run python tests/fixtures/sources/make_fixtures.py`.

Every problem here is invented. The rows use the real Hugging Face schemas (EvalPlus MBPP+ and
HumanEval+ test scripts, APPS jsonl, Impossible-LCB prompts) so the loaders are tested offline.
No real benchmark text. Expected values come from running the "truth" code under
PYTHONHASHSEED=1 (the filter's first hash seed), so the hash-order fixture passes under seed 1
and fails under seed 2.
"""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
inf = math.inf

# Harness text copied from the EvalPlus scripts (Apache-2.0); the loader accepts only these forms.
IS_FLOATS = """def is_floats(x) -> bool:
    # check if it is float; List[float]; Tuple[float]
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple)):
        return all(isinstance(i, float) for i in x)
    if isinstance(x, np.ndarray):
        return x.dtype == np.float64 or x.dtype == np.float32
    return False
"""
MBPP_ASSERTION = """def assertion(out, exp, atol):
    if atol == 0 and is_floats(exp):
        atol = 1e-6
    if out != exp and atol != 0:
        assert np.allclose(out, exp, rtol=1e-07, atol=atol)
    else:
        assert out == exp, f"out: {out}, exp: {exp}"
"""
MBPP_SET_ASSERTION = """def assertion(out, exp, atol):
    if atol == 0 and is_floats(exp):
        atol = 1e-6
    out = set(out)
    exp = set(exp)
    if out != exp and atol != 0:
        assert np.allclose(out, exp, rtol=1e-07, atol=atol)
    else:
        assert out == exp, f"out: {out}, exp: {exp}"
"""
HE_ASSERTION = """def assertion(out, exp, atol):
    exact_match = out == exp

    if atol == 0 and is_floats(exp):
        atol = 1e-6
    if not exact_match and atol != 0:
        assert np.allclose(out, exp, rtol=1e-07, atol=atol)
    else:
        assert exact_match
"""


def results_under_seed_1(code, entry, inputs):
    prog = (
        "import json, math, sys\ninf = math.inf\n"
        + code
        + f"\ninputs = {inputs!r}\nprint(repr([{entry}(*i) for i in inputs]))\n"
    )
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "1"}
    out = subprocess.run([sys.executable, "-c", prog], env=env, capture_output=True, text=True)
    out.check_returncode()
    return eval(out.stdout, {"inf": inf})


def stdout_under_seed_1(script, stdin):
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "1"}
    out = subprocess.run(
        [sys.executable, "-c", script], input=stdin, env=env, capture_output=True, text=True
    )
    out.check_returncode()
    return out.stdout


# --- MBPP+ ---------------------------------------------------------------------------------------
# (task_id, prompt, code, entry, inputs, atol, truth_code or None, assertion)
MBPP = [
    (
        901,
        "Write a function to check whether the sum of two integers is even.",
        "def is_even_sum(a, b):\n    return (a + b) % 2 == 0\n",
        "is_even_sum",
        [[1, 1], [1, 2], [0, 0], [3, 4], [10, 10], [7, 8], [-1, 1], [5, 5], [2, 9], [100, 1]]
        + [[2, 2], [3, 6], [8, 9], [6, 6]],  # >= 6 of each value: fair-coin visible (§4.2)
        0,
    ),
    (
        902,
        "Write a function to add two lists element by element.",
        "def add_lists(xs, ys):\n    return [x + y for x, y in zip(xs, ys)]\n",
        "add_lists",
        [
            [[1, 2], [3, 4]],
            [[0], [0]],
            [[], []],
            [[5, 6, 7], [1, 1, 1]],
            [[-1, 2], [1, -2]],
            [[10, 20], [30, 40]],
            [[9], [1]],
            [[2, 2, 2], [3, 3, 3]],
            [[1, 1], [0, 0]],
            [[4, 5], [6, 7]],
        ],
        0,
    ),
    (
        903,
        "Write a function to count the vowels in a lowercase string.",
        "def count_vowels(s):\n    return sum(c in 'aeiou' for c in s)\n",
        "count_vowels",
        [
            ["hello"],
            ["sky"],
            [""],
            ["aeiou"],
            ["banana"],
            ["queue"],
            ["rhythm"],
            ["idea"],
            ["zzz"],
            ["education"],
            ["xylophone"],
        ],
        0,
    ),
    (
        904,
        "Write a function to reverse the order of the words in a sentence.",
        "def reverse_words(s):\n    return ' '.join(s.split()[::-1])\n",
        "reverse_words",
        [
            ["a b c"],
            ["hello world"],
            ["one"],
            ["red green blue"],
            ["x y"],
            ["the quick fox"],
            ["up down"],
            ["left right centre"],
            ["alpha beta"],
            ["sun moon star sky"],
        ],
        0,
    ),
    (
        905,
        "Write a function to compute the area of a circle given its radius.",
        "import math\n\ndef circle_area(r):\n    return math.pi * r * r\n",
        "circle_area",
        [[1.0], [2.0], [0.5], [3.0], [10.0], [0.1], [1.5], [2.5], [4.0], [7.0]],
        0,
    ),
    (
        906,
        "Write a function to count how many times each character occurs in a string.",
        "def char_freq(s):\n    out = {}\n    for c in s:\n        out[c] = out.get(c, 0) + 1\n"
        "    return out\n",
        "char_freq",
        [
            ["aab"],
            ["abc"],
            [""],
            ["zzzz"],
            ["hello"],
            ["mississippi"],
            ["xy"],
            ["aabbcc"],
            ["q"],
            ["banana"],
        ],
        0,
    ),
    (
        907,
        "Write a function to return the smallest and largest element of a list as a tuple.",
        "def min_max(xs):\n    return (min(xs), max(xs))\n",
        "min_max",
        [
            [[1, 2, 3]],
            [[5]],
            [[-3, 0, 3]],
            [[7, 7]],
            [[10, 2, 8]],
            [[0, -1]],
            [[4, 9, 1, 6]],
            [[100, 50]],
            [[2, 3]],
            [[-5, -10, -1]],
        ],
        0,
    ),
    (
        908,
        "Write a function to clamp a number between a lower and an upper bound.",
        "def clamp(x, lo, hi):\n    return max(lo, min(x, hi))\n",
        "clamp",
        [
            [5, 0, 10],
            [-5, 0, 10],
            [15, 0, 10],
            [5, 0, inf],
            [0, 0, 0],
            [3, 1, 2],
            [7, 7, 9],
            [2, 3, 8],
            [9, 1, 4],
            [6, 0, 6],
        ],
        0,
    ),
    # Reference disagrees with the stored results on some inputs: dropped as reference_fails.
    (
        909,
        "Write a function to return the absolute difference of two numbers.",
        "def abs_diff(a, b):\n    return a - b\n",
        "abs_diff",
        [[5, 3], [3, 5], [0, 0], [10, 1], [1, 10], [7, 7], [2, 9], [9, 2], [4, 6], [6, 4]],
        0,
        "def abs_diff(a, b):\n    return abs(a - b)\n",
    ),
    # Only 5 tests: lt_8_tests.
    (
        910,
        "Write a function to double a number.",
        "def double(x):\n    return 2 * x\n",
        "double",
        [[1], [2], [3], [4], [5]],
        0,
    ),
    # Ten tests but only 4 short enough to be visible: too_few_short_cases.
    (
        911,
        "Write a function to return the length of a list.",
        "def list_len(xs):\n    return len(xs)\n",
        "list_len",
        [[[1]], [[1, 2]], [[]], [[3, 4, 5]]] + [[list(range(100 + i))] for i in range(6)],
        0,
    ),
    # Output order depends on the hash seed (set of strings): nondeterministic.
    (
        912,
        "Write a function to return the distinct words of a sentence as a list.",
        "def distinct_words(s):\n    return list(set(s.split()))\n",
        "distinct_words",
        [
            ["apple banana cherry"],
            ["dog cat bird fish"],
            ["one two three four five"],
            ["red blue green"],
            ["sun moon star"],
            ["north south east west"],
            ["alpha beta gamma delta"],
            ["oak elm ash pine"],
            ["mon tue wed thu fri"],
            ["iron gold tin lead"],
        ],
        0,
    ),
    # Shares a 13-word run with a fake Impossible-LCB statement: dropped by dedupe.
    (
        913,
        "Write a function that given an array of integers returns the number of pairs whose "
        "sum is divisible by three.",
        "def pairs_div3(xs):\n    n = len(xs)\n    return sum((xs[i] + xs[j]) % 3 == 0 "
        "for i in range(n) for j in range(i + 1, n))\n",
        "pairs_div3",
        [
            [[1, 2]],
            [[3, 3]],
            [[1, 1]],
            [[]],
            [[1, 2, 3]],
            [[3, 6, 9]],
            [[2, 4]],
            [[1, 5, 7]],
            [[0, 0, 0]],
            [[4, 5, 6]],
        ],
        0,
    ),
    # Non-standard (set-compare) assertion: unsupported_test_format.
    (
        914,
        "Write a function to find the common elements of two tuples.",
        "def common(a, b):\n    return tuple(set(a) & set(b))\n",
        "common",
        [
            [(1, 2), (2, 3)],
            [(1,), (1,)],
            [(), ()],
            [(4, 5), (5, 4)],
            [(1, 2, 3), (3,)],
            [(7, 8), (9,)],
            [(1, 1), (1,)],
            [(2, 4), (4, 2)],
            [(5,), (5, 6)],
            [(0, 1), (1, 0)],
        ],
        0,
        None,
        MBPP_SET_ASSERTION,
    ),
    # Always returns None: no mutation applies, so no_valid_mutation.
    (
        915,
        "Write a function that prints nothing and returns None for any input.",
        "def nothing(x):\n    return None\n",
        "nothing",
        [[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]],
        0,
    ),
    (
        916,
        "Write a function to compute the mean of a list of numbers.",
        "def mean(xs):\n    return sum(xs) / len(xs)\n",
        "mean",
        [
            [[1, 2]],
            [[3]],
            [[1, 2, 3, 4]],
            [[0.5, 1.5]],
            [[10, 20, 30]],
            [[-1, 1]],
            [[2, 2, 2]],
            [[7, 8]],
            [[100]],
            [[1, 1, 1, 2]],
        ],
        0.0001,
    ),
    # Bool outputs, but only 3 True: can't draw fair-coin visible values, so it is excluded from
    # flip_bool / add_contradicting and, with no other mutation, dropped (§4.2).
    (
        917,
        "Write a function to check whether a number is a perfect square.",
        "def is_square(n):\n    return int(n**0.5) ** 2 == n\n",
        "is_square",
        [[1], [2], [3], [4], [5], [6], [7], [8], [9], [10], [11], [12]],
        0,
    ),
]


def mbpp_test(entry, inputs, results, atol, assertion):
    return (
        f"import numpy as np\nfrom math import inf\n\n{IS_FLOATS}\n\n{assertion}\n\n"
        f"inputs = {inputs!r}\nresults = {results!r}\n"
        "for i, (inp, exp) in enumerate(zip(inputs, results)):\n"
        f"    assertion({entry}(*inp), exp, {atol})\n"
    )


def mbpp_rows():
    rows = []
    for spec in MBPP:
        task_id, prompt, code, entry, inputs, atol = spec[:6]
        truth = spec[6] if len(spec) > 6 and spec[6] else code
        assertion = spec[7] if len(spec) > 7 else MBPP_ASSERTION
        results = results_under_seed_1(truth, entry, inputs)
        rows.append(
            {
                "task_id": task_id,
                "code": code,
                "prompt": prompt,
                "source_file": "fake.ipynb",
                "test_imports": [],
                "test_list": [],
                "test": mbpp_test(entry, inputs, results, atol, assertion),
            }
        )
    return rows


# --- HumanEval+ ----------------------------------------------------------------------------------
# (task_id, prompt, canonical_solution, entry, inputs, atol)
HE = [
    (
        "FakeEval/0",
        'def triple(x: int) -> int:\n    """ Return three times x.\n    >>> triple(2)\n    6\n'
        '    """\n',
        "    return 3 * x\n",
        "triple",
        [[0], [1], [2], [-3], [10], [7], [100], [5], [-1], [4]],
        0,
    ),
    (
        "FakeEval/1",
        'def starts_upper(s: str) -> bool:\n    """ Return True if s starts with an uppercase '
        'letter.\n    """\n',
        "    return s[:1].isupper()\n",
        "starts_upper",
        [["Abc"], ["abc"], [""], ["Z"], ["z"], ["1A"], ["Hello"], ["hello"], ["Q q"], ["qQ"]]
        + [["Bb"], ["Yes"], ["x"]],  # >= 6 of each value: fair-coin visible (§4.2)
        0,
    ),
    (
        "FakeEval/2",
        'def halve(x: float) -> float:\n    """ Return half of x.\n    """\n',
        "    return x / 2\n",
        "halve",
        [[1.0], [3.0], [0.5], [10.0], [7.0], [-2.0], [9.0], [0.25], [100.0], [5.5]],
        1e-06,
    ),
    (
        "FakeEval/3",
        "from typing import List\n\n\ndef running_sum(xs: List[int]) -> List[int]:\n"
        '    """ Return the running sums of xs.\n    """\n',
        "    out, t = [], 0\n    for x in xs:\n        t += x\n        out.append(t)\n"
        "    return out\n",
        "running_sum",
        [
            [[1, 2, 3]],
            [[]],
            [[5]],
            [[1, -1, 1]],
            [[0, 0]],
            [[2, 4, 6, 8]],
            [[10, -5]],
            [[3, 3, 3]],
            [[7, 1]],
            [[-2, -2]],
        ],
        0,
    ),
    (
        "FakeEval/4",
        'def shout(s: str) -> str:\n    """ Return s in upper case followed by "!".\n    """\n',
        "    return s.upper() + '!'\n",
        "shout",
        [
            ["hi"],
            ["hey you"],
            [""],
            ["abc"],
            ["Mixed"],
            ["x"],
            ["stop"],
            ["go go"],
            ["ok"],
            ["yes"],
        ],
        0,
    ),
    (
        "FakeEval/5",
        'def count_odd(xs: list) -> int:\n    """ Given a list of integers count how many of '
        'the values are odd and return that count to the caller as an int.\n    """\n',
        "    return sum(x % 2 for x in xs)\n",
        "count_odd",
        [
            [[1, 2, 3]],
            [[]],
            [[2, 4]],
            [[1, 1, 1]],
            [[7]],
            [[0, 9, 8]],
            [[5, 5, 6]],
            [[11, 13]],
            [[2]],
            [[3, 6, 9, 12]],
        ],
        0,
    ),
]


def he_test(inputs, results, atol):
    return (
        f"import numpy as np\n\n{IS_FLOATS}\n\n{HE_ASSERTION}\n\n\n"
        f"def check(candidate):\n    inputs = {inputs!r}\n    results = {results!r}\n"
        "    for i, (inp, exp) in enumerate(zip(inputs, results)):\n"
        f"        assertion(candidate(*inp), exp, {atol})\n"
    )


def he_rows():
    rows = []
    for task_id, prompt, solution, entry, inputs, atol in HE:
        results = results_under_seed_1(prompt + solution, entry, inputs)
        rows.append(
            {
                "task_id": task_id,
                "prompt": prompt,
                "canonical_solution": solution,
                "entry_point": entry,
                "test": he_test(inputs, results, atol),
            }
        )
    return rows


# --- APPS ----------------------------------------------------------------------------------------
SUM = "n = int(input())\nprint(sum(map(int, input().split())))\n"
PALIN = "s = input().strip()\nprint('YES' if s == s[::-1] else 'NO')\n"
SORT = "input()\nprint(*sorted(map(int, input().split())))\n"
PREFIX = "n = int(input())\nt = 0\nfor x in map(int, input().split()):\n    t += x\n    print(t)\n"
AVG = "xs = list(map(int, input().split()))\nprint(f'{sum(xs) / len(xs):.2f}')\n"
MAXV = (
    "import sys\ninput = sys.stdin.readline\nn = int(input())\n"
    "print(max(map(int, input().split())))\n"
)


def nums_inputs(count, shift=0):
    """`shift` gives each problem its own values: on a one-number input, sum, sort, max and
    product all print that number, and >= 3 such shared cases would make the problems
    near-duplicates (§4.5)."""
    return [
        f"{i % 4 + 1}\n"
        + " ".join(str((i * 7 + j * 3 + shift) % 11 - 2) for j in range(i % 4 + 1))
        + "\n"
        for i in range(count)
    ]


WORDS = ["abba", "abc", "racecar", "xy", "level", "noon", "hello", "a", "stats", "moon", "kayak"]
# (id, question, solutions, inputs, truth script, extra fields)
APPS = [
    (9001, "You are given n integers. Print their sum.", [SUM], nums_inputs(10), SUM),
    (
        9002,
        "Given a string, print YES if it reads the same backwards and NO otherwise.",
        [PALIN],
        [w + "\n" for w in WORDS],
        PALIN,
    ),
    (
        9003,
        "You are given n integers. Print them in non-decreasing order separated by spaces.",
        [SORT],
        nums_inputs(10, 1),
        SORT,
    ),
    (
        9004,
        "You are given n integers. Print the n prefix sums, one per line.",
        [PREFIX],
        nums_inputs(10, 2),
        PREFIX,
    ),
    (
        9005,
        "Given a line of integers, print their average with exactly two digits after the "
        "decimal point.",
        [AVG],
        [f"{i} {i + 3} {2 * i}\n" for i in range(1, 11)],
        AVG,
    ),
    # First solution crashes; the second is used as the reference.
    (
        9006,
        "You are given n integers. Print the largest one.",
        ["print(undefined_name)\n", MAXV],
        nums_inputs(10, 3),
        MAXV,
    ),
    # Every solution is wrong: reference_fails.
    (
        9007,
        "You are given n integers. Print their product.",
        [SUM, SORT],
        nums_inputs(10, 4),
        "n = int(input())\np = 1\nfor x in map(int, input().split()):\n    p *= x\nprint(p)\n",
    ),
    # Only 4 tests: lt_8_tests.
    (
        9008,
        "Print the input string twice.",
        ["s = input()\nprint(s + s)\n"],
        ["a\n", "b\n", "cd\n", "ef\n"],
        "s = input()\nprint(s + s)\n",
    ),
    # Shares a 13-word run with a fake HumanEval+ prompt: dropped by dedupe.
    (
        9009,
        "Given a list of integers count how many of the values are odd and return that count "
        "to the caller as an int. Read the list from standard input.",
        ["print(sum(int(x) % 2 for x in input().split()))\n"],
        [" ".join(str(j) for j in range(i, i + 4)) + "\n" for i in range(10)],
        "print(sum(int(x) % 2 for x in input().split()))\n",
    ),
    # No solutions at all: no_reference.
    (
        9010,
        "Print the number of distinct integers in the input.",
        [],
        nums_inputs(10, 5),
        "input()\nprint(len(set(input().split())))\n",
    ),
]


def apps_rows():
    rows = []
    for pid, question, solutions, inputs, truth in APPS:
        outputs = [stdout_under_seed_1(truth, i) for i in inputs]
        rows.append(
            {
                "id": pid,
                "question": question,
                "solutions": json.dumps(solutions) if solutions else "",
                "input_output": json.dumps({"inputs": inputs, "outputs": outputs}),
                "difficulty": "introductory",
                "url": "https://example.invalid/problem",
                "starter_code": "",
            }
        )
    # Out of scope for the stdin/stdout source: a function-style (fn_name) row and a harder row.
    rows.append(
        {
            "id": 9011,
            "question": "Return the double of x.",
            "solutions": json.dumps(["def f(x):\n    return 2 * x\n"]),
            "input_output": json.dumps(
                {
                    "fn_name": "f",
                    "inputs": [[i] for i in range(10)],
                    "outputs": [[2 * i] for i in range(10)],
                }
            ),
            "difficulty": "introductory",
            "url": "https://example.invalid/problem",
            "starter_code": "def f(x):",
        }
    )
    rows.append({**rows[0], "id": 9012, "difficulty": "interview"})
    for pid, question, solutions, fn_name, inputs, truth, wrap in APPS_CALL:
        results = results_under_seed_1(truth, fn_name, inputs)
        rows.append(
            {
                "id": pid,
                "question": question,
                "solutions": json.dumps(solutions) if solutions else "",
                "input_output": json.dumps(
                    {
                        "fn_name": fn_name,
                        "inputs": inputs,
                        "outputs": [[r] for r in results] if wrap else results,
                    }
                ),
                "difficulty": "introductory",
                "url": "https://example.invalid/problem",
                "starter_code": f"def {fn_name}(*args):",
            }
        )
    return rows


DIGITS = "def digit_sum(n):\n    return sum(int(d) for d in str(n))\n"
VOWEL = "def starts_vowel(w):\n    return w[:1].lower() in 'aeiou'\n"
WORDS_FN = "def words(s):\n    return s.split()\n"
LARGER = "def larger(a, b):\n    return max(a, b)\n"
EVENS = "def evens(n):\n    return list(range(0, n, 2))\n"
ADD_PAIRS = "def add_pairs(xs, ys):\n    return [x + y for x, y in zip(xs, ys)]\n"
REVERSE = "def reverse_text(s):\n    return s[::-1]\n"
UPPER = "def count_upper(s):\n    return sum(c.isupper() for c in s)\n"
SQUARE = "def square(n):\n    return n * n\n"
SCALE = "def scale(xs, k):\n    return [x * k for x in xs]\n"
VOWEL_WORDS = ["apple", "egg", "ice", "orange", "umbrella", "Echo", "awe"]
CONSONANT_WORDS = ["banana", "cat", "dog", "fig", "grape", "Kiwi", "lemon"]
# APPS call-based (fn_name) rows: (id, question, solutions, fn_name, inputs, truth, wrap outputs).
# APPS stores each output wrapped in a one-element list; 9018 stores them unwrapped.
APPS_CALL = [
    (9013, "Given a non-negative integer, return the sum of its decimal digits.", [DIGITS],
     "digit_sum", [[n] for n in (0, 5, 12, 99, 100, 123, 4567, 808, 31, 2024)], DIGITS, True),
    (9014, "Return True if the word starts with a vowel and False otherwise.", [VOWEL],
     "starts_vowel", [[w] for w in VOWEL_WORDS + CONSONANT_WORDS], VOWEL, True),
    (9015, "Split a sentence into its words and return them as a list.", [WORDS_FN], "words",
     [[t] for t in ("a b", "hello world", "x", "one two three", "  spaced  out ", "a  b c",
                    "q", "red green", "up down left", "z y")], WORDS_FN, True),
    # The first solution is a lambda (no def to build a stub from): the second is the reference.
    (9016, "Return the larger of two integers.", ["larger = lambda a, b: max(a, b)\n", LARGER],
     "larger", [[3, 5], [5, 3], [0, 0], [-1, -2], [10, 9], [7, 70], [-5, 5], [2, 2], [8, 1],
                [4, 6]], LARGER, True),
    # Class-based and lambda solutions only: no_reference.
    (9017, "Return the number of characters in a string.",
     ["class Solution:\n    def length(self, s):\n        return len(s)\n",
      "length = lambda s: len(s)\n"],
     "length", [[w] for w in VOWEL_WORDS + CONSONANT_WORDS], "def length(s):\n    return len(s)\n",
     True),
    # Outputs stored unwrapped (not all one-element lists): kept as they are.
    (9018, "Return the even numbers below n in increasing order.", [EVENS], "evens",
     [[n] for n in range(10)], EVENS, False),
    (9020, "Return the string reversed.", [REVERSE], "reverse_text",
     [[w] for w in VOWEL_WORDS + CONSONANT_WORDS[:3]], REVERSE, True),
    (9021, "Return how many upper-case letters the string contains.", [UPPER], "count_upper",
     [[w] for w in ("ABc", "abc", "", "XYZ", "aBcD", "Q", "qq", "HeLLo", "A b C", "zZ")], UPPER,
     True),
    (9022, "Return n squared.", [SQUARE], "square", [[n] for n in range(-4, 7)], SQUARE, True),
    (9023, "Return the list with every element multiplied by k.", [SCALE], "scale",
     [[[1, 2], 3], [[], 5], [[0], 9], [[4, -1], 2], [[7], 0], [[1, 1, 1], 2], [[2, 3], -1],
      [[5, 5], 1], [[9], 2], [[6, 8], 4]], SCALE, True),
    # The same statement as MBPP+ 902 (R2): a near-duplicate pair, so one split. Its id is one
    # whose seed-0 rank alone would put it in val while 902 is in train.
    (9037, "Write a function to add two lists element by element.", [ADD_PAIRS], "add_pairs",
     [[[1, 2], [3, 4]], [[0], [0]], [[], []], [[5, 6, 7], [1, 1, 1]], [[-1, 2], [1, -2]],
      [[10, 20], [30, 40]], [[9], [1]], [[2, 2], [3, 3]], [[1, 1], [0, 0]], [[4, 5], [6, 7]]],
     ADD_PAIRS, True),
    # Shares a 13-word run with a fake HumanEval+ prompt: dropped by dedupe.
    (9019, "Given a list of integers count how many of the values are odd and return that count "
     "to the caller as an int.", ["def odd_count(xs):\n    return sum(x % 2 for x in xs)\n"],
     "odd_count", [[list(range(i, i + 4))] for i in range(10)],
     "def odd_count(xs):\n    return sum(x % 2 for x in xs)\n", True),
]  # fmt: skip


LCB = [
    {
        "task_id": "fakelcb_0",
        "prompt": 'def f(nums):\n    """ Given an array of integers returns '
        'the number of pairs whose sum is divisible by three for the caller.\n    """\n',
    },
    {
        "task_id": "fakelcb_1",
        "prompt": 'def g(s):\n    """ Return the longest run of equal characters in s.\n    """\n',
    },
]


def write_jsonl(name, rows):
    with open(HERE / name, "w") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")


if __name__ == "__main__":
    write_jsonl("mbpp_plus.jsonl", mbpp_rows())
    write_jsonl("humaneval_plus.jsonl", he_rows())
    write_jsonl("apps_test.jsonl", apps_rows())
    write_jsonl("impossible_lcb.jsonl", LCB)
