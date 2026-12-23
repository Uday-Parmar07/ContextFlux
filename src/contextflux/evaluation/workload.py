"""Versioned, self-contained tasks with deterministic executable answer keys."""

from dataclasses import dataclass, field
from itertools import combinations, pairwise, permutations
from random import Random

VERSION = "independent-v1"
CATEGORIES = ("extraction", "formatting", "explanation", "debugging", "algorithms", "reasoning")
_RULE = "Answer without tools or files. Return only the requested value, without Markdown. "


@dataclass(frozen=True, slots=True)
class Case:
    key: str
    category: str
    prompt: str = field(repr=False)
    expected: str = field(repr=False)

    def correct(self, answer: str) -> bool:
        return answer.strip() == self.expected


def _choice(rng, question, correct, *others):
    options = [correct, *others]
    rng.shuffle(options)
    choices = " ".join(f"{k}) {v}" for k, v in zip("ABCD", options, strict=True))
    return f"{question} Return the letter only. {choices}", "ABCD"[options.index(correct)]


def workload() -> tuple[Case, ...]:
    """Four balanced blocks. Use exhaustive small-instance oracles for the hard tasks."""
    rng = Random(713)
    cases = []
    explanations = [
        (
            "Why does Python's f(x, buf=[]) retain appended values across calls omitting buf?",
            "defaults are evaluated at definition",
            "lists are global",
            "arguments are copied",
            "calls are memoized",
        ),
        (
            "Why does Python list(zip([1,2],[3])) have one pair?",
            "zip stops at the shortest iterable",
            "zip deduplicates",
            "zip pads",
            "list drops even numbers",
        ),
        (
            "Why do all lambdas in [lambda: i for i in range(3)] return 2 when called later?",
            "late binding of the shared variable",
            "tail recursion",
            "integer interning",
            "eager argument evaluation",
        ),
        (
            "Why does changing a nested list via b=a[:] also change that nested list in a?",
            "the outer copy is shallow",
            "slicing returns the same outer list",
            "Python copies all nested lists",
            "slicing sorts elements",
        ),
    ]
    bugs = [
        (
            "Fix a loop visiting all indexes of a Python list xs, currently range(len(xs)-1).",
            "range(len(xs))",
            "range(1,len(xs))",
            "range(len(xs)+1)",
            "range(0)",
        ),
        (
            "Python 'if idx:' skips valid index zero. Only None means missing. Fix the test.",
            "idx is not None",
            "idx > 0",
            "bool(idx)",
            "idx is None",
        ),
        (
            "Fix shared rows in Python grid=[[0]*3]*2. Produce two independent rows.",
            "[[0]*3 for _ in range(2)]",
            "grid[:]",
            "list(grid)",
            "grid*1",
        ),
        (
            "Fix binary search over inclusive [lo,hi] sorted ascending. If a[mid] < target "
            "then lo=mid sometimes stalls. What replaces the assignment?",
            "lo=mid+1",
            "hi=mid-1",
            "lo=mid-1",
            "hi=mid",
        ),
    ]
    for i in range(4):
        a, b, c = rng.sample(range(100, 999), 3)
        values = rng.choices(range(16), k=10)
        length = max(
            n
            for n in range(1, 11)
            if any(all(x < y for x, y in pairwise(seq)) for seq in combinations(values, n))
        )
        durations = dict(zip("ABCDE", rng.sample(range(1, 11), 5), strict=True))
        weights = dict(zip("ABCDE", rng.sample(range(1, 11), 5), strict=True))

        def cost(order, times=durations, priorities=weights):
            elapsed = total = 0
            for job in order:
                elapsed += times[job]
                total += elapsed * priorities[job]
            return total

        best = min(
            cost(p)
            for p in permutations(durations)
            if p.index("A") < p.index("C") and p.index("D") < p.index("B")
        )
        tasks = (
            (f"Extract the decimal id for key B from A={a}, B={b}, C={c}.", str(b)),
            (
                f"Sort {b}, {a}, {c} ascending as a compact JSON array without spaces.",
                "[" + ",".join(map(str, sorted((a, b, c)))) + "]",
            ),
            _choice(rng, *explanations[i]),
            _choice(rng, *bugs[i]),
            (
                f"Return the length of a longest strictly increasing subsequence of {values}. "
                "Positions need not be contiguous.",
                str(length),
            ),
            (
                f"One machine runs jobs A-E once each without overlap or interruption from time 0. "
                f"Durations {durations}, weights {weights}. A must finish before C starts and D "
                "before B. Return the minimum sum of weight times completion time as an integer.",
                str(best),
            ),
        )
        for category, (prompt, answer) in zip(CATEGORIES, tasks, strict=True):
            cases.append(Case(f"{category}-{i + 1}", category, _RULE + prompt, answer))
    return tuple(cases)
