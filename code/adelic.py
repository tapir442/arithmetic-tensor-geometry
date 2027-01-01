# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

"""The matrix case of the adelic comparison (Chapter 8, Section 7).

For an integer matrix T of rank q with Smith invariants d_1 | ... | d_q,
    sum_p log(q / sum_j |d_j|_p^lam) <= lam log ||T||_F     for every lam > 0,
with equality for 1 x 1 matrices (the product formula).
"""
import random
from collections.abc import Iterator, Sequence
from itertools import combinations, count, product, takewhile
from math import gcd, log, prod, sqrt

from more_itertools import ilen
from sympy import Matrix, ZZ, factorint
from sympy.matrices.normalforms import smith_normal_form

type IntMatrix = Sequence[Sequence[int]]


def smith(T: IntMatrix) -> list[int]:
    S = smith_normal_form(Matrix(T), domain=ZZ)
    return [abs(int(S[i, i])) for i in range(min(S.shape)) if S[i, i] != 0]  # pyright: ignore[reportArgumentType]


def rank_mod(T: IntMatrix, p: int) -> int:
    return Matrix(T).applyfunc(lambda x: x % p).rank(iszerofunc=lambda x: x % p == 0)


def ordp(n: int, p: int) -> int:
    """The largest e such that p^e divides n (n not zero)."""
    return ilen(takewhile(lambda e: n % p ** e == 0, count(1)))


def sides(T: IntMatrix, lam: float) -> tuple[float, float, list[int]]:
    d = smith(T)
    q = len(d)
    primes = set(factorint(d[-1])) if d else set()
    left = sum(log(q / sum(p ** (-lam * ordp(x, p)) for x in d)) for p in primes)
    right = lam * log(sqrt(sum(x * x for row in T for x in row)))
    return left, right, d


def random_matrices(trials: int, rng: random.Random) -> Iterator[IntMatrix]:
    """Nonzero integer matrices with at most 4 rows and columns."""
    entries = (0, 0, 1, -1, 2, 3, 4, 6, 8, 9, -12, 27)
    for _ in range(trials):
        a, b = rng.randint(1, 4), rng.randint(1, 4)
        T = [[rng.choice(entries) for _ in range(b)] for _ in range(a)]
        if any(map(any, T)):
            yield T


def gcd_of_minors(T: IntMatrix, q: int) -> int:
    M = Matrix(T)
    minors = (M.extract(list(r), list(c)).det()
              for r, c in product(combinations(range(M.rows), q), combinations(range(M.cols), q)))
    return gcd(*map(int, minors))


def examine(T: IntMatrix) -> tuple[bool, float]:
    """Is the comparison true for T, and what is the largest ratio left / right?
    Also check that the rank mod p is the number of d_j not divisible by p, and
    that prod d_j is the gcd of the maximal minors."""
    d = smith(T)
    pairs = [sides(T, lam)[:2] for lam in (0.05, 0.3, 1, 2, 5, 30)]
    ok = (all(left <= right + 1e-9 for left, right in pairs)
          and prod(d) == gcd_of_minors(T, len(d))
          and all(rank_mod(T, p) == ilen(x for x in d if x % p) for p in (2, 3, 5)))
    return ok, max((left / right for left, right in pairs if right), default=0.0)


def check(trials: int, seed: int) -> tuple[bool, float]:
    """Examine random integer matrices."""
    oks, ratios = zip(*map(examine, random_matrices(trials, random.Random(seed))))
    return all(oks), max(ratios)


if __name__ == '__main__':
    print('product formula, equality for 1x1:',
          all(abs(sides([[c]], lam)[0] - sides([[c]], lam)[1]) < 1e-9
              for c in (2, 12, -360, 1001) for lam in (0.5, 1, 3)))
    ok, worst = check(400, 3)
    print('matrix comparison on 400 random integer matrices: %s (largest ratio %.3f)' % (ok, worst))
    for T in ([[2, 0], [0, 6]], [[2, 4], [6, 8]]):
        print('example', T, 'Smith', sides(T, 1)[2], ' '.join(
            'lam=%g: %.4f <= %.4f' % ((lam,) + sides(T, lam)[:2]) for lam in (0.5, 1, 4)))
