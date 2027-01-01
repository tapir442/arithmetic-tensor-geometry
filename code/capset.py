# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

"""The cap set bound by slice rank (Chapter 8, Section 4)."""
from collections.abc import Iterable
from functools import reduce
from itertools import combinations, product
from math import sqrt

import numpy as np
from more_itertools import convolve

type Point = tuple[int, ...]                      # a point of F_3^n


def low_degree(n: int) -> int:
    """Number of a in {0,1,2}^n with a_1 + ... + a_n <= 2n/3."""
    # the coefficients of (1 + t + t^2)^n
    coeffs = reduce(lambda c, _: list(convolve(c, (1, 1, 1))), range(n), [1])
    return sum(coeffs[:2 * n // 3 + 1])


def growth_constant() -> tuple[float, float]:
    """Minimum of (1 + t + t^2) / t^(2/3), attained where 4t^2 + t - 2 = 0."""
    t = (sqrt(33) - 1) / 8
    return t, (1 + t + t * t) / t ** (2 / 3)


def is_cap(A: Iterable[Point]) -> bool:
    A = set(A)
    return not any(tuple(-(a + b) % 3 for a, b in zip(x, y)) in A
                   for x, y in combinations(A, 2))


def largest_cap(n: int) -> int:
    """Size of a largest cap set in F_3^n, by exhaustive search (n <= 3).

    A translate of a cap set is a cap set, so we may assume it contains 0.
    """
    points = [p for p in product(range(3), repeat=n) if any(p)]
    third = {(x, y): tuple(-(a + b) % 3 for a, b in zip(x, y))
             for x in [(0,) * n] + points for y in points}

    def grow(chosen: list[Point], free: list[Point], best: int) -> int:
        """The larger of best and the size of a largest cap set between chosen and chosen + free."""
        best = max(best, len(chosen))
        for i, p in enumerate(free):
            if len(chosen) + len(free) - i <= best:
                break
            blocked = {third[q, p] for q in chosen}
            best = grow(chosen + [p], [r for r in free[i + 1:] if r not in blocked], best)
        return best
    return grow([(0,) * n], points, 0)


def line_tensor() -> np.ndarray:
    """t_xyz = 1 if x + y + z = 0 in Z/3, and 0 otherwise."""
    return np.array([[[int((x + y + z) % 3 == 0) for z in range(3)]
                      for y in range(3)] for x in range(3)])


if __name__ == '__main__':
    T = line_tensor()
    poly = all(T[x, y, z] == (1 - (x + y + z) ** 2) % 3
               for x, y, z in product(range(3), repeat=3))
    print('indicator equals 1 - (x+y+z)^2 over F_3:', poly)
    w = np.exp(2j * np.pi / 3)
    chars = np.array([[w ** (j * x) for x in range(3)] for j in range(3)])
    print('three characters give rank 3 over C:',
          np.allclose(T, np.einsum('jx,jy,jz->xyz', chars, chars, chars) / 3))
    caps = [largest_cap(n) for n in (1, 2, 3)]
    print('largest cap sets for n = 1, 2, 3:', caps)
    t, c = growth_constant()
    print('minimum at t = %.4f, growth constant %.4f' % (t, c))
    first = next(n for n in range(1, 200) if 3 * low_degree(n) < 3 ** n)
    print('3N < 3^n for the first time at n =', first)
    print('N <= c^n for n <= 100:', all(low_degree(n) <= c ** n for n in range(1, 101)))
    for n in (3, 10, 50, 100):
        print('n = %3d: (3N)^(1/n) = %.4f' % (n, (3 * low_degree(n)) ** (1 / n)))
