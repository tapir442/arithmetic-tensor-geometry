# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

"""The laser method in the simplest case (Chapter 8, Section 4)."""
import random
from collections.abc import Sequence, Set
from itertools import combinations, product
from math import log
from typing import Any

import sympy as sp

type Block = frozenset[int]
type Triple = tuple[Block, Block, Block]


def identity_holds(q: int) -> bool:
    """The border rank identity for T_q: q + 2 cubes give T_q + O(eps)."""
    eps = sp.symbols('eps')

    def cube(v: Sequence[Any], c: Any) -> dict[tuple[int, int, int], Any]:
        return {(i, j, k): c * v[i] * v[j] * v[k]
                for i, j, k in product(range(q + 1), repeat=3)}
    terms = [cube([1] + [eps * int(i == j) for j in range(1, q + 1)], eps ** -2)
             for i in range(1, q + 1)]
    terms.append(cube([1] + [eps ** 2] * q, -eps ** -3))
    terms.append(cube([1] + [0] * q, eps ** -3 - q * eps ** -2))

    def correct(key: tuple[int, int, int]) -> bool:
        total = sp.expand(sum(t[key] for t in terms))
        smallest, middle, largest = sorted(key)
        target = int(smallest == 0 and middle == largest != 0)
        rest = sp.expand((total - target) / eps)      # must be a polynomial in eps
        return rest == 0 or bool(rest.is_polynomial(eps))
    return all(map(correct, terms[0]))


def omega_bound(q: int, rho: float | None = None) -> float:
    """log_q(4 rho^3 / 27), where rho bounds the asymptotic rank of T_q."""
    rho = q + 2 if rho is None else rho
    return log(4 * rho ** 3 / 27) / log(q)


def barrier(q: int, rho: float) -> float:
    """2 log(rho) / log Q for T_q, where Q^3 = 27 q^2 / 4."""
    return 6 * log(rho) / log(27 * q * q / 4)


def isolated_triples(N: int, M: int, S: Set[int], rng: random.Random) -> list[Triple]:
    """One round of hashing: partitions (A, B, C) of 3N points into N-sets that
    survive and share no block with another survivor."""
    pts = frozenset(range(3 * N))
    w0, w = rng.randrange(M), [rng.randrange(M) for _ in pts]
    x = {A: sum(w[i] for i in A) % M for A in map(frozenset, combinations(pts, N))}
    alive = [(A, B, pts - A - B) for A in x if x[A] in S
             for B in map(frozenset, combinations(pts - A, N)) if (w0 + x[B]) % M == x[A]]
    return [t for t in alive
            if not any(t != u and any(a == b for a, b in zip(t, u)) for u in alive)]


def is_diagonal(triples: Sequence[Triple], N: int) -> bool:
    """The kept blocks A, B, C form a partition only when they belong together."""
    return all((not (a[0] & b[1] or a[0] & c[2] or b[1] & c[2])) == (a == b == c)
               for a in triples for b in triples for c in triples)


if __name__ == '__main__':
    print('border rank identity for q = 1, 2, 3:', all(map(identity_holds, (1, 2, 3))))
    for q in range(2, 13):
        print('q = %2d: omega <= %.4f' % (q, omega_bound(q)))
    best = min(range(2, 100), key=omega_bound)
    print('best q = %d, omega <= %.5f' % (best, omega_bound(best)))
    print('if the asymptotic rank of T_2 is 3: omega <= %.4f' % omega_bound(2, 3))
    print('barrier for T_8 with asymptotic rank 9: %.4f, with 10: %.4f'
          % (barrier(8, 9), barrier(8, 10)))
    rng = random.Random(1)
    for N, M, S in ((1, 3, {0, 1}), (2, 5, {0, 1}), (3, 11, {0, 1, 3, 4})):
        t = max((isolated_triples(N, M, S, rng) for _ in range(200)), key=len)
        print('N = %d: hashing keeps %d independent partitions, diagonal: %s'
              % (N, len(t), is_diagonal(t, N)))
