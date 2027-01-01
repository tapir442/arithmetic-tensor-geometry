# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

"""Polynomial packings and the bound omega <= 9/4, after Pass (Chapter 8, Section 8).

Checks the building blocks of arXiv:2610.28627v2 for small sizes, in exact
arithmetic. A is a polynomial with a coefficients. "Full" asks for all
coefficients of a product A.P, "Mid" for its middle ones.
  1. Theorem 3.1: c + 1 full products A.P_i and one middle product A.Q from c
     products, modulo eps; and the dual packing, with Full and Mid exchanged.
  2. The two together, in separate variables: (c + 2)^2 results from c^2 products.
  3. Lemma 3.4: the same with independent left factors A_i.
  4. The exponent that follows, and its limit 9/4.
The inputs are random integers up to 10^6. Every identity is bilinear in them,
so a false one would almost surely show. The general proof and the limit are
not checked by this.
"""
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import log, log1p, prod
from random import Random

type Laurent = dict[int, Fraction]                  # in eps: exponent -> coefficient
type Poly = dict[tuple[int, ...], Laurent]          # in z_1, z_2, ...
type Shape = tuple[range, range, range]             # exponents of left input, right input, output
type Matrix = dict[tuple[tuple[int, int], tuple[int, int]], Laurent]

ONE: Laurent = {0: Fraction(1)}
rng = Random(1)


def l_add(x: Laurent, y: Laurent, sign: int = 1) -> Laurent:
    out = {k: x.get(k, Fraction(0)) + sign * y.get(k, Fraction(0)) for k in x.keys() | y.keys()}
    return {k: v for k, v in out.items() if v}


def l_mul(x: Laurent, y: Laurent) -> Laurent:
    out: Laurent = {}
    for (i, u), (j, v) in product(x.items(), y.items()):
        out[i + j] = out.get(i + j, Fraction(0)) + u * v
    return {k: v for k, v in out.items() if v}


def add(P: Poly, Q: Poly, sign: int = 1) -> Poly:
    return {m: l_add(P.get(m, {}), Q.get(m, {}), sign) for m in P.keys() | Q.keys()}


def times(P: Poly, factor: Laurent) -> Poly:
    return {m: l_mul(v, factor) for m, v in P.items()}


def selected_product(P: Poly, Q: Poly, wanted: Sequence[range]) -> Poly:
    """The coefficients of P.Q whose exponents lie in the given ranges."""
    out: Poly = {}
    for (i, u), (j, v) in product(P.items(), Q.items()):
        m = tuple(map(sum, zip(i, j)))
        if all(e in r for e, r in zip(m, wanted)):
            out[m] = l_add(out.get(m, {}), l_mul(u, v))
    return out


def equal_mod_eps(P: Poly, Q: Poly) -> bool:
    """P = Q + eps.(something polynomial in eps)"""
    return all(k >= 1 for v in add(P, Q, -1).values() for k in v)


def full(a: int, b: int) -> Shape:
    return range(a), range(b), range(a + b - 1)


def mid(a: int, b: int) -> Shape:
    return range(a), range(2 - a - b, 1), range(1 - b, 1)


@dataclass
class Packing:
    """Targets A.B_i computed from `sources` products A.E_j, all with the same A."""
    targets: list[Shape]
    source: Shape
    sources: int
    encoder: Matrix             # from the coefficients of the B_i to those of the E_j
    decoder: Matrix             # from the coefficients of the A.E_j to the results

    def dual(self) -> 'Packing':
        """Exchange right input and output: transpose the maps, invert the exponents."""
        def invert(r: range) -> range:
            return range(1 - r.stop, 1 - r.start)

        def flip(s: Shape) -> Shape:
            return s[0], invert(s[2]), invert(s[1])

        def transpose(M: Matrix) -> Matrix:
            return {((j, -y), (i, -x)): v for ((i, x), (j, y)), v in M.items()}
        return Packing([flip(s) for s in self.targets], flip(self.source), self.sources,
                       transpose(self.decoder), transpose(self.encoder))


def primal(a: int, b: int, c: int, t: int) -> Packing:
    """Theorem 3.1. It is correct when c.t >= a + 2b - 1.

    E_j = P_j - z^t P_(j+1) + eps z^b Q_j, where Q_j is the j-th block of t coefficients of Q.
    """
    s = a + b - 1
    encoder: Matrix = {}
    for i, v in product(range(c + 1), range(b)):
        if i < c:
            encoder[(i, v), (i, v)] = ONE
        if i > 0:
            encoder[(i - 1, v + t), (i, v)] = {0: Fraction(-1)}
    for v in range(min(s, c * t)):
        encoder[(v // t, b + v % t), (c + 1, v - s + 1)] = {1: Fraction(1)}

    decoder: Matrix = {}
    for j, y in product(range(c), range(s + t)):        # the decoder on each unit vector
        W: list[dict[int, int]] = [{y: 1} if q == j else {} for q in range(c)]
        k = y + t * j                                   # position in the telescoping sum
        Z = {k: 1} if k < s else {}
        for i in range(c + 1):
            decoder.update({((i, e), (j, y)): {0: Fraction(v)} for e, v in Z.items() if v})
            if i < c:
                D = {e: Z.get(e, 0) - W[i].get(e, 0) for e in Z.keys() | W[i].keys()}
                Z = {e - t: v for e, v in D.items() if t <= e < t + s}
        if s <= k < s + b:
            decoder[(c + 1, k - s + 1 - b), (j, y)] = {-1: Fraction(1)}
    return Packing([full(a, b)] * (c + 1) + [mid(a, b)], full(a, b + t), c, encoder, decoder)


def apply(M: Matrix, lists: dict[tuple[int, ...], Poly], axis: int,
          power: int) -> dict[tuple[int, ...], Poly]:
    """Apply M along one variable, with eps replaced by eps^power."""
    columns: dict[tuple[int, int], list[tuple[tuple[int, int], Laurent]]] = {}
    for (row, col), v in M.items():
        columns.setdefault(col, []).append((row, {k * power: x for k, x in v.items()}))
    out: dict[tuple[int, ...], Poly] = {}
    for idx, P in lists.items():
        for m, v in P.items():
            for (i, e), x in columns.get((idx[axis], m[axis]), []):
                R = out.setdefault((*idx[:axis], i, *idx[axis + 1:]), {})
                n = (*m[:axis], e, *m[axis + 1:])
                R[n] = l_add(R.get(n, {}), l_mul(v, x))
    return out


def run(packs: Sequence[Packing], A: Poly, B: dict[tuple[int, ...], Poly],
        power: int = 1) -> dict[tuple[int, ...], Poly]:
    """The tensor product of the packings, one variable each, with common left factor A."""
    for axis, p in enumerate(packs):
        B = apply(p.encoder, B, axis, power)
    assert len(B) <= prod(p.sources for p in packs)
    Y = {j: selected_product(A, E, [p.source[2] for p in packs]) for j, E in B.items()}
    for axis, p in reversed(list(enumerate(packs))):
        Y = apply(p.decoder, Y, axis, power)
    return Y


def random_poly(support: Iterable[range]) -> Poly:
    return {m: {0: Fraction(rng.randint(1, 10 ** 6))} for m in product(*support)}


def shapes(packs: Sequence[Packing], i: tuple[int, ...]) -> list[Shape]:
    return [p.targets[k] for p, k in zip(packs, i)]


def same_left_correct(packs: Sequence[Packing]) -> bool:
    A = random_poly(p.source[0] for p in packs)
    B = {i: random_poly(s[1] for s in shapes(packs, i))
         for i in product(*(range(len(p.targets)) for p in packs))}
    Y = run(packs, A, B)
    return all(equal_mod_eps(Y.get(i, {}), selected_product(A, B[i], [s[2] for s in shapes(packs, i)]))
               for i in B)


def interpolate(points: Sequence[Laurent], values: Sequence[Poly]) -> Callable[[Laurent], Poly]:
    """Lagrange interpolation; every difference of two points is a single power of eps."""
    def inverse(x: Laurent) -> Laurent:
        (k, v), = x.items()
        return {-k: 1 / v}

    def evaluate(x: Laurent) -> Poly:
        out: Poly = {}
        for i, (p, value) in enumerate(zip(points, values)):
            weight = ONE
            for q in (*points[:i], *points[i + 1:]):
                weight = l_mul(l_mul(weight, l_add(x, q, -1)), inverse(l_add(p, q, -1)))
            out = add(out, times(value, weight))
        return out
    return evaluate


def point(i: int, j: int = 0) -> Laurent:
    """i + j.eps"""
    return {k: Fraction(v) for k, v in ((0, i), (1, j)) if v}


def independent_left_correct(packs: Sequence[Packing], targets: Sequence[tuple[int, ...]]) -> bool:
    """Lemma 3.4: w products A_i.(B_i0, ..., B_i(w-1)) from 2w - 1 uses of the packing."""
    w = len(targets)
    A = [random_poly(p.source[0] for p in packs) for _ in targets]
    B = [[random_poly(s[1] for s in shapes(packs, i)) for _ in range(w)] for i in targets]
    left = interpolate([point(i) for i in range(1, w + 1)], A)
    right = [interpolate([point(i, j) for j in range(w)], row) for i, row in enumerate(B, 1)]
    results = [run(packs, left(point(k)), {t: f(point(k)) for t, f in zip(targets, right)}, w)
               for k in range(2 * w - 1)]
    nodes = [point(k) for k in range(2 * w - 1)]
    return all(
        equal_mod_eps(recovered(point(i + 1, j)),
                      selected_product(A[i], B[i][j], [s[2] for s in shapes(packs, t)]))
        for i, t in enumerate(targets)
        for recovered in [interpolate(nodes, [r.get(t, {}) for r in results])]
        for j in range(w))


def exponent(c: int) -> float:
    """Corollary 4.4: omega is at most this, for every c >= 2."""
    return 1.5 * log1p(3 / (c - 1)) / log1p(2 / c)


def digits_needed(tau: float) -> tuple[int, int, int]:
    """Decimal digits of w^2, a lower bound for the matrix size in the proof of Theorem 4.3.

    The proof needs 64 rho^(6d) < Lambda^tau with rho = 1 + 3/(c-1) and Lambda about (w/u)^2,
    where w = (c+2)^(2d)/(d+1) and u = c^(2d). Returns the digits, c and d for the best c.
    """
    def margin(c: int, d: int) -> float:         # convex in d and negative at 0: one sign change
        return tau * 2 * (2 * d * log1p(2 / c) - log(d + 1)) - log(64) - 6 * d * log1p(3 / (c - 1))

    def digits(c: int) -> tuple[int, int, int]:
        low, d = 0, 1
        while margin(c, d) <= 0:
            low, d = d, 2 * d
        while d - low > 1:
            m = (low + d) // 2
            low, d = (low, m) if margin(c, m) > 0 else (m, d)
        return int(2 * (2 * d * log(c + 2) - log(d + 1)) / log(10)) + 1, c, d
    return min(digits(c) for c in range(2, 1000) if exponent(c) < tau)


def least_shift(a: int, b: int, c: int) -> int:
    return -(-(a + 2 * b - 1) // c)


if __name__ == '__main__':
    sizes = list(product(range(1, 5), range(1, 5), range(1, 6)))
    good = [same_left_correct([q]) for a, b, c in sizes for t in (0, 1)
            for p in [primal(a, b, c, least_shift(a, b, c) + t)] for q in (p, p.dual())]
    print(f'c + 2 results from c products, and the dual: {sum(good)} of {len(good)} cases correct')
    bad = [same_left_correct([primal(a, b, c, least_shift(a, b, c) - 1)])
           for a, b, c in sizes if least_shift(a, b, c) > 1]
    print(f'control, shift t too small: {sum(bad)} of {len(bad)} cases correct')
    two = [same_left_correct([p, p.dual()]) for a, b, c in ((1, 1, 2), (2, 1, 2), (2, 2, 2), (1, 1, 4))
           for p in [primal(a, b, c, least_shift(a, b, c))]]
    print(f'(c + 2)^2 results from c^2 products: {sum(two)} of {len(two)} cases correct')
    for a, b, c in ((1, 1, 1), (2, 1, 1), (2, 2, 2)):
        p = primal(a, b, c, least_shift(a, b, c))
        print(f'independent left factors, a={a} b={b} c={c}: {c + 2} targets, {2 * c + 3} sources, correct:',
              independent_left_correct([p], [(i,) for i in range(c + 2)]))
    p = primal(2, 1, 1, 3)              # targets Full, Full, Mid; dual Mid, Mid, Full
    balanced = [(i, j) for i, j in product(range(3), repeat=2) if (i == 2) == (j == 2)]
    print(f'the same in two variables: {len(balanced)} targets, {2 * len(balanced) - 1} sources, correct:',
          independent_left_correct([p, p.dual()], balanced))
    print('omega <=', ', '.join(f'{exponent(c):.4f} (c={c})' for c in (10, 100, 1000, 10 ** 6)))
    print('to get below 2.371, the matrix size has at least %d digits (c=%d, d=%d)' % digits_needed(2.371))
