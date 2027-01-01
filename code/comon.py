# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

"""Lovitz's claimed counterexample to Comon's conjecture (Chapter 6, exercises for Section 3).

Rebuilds the symmetric 27 x 27 x 27 tensor T of arXiv:2609.28292v1, Section 4,
in exact arithmetic and checks
  1. that T is symmetric, a sum of 55 rank one tensors, and a sum of 56
     symmetric rank one tensors;
  2. Theorem 4.2 of the paper: the affine space A = T0 + J(K) contains no
     tensor h x h x h, h = 0 included. Over C this is a system of cubic
     equations in h; a Groebner basis equal to {1} shows that it has no solution.
That rank 55 and Waring rank 56 follow from this is Theorem 3.2 of the paper,
a proof that no computation here replaces.
"""
from collections.abc import Iterable, Sequence
from fractions import Fraction
from itertools import combinations_with_replacement, permutations, product

import numpy as np
from sympy import QQ, Matrix
from sympy.polys.groebnertools import groebner
from sympy.polys.matrices import DomainMatrix
from sympy.polys.orderings import grevlex
from sympy.polys.rings import ring

ALPHA = (1, 1, -2)
MONOMIALS = list(combinations_with_replacement(range(9), 3))


def outer(u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.multiply.outer(np.multiply.outer(u, v), w)


def cube(v: np.ndarray) -> np.ndarray:
    return outer(v, v, v)


def symmetric_product(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The three placements of u in u x v x v, added: the cubic form 3uv^2."""
    return outer(u, v, v) + outer(v, u, v) + outer(v, v, u)


def unit(i: int, n: int) -> np.ndarray:
    return np.array([Fraction(i == j) for j in range(n)], dtype=object)


# The space G in k^3 + k^3, spanned by the w_rs = (d_r, -2d_s), has dimension 5.
# V = k^9 consists of two copies G_1, G_2 of G that share the line of c.
def w_vector(r: int, s: int) -> list[int]:
    return [int(r == j) for j in range(3)] + [-2 * int(s == j) for j in range(3)]


C6 = [*ALPHA, *ALPHA]
A6 = [*ALPHA, *(-x for x in ALPHA)]
BASIS = Matrix([C6, w_vector(0, 0), w_vector(0, 1), w_vector(0, 2), w_vector(1, 0)]).T


def embed(v: Sequence[int], i: int) -> np.ndarray:
    """The copy in G_i (i = 0, 1) of a vector v of G, in coordinates of V."""
    x = (BASIS.T * BASIS).inv() * BASIS.T * Matrix(v)
    assert BASIS * x == Matrix(v)
    x = [Fraction(int(y.p), int(y.q)) for y in x]
    out = np.array([Fraction(0)] * 9, dtype=object)
    out[0], out[1 + 4 * i:5 + 4 * i] = x[0], np.array(x[1:], dtype=object)
    return out


INDEX = list(product(range(2), range(3), range(3)))
c = embed(C6, 0)
a = [embed(A6, i) for i in range(2)]
w = [embed(w_vector(r, s), i) for i, r, s in INDEX]
lam = [ALPHA[r] * ALPHA[s] for _, r, s in INDEX]


def to_sympy(rows: Iterable[Iterable[Fraction]]) -> DomainMatrix:
    M = [[QQ(x.numerator, x.denominator) for x in row] for row in rows]
    return DomainMatrix(M, (len(M), len(M[0])), QQ)


def decompositions() -> tuple[np.ndarray, list[tuple[np.ndarray, ...]],
                              list[tuple[Fraction, np.ndarray]]]:
    """T, its rank one terms, and its symmetric terms (coefficient, vector)."""
    def big(v: np.ndarray) -> np.ndarray:
        return np.concatenate([v, np.array([Fraction(0)] * 18, dtype=object)])
    e = [unit(9 + n, 27) for n in range(18)]
    W, (a1, a2), c27 = [big(v) for v in w], map(big, a), big(c)
    T = cube(a1) + cube(a2) + cube(c27) + sum(
        l * symmetric_product(x, y) for l, x, y in zip(lam, e, W))
    terms = [(a1 + a2 + c27, c27, c27)]
    sym = [(Fraction(1, 4), a1 + a2), (Fraction(1), c27)]
    for (i, _, _), l, x, y in zip(INDEX, lam, e, W):
        terms += [(l * (x + (a1, a2)[i]), y, y), (y, l * x, y), (y, y, l * x)]
        z = l * (x + Fraction((-1) ** i, 4) * (a1 - a2))      # 3zy^2 is a sum of three cubes
        sym += [(Fraction(1, 2), y + z), (Fraction(-1, 2), y - z), (Fraction(-1), z)]
    return T, terms, sym


def cube_equations(T0: np.ndarray) -> list:
    """The equations on h in k^9 that say: h x h x h lies in T0 + J(K).

    A difference of symmetric tensors lies in J(K) exactly when it lies in
    V.K, so the equations come from the linear forms that vanish on V.K.
    """
    VK = [symmetric_product(unit(i, 9), y) for i in range(9) for y in w]
    forms = to_sympy([t[m] for m in MONOMIALS] for t in VK).nullspace().to_Matrix().tolist()
    R, *x = ring([f'x{i}' for i in range(9)], QQ, grevlex)
    value = [QQ(T0[m].numerator, T0[m].denominator) for m in MONOMIALS]
    return [sum((QQ(f.p, f.q) * (x[i] * x[j] * x[k] - t)
                 for f, (i, j, k), t in zip(form, MONOMIALS, value) if f), R(0))
            for form in forms]


def contains_cube(T0: np.ndarray) -> tuple[bool, int]:
    """Does T0 + J(K) contain some h x h x h over C? Also the number of equations."""
    eqs = cube_equations(T0)
    return groebner(eqs, eqs[0].ring) != [eqs[0].ring(1)], len(eqs)


if __name__ == '__main__':
    squares = [l * np.multiply.outer(y, y) for l, y in zip(lam, w)]
    print('the 18 matrices are independent:', to_sympy(m.ravel() for m in squares).rank() == 18)
    print('their sums are a_i^2 - c^2:', all(
        np.array_equal(sum(squares[9 * i:9 * i + 9]), np.multiply.outer(a[i], a[i]) - np.multiply.outer(c, c))
        for i in range(2)))
    T, terms, sym = decompositions()
    print('T has format', T.shape, 'and is symmetric:',
          all(np.array_equal(T, T.transpose(p)) for p in permutations(range(3))))
    print(len(terms), 'rank one terms, sum equal to T:', np.array_equal(sum(outer(*t) for t in terms), T))
    print(len(sym), 'symmetric terms, sum equal to T:', np.array_equal(sum(k * cube(v) for k, v in sym), T))
    found, n = contains_cube(cube(a[0]) + cube(a[1]) + cube(c))
    print(f'A contains a tensor h x h x h over C: {found} ({n} cubic equations in 9 unknowns)')
    print('control, T0 = a_1^3, which is such a tensor:', contains_cube(cube(a[0]))[0])
