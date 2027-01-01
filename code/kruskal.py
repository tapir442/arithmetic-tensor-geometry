# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

"""Kruskal's theorem and Jennrich's algorithm (Chapter 7, Section 5)."""
from collections import Counter
from collections.abc import Iterator, Sequence
from functools import cache, reduce
from itertools import chain, combinations, product, takewhile
from operator import xor

import numpy as np
from more_itertools import ilen
from sympy import Matrix


def k_rank(A: Matrix) -> int:
    """Largest k such that every k columns of A are independent (exact)."""
    def independent(k: int) -> bool:
        return all(A[:, list(c)].rank() == k  # pyright: ignore[reportAttributeAccessIssue]
                   for c in combinations(range(A.cols), k))
    return ilen(takewhile(independent, range(1, A.cols + 1)))


def tensor(A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    return np.einsum('is,js,ks->ijk', A, B, C)


def k_rank_f2(vectors: Sequence[int]) -> int:
    """k-rank over F_2 of vectors given as bit masks: no small subset sums to 0."""
    return next((k - 1 for k in range(1, len(vectors) + 1)
                 for c in combinations(vectors, k) if reduce(xor, c) == 0), len(vectors))


def rank_one_code(term: Sequence[int], shape: Sequence[int]) -> int:
    """The tensor u x v x w over F_2 as a bit mask, for bit masks u, v, w."""
    u, v, w = term
    return sum(1 << n for n, (i, j, k) in enumerate(product(*map(range, shape)))
               if u >> i & v >> j & w >> k & 1)


def exhaustive_f2(a: int, b: int, c: int, r: int) -> tuple[int, bool]:
    """Check the theorem for all sets of r rank one tensors in F_2^(a x b x c).

    Returns the number of sets that satisfy Kruskal's condition, and whether
    each of their sums has no other decomposition with at most r terms.
    """
    vecs = list(product(range(1, 2 ** a), range(1, 2 ** b), range(1, 2 ** c)))
    codes = [rank_one_code(t, (a, b, c)) for t in vecs]

    def families(size: int) -> Iterator[tuple[tuple[int, ...], int]]:
        """All sets of this many rank one tensors (by number), each with its sum."""
        return ((idx, reduce(xor, (codes[i] for i in idx)))
                for idx in combinations(range(len(vecs)), size))
    largest = list(families(r))
    smaller = chain.from_iterable(map(families, range(1, r)))
    count = Counter(chain([0], (s for _, s in smaller), (s for _, s in largest)))
    kr = cache(k_rank_f2)

    def satisfies_condition(idx: tuple[int, ...]) -> bool:
        factors = zip(*(vecs[i] for i in idx))
        return sum(kr(tuple(sorted(vs))) for vs in factors) >= 2 * r + 2
    sums = [s for idx, s in largest if satisfies_condition(idx)]
    return len(sums), all(count[s] == 1 for s in sums)


def components(vectors: Sequence[int]) -> list[tuple[list[int], int]]:
    """Connected parts of a family of nonzero bit vectors over F_2, with ranks."""
    basis: list[tuple[int, int]]
    basis, parent = [], list(range(len(vectors)))

    def find(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i
    independent = []
    for i, v in enumerate(vectors):
        used = 0                             # which vectors were added up
        for b, u in basis:
            if v ^ b < v:
                v, used = v ^ b, used ^ u
        if v:
            basis = sorted(basis + [(v, used | 1 << i)], reverse=True)
            independent.append(i)
        else:                                # a circuit joins its elements
            for j in range(i):
                if used >> j & 1:
                    parent[find(j)] = find(i)
    parts: dict[int, list[int]] = {}
    for i in range(len(vectors)):
        parts.setdefault(find(i), []).append(i)
    return [(p, sum(i in independent for i in p)) for p in parts.values()]


def splitting_f2(a: int, b: int, c: int, trials: int,
                 rng: np.random.Generator) -> tuple[int, int, bool]:
    """Test dim span >= d1 + d2 + d3 - 2 on the connected parts, with at least
    three elements, of random families of rank one tensors over F_2."""
    def dims_and_bounds() -> Iterator[tuple[int, int]]:
        for _ in range(trials):
            n = rng.integers(4, a * b * c + 4)
            fam = [[int(x) for x in rng.integers(1, 2 ** d, n)] for d in (a, b, c)]
            for part, dim in components([rank_one_code(t, (a, b, c)) for t in zip(*fam)]):
                if len(part) > 2:
                    yield dim, sum(r for f in fam for _, r in components([f[i] for i in part])) - 2
    found = list(dims_and_bounds())
    return len(found), ilen(d for d, m in found if d == m), all(d >= m for d, m in found)


def jennrich(T: np.ndarray, r: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Terms of T = sum a_s x b_s x c_s, if A, B have rank r and no two c_s are
    parallel. Floating point; r is the common rank of the first two flattenings."""
    a, b, c = T.shape
    U = np.linalg.svd(T.reshape(a, -1))[0][:, :r]
    V = np.linalg.svd(T.transpose(1, 0, 2).reshape(b, -1))[0][:, :r]
    S = np.einsum('ijk,ia,jb->abk', T, U, V)             # now r x r x c
    X, Y = S @ rng.standard_normal(c), S @ rng.standard_normal(c)
    P = np.linalg.eig(X @ np.linalg.inv(Y))[1]
    rows = np.einsum('sa,abk->sbk', np.linalg.inv(P), S)  # row s is b_s x c_s
    return [np.einsum('i,jk->ijk', U @ P[:, s], V @ rows[s]) for s in range(r)]


if __name__ == '__main__':
    I3, V = Matrix.eye(3), Matrix([[1, 1, 1, 1], [0, 1, 2, 3], [0, 1, 4, 9]])
    V5 = Matrix(4, 5, lambda i, t: t ** i)
    print('five points on the cubic curve: k-rank %d, condition: %s'
          % (k_rank(V5), 3 * k_rank(V5) >= 2 * 5 + 2))
    print('k-ranks: identity %d, 3 x 4 Vandermonde %d, with a repeated column %d'
          % (k_rank(I3), k_rank(V), k_rank(I3.row_join(I3[:, 0]))))
    for fmt, r in (((2, 2, 2), 2), ((3, 3, 2), 3)):
        n, unique = exhaustive_f2(*fmt, r)
        print('F_2, format %s, r = %d: %d sets satisfy the condition, all unique: %s'
              % ('x'.join(map(str, fmt)), r, n, unique))
    rng = np.random.default_rng(1)
    for fmt in ((2, 2, 2), (3, 2, 2), (3, 3, 2)):
        print('splitting bound, %s: %d connected families, %d with equality, holds: %s'
              % (('x'.join(map(str, fmt)),) + splitting_f2(*fmt, 3000, rng)))
    A, B, C = (rng.standard_normal(s) for s in ((5, 4), (6, 4), (2, 4)))
    found = jennrich(tensor(A, B, C), 4, rng)
    true = [tensor(A[:, [s]], B[:, [s]], C[:, [s]]) for s in range(4)]
    err = max(min(np.abs(t - f).max() for f in found) for t in true)
    print('Jennrich, 5x6x2, r = 4: terms recovered:', bool(err < 1e-8))
