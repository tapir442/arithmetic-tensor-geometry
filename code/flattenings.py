# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

"""Flattenings and cut ranks of tensors with any number of factors (Chapter 8, Section 5).

A tensor with m factors is a NumPy array with m axes. A cut is a set A of
axes, read as the partition A | (all axes not in A). The ranks computed
here are exact for the small 0/1 tensors used in the book, but they are
floating-point ranks (numpy.linalg.matrix_rank): numerical evidence for
small cases, not a proof.
"""
from collections.abc import Iterable, Set
from functools import reduce
from itertools import combinations
from math import prod
import numpy as np
from more_itertools import interleave

type Wire = tuple[Set[int], int]      # a shared index: its set of points I, its dimension d


def flattening(T: np.ndarray, side: Iterable[int]) -> np.ndarray:
    """The matrix of T across the cut side | rest (rows indexed by side)."""
    side = sorted(side)
    rest = [a for a in range(T.ndim) if a not in side]
    rows = prod(T.shape[a] for a in side)
    return np.transpose(T, side + rest).reshape(rows, -1)


def flattening_rank(T: np.ndarray, side: Iterable[int]) -> int:
    return int(np.linalg.matrix_rank(flattening(T, side)))


def cuts(m: int) -> list[frozenset[int]]:
    """All 2^(m-1) - 1 cuts of {0, ..., m-1}, each given by the side containing 0."""
    return [frozenset((0, *others)) for size in range(m - 1)
            for others in combinations(range(1, m), size)]


def shared_index(I: Iterable[int], d: int, m: int) -> np.ndarray:
    """D_I(d) as a tensor with m factors: dimension d at the points of I, 1 elsewhere."""
    I = set(I)
    T = np.zeros(tuple(d if x in I else 1 for x in range(m)), dtype=int)
    for j in range(d):
        T[tuple(j if x in I else 0 for x in range(m))] = 1
    return T


def kron(S: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Kronecker product of tensors with the same number of factors: group factor by factor."""
    m = S.ndim
    P = np.multiply.outer(S, T)                       # axes s_0..s_{m-1}, t_0..t_{m-1}
    order = list(interleave(range(m), range(m, 2 * m)))   # s_0, t_0, s_1, t_1, ...
    return np.transpose(P, order).reshape(tuple(S.shape[x] * T.shape[x] for x in range(m)))


def network(wires: Iterable[Wire], m: int) -> np.ndarray:
    """The product of shared indices prod_nu D_{I_nu}(d_nu); wires is a list of (I, d)."""
    return reduce(kron, (shared_index(I, d, m) for I, d in wires), np.ones((1,) * m, dtype=int))


if __name__ == '__main__':
    # Proposition (cut ranks): the cut rank of a network is the product of the
    # dimensions of the shared indices that cross the cut. Check on a 4-cycle.
    cycle = [({0, 1}, 2), ({1, 2}, 2), ({2, 3}, 2), ({3, 0}, 2)]
    T = network(cycle, 4)
    for side in cuts(4):
        crossing = prod(d for I, d in cycle if I & side and I - side)
        print(sorted(side), flattening_rank(T, side), crossing)
