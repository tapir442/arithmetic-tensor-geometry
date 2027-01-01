# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

from collections.abc import Sequence

type Matrix = Sequence[Sequence[int]]
type Tensor = Sequence[Matrix]                    # T[i][j][k]

def det2(m: Matrix, p: int) -> int:
    return (m[0][0]*m[1][1] - m[0][1]*m[1][0]) % p

def flattening_ranks(T: Tensor, p: int) -> list[int]:
    """Ranks over F_p of the three 2 x 4 flattenings."""
    def rank_2x4(rows: Matrix) -> int:
        r0, r1 = rows
        if not any(r0) and not any(r1):
            return 0
        minors = [(r0[a]*r1[b] - r0[b]*r1[a]) % p
                  for a in range(4) for b in range(a+1, 4)]
        return 2 if any(minors) else 1
    f1 = [[T[i][j][k] for j in (0, 1) for k in (0, 1)] for i in (0, 1)]
    f2 = [[T[i][j][k] for i in (0, 1) for k in (0, 1)] for j in (0, 1)]
    f3 = [[T[i][j][k] for i in (0, 1) for j in (0, 1)] for k in (0, 1)]
    return [rank_2x4(f) for f in (f1, f2, f3)]

def hyperdet(T: Tensor, p: int) -> int:
    """Cayley's hyperdeterminant: discriminant of det(x*A + y*B)."""
    A, B = T[0], T[1]
    alpha = det2(A, p)
    gamma = det2(B, p)
    beta = (A[0][0]*B[1][1] + A[1][1]*B[0][0]
            - A[0][1]*B[1][0] - A[1][0]*B[0][1]) % p
    return (beta*beta - 4*alpha*gamma) % p

def is_square(a: int, p: int) -> bool:
    return a % p == 0 or pow(a, (p - 1)//2, p) == 1

def rank222(T: Tensor, p: int) -> int:
    """Rank over F_p (p an odd prime) of a 2x2x2 tensor T[i][j][k]."""
    ranks = flattening_ranks(T, p)
    if max(ranks) == 0:
        return 0
    if max(ranks) == 1:
        return 1
    D = hyperdet(T, p)
    if D != 0:
        return 2 if is_square(D, p) else 3
    return 2 if min(ranks) == 1 else 3
