# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

"""Checks for the computations of Chapter 8."""
from collections.abc import Callable, Sequence
from functools import reduce
from itertools import accumulate, product, repeat
from math import log2, sqrt, pi
from typing import Any
import numpy as np
from sympy import Matrix, I, re, im, Rational, eye

def e(i: int, d: int) -> np.ndarray:
    v = np.zeros(d, dtype=int); v[i] = 1; return v

def outer(*vs: np.ndarray) -> np.ndarray:
    return reduce(np.multiply.outer, vs)

def cut_ranks(T: np.ndarray) -> list[int]:
    """Ranks of the three flattenings {i} | rest of a 3-tensor."""
    a, b, c = T.shape
    return [int(np.linalg.matrix_rank(M)) for M in (T.reshape(a, b*c),
            T.transpose(1, 0, 2).reshape(b, a*c),
            T.transpose(2, 0, 1).reshape(c, a*b))]

# 1. Y = D_{x,w,y}(d) and the little Coppersmith-Winograd tensor U
for d in range(2, 7):
    Y = sum(outer(e(j, d), e(j, d), e(j, d)) for j in range(d))
    U = sum(outer(e(0, d), e(j, d), e(j, d)) + outer(e(j, d), e(0, d), e(j, d))
            + outer(e(j, d), e(j, d), e(0, d)) for j in range(1, d))
    print('d =', d, 'cut ranks Y', cut_ranks(Y), 'U', cut_ranks(U),  # pyright: ignore[reportArgumentType]
          ' bound P(U) <= %.3f, w(Y) = %.3f' % (log2(d-1) + 1.5*log2(3), 1.5*log2(d)))

# 2. Gaussian width: sqrt(2 pi) E max g.x equals half the perimeter
rng = np.random.default_rng(1)
g = rng.standard_normal((2_000_000, 2))
def width(pts: Sequence[tuple[float, float]]) -> float:
    return sqrt(2*pi) * (g @ np.array(pts, float).T).max(axis=1).mean()
tri = [(0, 0), (1, 0), (0.5, sqrt(3)/2)]
print('width: segment %.4f (1), triangle %.4f (1.5), unit square %.4f (2)'
      % (width(tri[:2]), width(tri), width([(0, 0), (1, 0), (1, 1), (0, 1)])))
print('width: tripod centre + triangle %.4f (1.5)' % width(tri + [(0.5, sqrt(3)/6)]))

# 3. Points 0,1,2 on a line: D_{01}(d) (+) D_{12}(d) has cut rank d+1 at both cuts
for d in range(2, 6):
    T = np.zeros((d+1, 2*d, d+1), dtype=int)
    for j in range(d):
        T[j, j, d] = 1            # first summand: blocks 0..d-1, 0..d-1, {d}
        T[d, d+j, j] = 1          # second summand: blocks {d}, d..2d-1, 0..d-1
    a, b, c = T.shape
    left = np.linalg.matrix_rank(T.reshape(a, b*c))          # {0} | {1,2}
    right = np.linalg.matrix_rank(T.reshape(a*b, c))         # {0,1} | {2}
    print('line d=%d cut ranks %d %d; integral 2log(d+1)=%.3f vs log d + 2=%.3f'
          % (d, left, right, 2*log2(d+1), log2(d)+2))

# 4. W: tensor powers have flattening rank 2^n, and the rank bound (3n+1)2^n
W = outer(e(0,2),e(0,2),e(1,2)) + outer(e(0,2),e(1,2),e(0,2)) + outer(e(1,2),e(0,2),e(0,2))
def kron3(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a, b, c = A.shape; x, y, z = B.shape
    return np.einsum('ijk,lmn->iljmkn', A, B).reshape(a*x, b*y, c*z)
for n, Wn in enumerate(accumulate(repeat(W, 4), kron3), 1):
    print('W^%d cut ranks' % n, cut_ranks(Wn), ' 2^n =', 2**n)
print('h(1/3) = %.5f, asymptotic subrank of W = 2^h(1/3) = %.5f'
      % (log2(3) - 2/3, 2**(log2(3) - 2/3)))

# 5. The real rotation tensor is the structure tensor of C over R, and
#    C (x)_R C = C x C, so T^(x)2 is equivalent over R to T (+) T.
def struct(mult: Callable[[Any, Any], Sequence[int]], basis: Sequence[Any]) -> np.ndarray:
    """Structure tensor t_{ijk}: e_i * e_j = sum_k t_{ijk} e_k."""
    n = len(basis)
    return np.array([[mult(basis[i], basis[j]) for j in range(n)] for i in range(n)])
TC = np.zeros((2, 2, 2), dtype=int)
for (i, a), (j, b) in product(enumerate([1, I]), repeat=2):
    z = complex(a*b)
    TC[i, j] = [round(z.real), round(z.imag)]
print('slices of the structure tensor of C:', TC[0].tolist(), TC[1].tolist())
T2 = kron3(TC, TC)
# phi: C (x) C -> C x C, z (x) w -> (zw, z conj(w)), in real coordinates
basis = [(1, 1), (1, I), (I, 1), (I, I)]
Phi = Matrix([[re(z*w), im(z*w), re(z*w.conjugate()), im(z*w.conjugate())]
              for z, w in basis]).T          # columns are images of basis vectors
P = np.array(Phi.tolist(), dtype=float)
Pinv = np.linalg.inv(P)
# transform: inputs by Pinv^T (coordinates), output by P
S = np.einsum('ijk,ai,bj,ck->abc', T2, Pinv.T, Pinv.T, P)
TT = np.zeros((4, 4, 4)); TT[:2, :2, :2] = TC; TT[2:, 2:, 2:] = TC
print('T(x)T equivalent to T(+)T over R:', np.allclose(S, TT))

# 6. The rank bound with two errors needs b/q -> 0: a rank-one Z with Z in 2^-q Z, G in 2^q Z, |E| = 2^-q
for q in (1, 3, 8):
    Z = Matrix([[1, -2**q], [Rational(-1, 2**q), 1]]); G = Matrix([[0, 2**q], [0, 0]])
    E = eye(2) - Z - G
    print('q=%d rank Z=%d, |E|_F=%s' % (q, Z.rank(), sqrt(sum(x**2 for x in E))))

#    Random instances of the theorem: the rank of Z is never below (1-e^2) r (q-log2(1+e))/(q+b).
rng = np.random.default_rng(1)
cases = violations = 0
for _ in range(5000):
    r, q, b = int(rng.integers(1, 7)), int(rng.integers(1, 4)), int(rng.integers(0, 4))
    k = int(rng.integers(0, r + 1))
    Zn = rng.integers(-2, 3, (r, k)) @ rng.integers(-4, 5, (k, r)) / 2**b
    Gn = 2**q * np.round((np.eye(r) - Zn) / 2**q)
    eps = np.linalg.norm(np.eye(r) - Zn - Gn) / sqrt(r)
    if eps < 1:
        cases += 1
        violations += np.linalg.matrix_rank(Zn) < (1 - eps**2) * r * (q - log2(1 + eps)) / (q + b) - 1e-9
print('rank under two errors: %d random cases, %d violations' % (cases, violations))

# 7. Numerical evidence: W (x) W (Kronecker, 4x4x4) has a real 7-term decomposition
#    with bounded factors, while 6 terms only give approximations (border rank 4).
def als(T: np.ndarray, r: int, seed: int, it: int = 3000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    A, B, C = [rng.standard_normal((4, r)) for _ in range(3)]
    for _ in range(it):
        A = np.linalg.lstsq(np.einsum('jr,kr->jkr', B, C).reshape(16, r), T.reshape(4, 16).T, rcond=None)[0].T
        B = np.linalg.lstsq(np.einsum('ir,kr->ikr', A, C).reshape(16, r), T.transpose(1, 0, 2).reshape(4, 16).T, rcond=None)[0].T
        C = np.linalg.lstsq(np.einsum('ir,jr->ijr', A, B).reshape(16, r), T.transpose(2, 0, 1).reshape(4, 16).T, rcond=None)[0].T
    err = np.linalg.norm(np.einsum('ir,jr,kr->ijk', A, B, C) - T)
    return err, max(np.abs(M).max() for M in (A, B, C))
WW = kron3(W, W).astype(float)
for r in (6, 7):
    err, size = min(als(WW, r, s) for s in range(8))
    print('W(x)W with %d terms: best error %.1e, largest factor entry %.1f' % (r, err, size))

# 8. Two tensors on a square (Example "Two tensors on a square", after Eto 2026).
#    Points a=(-1,0), a'=(1,0), b=(0,-1), b'=(0,1); axes in the order a, a', b, b'.
#    T_C has entry c_ij at (i, i, j, j). Ranks across all seven cuts, and whether
#    the cut is made by a line (for four points in convex position: every cut but
#    the one into the two diagonals {a,a'} | {b,b'}).
def square_tensor(C: Sequence[Sequence[int]]) -> np.ndarray:
    T = np.zeros((2, 2, 2, 2), dtype=int)
    for i, j in product(range(2), repeat=2):
        T[i, i, j, j] = C[i][j]
    return T

def rank_across(T: np.ndarray, side: Sequence[int]) -> int:
    rest = [k for k in range(4) if k not in side]
    M = T.transpose(list(side) + rest).reshape(2 ** len(side), -1)
    return int(np.linalg.matrix_rank(M))

square_cuts = [(0,), (1,), (2,), (3,), (0, 2), (0, 3), (0, 1)]
names = {0: 'a', 1: "a'", 2: 'b', 3: "b'"}
T1 = square_tensor([[1, 1], [1, 1]]); Tm = square_tensor([[-1, 1], [1, 1]])
print('square: T_C1 and T_C-1 congruent mod 2:', bool(((T1 - Tm) % 2 == 0).all()))
for side in square_cuts:
    line = side != (0, 1)
    print('square cut {%s}: ranks %d %d, made by a line: %s' % (
        ','.join(names[k] for k in side), rank_across(T1, side), rank_across(Tm, side), line))
wire = np.eye(2, dtype=int)
print('square: T_C1 is the product of the wires aa\' and bb\':',
      bool((T1 == np.einsum('ij,kl->ijkl', wire, wire)).all()))
# T_C is a product of two wires after a change of basis at a and b exactly when
# rk C = 1 and C has no zero entry: check over all C with entries in {-1,0,1,2}.
def product_criterion(c: tuple[int, ...]) -> bool:
    C = [c[:2], c[2:]]; T = square_tensor(C)
    crossing, line4, rank = rank_across(T, (0, 1)), rank_across(T, (0, 2)), Matrix(C).rank()
    wires = (crossing == 1 and line4 == 4)
    return crossing == rank and line4 == sum(map(bool, c)) and wires == (rank == 1 and 0 not in c)
ok = all(map(product_criterion, product((-1, 0, 1, 2), repeat=4)))
print('square: crossing cut rank = rk C, line cut {a,b} rank = number of nonzero entries:', ok)

# 9. Exercise 2 of Section 6 is optimal (Gao 2026): if Z in 2^-q Z, G in 2^q Z, rk Z <= 1
#    and I_2 = Z + G + E, then 2^q E is integral; E = 0 would make Z = I - G integral and
#    congruent to I mod 2, hence invertible. So |E|_F >= 2^-q. Brute force for q = 1.
q = 1
vals = [Rational(k, 2 ** q) for k in range(-8, 9)]
def least_error(z: tuple[Any, ...]) -> Any:
    """Least |E|_F^2 for this Z: I - Z = G + E, and we choose G in 2Z entrywise."""
    return sum(min((x - 2 * k) ** 2 for k in range(-6, 7)) for x in eye(2) - Matrix(2, 2, z))
best = min(least_error(z) for z in product(vals, repeat=4) if z[0] * z[3] == z[1] * z[2])
print('q=1, rank Z <= 1: least |E|_F^2 over the search = %s (2^-2q = %s)' % (best, Rational(1, 4 ** q)))

# 10. Section 7, the case of Q(sqrt 2): if a+b*sqrt2 is close to 1 and a-b*sqrt2 is close to an integer v, then v is odd.
near = [(a, b) for a, b in product(range(-300, 301), repeat=2)
        if abs(a + b * sqrt(2) - 1) < 0.2 and abs(a - b * sqrt(2) - round(a - b * sqrt(2))) < 0.2]
print('Q(sqrt2): %d cases, all v odd: %s' % (len(near), all(round(a - b * sqrt(2)) % 2 == 1 for a, b in near)))
print('Q(sqrt2): %.5f and %.5f' % (1 + (1 - sqrt(2)) ** 10, 1 + (1 + sqrt(2)) ** 10))
#     Rounding the entries of the rank-one matrix (1,s)(1,s)^T, s = sqrt 2, gives rank 2; rounding s first keeps rank 1.
rounded = [Rational(round(sqrt(2) * 2 ** h), 2 ** h) for h in range(1, 31)]
print('rounding entries: rank 2, rounding factors: rank 1:',
      all(Matrix([[1, x], [x, 2]]).rank() == 2 and Matrix([[1, x], [x, x ** 2]]).rank() == 1 for x in rounded))
