# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

"""Checks for (C) exercises that no other script covers.

1. Chapter 1: multilinear ranks of all 256 tensors in F_2^(2x2x2).
2. Chapter 5: 2x2 matrices of rank at most one over F_p, and their zeta function.
3. Chapter 6: Waring ranks of all binary cubics over F_5 and F_7.
4. Chapter 7: the secant varieties sigma_2 of binary quintics, of 2x2x2 and of
   2x2x3 tensors.
5. Chapter 2: the rank of the rotation tensor (I | J) over F_p for p < 50, by brute force.
6. Chapter 2: the ranks of all 2x2x2 tensors over F_2, and Theorem 2.2.1 for invertible A.
7. Chapter 3: the points of the Segre variety P1 x P1 x P1 over F_2 and F_3.
8. Chapter 5: the rank distribution of 2x2x3 tensors over F_3.
9. Chapter 1: the 18 flattening minors of a 2x2x2 tensor span a space of dimension 9.
10. Chapter 1: the rank-one tensors in F_2^(2x2x3), counted in two ways.
11. Chapter 2: ranks over Q, R and C of the tensors (A | B) with entries in {-1, 0, 1}.
12. Chapter 3: the Hilbert function of the Segre ideal of 2x2x2 tensors.
13. Chapter 4: the probability that a random real 2x2x2 tensor has Det > 0.
14. Chapter 7: the maximal ranks of 2x2x3 tensors over F_2 and F_3.
15. Chapter 5: the GL_2^3-orbits on all 2x2x2 tensors over F_2, F_3 and F_4, against the
   counts of the four families (F_4 covers an even q that is not prime).

Run from the code/ directory: python check_exercises.py
"""
from collections import Counter
from collections.abc import Iterable, Sequence
from fractions import Fraction
from math import isqrt
from itertools import combinations, product
from operator import ge
import random
from typing import Any

import numpy as np
import sympy as sp
from more_itertools import ilen
from numpy.typing import ArrayLike

type IntMatrix = Sequence[Sequence[int]]
type Cubic = tuple[int, ...]                      # the coefficients (c0, c1, c2, c3)


def rank_mod(rows: Iterable[Iterable[int]], p: int) -> int:
    """Rank of a matrix (list of rows) over F_p by Gaussian elimination."""
    M = [[x % p for x in r] for r in rows]
    r = 0
    for c in range(len(M[0]) if M else 0):
        piv = next((i for i in range(r, len(M)) if M[i][c]), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        inv = pow(M[r][c], p - 2, p)
        M[r] = [x * inv % p for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c]:
                f = M[i][c]
                M[i] = [(a - f * b) % p for a, b in zip(M[i], M[r])]
        r += 1
    return r


# 1. Multilinear ranks over F_2 ------------------------------------------------
def flattenings(t: Sequence[IntMatrix]) -> tuple[IntMatrix, IntMatrix, IntMatrix]:
    """The three flattenings of t[i][j][k] (2x2x2) as 2x4 matrices."""
    T1 = [[t[i][j][k] for j in (0, 1) for k in (0, 1)] for i in (0, 1)]
    T2 = [[t[i][j][k] for i in (0, 1) for k in (0, 1)] for j in (0, 1)]
    T3 = [[t[i][j][k] for i in (0, 1) for j in (0, 1)] for k in (0, 1)]
    return T1, T2, T3


def multilinear_rank_counts() -> Counter[tuple[int, ...]]:
    def ranks(e: tuple[int, ...]) -> tuple[int, ...]:
        t = [[e[0:2], e[2:4]], [e[4:6], e[6:8]]]
        return tuple(rank_mod(F, 2) for F in flattenings(t))
    return Counter(map(ranks, product((0, 1), repeat=8)))


ml = multilinear_rank_counts()
print('multilinear ranks over F_2:', dict(sorted(ml.items())))
print('each r_i <= product of the other two:',
      all(r[i] <= r[(i + 1) % 3] * r[(i + 2) % 3] for r in ml for i in range(3)))


# 2. Rank at most one 2x2 matrices and the zeta function ------------------------
def count_rank_le1(p: int) -> int:
    return ilen(m for m in product(range(p), repeat=4) if (m[0] * m[3] - m[1] * m[2]) % p == 0)


q = sp.symbols('q')
counts = {p: count_rank_le1(p) for p in (2, 3, 5, 7)}
poly = sp.expand(sp.interpolate([(p, n) for p, n in counts.items()], q))
print('2x2 rank <= 1 over F_p, p = 2, 3, 5, 7:', list(counts.values()), ' polynomial:', poly)
T = sp.symbols('T')
m = sp.symbols('m', positive=True, integer=True)
# Z(T) = exp(sum_m N_m T^m / m) with N_m = poly(q^m); compare power series.
N = lambda k: poly.subs(q, q ** k)
# T Z' = Z * sum_m N_m T^m gives the coefficients: k z_k = N_1 z_(k-1) + ... + N_k z_0.
z: list[Any] = [sp.Integer(1)]
for k in range(1, 8):
    z.append(sp.expand(sum(N(j) * z[k - j] for j in range(1, k + 1)) / k))
# Z = (1-qT)/((1-q^2T)(1-q^3T)) up to T^7 iff Z (1-q^2T)(1-q^3T) - (1-qT) has no terms up to T^7.
excess = sp.Poly(sum(c * T ** k for k, c in enumerate(z)) * (1 - q ** 2 * T) * (1 - q ** 3 * T) - (1 - q * T), T)
print('zeta function = (1-qT)/((1-q^2T)(1-q^3T)) up to T^7:',
      all(sp.expand(excess.coeff_monomial(T ** k)) == 0 for k in range(8)))


# 3. Waring ranks of binary cubics over F_5 and F_7 -----------------------------
def waring_ranks(p: int) -> dict[Cubic, int]:
    """Waring rank of every binary cubic over F_p, as a dict coeffs -> rank.

    A cubic is the coefficient vector (c0, c1, c2, c3) of
    c0 x^3 + c1 x^2 y + c2 x y^2 + c3 y^3.
    """
    lines = [(1, b) for b in range(p)] + [(0, 1)]           # alpha x + beta y up to scalars
    cube = lambda a, b: ((a ** 3) % p, (3 * a * a * b) % p, (3 * a * b * b) % p, (b ** 3) % p)
    terms = {tuple(l * c % p for c in cube(*ln)) for ln in lines for l in range(1, p)}
    rank: dict[Cubic, int] = {(0, 0, 0, 0): 0}
    level: set[Cubic] = {(0, 0, 0, 0)}
    r = 0
    while len(rank) < p ** 4:
        r += 1
        new = set()
        for f in level:
            for t in terms:
                g = tuple((a + b) % p for a, b in zip(f, t))
                if g not in rank:
                    rank[g] = r
                    new.add(g)
        level = new
    return rank


for p in (5, 7):
    R = waring_ranks(p)
    dist = Counter(R.values())
    top = max(dist)
    print('F_%d: Waring ranks %s; largest %d; x^2y has rank %d'
          % (p, dict(sorted(dist.items())), top, R[(0, 1, 0, 0)]))
    # Which cubics have the largest rank: classify them by how they factor.
    # Dehomogenize with y = 1; if the degree in x drops by k, then y^k divides the cubic.
    s_ = sp.symbols('s')
    shapes = Counter()
    for f, r in R.items():
        if r == top:
            g = sp.Poly(sum(c * s_ ** (3 - i) for i, c in enumerate(f)), s_, modulus=p)
            fl: list[tuple[Any, Any]] = [(fac.degree(), e) for fac, e in g.factor_list()[1]]
            if g.degree() < 3:
                fl.append((1, 3 - g.degree()))
            shapes[tuple(sorted(fl))] += 1
    print('   cubics of largest rank, by (degree, multiplicity) of their factors:', dict(shapes))


# 4. Secant varieties by elimination --------------------------------------------
def jacobian_rank(param: Sequence[Any], params: Sequence[sp.Symbol], seed: int) -> int:
    rnd = random.Random(seed)
    J = sp.Matrix(param).jacobian(params)
    vals = {s: sp.Rational(rnd.randint(-9, 9), rnd.randint(1, 9)) for s in params}
    return J.subs(vals).rank()


# Binary quintics: f = l1 (x + a y)^5 + l2 (x + b y)^5 in the chart u_s = 1;
# the coefficient of binom(5, i) x^(5-i) y^i is l1 a^i + l2 b^i.
l1, l2, a, b = sp.symbols('l1 l2 a b')
A = sp.symbols('A0:6')
G = sp.groebner([A[i] - (l1 * a ** i + l2 * b ** i) for i in range(6)],
                l1, l2, a, b, *A, order='lex')
E = [g for g in G.exprs if g.free_symbols <= set(A)]
H2 = sp.Matrix(3, 4, lambda i, j: A[i + j])
minors = [H2.extract([0, 1, 2], list(c)).det() for c in combinations(range(4), 3)]
same = (sp.groebner(E, *A, order='grevlex') == sp.groebner(minors, *A, order='grevlex'))
print('quintics: elimination ideal has %d generators, equal to the ideal of 3x3 minors of H_2: %s'
      % (len(E), same))


def two_terms(dims: tuple[int, int, int]) -> tuple[list[Any], list[sp.Symbol]]:
    syms = []
    for s in range(2):
        syms.append([sp.symbols('%s%d_0:%d' % (n, s, d)) for n, d in zip('uvw', dims)])
    params = [z for S in syms for vec in S for z in vec]
    T = [sum(syms[s][0][i] * syms[s][1][j] * syms[s][2][k] for s in range(2))
         for i in range(dims[0]) for j in range(dims[1]) for k in range(dims[2])]
    return T, params


T222, P222 = two_terms((2, 2, 2))
print('2x2x2: the parametrization of sigma_2 has Jacobian rank %d = 8, so it is dominant and '
      'the elimination ideal is zero' % jacobian_rank(T222, P222, 1))

T223, P223 = two_terms((2, 2, 3))
t = sp.symbols('t0:12')
F3 = sp.Matrix(3, 4, lambda k, ij: t[(ij // 2) * 6 + (ij % 2) * 3 + k])   # rows: third factor
m3 = [F3.extract([0, 1, 2], list(c)).det() for c in combinations(range(4), 3)]
sub = dict(zip(t, T223))
vanish = all(sp.expand(m.subs(sub)) == 0 for m in m3)
dim_sigma = jacobian_rank(T223, P223, 2)
rnd = random.Random(3)
point = {s: sp.Rational(rnd.randint(-9, 9), rnd.randint(1, 9)) for s in P223}
at = dict(zip(t, [x.subs(point) for x in T223]))               # a general point of sigma_2
dim_minors = 12 - sp.Matrix(m3).jacobian(t).subs(at).rank()
print('2x2x3: the 3x3 minors of the 3 x 4 flattening vanish on sigma_2: %s; '
      'dim sigma_2 = %d, dim of the minors variety = %d' % (vanish, dim_sigma, dim_minors))


# 5. Chapter 2: the rotation tensor (I | J) over F_p, p < 50, by brute force ----------


def rank_le1_mask(S: np.ndarray, p: int) -> np.ndarray:
    """For an array S of 2x2x2 tensors (shape N x 2 x 2 x 2) over F_p: which have rank <= 1.

    A tensor has rank at most one exactly when all 2x2 minors of its three flattenings vanish."""
    ok = np.ones(len(S), dtype=bool)
    for axis in range(3):
        F = np.moveaxis(S, axis + 1, 1).reshape(len(S), 2, 4)
        for c1, c2 in combinations(range(4), 2):
            ok &= (F[:, 0, c1] * F[:, 1, c2] - F[:, 0, c2] * F[:, 1, c1]) % p == 0
    return ok


def rank_le2(T: ArrayLike, p: int) -> bool:
    """Brute force: is T = R + R' with rank R, rank R' <= 1?  R = u (x) v (x) w, where u and v
    run through representatives of the projective line and w through all nonzero vectors."""
    P1 = [(1, b) for b in range(p)] + [(0, 1)]
    W = np.array(list(filter(any, product(range(p), repeat=2))))
    T = np.array(T)
    rank_ones = (np.outer(u, v)[None, :, :, None] * W[:, None, None, :]
                 for u, v in product(P1, repeat=2))
    return any(rank_le1_mask((T[None] - R) % p, p).any() for R in rank_ones)


primes = [p for p in range(2, 50) if all(p % d for d in range(2, p))]
rot = {}
for p in primes:
    T = [[[1, 0], [0, -1 % p]], [[0, 1], [1, 0]]]   # T[i][j][k]: slices T[:, :, 0] = I, T[:, :, 1] = J
    rot[p] = 2 if rank_le2(T, p) else 3
predicted = {p: 2 if p % 4 == 1 else 3 for p in primes}
print('rotation tensor over F_p, p < 50: rank 2 for p =', [p for p in primes if rot[p] == 2],
      '; agrees with Example 2.2.2:', rot == predicted)


# 6. Chapter 2: ranks over F_2 and Theorem 2.2.1 on tensors with invertible A ------------
def rank_distribution_codes(dims: Sequence[int], p: int) -> tuple[np.ndarray, np.ndarray]:
    """Rank of every tensor of format dims over F_p, by breadth-first search over sums of
    rank-one tensors. Tensors are coded as integers in base p (C order of the entries)."""
    n = int(np.prod(dims))
    weights = p ** np.arange(n)[::-1]
    vecs = [list(filter(any, product(range(p), repeat=d))) for d in dims]
    ones = sorted({int((np.einsum('i,j,k->ijk', *map(np.array, uvw)).ravel() % p) @ weights)
                   for uvw in product(*vecs)})
    digits = lambda codes: (np.asarray(codes)[:, None] // weights) % p
    one_digits = digits(ones)
    rank = np.full(p ** n, -1, dtype=np.int8)
    rank[0] = 0
    frontier = np.array([0])
    r = 0
    while (rank < 0).any():
        r += 1
        fd = digits(frontier)
        new = np.unique(np.concatenate([((fd + od) % p) @ weights for od in one_digits]))
        new = new[rank[new] < 0]
        rank[new] = r
        frontier = new
    return rank, weights


rank2, w2 = rank_distribution_codes((2, 2, 2), 2)
inv = [np.array(M) for M in product((0, 1), repeat=4) if (M[0] * M[3] - M[1] * M[2]) % 2]
inv = [M.reshape(2, 2) for M in inv]
ok = True
by_rank = Counter()
for e in product((0, 1), repeat=8):
    T = np.array(e).reshape(2, 2, 2)
    A, B = T[:, :, 0], T[:, :, 1]
    if (A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]) % 2 == 0:
        continue
    M = np.array([[A[1, 1], A[0, 1]], [A[1, 0], A[0, 0]]]) @ B % 2     # A^-1 B over F_2
    # Over F_2 the adjugate is the inverse. M is diagonalizable if P^-1 M P is diagonal for some P.
    adj = lambda P: np.array([[P[1, 1], -P[0, 1]], [-P[1, 0], P[0, 0]]]) % 2
    diag = any(not ((adj(P) @ M @ P) % 2)[[0, 1], [1, 0]].any() for P in inv)
    r = int(rank2[int(T.ravel() @ w2)])
    ok &= r in (2, 3) and (r == 2) == diag
    by_rank[r] += 1
print('F_2, 2x2x2: rank distribution', np.bincount(rank2).tolist(),
      '; A invertible: %d of rank 2, %d of rank 3; Theorem 2.2.1 holds: %s' % (by_rank[2], by_rank[3], ok))


# 7. Chapter 3: points of the Segre variety P1 x P1 x P1 over F_2 and F_3 --------------
def segre_points(q: int) -> int:
    """Nonzero 2x2x2 tensors over F_q, up to scalars, whose flattening minors all vanish."""
    S = np.array(list(filter(any, product(range(q), repeat=8)))).reshape(-1, 2, 2, 2)
    return int(rank_le1_mask(S, q).sum()) // (q - 1)


seg = {q: segre_points(q) for q in (2, 3)}
print('Segre points over F_2, F_3:', [seg[2], seg[3]], '= (q+1)^3:', seg == {2: 27, 3: 64})


# 8. Chapter 5: rank distribution of 2x2x3 tensors over F_3 -----------------------------
rank3, _ = rank_distribution_codes((2, 2, 3), 3)
print('F_3, 2x2x3: rank distribution', np.bincount(rank3).tolist(), '; largest rank', int(rank3.max()))


# 9. Chapter 1: the 18 flattening minors of a 2x2x2 tensor span a space of dimension 9 ----
tt = {key: sp.Symbol('t%d%d%d' % key) for key in product((1, 2), repeat=3)}
flats = [sp.Matrix(2, 4, lambda i, c: tt[(i + 1, c // 2 + 1, c % 2 + 1)]),
         sp.Matrix(2, 4, lambda j, c: tt[(c // 2 + 1, j + 1, c % 2 + 1)]),
         sp.Matrix(2, 4, lambda k, c: tt[(c // 2 + 1, c % 2 + 1, k + 1)])]
minors18 = [F.extract([0, 1], list(c)).det() for F in flats for c in combinations(range(4), 2)]
monos = sorted({m for q in minors18 for m in sp.Poly(q, *tt.values()).monoms()})
coeffs = sp.Matrix([[dict(sp.Poly(q, *tt.values()).terms()).get(m, 0) for m in monos] for q in minors18])
print('the %d minors span a space of dimension %d' % (len(minors18), coeffs.rank()))


# 10. Chapter 1: rank-one tensors in F_2^(2x2x3), counted in two ways --------------------
vec = lambda d: filter(any, product((0, 1), repeat=d))
products = {tuple((np.einsum('i,j,k->ijk', *map(np.array, uvw)) % 2).ravel())
            for uvw in product(vec(2), vec(2), vec(3))}


def condition_iii(e: tuple[int, ...]) -> bool:
    """The first two flattenings have rank one."""
    T = np.array(e).reshape(2, 2, 3)
    return all(rank_mod(F.reshape(2, 6).tolist(), 2) == 1 for F in (T, T.transpose(1, 0, 2)))


by_condition = ilen(filter(condition_iii, product((0, 1), repeat=12)))
formula = (2**2 - 1) * (2**2 - 1) * (2**3 - 1)
print('rank one in F_2^(2x2x3): %d products, %d by condition (iii), formula %d'
      % (len(products), by_condition, formula))


# 11. Chapter 2: ranks over Q, R, C of (A | B) with entries in {-1, 0, 1}, A invertible ------


def ranks_QRC(A: IntMatrix, B: IntMatrix) -> tuple[int, int, int]:
    """Ranks over Q, R, C by Theorem 2.2.1: rank 2 iff A^-1 B is diagonalizable over the field."""
    d = A[0][0] * A[1][1] - A[0][1] * A[1][0]
    inv = [[Fraction(A[1][1], d), Fraction(-A[0][1], d)], [Fraction(-A[1][0], d), Fraction(A[0][0], d)]]
    M = [[sum(inv[i][l] * B[l][j] for l in range(2)) for j in range(2)] for i in range(2)]
    tr, det = M[0][0] + M[1][1], M[0][0] * M[1][1] - M[0][1] * M[1][0]
    disc = tr * tr - 4 * det
    if disc == 0:
        r = 2 if (M[0][1] == 0 and M[1][0] == 0 and M[0][0] == M[1][1]) else 3
        return r, r, r
    rational_root = disc > 0 and isqrt(disc.numerator) ** 2 == disc.numerator \
        and isqrt(disc.denominator) ** 2 == disc.denominator
    return (2 if rational_root else 3), (2 if disc > 0 else 3), 2


matrices = [(e[:2], e[2:]) for e in product((-1, 0, 1), repeat=4)]
invertible = [A for A in matrices if A[0][0] * A[1][1] != A[0][1] * A[1][0]]
ranks = [ranks_QRC(A, B) for A, B in product(invertible, matrices)]
total = len(ranks)
diffQR = ilen(r for r in ranks if r[0] != r[1])
diffRC = ilen(r for r in ranks if r[1] != r[2])
print('entries in {-1,0,1}, A invertible: %d tensors; rank differs over Q and R for %d, over R and C for %d'
      % (total, diffQR, diffRC))


# 12. Chapter 3: Hilbert function of the Segre ideal of 2x2x2 tensors -------------------
xs3, ys3, zs3 = sp.symbols('x1 x2'), sp.symbols('y1 y2'), sp.symbols('z1 z2')
tvars = [tt[key] for key in product((1, 2), repeat=3)]
ideal = [tt[(i, j, k)] - xs3[i - 1] * ys3[j - 1] * zs3[k - 1] for (i, j, k) in tt]
G = sp.groebner(ideal, *xs3, *ys3, *zs3, *tvars, order='lex')
E = [g for g in G.exprs if g.free_symbols <= set(tvars)]
lead = [sp.Poly(g, *tvars).monoms(order='lex')[0] for g in E]


def standard(d: int) -> int:
    """Monomials of degree d in the t's divisible by no leading term of the Groebner basis."""
    return ilen(m for m in product(range(d + 1), repeat=8) if sum(m) == d
                and not any(all(map(ge, m, l)) for l in lead))


H = [standard(d) for d in range(5)]
print('Hilbert function H_I(d), d = 0..4:', H, '= (d+1)^3:', H == [(d + 1) ** 3 for d in range(5)])


# 13. Chapter 4: probability that a random real 2x2x2 tensor has Det > 0 -----------------
def det_positive_fraction(T: np.ndarray) -> float:
    A, B = T[:, :, :, 0], T[:, :, :, 1]
    al = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0]
    ga = B[:, 0, 0] * B[:, 1, 1] - B[:, 0, 1] * B[:, 1, 0]
    be = A[:, 0, 0] * B[:, 1, 1] + A[:, 1, 1] * B[:, 0, 0] - A[:, 0, 1] * B[:, 1, 0] - A[:, 1, 0] * B[:, 0, 1]
    return float(np.mean(be * be - 4 * al * ga > 0))


gen = np.random.default_rng(2026)
N = 2_000_000
gauss = det_positive_fraction(gen.standard_normal((N, 2, 2, 2)))
unif = det_positive_fraction(gen.uniform(-1, 1, (N, 2, 2, 2)))
print('P(Det > 0): Gaussian %.4f (pi/4 = %.4f), uniform on [-1,1] %.4f' % (gauss, np.pi / 4, unif))


# 14. Chapter 7: maximal ranks of 2x2x3 tensors over F_2 and F_3 -------------------------
for p in (2, 3):
    rk = rank3 if p == 3 else rank_distribution_codes((2, 2, 3), p)[0]   # F_3: computed in 8.
    dist = np.bincount(rk).tolist()
    print('F_%d, 2x2x3: maximal rank %d, attained by %d tensors (distribution %s)'
          % (p, len(dist) - 1, dist[-1], dist))


# 15. Chapter 5: orbits of GL_2(F_q)^3 on F_q^(2x2x2) for q = 2, 3, 4 ----------------------
def field_tables(q: int) -> tuple[np.ndarray, np.ndarray]:
    """Addition and multiplication tables; F_4 = {0, 1, w, w+1} is coded as 0, 1, 2, 3."""
    if q == 4:
        mul4 = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
        return np.array([[a ^ b for b in range(4)] for a in range(4)]), np.array(mul4)
    r = np.arange(q)
    return (r[:, None] + r) % q, (r[:, None] * r) % q


def orbits(q: int) -> tuple[np.ndarray, np.ndarray]:
    """Label every tensor by the smallest code in its orbit."""
    add, mul = field_tables(q)
    weights = q ** np.arange(8).reshape(2, 2, 2)
    T = (np.arange(q ** 8)[:, None, None, None] // weights) % q
    gens = [((0, 1), (1, 0))] + [((1, c), (0, 1)) for c in range(1, q)] + [((c, 0), (0, 1)) for c in range(2, q)]
    maps = []
    for axis in (1, 2, 3):
        X = np.moveaxis(T, axis, 1)
        for g in gens:
            Y = np.stack([add[mul[g[i][0], X[:, 0]], mul[g[i][1], X[:, 1]]] for i in (0, 1)], axis=1)
            maps.append((np.moveaxis(Y, 1, axis) * weights).sum(axis=(1, 2, 3)))
    label = np.arange(q ** 8)
    while True:
        new = label.copy()
        for m in maps:
            new = np.minimum(new, new[m])
            np.minimum.at(new, m, new.copy())
        if np.array_equal(new, label):
            return label, weights
        label = new


for q in (2, 3, 4):
    label, weights = orbits(q)
    sizes = np.bincount(label)
    split = q ** 3 * (q - 1) ** 2 * (q + 1) ** 3 // 2
    nonsplit = q ** 3 * (q - 1) ** 4 * (q + 1) // 2
    bisep = q * (q - 1) ** 2 * (q + 1) ** 2
    w = q * (q * q - 1) ** 3
    expected = sorted([1, (q - 1) * (q + 1) ** 3, bisep, bisep, bisep, split, nonsplit, w])
    orbit_w = int(sizes[label[weights[0, 0, 1] + weights[0, 1, 0] + weights[1, 0, 0]]])
    order = (q * (q - 1) ** 2 * (q + 1)) ** 3
    print('F_%d: %d orbits, sizes as in Chapter 5: %s; stabilizer of W has order %d = q^2(q-1)^3: %s'
          % (q, np.count_nonzero(sizes), sorted(sizes[sizes > 0].tolist()) == expected,
             order // orbit_w, orbit_w == w and order // orbit_w == q ** 2 * (q - 1) ** 3))
