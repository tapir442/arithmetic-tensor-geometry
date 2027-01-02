# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

"""Computer checks of the solutions in Appendix D.

Each check tests the claims of one solution: exactly where the claim is finite (small fields,
small formats), and symbolically or on random instances otherwise.  Solutions that are pure
proofs with nothing to compute (4.1.2, 4.1.4, 7.3.1) are listed but not checked.
Run from the code/ directory: python check_solutions.py
"""
import random
from collections.abc import Sequence
from fractions import Fraction
from itertools import product, combinations, permutations, takewhile
from math import log2, prod, sqrt
from typing import Any, Protocol

import numpy as np
from more_itertools import ilen, map_reduce
from sympy import Matrix, Poly, Rational, expand, factor_list, symbols, series, log, simplify

rng = random.Random(20261230)
IDX = list(product((0, 1), repeat=3))

type Shape = tuple[int, int, int]
type IntMatrix = Sequence[Sequence[int]]


# ---------- small finite fields ----------------------------------------------------------
class Field[E](Protocol):
    """What the checks need from a finite field with elements of type E."""
    q: int
    elems: list[E]
    zero: E
    one: E

    def add(self, a: E, b: E, /) -> E: ...
    def sub(self, a: E, b: E, /) -> E: ...
    def mul(self, a: E, b: E, /) -> E: ...
    def emb(self, n: int, /) -> E: ...


class Fp:
    def __init__(self, p: int) -> None:
        self.p, self.q = p, p
        self.elems = list(range(p))

    def add(self, a: int, b: int) -> int: return (a + b) % self.p
    def sub(self, a: int, b: int) -> int: return (a - b) % self.p
    def mul(self, a: int, b: int) -> int: return (a * b) % self.p
    def emb(self, n: int) -> int: return n % self.p
    zero, one = 0, 1


type Pair = tuple[int, int]


class F9:
    """F_3(i) with i^2 = -1; elements (a, b) = a + b i."""
    q = 9
    elems = [(a, b) for a in range(3) for b in range(3)]
    zero, one = (0, 0), (1, 0)

    def add(self, x: Pair, y: Pair) -> Pair: return ((x[0] + y[0]) % 3, (x[1] + y[1]) % 3)
    def sub(self, x: Pair, y: Pair) -> Pair: return ((x[0] - y[0]) % 3, (x[1] - y[1]) % 3)
    def mul(self, x: Pair, y: Pair) -> Pair:
        return ((x[0] * y[0] - x[1] * y[1]) % 3, (x[0] * y[1] + x[1] * y[0]) % 3)
    def emb(self, n: int) -> Pair: return (n % 3, 0)


def outer[E](F: Field[E], u: Sequence[E], v: Sequence[E], w: Sequence[E],
             shape: Shape = (2, 2, 2)) -> tuple[E, ...]:
    a, b, c = shape
    return tuple(F.mul(F.mul(u[i], v[j]), w[k]) for i in range(a) for j in range(b) for k in range(c))


def rank_one_set[E](F: Field[E], shape: Shape = (2, 2, 2)) -> set[tuple[E, ...]]:
    a, b, c = shape
    nz = lambda n: [v for v in product(F.elems, repeat=n) if any(x != F.zero for x in v)]
    return {outer(F, u, v, w, shape) for u, v, w in product(nz(a), nz(b), nz(c))}


def rank_le2[E](F: Field[E], T: tuple[E, ...], R1: set[tuple[E, ...]]) -> int | None:
    """Rank of T if it is at most 2, else None."""
    if all(x == F.zero for x in T):
        return 0
    if T in R1:
        return 1
    return 2 if any(tuple(map(F.sub, T, R)) in R1 for R in R1) else None


def tensor[E](F: Field[E], A: IntMatrix, B: IntMatrix) -> tuple[E, ...]:
    """(A | B) as a flat tuple t_{ijk}, i = slice index."""
    return tuple(F.emb(x) for S in (A, B) for row in S for x in row)


def flat(T: Sequence[int], shape: Shape, mode: int) -> Matrix:
    a, b, c = shape
    t = np.array(T, dtype=object).reshape(shape)
    return Matrix(np.moveaxis(t, mode, 0).reshape(shape[mode], -1).tolist())


def mlranks(T: Sequence[int], shape: Shape = (2, 2, 2), p: int | None = None) -> tuple[int, ...]:
    def rank(M: Matrix) -> int:
        return M.rank() if p is None else M.applyfunc(lambda x: x % p).rank(iszerofunc=lambda x: x % p == 0)
    return tuple(rank(flat(T, shape, m)) for m in range(3))


def rank_mod_p(M: IntMatrix, p: int) -> int:
    """Rank of an integer matrix over F_p by Gaussian elimination."""
    M = [[x % p for x in row] for row in M]
    r, cols = 0, len(M[0]) if M else 0
    for c in range(cols):
        piv = next((i for i in range(r, len(M)) if M[i][c]), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        inv = pow(M[r][c], -1, p)
        M[r] = [x * inv % p for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c]:
                f = M[i][c]
                M[i] = [(x - f * y) % p for x, y in zip(M[i], M[r])]
        r += 1
    return r


def flatmod(T: Sequence[int], shape: Shape, mode: int, p: int) -> int:
    t = np.array(T, dtype=object).reshape(shape)
    return rank_mod_p(np.moveaxis(t, mode, 0).reshape(shape[mode], -1).tolist(), p)


def mod_ranks(T: Sequence[int], shape: Shape, p: int) -> list[int]:
    """The multilinear ranks over F_p."""
    return [flatmod(T, shape, m, p) for m in range(3)]


def matmul(n: int) -> np.ndarray:
    """The matrix multiplication tensor M_<n>."""
    T = np.zeros((n * n,) * 3, dtype=int)
    for i, j, l in product(range(n), repeat=3):
        T[i * n + j, j * n + l, l * n + i] = 1
    return T


def Det(t: Sequence[Any]) -> Any:
    """Cayley's hyperdeterminant, from the formula of Chapter 4 (t indexed by (i,j,k) in {0,1}^3)."""
    g = lambda i, j, k: t[(i - 1) * 4 + (j - 1) * 2 + (k - 1)]
    a = (g(1,1,1)**2*g(2,2,2)**2 + g(1,1,2)**2*g(2,2,1)**2 + g(1,2,1)**2*g(2,1,2)**2 + g(2,1,1)**2*g(1,2,2)**2)
    b = (g(1,1,1)*g(1,1,2)*g(2,2,1)*g(2,2,2) + g(1,1,1)*g(1,2,1)*g(2,1,2)*g(2,2,2)
         + g(1,1,1)*g(1,2,2)*g(2,1,1)*g(2,2,2) + g(1,1,2)*g(1,2,1)*g(2,1,2)*g(2,2,1)
         + g(1,1,2)*g(1,2,2)*g(2,1,1)*g(2,2,1) + g(1,2,1)*g(1,2,2)*g(2,1,1)*g(2,1,2))
    c = g(1,1,1)*g(1,2,2)*g(2,1,2)*g(2,2,1) + g(1,1,2)*g(1,2,1)*g(2,1,1)*g(2,2,2)
    return a - 2 * b + 4 * c


def act(A: IntMatrix, B: IntMatrix, C: IntMatrix, T: Sequence[Any], shape: Shape) -> np.ndarray:
    t = np.array(T, dtype=object).reshape(shape)
    return np.einsum('ai,bj,ck,ijk->abc', np.array(A, dtype=object), np.array(B, dtype=object),
                     np.array(C, dtype=object), t)


results: list[bool] = []


def check(name: str, ok: bool) -> None:
    results.append(ok)
    print(f"{name}: {ok}")


# ---------- Chapter 1 ---------------------------------------------------------------------
def ch1() -> None:
    F = Fp(3)
    nz = [v for v in product(range(3), repeat=2) if any(v)]
    fibres = map_reduce(product(nz, repeat=3), lambda t: outer(F, t[0], t[1], t[2]))
    ok = all(len(f) == 4 for f in fibres.values())  # (q-1)^2 = 4 scalings with lambda mu nu = 1
    prop = lambda u, u2: any(all(l * x % 3 == y for x, y in zip(u, u2)) for l in (1, 2))
    ok &= all(prop(f[0][m], g[m]) for f in fibres.values() for g in f for m in range(3))
    check("1.2.2 u(x)v(x)w determines u, v, w up to scalars with product 1 (F_3)", ok)

    T = (1, 0, 0, 1, 0, 0, 0, 0)  # (I | 0)
    check("1.3.2 (I|0) has multilinear ranks (1,2,2)", mlranks(T) == (1, 2, 2))

    bounded = lambda r: all(r[i] <= r[j] * r[k] for i, j, k in permutations(range(3)))
    ok = all(bounded(mod_ranks(T, (2, 2, 2), 2)) for T in product(range(2), repeat=8))
    ok &= all(bounded(mod_ranks([rng.randrange(3) for _ in range(18)], (2, 3, 3), 3)) for _ in range(300))
    check("1.3.3 r_i <= r_j r_k (all of F_2^{2x2x2}, 300 random in F_3^{2x3x3})", ok)

    T1 = (1, 2, 2, 4, 3, 6, 6, 12)
    T2 = (1, 2, 2, 4, 3, 6, 6, 13)
    ok = T1 == tuple(u * v * w for u in (1, 3) for v in (1, 2) for w in (1, 2)) and Matrix([[3, 6], [6, 13]]).det() == 3
    ok &= mlranks(T2) != (1, 1, 1)
    check("1.4.1 first tensor = (1,3)(x)(1,2)(x)(1,2); second has a slice of det 3", ok)

    ok = mlranks((1, 0, 0, 1, 0, 0, 0, 0))[0] == 1
    all_ranks = (mod_ranks(T, (2, 2, 2), 3) for T in product(range(3), repeat=8))
    ok &= all(r == [1, 1, 1] for r in all_ranks if sorted(r)[:2] == [1, 1])
    check("1.4.2 two flattenings of rank one force rank one (all of F_3^{2x2x2})", ok)


# ---------- Chapter 2 ---------------------------------------------------------------------
def ch2() -> None:
    G = ((1, 0), (0, 0)), ((0, 0), (0, 1))
    W = ((0, 1), (1, 0)), ((1, 0), (0, 0))
    ok_G = ok_W = True
    R1 = {}
    for p in (2, 3, 5, 7):
        F = Fp(p)
        R1[p] = rank_one_set(F)
        ok_G &= rank_le2(F, tensor(F, *G), R1[p]) == 2
        ok_W &= rank_le2(F, tensor(F, *W), R1[p]) is None
    check("2.1.1 rank G = 2 over F_2, F_3, F_5, F_7", ok_G)

    M = ((0, 2), (1, 0))
    I = ((1, 0), (0, 1))
    x = symbols('x')
    ok = len(factor_list(x**2 - 2)[1]) == 1  # irreducible over Q
    for p in (2, 3, 5, 7, 11, 13):
        F = Fp(p)
        R = R1[p] if p in R1 else rank_one_set(F)
        r = rank_le2(F, tensor(F, I, M), R)
        ok &= (r == 2) == (p % 8 in (1, 7))
    check("2.2.2 (I|M), M=[[0,2],[1,0]]: x^2-2 irreducible over Q; rank 2 over F_p iff p = +-1 mod 8 (p<=13)", ok)
    check("2.2.3 rank W > 2 over F_2, F_3, F_5, F_7", ok_W)

    ok = all(Matrix(matmul(n).reshape(n * n, -1).tolist()).rank() == n * n for n in (2, 3, 4))
    check("2.3.4 the first flattening of M_<n> has rank n^2 (n = 2, 3, 4)", ok)

    F = F9()
    J = ((0, -1), (1, 0))
    r = rank_le2(F, tensor(F, I, J), rank_one_set(F))
    check("2.4.4 rank of (I|J) over F_9 is 2", r == 2)


# ---------- Chapter 3 ---------------------------------------------------------------------
def ch3() -> None:
    rows = []
    for _ in range(40):
        u, v, w = ([rng.randint(-5, 5) for _ in range(2)] for _ in range(3))
        rows.append([1] + [u[i] * v[j] * w[k] for i, j, k in IDX])
    rows.append([1] + [0] * 8)
    check("3.2.3 no nonzero polynomial of degree <= 1 vanishes on all rank-one tensors", Matrix(rows).rank() == 9)

    s, t = symbols('s t')
    ok = True
    line = [s, 0, 0, t]  # t12 = t21 = 0
    f = Poly(expand(line[0] * line[3] - line[1] * line[2]), s, t)
    ok &= f.as_expr() == s * t
    for _ in range(20):
        p = [rng.randint(-9, 9) for _ in range(4)]
        q = [rng.randint(-9, 9) for _ in range(4)]
        z = [s * a + t * b for a, b in zip(p, q)]
        g = expand(z[0] * z[3] - z[1] * z[2])
        P = Poly(g, s, t)
        A, B, C = (P.coeff_monomial(m) for m in (s**2, s * t, t**2))
        ok &= g != 0 and B * B - 4 * A * C != 0
    check("3.3.2 the line t12=t21=0 meets the quadric where st=0; 20 random lines meet it in 2 points", ok)

    ok = True
    for m, n, q in ((2, 2, 2), (2, 3, 2), (3, 3, 2), (2, 2, 3), (2, 3, 3), (2, 2, 5)):
        cnt = ilen(M for M in product(range(q), repeat=m * n)
                   if any(M) and rank_mod_p([list(M[i * n:(i + 1) * n]) for i in range(m)], q) == 1)
        ok &= cnt == (q**m - 1) * (q**n - 1) // (q - 1)
    check("3.4.2 number of rank-one m x n matrices over F_q (six cases)", ok)


# ---------- Chapter 4 ---------------------------------------------------------------------
def ch4() -> None:
    a, b, c, p11, p12, p21, p22, x, y = symbols('a b c p11 p12 p21 p22 x y')
    f = lambda X, Y: a * X**2 + b * X * Y + c * Y**2
    X, Y = x * p11 + y * p21, x * p12 + y * p22
    P = Poly(expand(f(X, Y)), x, y)
    A, B, C = (P.coeff_monomial(m) for m in (x**2, x * y, y**2))
    ok = expand(B**2 - 4 * A * C - (p11 * p22 - p12 * p21)**2 * (b**2 - 4 * a * c)) == 0
    check("4.3.3 disc(g) = (det P)^2 disc(f), as a polynomial identity", ok)

    T = (1, 0, 0, 1, 0, 2, 1, 0)  # (I | M)
    ok = Det(T) == 8
    for p in (3, 5, 7, 11, 13):
        F = Fp(p)
        r = rank_le2(F, T, rank_one_set(F))
        ok &= (r == 2) == (p % 8 in (1, 7))
    check("4.3.4 Det(I|M) = 8; rank 2 over F_p exactly for p = +-1 mod 8 (odd p <= 13)", ok)
    print("4.1.2, 4.1.4: proofs about limits, nothing to compute")


# ---------- Chapter 5 ---------------------------------------------------------------------
def ch5() -> None:
    ok = True
    for n, q in ((2, 2), (3, 2), (2, 3)):
        cnt = ilen(M for M in product(range(q), repeat=n * n)
                   if rank_mod_p([list(M[i * n:(i + 1) * n]) for i in range(n)], q) == n)
        ok &= cnt == prod(q**n - q**i for i in range(n))
        ok &= Fraction(cnt, q**(n * n)) == prod(Fraction(1) - Fraction(1, q**j) for j in range(1, n + 1))
    val = prod(1 - 2.0**-j for j in range(1, 200))
    ok &= abs(val - 0.28878809508660) < 1e-12
    check("5.1.2 #GL_n(F_q)/q^(n^2) = prod (1-q^-j) for small n, q; limit 0.288788... for q=2", ok)

    q = 3
    cnt = ilen(T for T in product(range(q), repeat=8)
               if Det(T) % q == 0 and mod_ranks(T, (2, 2, 2), q) == [2, 2, 2])
    ok = cnt == q * (q * q - 1)**3
    Q, Tv = symbols('q T')
    N = lambda m: Q**m * (Q**(2 * m) - 1)**3
    Z = (1 - Q * Tv) * (1 - Q**5 * Tv)**3 / ((1 - Q**7 * Tv) * (1 - Q**3 * Tv)**3)
    lz = series(log(Z), Tv, 0, 5).removeO()
    ok &= all(simplify(lz.coeff(Tv, m) - N(m) / m) == 0 for m in range(1, 5))
    check("5.3.2 W family over F_3 has q(q^2-1)^3 = 1536 elements; the zeta function matches N_m (m<=4)", ok)


# ---------- Chapter 6 ---------------------------------------------------------------------
def ch6() -> None:
    n = 3
    t = {}
    for i, j, k in product(range(n), repeat=3):
        key = tuple(sorted((i, j, k)))
        t.setdefault(key, Rational(rng.randint(-9, 9)))
    Tf = lambda x, y, z: sum(t[tuple(sorted((i, j, k)))] * x[i] * y[j] * z[k] for i, j, k in product(range(n), repeat=3))
    xs, ys, zs = (symbols(f'{c}0:{n}') for c in 'xyz')
    f = lambda v: Tf(v, v, v)
    add = lambda *vs: [sum(c) for c in zip(*vs)]
    comb = (f(add(xs, ys, zs)) - f(add(xs, ys)) - f(add(xs, zs)) - f(add(ys, zs)) + f(list(xs)) + f(list(ys)) + f(list(zs)))
    check("6.1.1 polarization: the combination equals 6 T(x,y,z)", expand(comb - 6 * Tf(xs, ys, zs)) == 0)

    x, y = symbols('x y')
    ok = True
    for d in range(2, 8):
        for trial in range(5):
            ts = rng.sample(range(-20, 21), d + 1)
            forms = [(tt * x + y)**d for tt in ts]
            if trial % 2:
                forms[0] = x**d  # one form proportional to x
            rows = [[Poly(g, x, y).coeff_monomial(x**i * y**(d - i)) for i in range(d + 1)] for g in forms]
            ok &= Matrix(rows).rank() == d + 1
    check("6.2.2 d+1 pairwise non-proportional d-th powers are independent (d <= 7, over Q)", ok)

    ok = expand(x**3 + 3 * x * y**2 - Rational(1, 2) * ((x + y)**3 + (x - y)**3)) == 0
    for p in (5, 7, 11, 13):
        target = tuple(c % p for c in (1, 0, 3, 0))  # coefficients of x^3, x^2y, xy^2, y^3
        cubes = set()
        for lam in range(1, p):
            for al, be in product(range(p), repeat=2):
                if al or be:
                    cubes.add(tuple(lam * c % p for c in (al**3, 3 * al**2 * be, 3 * al * be**2, be**3)))
        ok &= target not in cubes
    check("6.3.2 x^3+3xy^2 = (1/2)((x+y)^3+(x-y)^3), and it is not lambda*l^3 over F_p (p=5,7,11,13)", ok)

    # Explain the table of Example 6.3.3: Waring ranks of binary cubics over F_5 and F_7.
    ok = (expand(6 * x**2 * y - ((x + y)**3 - (x - y)**3 - 2 * y**3)) == 0
          and expand(3 * (x**2 * y + x * y**2) - ((x + y)**3 - x**3 - y**3)) == 0)
    # The irreducible example over F_5: f = 2(x+y)^3 - x^3 + y^3 mod 5, with no root, and the
    # transitivity count: PGL_2(F_5) has 120 elements, as many as points of degree 3.
    fex = Poly(x**3 + x**2 * y + x * y**2 + 3 * y**3 - (2 * (x + y)**3 - x**3 + y**3), x, y)
    ok &= all(c % 5 == 0 for c in fex.coeffs())
    ok &= [(t**3 + t**2 + t + 3) % 5 for t in range(5)] == [3, 1, 2, 2, 2]
    gl2 = ilen(M for M in product(range(5), repeat=4) if (M[0] * M[3] - M[1] * M[2]) % 5)
    ok &= gl2 // 4 == 120 == (5**3 + 1) - (5 + 1)
    expected = {5: {'l^3': 1, 'l1 l2^2': 3, 'l1 l2 l3': 3, 'l q': 2, 'irreducible': 3},
                7: {'l^3': 1, 'l1 l2^2': 3, 'l1 l2 l3': 2, 'l q': 3, 'irreducible': 2}}
    for p in (5, 7):
        cubes = {c**3 % p for c in range(1, p)}
        minus3_square = (-3) % p in {c * c % p for c in range(1, p)}
        ok &= (len(cubes) == p - 1) == (p == 5) and minus3_square == (p == 7)
        # Waring rank of every cubic, by breadth-first search over sums of lambda*l^3.
        lines = [(1, b) for b in range(p)] + [(0, 1)]
        terms = {tuple(lam * c % p for c in (al**3, 3 * al**2 * be, 3 * al * be**2, be**3))
                 for al, be in lines for lam in range(1, p)}
        rank, level, r = {(0, 0, 0, 0): 0}, {(0, 0, 0, 0)}, 0
        while len(rank) < p**4:
            r += 1
            level = {tuple((a + b) % p for a, b in zip(f, t)) for f in level for t in terms} - rank.keys()
            rank.update({g: r for g in level})  # pyright: ignore[reportCallIssue, reportArgumentType]
        ok &= ilen(v for v in rank.values() if v == 2) == (p + 1) * p // 2 * (p - 1)**2
        # Factorization type of each nonzero cubic, from its roots on the projective line.
        def ftype(f: Sequence[int]) -> str:
            mult: dict[int | str, int] = {}
            for b in range(p):                      # the point (b : 1), i.e. the factor x - b y
                g = list(f)
                m = 0
                while len(g) > 1 and any(g) and sum(c * b**(len(g) - 1 - i) for i, c in enumerate(g)) % p == 0:
                    g = [sum(g[j] * b**(i - j) for j in range(i + 1)) % p for i in range(len(g) - 1)]  # divide by x - b y
                    m += 1
                if m:
                    mult[b] = m
            k = 0
            while k < 3 and f[k] == 0:              # the point (1 : 0): y divides f
                k += 1
            if k:
                mult['inf'] = k
            ms = sorted(mult.values())
            return {(3,): 'l^3', (1, 2): 'l1 l2^2', (1, 1, 1): 'l1 l2 l3', (1,): 'l q', (): 'irreducible'}[tuple(ms)]
        for f, v in rank.items():
            if v:
                ok &= expected[p][ftype(f)] == v
    check("6.3.7 the table of Example 6.3.3: ranks by type over F_5, F_7; (p+1 choose 2)(p-1)^2 cubics of rank 2", ok)

    # Symmetric tensors over F_2, as bit masks: addition is xor.
    def mask(a: Sequence[int], b: Sequence[int], c: Sequence[int]) -> int:
        return sum(1 << (9*i + 3*j + k) for i, j, k in product(range(3), repeat=3) if a[i] & b[j] & c[k])
    def xor(ms: Sequence[int]) -> int:
        s = 0
        for m in ms: s ^= m
        return s
    vecs = [v for v in product((0, 1), repeat=3) if any(v)]
    cubes2 = [mask(v, v, v) for v in vecs]
    sums = {xor(c): r for r in range(8) for c in combinations(cubes2, r)}
    sets = [s for r in (1, 2, 3) for s in combinations(range(3), r)]
    cond = {sum(1 << (9*i + 3*j + k) for i, j, k in product(range(3), repeat=3) if tuple(sorted({i, j, k})) in chosen)
            for r in range(8) for chosen in combinations(sets, r)}
    check("6.3.9 over F_2, n=3: the sums of cubes are exactly the 128 tensors with t_iij = t_ijj", len(cond) == 128 and set(sums) == cond)
    one = {mask(*t) for t in product(vecs, repeat=3)} | {0}
    two = {s ^ t for s in one for t in one}
    def at_most(T: int, r: int) -> bool:    # rank over F_2 at most r, for 0 <= r <= 5
        if r == 0: return T == 0
        if r == 1: return T in one
        if r == 2: return T in two
        if r == 3: return any(T ^ s in two for s in one)
        if r == 4: return any(T ^ s in two for s in two)
        return any(T ^ s ^ t in two for s in one for t in two)
    # Six cubes are enough to look at (fewer could be extended to six), and by symmetry one choice of six (see the solution).
    six, seven = xor(cubes2[1:]), xor(cubes2)
    check("6.3.10 over F_2, n=3: only the sum of all seven cubes has smaller rank, namely 5",
          not at_most(six, 5) and at_most(seven, 5) and not at_most(seven, 4))


# ---------- Chapter 7 ---------------------------------------------------------------------
def krank(A: IntMatrix | Matrix) -> int:
    M = Matrix(A)

    def independent(m: int) -> bool:
        return all(M[:, list(S)].rank() == m  # pyright: ignore[reportAttributeAccessIssue]
                   for S in combinations(range(M.cols), m))
    return ilen(takewhile(independent, range(1, M.cols + 1)))


def ch7() -> None:
    A = [[1, 0, 1, 1], [0, 1, 1, 2], [0, 0, 0, 1]]
    check("7.5.1 k-rank 2, rank 3", krank(A) == 2 and Matrix(A).rank() == 3)

    ok = True
    for n in range(2, 8):
        r = max(n, (3 * n - 2) // 2)
        V = [[tt**e for tt in range(r)] for e in range(n)]
        ok &= krank(V) == n and 3 * n >= 2 * r + 2
        ok &= (r > n) == (n >= 4)
    check("7.5.2 Vandermonde k-rank n; Kruskal applies with r = floor((3n-2)/2), and r > n iff n >= 4", ok)
    print("7.3.1: a complexity argument, nothing to compute")


# ---------- Chapter 8 ---------------------------------------------------------------------
def unit(r: int) -> np.ndarray:
    T = np.zeros((r, r, r), dtype=int)
    for i in range(r):
        T[i, i, i] = 1
    return T


def kron(S: np.ndarray, T: np.ndarray) -> np.ndarray:
    a, b, c = S.shape
    d, e, f = T.shape
    return np.einsum('ijk,lmn->iljmkn', S, T).reshape(a * d, b * e, c * f)


def ch8() -> None:
    ok = True
    for _ in range(20):
        p, q = rng.randint(1, 3), rng.randint(1, 3)
        dec = lambda r, sh: [tuple(np.array([rng.randint(-3, 3) for _ in range(n)]) for n in sh) for _ in range(r)]
        dS, dT = dec(p, (2, 3, 2)), dec(q, (3, 2, 2))
        build = lambda d: sum(np.einsum('i,j,k->ijk', *t) for t in d)
        S, T = build(dS), build(dT)
        terms = [np.einsum('i,j,k->ijk', np.kron(a, a2), np.kron(b, b2), np.kron(c, c2)) for (a, b, c) in dS for (a2, b2, c2) in dT]
        ok &= np.array_equal(kron(S, T), sum(terms)) and len(terms) == p * q  # pyright: ignore[reportArgumentType]
    ok &= all(np.array_equal(kron(unit(r), unit(s)), unit(r * s)) for r in (1, 2, 3) for s in (1, 2, 3))
    check("8.1.2 Kronecker product of decompositions has pq terms; <r>(x)<s> = <rs>", ok)

    G = (1, 0, 0, 0, 0, 0, 0, 1)
    W = (0, 1, 1, 0, 1, 0, 0, 0)
    ok = Det(G) == 1 and Det(W) == 0
    syms = symbols('t0:8')
    P = [[rng.randint(-3, 3) for _ in range(2)] for _ in range(2)]
    Qm = [[rng.randint(-3, 3) for _ in range(2)] for _ in range(2)]
    R = [[rng.randint(-3, 3) for _ in range(2)] for _ in range(2)]
    U = tuple(act(P, Qm, R, syms, (2, 2, 2)).reshape(-1))
    dets = Matrix(P).det() * Matrix(Qm).det() * Matrix(R).det()  # pyright: ignore[reportOperatorIssue]
    ok &= expand(Det(U) - dets**2 * Det(syms)) == 0
    mats = [m for m in product(range(2), repeat=4)]
    Wt = np.array(W, dtype=int).reshape(2, 2, 2)
    Gt = np.array(G, dtype=int).reshape(2, 2, 2)
    found = any(np.array_equal(np.einsum('ai,bj,ck,ijk->abc', np.reshape(a, (2, 2)), np.reshape(b, (2, 2)),
                                         np.reshape(c, (2, 2)), Wt) % 2, Gt)
                for a in mats for b in mats for c in mats)
    ok &= not found
    check("8.1.3 Det(G)=1, Det(W)=0, Det is a relative invariant; G is no restriction of W over F_2", ok)

    ok = True
    for n in (2, 3, 4):
        D = np.zeros((n, n * n), dtype=int)
        for i in range(n):
            D[i, i * n + i] = 1
        ok &= np.array_equal(np.einsum('ai,bj,ck,ijk->abc', D, D, D, matmul(n)), unit(n))
    check("8.1.4 (D,D,D) . M_<n> = <n> (n = 2, 3, 4)", ok)

    # 8.6.2: I_m = Z + G + E with rk Z = 1 and b = q(m-1); exact arithmetic for the matrices.
    ok = True
    for m in range(2, 7):
        gaps = []
        for q in (1, 2, 5, 20):
            Z = Matrix(m, m, lambda i, j: Rational(2)**(q * (i - j)))
            G = Matrix(m, m, lambda i, j: -Z[i, j] if i > j else 0)
            E = Matrix.eye(m) - Z - G
            e2 = sum(x**2 for x in E)
            ok &= Z.rank() == 1 and all((2**(q * (m - 1)) * x).is_integer for x in Z)
            ok &= all((x / 2**q).is_integer for x in G) and all(E[i, j] == 0 for i in range(m) for j in range(i + 1))
            ok &= bool(e2 < Rational(m, 4**q - 1))
            eps2 = float(e2) / m
            gaps.append(1 - (1 - eps2) * m * (q - log2(1 + sqrt(eps2))) / (q * m))
        ok &= all(x > y >= -1e-12 for x, y in zip(gaps, gaps[1:])) and gaps[-1] < 1e-6
    check("8.6.2 rank-one Z with b/q = m-1: errors as stated, bound tends to 1 (m = 2..6)", ok)


if __name__ == '__main__':
    for f in (ch1, ch2, ch3, ch4, ch5, ch6, ch7, ch8):
        f()
    print(f"all solution checks passed: {all(results)}")
