# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

"""Checks the computable claims in the 'Examples and counterexamples' lists."""
from collections.abc import Callable, Iterable, Sequence
from itertools import combinations, permutations, product, starmap
from math import comb
from typing import Any
import numpy as np
from sympy import Matrix, Rational, expand, symbols
from rank222 import rank222, hyperdet

type Vector = Sequence[Any] | np.ndarray

R2 = (0, 1)
def tensor(f: Callable[[int, int, int], int], a: int = 2, b: int = 2, c: int = 2) -> np.ndarray:
    return np.array([[[f(i, j, k) for k in range(1, c+1)] for j in range(1, b+1)]
                     for i in range(1, a+1)], dtype=int)
def flat(T: np.ndarray) -> list[int]:
    return [Matrix(np.moveaxis(T, m, 0).reshape(T.shape[m], -1).tolist()).rank() for m in range(3)]
def det(T: np.ndarray) -> int:   # Cayley's hyperdeterminant over Z
    A, B = T[0], T[1]
    d = lambda M: M[0, 0]*M[1, 1] - M[0, 1]*M[1, 0]
    b = A[0, 0]*B[1, 1] + A[1, 1]*B[0, 0] - A[0, 1]*B[1, 0] - A[1, 0]*B[0, 1]
    return int(b*b - 4*d(A)*d(B))
def out(u: Vector, v: Vector, w: Vector) -> np.ndarray: return np.einsum('i,j,k->ijk', u, v, w)
def oplus(S: np.ndarray, T: np.ndarray) -> np.ndarray:
    Z = np.zeros(tuple(np.add(S.shape, T.shape)), dtype=int)
    a, b, c = S.shape
    Z[:a, :b, :c], Z[a:, b:, c:] = S, T
    return Z
def check(name: str, ok: bool | np.bool_) -> None:
    assert ok, name
    print('ok  ', name)

e1, e2, one, x = map(np.array, ([1, 0], [0, 1], [1, 1], [1, 2]))
G = out(e1, e1, e1) + out(e2, e2, e2)
W = out(e1, e1, e2) + out(e1, e2, e1) + out(e2, e1, e1)
rot = np.array([[[1, 0], [0, 1]], [[0, -1], [1, 0]]])
prod_, sum_ = tensor(lambda i, j, k: i*j*k), tensor(lambda i, j, k: i+j+k)
almost = np.ones((2, 2, 2), dtype=int); almost[1, 1, 1] = 2
bis = out(e1, e1, e1) + out(e1, e2, e2)

# Chapters 1 and 2
check('product array = x(x)x(x)x', (prod_ == out(x, x, x)).all())
check('sum array flattening', sum_.reshape(2, 4).tolist() == [[3, 4, 4, 5], [4, 5, 5, 6]])
check('sum array = W in the basis (1, x)', (np.einsum('ai,bj,ck,ijk->abc', *[np.array([one, x]).T]*3, W) == sum_).all())
check('the basis (1, x) has determinant 1', one[0]*x[1] - one[1]*x[0] == 1)
check('multilinear ranks', flat(G) == flat(W) == flat(sum_) == [2, 2, 2] and flat(bis) == [1, 2, 2])
check('all six slices of G have rank one', all(np.linalg.matrix_rank(np.take(G, i, m)) == 1 for m in range(3) for i in R2))
check('all-ones + e2^3', (almost == out(one, one, one) + out(e2, e2, e2)).all() and flat(almost)[0] == 2)
check('three terms collapse to one', (out(e1, e1, e1) + out(e1, e1, e2) + out(e1, e2, one) == out(e1, one, one)).all())
for p in (3, 5, 7, 11, 13):
    r = lambda T: rank222((T % p).tolist(), p)
    check('ranks over F_%d' % p, [r(prod_), r(almost), r(G), r(W), r(sum_), r(bis)] == [1, 2, 2, 3, 3, 2]
          and r(rot) == (2 if p % 4 == 1 else 3))
vecs = [np.array(v) for v in product(R2, repeat=2) if any(v)]     # F_2 by brute force
ones = {tuple(R.ravel()) for R in starmap(out, product(vecs, repeat=3))}
twos = {tuple((np.array(a)+b) % 2) for a, b in product(ones, repeat=2)}
check('sum array and rotation tensor have rank 3 over F_2',
      all(tuple(T.ravel() % 2) not in ones | twos for T in (sum_, rot)))

# Chapter 3
check('Segre map example', out(x, np.array([1, 3]), e1).ravel().tolist() == [1, 0, 3, 0, 2, 0, 6, 0])
check('minor of the sum array', sum_[0, 0, 0]*sum_[1, 1, 0] - sum_[0, 1, 0]*sum_[1, 0, 0] == -1)
check('Hilbert function of a conic', all(comb(d+2, 2) - comb(d, 2) == 2*d+1 for d in range(9)))

from sympy import groebner
gx, g1, g2 = symbols('x t1 t2')
check('Groebner basis of the cuspidal curve', {g.expand() for g in groebner([g1-gx**2, g2-gx**3], gx, g1, g2, order='lex').exprs}
      == {gx**2-g1, gx*g1-g2, gx*g2-g1**2, g1**3-g2**2})

# Chapter 4
check('hyperdeterminants', [det(T) for T in (G, W, almost, sum_, rot, bis, out(e1, e1, e1))] == [1, 0, 1, 0, -4, 0, 0])
check('degree 4', det(3*almost) == 81*det(almost))
check('J - I nilpotent mod 2', not ((rot[1]-rot[0]) @ (rot[1]-rot[0]) % 2).any() and ((rot[1]-rot[0]) % 2).any())
rng = np.random.default_rng(0)
def jac_rank(a: int, b: int, c: int, r: int) -> int:       # dimension of sigma_r (Terracini), at a random point
    J = []
    for _ in range(r):
        u, v, w = rng.standard_normal(a), rng.standard_normal(b), rng.standard_normal(c)
        J += [out(e, v, w).ravel() for e in np.eye(a)] + [out(u, e, w).ravel() for e in np.eye(b)]
        J += [out(u, v, e).ravel() for e in np.eye(c)]
    return np.linalg.matrix_rank(np.array(J))
check('3x3x3: dim sigma_4 = 26, sigma_5 = 27', (jac_rank(3, 3, 3, 4), jac_rank(3, 3, 3, 5)) == (26, 27))
check('n x n matrices: dim r(2n-r)', all(jac_rank(n, n, 1, r) == r*(2*n-r) for n in (3, 4) for r in range(1, n+1)))

# Chapter 5
i3 = lambda p: sum((t*t+1) % p == 0 for t in range(p))
check('x^2+1 over F_p', all(i3(p) == (2 if p % 4 == 1 else 0) for p in (3, 5, 7, 11, 13, 17)))
check('rotation over F_3 and F_5', hyperdet((rot % 3).tolist(), 3) == 2 and rank222((rot % 5).tolist(), 5) == 2)

# The rotation tensor followed through the book ("One tensor, four fields" and the perspectives)
three = out([1, 1], e1, e1) + out([1, -1], e2, e2) + out(e2, [-1, 1], one)
check('rotation tensor: three integral terms', (three == rot).all())
def two_terms(p: int, i: int) -> np.ndarray:
    half = pow(2, -1, p)
    return (out([1, i], [1, -i], [half, half*i]) + out([1, -i], [1, i], [half, -half*i])) % p
check('rotation tensor: two terms over F_5', (two_terms(5, 2) == rot % 5).all()
      and ((out([1, 2], [1, 3], [3, 1]) + out([1, 3], [1, 2], [3, 4])) % 5 == rot % 5).all())
check('rotation tensor: two terms for p = 1 mod 4', all((two_terms(p, i) == rot % p).all()
      for p in (5, 13, 17, 29) for i in range(p) if (i*i + 1) % p == 0))

# Chapter 6
X, Y = symbols('X Y')
def form(T: np.ndarray) -> Any: return sum(int(T[i, j, k])*(X, Y)[i]*(X, Y)[j]*(X, Y)[k] for i in R2 for j in R2 for k in R2)
check('forms of the arrays', (form(prod_) - (X+2*Y)**3).expand() == 0 and (form(sum_) - 3*(X+Y)**2*(X+2*Y)).expand() == 0)
check('form of W is 3x^2y', (form(W) - 3*X**2*Y).expand() == 0)
sym = np.einsum('jl,ilk->ijk', np.diag([1, -1]), rot)
check('rotation tensor is symmetric in other coordinates', all((sym == sym.transpose(s)).all()
      for s in ((0, 2, 1), (1, 0, 2), (2, 1, 0))) and (form(sym) - (X**3 - 3*X*Y**2)).expand() == 0)
# Side by side: each Waring term c*l^3 of x^3-3xy^2 gives a term of sym and, with a sign change, one of rot
for name, terms in (('two terms', ((.5, (1, 1j)), (.5, (1, -1j)))),
                    ('three terms', ((2, (1, 0)), (-.5, (1, 1)), (-.5, (1, -1))))):
    check(f'side by side: {name}', np.array_equal(sum(c*out(v, v, v) for c, v in terms), sym)
          and np.array_equal(sum(c*out(v, (v[0], -v[1]), v) for c, v in terms), rot))
H = lambda a, r: Matrix(len(a)-r, r+1, lambda m, j: a[m+j])
check('Hankel ranks', H([1]*4, 1).rank() == 1 and H([1, 3, 3, 1], 1).rank() == 2
      and H([0, 1, 0, 0], 1).rank() == H([0, 1, 0, 0], 2).rank() == 2)
check('x^4+y^4', H([1, 0, 0, 0, 1], 2) == Matrix([[1, 0, 0], [0, 0, 0], [0, 0, 1]]))

# Chapter 8
S = np.array([np.eye(4, dtype=int)]); T = np.moveaxis(S, 0, 1)
check('geometric mean of flattening ranks not additive', (flat(S), flat(T), flat(oplus(S, T))) == ([1, 4, 4], [4, 1, 4], [5, 5, 8]))
check('G+G and G(+)G', flat(2*G) == [2, 2, 2] and flat(oplus(G, G)) == [4, 4, 4])
# Tight tensors (remark on the asymptotic rank conjecture): labels of the support add up to 0
def tight(T: np.ndarray, la: Sequence[int], lb: Sequence[int], lc: Sequence[int]) -> bool:
    distinct = all(len(set(l)) == len(l) for l in (la, lb, lc))
    return distinct and all(la[i]+lb[j]+lc[k] == 0 for i, j, k in zip(*np.nonzero(np.abs(T) > 1e-12)))
check('W is tight', tight(W, [1, -2], [1, -2], [1, -2]))
def matmul(n: int) -> np.ndarray:
    M = np.zeros((n*n,)*3, dtype=int)
    for i, j, l in product(range(n), repeat=3): M[i*n+j, j*n+l, l*n+i] = 1
    return M
for n in (2, 3):
    N, r = n+1, range(n)
    check('M_<%d> is tight' % n, tight(matmul(n), [i-N*j for i in r for j in r],
          [N*j-N*N*l for j in r for l in r], [N*N*l-i for l in r for i in r]))
T2 = np.zeros((3, 3, 3))
for i in (1, 2): T2[0, i, i] = T2[i, 0, i] = T2[i, i, 0] = 1
P = np.linalg.inv(np.array([[1, 0, 0], [0, 1, 1], [0, 1j, -1j]]))      # to the basis e0, f+, f-
T2f = np.einsum('ai,bj,ck,ijk->abc', P, P, P, T2)
check('T_2 is tight in the basis e0, f+, f-', tight(T2f, [0, 1, -1], [0, 1, -1], [0, 1, -1])
      and np.count_nonzero(np.abs(T2f) > 1e-12) == 6 and np.allclose(T2f[0], [[0, 0, 0], [0, 0, .5], [0, .5, 0]]))
d = 3
Y2 = np.zeros((d, d*d, d), dtype=int)
for i, j in product(range(d), repeat=2): Y2[i, i*d+j, j] = 1
check('two wires in a row', flat(Y2) == [d, d*d, d])
levels = np.array([1]);
for _ in range(3): levels = np.convolve(levels, np.ones(4, dtype=int))
check('largest antichain in {1..4}^3 (middle level) = 12', levels.max() == 12)
square = [np.array(v) for v in ((0, 0), (1, 0), (1, 1), (0, 1))]
cuts = set()
for t in np.linspace(0, 2*np.pi, 721)[:-1] + 1e-3:
    h = [v @ (np.cos(t), np.sin(t)) for v in square]
    for s in sorted(h)[1:]:
        side = frozenset(i for i in range(4) if h[i] < s)
        cuts.add(frozenset((side, frozenset(range(4)) - side)))
check('lines make 6 of the 7 cuts of a square', len(cuts) == 6)
tr = lambda a, b, D: Matrix([[a, D*b], [b, a]]).trace()
check('traces', (tr(3, 5, 2), tr(Rational(1, 2), Rational(1, 2), 5), tr(Rational(1, 4), 0, 2), tr(Rational(1, 2), 0, 2)) == (6, 1, Rational(1, 2), 1))

# Chapter 9: the computable rows of the table "Two tensors, two reasons"
def minors_nonzero(T: np.ndarray, p: int) -> Any:       # T: array (..., 2, 2, 2); for each flattening, is its rank 2 over F_p?
    res = []
    for m in range(3):
        F = np.moveaxis(T, m-3, -3).reshape(T.shape[:-3] + (2, 4))
        res.append(np.any([(F[..., 0, i]*F[..., 1, j] - F[..., 0, j]*F[..., 1, i]) % p != 0
                           for i in range(4) for j in range(i)], axis=0))
    return np.all(res, axis=0)
check('table: ranks (2,2,2) over Q and F_p', flat(rot) == flat(W) == [2, 2, 2]
      and all(minors_nonzero(T, p) for T in (rot, W) for p in (2, 3, 5, 7, 11, 13)))
check('table: hyperdeterminants -4 and 0', (det(rot), det(W)) == (-4, 0))
check('table: both have rank 3 over F_2', all(tuple(T.ravel() % 2) not in ones | twos for T in (rot, W)))
check('table: ranks over F_p', all(rank222((W % p).tolist(), p) == 3
      and rank222((rot % p).tolist(), p) == (2 if i3(p) == 2 else 3) for p in (3, 5, 7, 11, 13, 17, 19)))
def w_family(p: int) -> int:    # all tensors over F_p with ranks (2,2,2) and Det = 0
    T = np.array(np.unravel_index(np.arange(p**8), (p,)*8)).T.reshape(-1, 2, 2, 2)
    A, B = T[:, 0], T[:, 1]
    d = lambda M: M[:, 0, 0]*M[:, 1, 1] - M[:, 0, 1]*M[:, 1, 0]
    b = A[:, 0, 0]*B[:, 1, 1] + A[:, 1, 1]*B[:, 0, 0] - A[:, 0, 1]*B[:, 1, 0] - A[:, 1, 0]*B[:, 0, 1]
    return int(np.sum(((b*b - 4*d(A)*d(B)) % p == 0) & minors_nonzero(T, p)))
check('table: size of the W family over F_3 and F_5', all(w_family(q) == q*(q*q-1)**3 for q in (3, 5)))
def waring(f: Sequence[int], p: int) -> int:    # Waring rank over F_p of a cubic, given by its four coefficients
    cubes = {tuple(c*t % p for t in (a**3, 3*a*a*b, 3*a*b*b, b**3))
             for a, b in [(1, t) for t in range(p)] + [(0, 1)] for c in range(1, p)}
    minus = lambda g, h: tuple((s-t) % p for s, t in zip(g, h))
    f = tuple(t % p for t in f)
    if f in cubes: return 1
    if any(minus(f, g) in cubes for g in cubes): return 2
    return 3 if any(minus(minus(f, g), h) in cubes for g in cubes for h in cubes) else 4
check('table: Waring ranks over F_p', all(waring((0, 3, 0, 0), p) == 3
      and waring((1, 0, -3, 0), p) == (2 if p % 4 == 1 else 3) for p in (5, 7, 11, 13)))

# Chapter 6, "When 2=0": tensors over F_2 as bit masks, so that addition is xor
vecs = [v for v in product((0, 1), repeat=3) if any(v)]
def mask(a: Sequence[int], b: Sequence[int], c: Sequence[int]) -> int:
    return sum(1 << (9*i + 3*j + k) for i in range(3) for j in range(3) for k in range(3) if a[i] & b[j] & c[k])
S2 = sum(1 << (9*i + 3*j + k) for i, j, k in permutations(range(3)))
def total(masks: Iterable[int]) -> int:
    t = 0
    for m in masks: t ^= m
    return t
sym = [mask(v, v, v) for v in vecs]
check('F_2: only the sum of all seven cubes gives S',
      [n for n in range(8) for c in combinations(sym, n) if total(c) == S2] == [7])
u, e1, e2, e3 = (1, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1)
check('F_2: five terms give S', total(mask(*t) for t in ((e3, e2, e1), (e2, e3, u), (u, e1, e2), (e1, u, e3),
      ((1, 1, 0), (1, 0, 1), (0, 1, 1)))) == S2)
one2 = {mask(*t) for t in product(vecs, repeat=3)} | {0}
two2 = {s ^ t for s in one2 for t in one2}
check('F_2: four terms do not give S', len(one2) == 344 and not any(S2 ^ t in two2 for t in two2))
check('F_2: W is not a sum of cubes', all(W[0, 0, 1] != W[0, 1, 1] and v[0]*v[0]*v[1] == v[0]*v[1]*v[1] for v in product((0, 1), repeat=2)))
sq = [np.outer(v, v) for v in ((1, 0), (0, 1), (1, 1))]
check('F_2: the matrix (0 1; 1 0) has rank 2 and needs all three vv^T', [n for n in range(4) for c in combinations(sq, n)
      if np.array_equal(sum(c, np.zeros((2, 2), dtype=int)) % 2, [[0, 1], [1, 0]])] == [3])
x6, y6, z6 = symbols('x6 y6 z6')
check('24xyz is a sum of four cubes', expand((x6+y6+z6)**3 + (x6-y6-z6)**3 + (-x6+y6-z6)**3 + (-x6-y6+z6)**3 - 24*x6*y6*z6) == 0)
print('all checks passed')
