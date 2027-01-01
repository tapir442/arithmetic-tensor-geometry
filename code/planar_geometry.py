# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

"""Geometric costs of tensors in the plane (Chapter 8, Section 5).

Computes, for the configurations of the gallery in Section 4:
  * the perimeter of the convex hull and the half-perimeter Delta(S),
  * the weighted wire length w(Y) of a product of shared indices Y,
  * the normalized cost w(Y) / (Delta(S) log2 d), which is the exponent
    e with phi_S(Y) = d^e for the planar spectral functionals of Section 5
    (a research claim; see Theorem 'Planar spectral functionals'),
  * the cut ranks of Y, both for all cuts and for the cuts made by lines,
  * for three points, the weights theta of the support functional that
    gives a wire the same value as phi_S (Remark after the theorem).

Everything except the line-cut enumeration is exact arithmetic on the
formulas of the book. The cut ranks use Proposition 'cut ranks'; the
function check_against_tensors() compares them with ranks of actual
flattenings for d = 2 (floating point, small cases).
"""
from collections.abc import Iterable, Iterator, Sequence, Set
from itertools import pairwise, permutations, product
from math import atan2, cos, dist, sin, pi, sqrt, log2
from typing import TypedDict
import numpy as np
from flattenings import Wire, cuts, flattening_rank, network
from moment import functional_W

type Point = Sequence[float]                     # (x, y)
type Cut = frozenset[int]                        # the side that contains point 0
type AnyWire = tuple[Set[int], object]           # the dimension may be the symbol 'd'
type NamedTensor = tuple[str, Sequence[AnyWire]]
type Configuration = tuple[str, Sequence[Point], Sequence[NamedTensor]]


class Summary(TypedDict):
    exponent: float
    cuts: dict[Cut, int]
    line_cut_range: tuple[int, int]
    all_cut_range: tuple[int, int]


def _cross(o: Point, a: Point, b: Point) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _half_hull(pts: Iterable[Point]) -> list[Point]:
    """One of the two chains between the extreme points, without its last point."""
    chain: list[Point] = []
    for p in pts:
        while len(chain) >= 2 and _cross(chain[-2], chain[-1], p) <= 1e-12:
            chain.pop()
        chain.append(p)
    return chain[:-1]


def hull(points: Iterable[Point]) -> Sequence[Point]:
    """Vertices of the convex hull in counterclockwise order (Andrew's monotone chain)."""
    pts = sorted(set(map(tuple, points)))
    return pts if len(pts) <= 2 else _half_hull(pts) + _half_hull(reversed(pts))


def perimeter(points: Iterable[Point]) -> float:
    """Perimeter of the convex hull; a segment counts twice, a point is 0."""
    h = hull(points)
    return sum(dist(p, q) for p, q in pairwise([h[-1], *h]))


def Delta(points: Iterable[Point]) -> float:
    """Half the perimeter of the convex hull."""
    return perimeter(points) / 2


def cost(S: Sequence[Point], wires: Iterable[Wire]) -> float:
    """The weighted wire length w(Y) = sum Delta(I_nu) log2 d_nu, for numeric d_nu."""
    return sum(Delta([S[x] for x in I]) * log2(d) for I, d in wires)


def exponent(S: Sequence[Point], wires: Iterable[AnyWire]) -> float:
    """w(Y) / (Delta(S) log2 d): the exponent e with 2^(w/Delta(S)) = d^e (all d_nu = d)."""
    return sum(Delta([S[x] for x in I]) for I, _ in wires) / Delta(S)


def cut_rank_exponent(wires: Iterable[AnyWire], side: Set[int]) -> int:
    """log_d of the cut rank across side | rest (Proposition 'cut ranks'), all d_nu = d."""
    return sum(1 for I, _ in wires if set(I) & side and set(I) - side)


def line_cuts(S: Sequence[Point]) -> set[Cut]:
    """The cuts of S made by lines {x : g.x < t}, each given by the side containing point 0."""
    everything = frozenset(range(len(S)))
    # The critical directions g, those with g.(q - p) = 0 for two points p and q.
    angles = sorted({0.0} | {(atan2(q[1] - p[1], q[0] - p[0]) + pi / 2 + turn) % (2 * pi)
                             for p, q in permutations(S, 2) if tuple(p) != tuple(q)
                             for turn in (0, pi)})

    def sides(angle: float) -> Iterator[Cut]:
        """The sets {x in S : g.x < t} for the direction g with this angle."""
        g = (cos(angle), sin(angle))
        h = [round(g[0] * p[0] + g[1] * p[1], 12) for p in S]
        return (frozenset(i for i in everything if h[i] < t) for t in sorted(set(h))[1:])
    # One direction strictly between any two neighbouring critical ones.
    return {side if 0 in side else everything - side
            for a, b in pairwise(angles + [angles[0] + 2 * pi]) for side in sides((a + b) / 2)}


def triangle_theta(a: Point, b: Point, c: Point) -> tuple[float, float, float]:
    """Weights (theta_a, theta_b, theta_c) matching phi_S on a triangle: (s - opposite side)/s."""
    s = (dist(b, c) + dist(c, a) + dist(a, b)) / 2
    return ((s - dist(b, c)) / s, (s - dist(c, a)) / s, (s - dist(a, b)) / s)


def entropy_value(T: np.ndarray, theta: Iterable[float]) -> float:
    """2^(sum theta_x H_x), H_x the entropy of the reduced density matrix of T at x."""
    T = T / np.linalg.norm(T)

    def entropy(x: int) -> float:
        M = np.moveaxis(T, x, 0).reshape(T.shape[x], -1)
        p = np.linalg.svd(M, compute_uv=False) ** 2
        p = p[p > 1e-14]
        return -(p * np.log2(p)).sum()
    return 2 ** sum(th * entropy(x) for x, th in enumerate(theta))


def check_triangle(S: Sequence[Point], dims: Sequence[int] = (2, 3, 4)) -> bool:
    """Example 'The theorem for one triangle, checked': on shared indices the quantum
    functional F^theta (attained at the tensor itself) equals d^(Delta(I)/Delta(S))."""
    theta = triangle_theta(*S)
    return all(abs(entropy_value(network([(I, d)], 3), theta)
                   - d ** (Delta([S[x] for x in I]) / Delta(S))) < 1e-9
               for I, d in product(({0, 1}, {1, 2}, {2, 0}, {0, 1, 2}), dims))


# ---------------------------------------------------------------- the gallery
GOLDEN = (1 + sqrt(5)) / 2
PENTAGON = [(cos(pi / 2 + 2 * pi * k / 5) / (2 * sin(pi / 5)),
             sin(pi / 2 + 2 * pi * k / 5) / (2 * sin(pi / 5))) for k in range(5)]  # unit sides


def gallery(t: float = 2.0) -> list[Configuration]:
    """Configurations S (points indexed 0..m-1) and tensors Y on them (all wires of dimension d)."""
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    rect = [(0, 0), (t, 0), (t, 1), (0, 1)]
    line = [(0, 0), (1, 0), (2, 0), (3, 0)]
    degenerate = [(0, 0), (1, 0), (1, 0)]
    cycle = lambda m: [({i, (i + 1) % m}, 'd') for i in range(m)]
    full = lambda m: [(set(range(m)), 'd')]
    return [
        ('unit square', square, [
            ('shared index D_S(d)', full(4)),
            ('boundary 4-cycle', cycle(4)),
            ('two diagonals', [({0, 2}, 'd'), ({1, 3}, 'd')])]),
        ('rectangle %g x 1' % t, rect, [
            ('boundary 4-cycle', cycle(4)),
            ('two long sides', [({0, 1}, 'd'), ({2, 3}, 'd')]),
            ('two short sides', [({1, 2}, 'd'), ({3, 0}, 'd')]),
            ('two diagonals', [({0, 2}, 'd'), ({1, 3}, 'd')])]),
        ('regular pentagon, unit sides', PENTAGON, [
            ('shared index D_S(d)', full(5)),
            ('boundary 5-cycle', cycle(5)),
            ('pentagram (5 diagonals)', [({i, (i + 2) % 5}, 'd') for i in range(5)])]),
        ('collinear 0,1,2,3', line, [
            ('shared index D_S(d)', full(4)),
            ('path 0-1-2-3', [({0, 1}, 'd'), ({1, 2}, 'd'), ({2, 3}, 'd')]),
            ('one wire 0-3', [({0, 3}, 'd')])]),
        ('degenerate triangle a, b = c', degenerate, [
            ('shared index D_S(d)', full(3)),
            ('wire a-b', [({0, 1}, 'd')]),
            ('wire b-c (coincident)', [({1, 2}, 'd')])]),
    ]


def summary(S: Sequence[Point], wires: Sequence[AnyWire]) -> Summary:
    """Exponents (of d): normalized cost, cut ranks over all cuts and over line cuts."""
    allc = {side: cut_rank_exponent(wires, side) for side in cuts(len(S))}
    lc = line_cuts(S)
    return {
        'exponent': exponent(S, wires),
        'cuts': allc,
        'line_cut_range': (min(allc[c] for c in lc), max(allc[c] for c in lc)),
        'all_cut_range': (min(allc.values()), max(allc.values())),
    }


def check_against_tensors(d: int = 2) -> bool:
    """Compare Proposition 'cut ranks' with ranks of actual flattenings."""
    for name, S, tensors in gallery():
        for tname, wires in tensors:
            T = network([(I, d) for I, _ in wires], len(S))
            for side, e in summary(S, wires)['cuts'].items():
                assert flattening_rank(T, side) == d ** e, (name, tname, side)
    return True


def main() -> None:
    for name, S, tensors in gallery():
        print('%s: perimeter %.4f, Delta(S) = %.4f, %d cuts, %d made by lines'
              % (name, perimeter(S), Delta(S), len(cuts(len(S))), len(line_cuts(S))))
        for tname, wires in tensors:
            s = summary(S, wires)
            cutlist = ' '.join('%s:%d' % (''.join('abcde'[i] for i in sorted(c)), e)
                               for c, e in sorted(s['cuts'].items(), key=lambda x: sorted(x[0])))
            print('   %-26s w/(Delta(S) log d) = %.4f   line cuts d^%d..d^%d   all cuts d^%d..d^%d'
                  % ((tname, s['exponent']) + s['line_cut_range'] + s['all_cut_range']))
            print('   %-26s cut exponents %s' % ('', cutlist))
    print('pentagram exponent 2*golden = 1 + sqrt 5 = %.4f' % (1 + sqrt(5)))
    eq = [(0, 0), (1, 0), (0.5, sqrt(3) / 2)]
    print('theta: equilateral %s, collinear 0,1,2 %s, degenerate a,b=c %s'
          % tuple(tuple(round(x, 4) for x in triangle_theta(*T))
                  for T in (eq, [(0, 0), (1, 0), (2, 0)], [(0, 0), (1, 0), (1, 0)])))
    right = [(0, 0), (4, 0), (0, 3)]
    theta = triangle_theta(*right)
    value = functional_W(theta, 120)
    print('triangle 3-4-5: theta = (%.4f, %.4f, %.4f)' % theta)
    print('F^theta = d^(Delta(I)/Delta(S)) on wires and D_S, triangle 3-4-5: %s, b = c: %s'
          % (check_triangle(right), check_triangle([(0, 0), (1, 0), (1, 0)])))
    print('triangle 3-4-5: F^theta(W) = %.3f, H(W) = %.2f' % (value, Delta(right) * log2(value)))
    print('cut ranks agree with actual flattenings (d = 2):', check_against_tensors())


if __name__ == '__main__':
    main()
