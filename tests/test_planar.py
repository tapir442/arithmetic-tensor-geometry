# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

"""Exact checks of the planar geometry of Chapter 8, Section 5."""
from math import sqrt, log2, isclose

import pytest
from flattenings import cuts, flattening_rank, network, kron, shared_index
from planar_geometry import (Delta, line_cuts, exponent, cost, summary,
                             triangle_theta, gallery, PENTAGON, check_against_tensors)

TRI = [(0, 0), (1, 0), (0.5, sqrt(3) / 2)]
SQUARE = [(0, 0), (1, 0), (1, 1), (0, 1)]


@pytest.mark.parametrize('points, half', [
    ([(0, 0)], 0), ([(0, 0), (3, 4)], 5), (TRI, 1.5), (SQUARE, 2),
    (TRI + [(0.5, sqrt(3) / 6)], 1.5),               # the tripod: the centre is free
    ([(0, 0), (1, 0), (2, 0)], 2), (PENTAGON, 2.5)])
def test_half_perimeter(points: list[tuple[float, float]], half: float) -> None:
    assert isclose(Delta(points), half, abs_tol=1e-12)


def test_number_of_cuts() -> None:
    assert [len(cuts(m)) for m in (2, 3, 4, 5)] == [1, 3, 7, 15]


def test_line_cuts_convex_position() -> None:
    # n points in convex position: exactly n(n-1)/2 cuts are made by lines.
    assert len(line_cuts(TRI)) == 3
    assert len(line_cuts(SQUARE)) == 6
    assert len(line_cuts(PENTAGON)) == 10
    assert frozenset({0, 2}) not in line_cuts(SQUARE)


def test_line_cuts_degenerate() -> None:
    assert len(line_cuts([(0, 0), (1, 0), (2, 0), (3, 0)])) == 3
    assert line_cuts([(0, 0), (1, 0), (1, 0)]) == {frozenset({0})}


def test_table_exponents() -> None:
    expected = {
        ('unit square', 'two diagonals'): sqrt(2),
        ('rectangle 2 x 1', 'two long sides'): 4 / 3,
        ('rectangle 2 x 1', 'two short sides'): 2 / 3,
        ('rectangle 2 x 1', 'two diagonals'): 2 * sqrt(5) / 3,
        ('regular pentagon, unit sides', 'pentagram (5 diagonals)'): 1 + sqrt(5),
        ('degenerate triangle a, b = c', 'wire b-c (coincident)'): 0,
    }
    found = {(name, t): exponent(S, w) for name, S, ts in gallery() for t, w in ts}
    for key, value in expected.items():
        assert isclose(found[key], value, abs_tol=1e-12), key
    for (name, t), e in found.items():
        if 'cycle' in t:
            assert isclose(e, 2), name                 # boundary cycles: always d^2
        if 'collinear' in name:
            assert isclose(e, 1)


def test_average_over_line_cuts() -> None:
    # Proposition 'cost is an average over line cuts': min <= w/Delta(S) <= max.
    for name, S, tensors in gallery(t=3.7):
        for tname, wires in tensors:
            s = summary(S, wires)
            lo, hi = s['line_cut_range']
            assert lo - 1e-12 <= s['exponent'] <= hi + 1e-12, (name, tname)


def test_cut_rank_formula_matches_tensors() -> None:
    assert check_against_tensors(d=2)


def test_cost_of_matrix_multiplication() -> None:
    # M_<n> is a triangle of wires: on the unit triangle it costs 3 log2 n.
    wires = [({0, 1}, 4), ({1, 2}, 4), ({2, 0}, 4)]
    assert isclose(cost(TRI, wires), 3 * log2(4))
    T = network(wires, 3)
    assert [flattening_rank(T, {i}) for i in range(3)] == [16, 16, 16]


def test_kron_of_unit_tensors() -> None:
    # <2> (x) <3> = <6>
    T = kron(shared_index({0, 1, 2}, 2, 3), shared_index({0, 1, 2}, 3, 3))
    assert T.shape == (6, 6, 6) and T.sum() == 6
    assert all(flattening_rank(T, {i}) == 6 for i in range(3))


def test_triangle_theta() -> None:
    th = triangle_theta(*TRI)
    assert all(isclose(x, 1 / 3) for x in th)
    assert triangle_theta((0, 0), (1, 0), (1, 0)) == (1.0, 0.0, 0.0)
    assert triangle_theta((0, 0), (1, 0), (2, 0)) == (0.5, 0.0, 0.5)
    assert isclose(sum(triangle_theta((0, 0), (3, 0), (1, 2))), 1)
