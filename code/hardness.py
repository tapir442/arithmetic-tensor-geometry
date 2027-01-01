# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

"""Why tensor rank is hard (Chapter 7, Section 3): from polynomial equations to
rank three matrix completions to tensor rank."""
from collections.abc import Iterable, Mapping, Sequence
from itertools import chain, count, product
from math import sumprod

from more_itertools import ilen

STAR = None

type Entry = int | None                          # an entry of a partial matrix, None = star
type Equation = tuple[str, ...]                  # ('one', x), ('+', x, y, z) or ('*', x, y, z)
type System = Sequence[Equation]
type Coordinate = int | tuple[int, str]          # a constant or (sign, variable)
type Vector = tuple[Coordinate, Coordinate, Coordinate]
type Label = tuple[str, str | int]               # name of a line or point, such as ('U', x)


def rank_mod(rows: Iterable[Iterable[int]], p: int) -> int:
    rows, r = [[x % p for x in row] for row in rows], 0
    for c in range(len(rows[0])):
        piv = next((i for i in range(r, len(rows)) if rows[i][c]), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        inv = pow(rows[r][c], -1, p)
        for i in range(r + 1, len(rows)):
            f = rows[i][c] * inv % p
            if f:
                rows[i] = [(a - f * b) % p for a, b in zip(rows[i], rows[r])]
        r += 1
    return r


def tensor_slices(M: Sequence[Sequence[Entry]]) -> list[list[list[int]]]:
    """Slices of the tensor of a partial matrix: the known part, one unit per star."""
    known = [[0 if x is STAR else x for x in row] for row in M]
    stars = [(i, j) for i, row in enumerate(M) for j, x in enumerate(row) if x is STAR]
    return [known] + [[[int((i, j) == s) for j in range(len(M[0]))]  # pyright: ignore[reportReturnType]
                       for i in range(len(M))] for s in stars]


def completion_lemma_holds(m: int) -> bool:
    """rank T = m + smallest rank of a completion, for all partial 2 x 2 matrices
    over F_2 with m stars; rank T by breadth-first search."""
    def code(slices: Iterable[Iterable[Iterable[int]]]) -> int:
        bits = chain.from_iterable(chain.from_iterable(slices))
        return sum(b % 2 << i for i, b in enumerate(bits))

    def completion_rank(e: Sequence[Entry]) -> int:
        return min(rank_mod([f[:2], f[2:]], 2) for f in product((0, 1), repeat=4)
                   if all(x is STAR or x == y for x, y in zip(e, f)))
    V2, Vm = list(product((0, 1), repeat=2)), list(product((0, 1), repeat=m + 1))
    ones = {code([[[u * v * w for v in b] for u in a] for w in c])
            for a, b, c in product(V2, V2, Vm)} - {0}
    rank, layer = {0: 0}, {0}
    for r in count(1):
        layer = {t ^ o for t, o in product(layer, ones)} - rank.keys()
        if not layer:
            break
        rank |= dict.fromkeys(layer, r)
    return all(rank[code(tensor_slices([e[:2], e[2:]]))] == m + completion_rank(e)
               for e in product((0, 1, STAR), repeat=4) if e.count(STAR) == m)


def check_completion_lemma() -> bool:
    """The lemma for one and for two stars."""
    return all(map(completion_lemma_holds, (1, 2)))


def encode(system: System) -> tuple[list[str], dict[Label, Vector], dict[Label, Vector],
                                    set[tuple[Label, Label]]]:
    """Lines, points and prescribed incidences for a system of equations
    ('one', x), ('+', x, y, z) for x + y = z, ('*', x, y, z) for x y = z.

    Coordinates are constants or (sign, variable)."""
    names = sorted({v for eq in system for v in eq[1:]})
    ones = {eq[1] for eq in system if eq[0] == 'one'}
    lines: dict[Label, Vector]
    points: dict[Label, Vector]
    inc: set[tuple[Label, Label]]
    lines, points, inc = {}, {}, set()
    for x in names:
        lines['U', x] = (1, 0, -1 if x in ones else (-1, x))   # X = x
        lines['V', x] = (0, 1, (-1, x))                        # Y = x
        lines['D', x] = (1, 1, (-1, x))                        # X + Y = x
        lines['R', x] = ((1, x), -1, 0)                        # Y = x X
        points['a', x] = ((1, x), 0, 1)
        points['b', x] = (0, (1, x), 1)
        points['c', x] = (1, (1, x), 1)
        inc |= {(('U', x), ('a', x)), (('D', x), ('a', x)), (('D', x), ('b', x)),
                (('V', x), ('b', x)), (('V', x), ('c', x)), (('R', x), ('c', x))}
    for n, eq in enumerate(system):
        if eq[0] != 'one':
            op, x, y, z = eq
            first, second = (x, y) if op == '+' else (y, z)
            points['p', n] = ((1, first), (1, second), 1)
            third = ('D', z) if op == '+' else ('R', x)
            inc |= {(('U', first), ('p', n)), (('V', second), ('p', n)), (third, ('p', n))}
    return names, lines, points, inc


def partial_matrix(system: System) -> list[list[Entry]]:
    _, lines, points, inc = encode(system)

    def known(c: Coordinate) -> Entry:
        return STAR if isinstance(c, tuple) else c
    M = [[int(i == j) for j in range(3)] + [known(P[i]) for P in points.values()]
         for i in range(3)]
    return M + [[known(c) for c in L] + [0 if (l, p) in inc else STAR for p in points]
                for l, L in lines.items()]


def completes(system: System, values: Mapping[str, int], p: int) -> bool:
    """Do these values of the variables give a rank 3 completion over F_p?"""
    _, lines, points, _ = encode(system)
    M = partial_matrix(system)

    def val(c: Coordinate) -> int:
        return c[0] * values[c[1]] if isinstance(c, tuple) else c
    A = [[int(i == j) for j in range(3)] for i in range(3)]
    A += [[val(c) for c in L] for L in lines.values()]
    B = [[int(i == j) for j in range(3)] + [val(P[i]) for P in points.values()]
         for i in range(3)]
    full = [[sum(a * B[t][j] for t, a in enumerate(row)) % p for j in range(len(B[0]))]
            for row in A]
    return all(x is STAR or (x - y) % p == 0  # pyright: ignore[reportOptionalOperand]
               for r, s in zip(M, full) for x, y in zip(r, s)) and rank_mod(full, p) == 3


def solvable_by_completion(system: System, p: int) -> bool:
    names = encode(system)[0]
    return any(completes(system, dict(zip(names, v)), p)
               for v in product(range(p), repeat=len(names)))


def copies_are_forced(p: int) -> bool:
    """For one variable, run through all values of the 7 starred coordinates and
    keep those with the prescribed incidences: only p remain, all copies equal."""
    def incident(values: tuple[int, ...]) -> bool:
        u, v, d, r, a, b, c = values
        L = {'U': (1, 0, -u), 'V': (0, 1, -v), 'D': (1, 1, -d), 'R': (r, -1, 0)}
        P = {'a': (a, 0, 1), 'b': (0, b, 1), 'c': (1, c, 1)}
        return all(sumprod(L[l], P[q]) % p == 0
                   for l, q in ('Ua', 'Da', 'Db', 'Vb', 'Vc', 'Rc'))
    return list(filter(incident, product(range(p), repeat=7))) == [(x,) * 7 for x in range(p)]


# x^2 + 1 = 0:  x x = y,  y + e = z,  z + z = z  (so z = 0),  e = 1
MINUS_ONE = [('one', 'e'), ('*', 'x', 'x', 'y'), ('+', 'y', 'e', 'z'), ('+', 'z', 'z', 'z')]


def colouring_solutions(n: int, edges: Sequence[tuple[int, int]], p: int) -> int:
    """Number of solutions over F_p of the equations for 3-colourings."""
    vecs = [v for v in product(range(p), repeat=3) if sum(v) % p == 1
            and v[0] * v[1] % p == v[0] * v[2] % p == v[1] * v[2] % p == 0]
    return ilen(c for c in product(vecs, repeat=n)
                if all(x * y % p == 0 for i, j in edges for x, y in zip(c[i], c[j])))


if __name__ == '__main__':
    print('rank T = stars + completion rank, all small cases over F_2:',
          check_completion_lemma())
    print('copies of a variable are forced over F_2, F_3, F_5:',
          all(map(copies_are_forced, (2, 3, 5))))
    M = partial_matrix(MINUS_ONE)
    m = sum(row.count(STAR) for row in M)
    print('x^2 + 1 = 0: partial matrix %d x %d with %d stars, so r = %d'
          % (len(M), len(M[0]), m, m + 3))
    for p in (2, 3, 5, 7):
        print('  rank 3 completion over F_%d: %s' % (p, solvable_by_completion(MINUS_ONE, p)))
    K = {n: [(i, j) for i in range(n) for j in range(i)] for n in (3, 4)}
    for p in (2, 3, 5):
        print('F_%d: 3-colourings from equations: triangle %d, K4 %d'
              % (p, colouring_solutions(3, K[3], p), colouring_solutions(4, K[4], p)))
