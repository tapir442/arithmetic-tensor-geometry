# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

"""Independent checks of three proofs that the preface singles out.

1. Lemma 7.5.4 (connected families of rank one tensors span a space of
   dimension at least d1 + d2 - 1) and Theorem 7.5.5 (d1 + d2 + d3 - 2),
   on many random families over F_2 and F_3.
2. The encoding of Section 7.3: we enumerate *all* rank 3 completions of
   the partial matrix, treating every star as a fresh unknown (the script
   does not use which variable a star was meant to carry), and compare with
   the solutions of the system.
3. Lemma 8.4.3: the exact combinatorial facts the proof uses, for small N,
   and the random construction itself, whose output is checked exactly.
"""
import random
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import combinations, count, product, starmap
from math import comb, isqrt, prod
from operator import itemgetter

from more_itertools import map_reduce, set_partitions

from hardness import Equation, Label, System, encode, rank_mod

type Vector = Sequence[int]
type Term = Sequence[Vector]                     # the factors of a rank one tensor
type Entry = int | tuple[str, int]               # a constant or ('?', number of the unknown)
type Constraint = tuple[list[Entry], ...]        # a line and a point that are incident
type Block = frozenset[int]
type Partition = tuple[Block, Block, Block]
type Form = Callable[[Block], list[int]]         # the coefficients of a linear form

# ---------------------------------------------------------------- 1. splitting


def kron(*vs: Vector) -> list[int]:
    return [prod(entries) for entries in product(*vs)]


def is_connected(xs: Sequence[Vector], p: int) -> bool:
    """No bipartition I = J + J' with X_J and X_J' meeting only in 0."""
    total = rank_mod(xs, p)
    return all(rank_mod(J, p) + rank_mod(K, p) != total for J, K in set_partitions(xs, 2))


def splitting_ok(fam: Sequence[Term], p: int) -> tuple[bool, bool] | None:
    """None if the family is not connected; else (violates bound, attains it)."""
    xs = [kron(*f) for f in fam]
    if not is_connected(xs, p):
        return None
    bound = sum(rank_mod(factors, p) for factors in zip(*fam)) - len(fam[0]) + 1
    dim = rank_mod(xs, p)
    return dim < bound, dim == bound


def tally(results: Iterable[tuple[bool, bool] | None]) -> tuple[int, int, int]:
    res = [r for r in results if r is not None]
    return len(res), sum(r[0] for r in res), sum(r[1] for r in res)


def nonzero(p: int, d: int) -> list[list[int]]:
    return [list(v) for v in product(range(p), repeat=d) if any(v)]


def check_splitting_exhaustive(p: int, dims: Sequence[int], max_size: int) -> tuple[int, int, int]:
    """All sets of at most max_size distinct rank one tensors (one vector per
    line over F_2, so up to scalars)."""
    ones = list(product(*(nonzero(p, d) for d in dims)))
    return tally(splitting_ok([list(f) for f in fam], p)
                 for n in range(2, max_size + 1) for fam in combinations(ones, n))


def check_splitting_random(p: int, dims: Sequence[int], size: int, trials: int,
                           rng: random.Random) -> tuple[int, int, int]:
    """Random families whose vectors come from small pools, so that many of
    them are connected; over F_3 with random scalars."""
    def draw() -> list[Term]:
        pools = [rng.sample(nonzero(p, d), rng.choice((2, 2, d))) for d in dims]
        return [[[rng.randrange(1, p) * x % p for x in rng.choice(pool)] for pool in pools]
                for _ in range(size)]
    return tally(splitting_ok(draw(), p) for _ in range(trials))


# ---------------------------------------------------------------- 2. encoding


def rank3_shape(p: int) -> bool:
    """A 4 x 4 matrix with I_3 in the corner has rank 3 iff its last entry
    is (last row) times (last column): all such matrices over F_p."""
    def claim(values: tuple[int, ...]) -> bool:
        l1, l2, l3, q1, q2, q3, s = values
        M = [[1, 0, 0, q1], [0, 1, 0, q2], [0, 0, 1, q3], [l1, l2, l3, s]]
        return (rank_mod(M, p) == 3) == ((s - l1 * q1 - l2 * q2 - l3 * q3) % p == 0)
    return all(map(claim, product(range(p), repeat=7)))


def all_completions(system: System, p: int) -> tuple[list[tuple[Label, tuple[int, str]]],
                                                    list[tuple[int, ...]]]:
    """All rank 3 completions of the partial matrix of Section 7.3, given by
    the values of their unknown coordinates. Every starred coordinate of a
    line or point is a separate unknown; the constraints are the zeros of
    the block LQ. Backtracking in a fixed order."""
    _, lines, points, inc = encode(system)
    unknowns: list[tuple[Label, tuple[int, str]]]
    objs: dict[Label, list[Entry]]
    unknowns, objs = [], {}
    for key, vec in list(lines.items()) + list(points.items()):
        objs[key] = []
        for c in vec:
            if isinstance(c, tuple):
                objs[key].append(('?', len(unknowns)))
                unknowns.append((key, c))
            else:
                objs[key].append(c)
    cons: list[Constraint] = [(objs[l], objs[q]) for l, q in inc]

    def ids(c: Constraint) -> set[int]:
        return {x[1] for v in c for x in v if isinstance(x, tuple)}
    # Renumber the unknowns greedily, so that constraints close early.
    order: list[int]
    order, todo = [], set(range(len(unknowns)))
    while todo:
        done = set(order)
        u = max(sorted(todo), key=lambda u: sum(ids(c) <= done | {u} and u in ids(c)
                                                 for c in cons))
        order.append(u)
        todo.remove(u)
    new = {u: i for i, u in enumerate(order)}
    unknowns = [unknowns[u] for u in order]
    cons = [tuple([('?', new[x[1]]) if isinstance(x, tuple) else x for x in v] for v in c)
            for c in cons]
    last = map_reduce(cons, lambda c: max(ids(c)))     # constraints by their last unknown

    def val(x: Entry, a: Sequence[int]) -> int:
        return a[x[1]] if isinstance(x, tuple) else x

    def extend(a: tuple[int, ...]) -> Iterator[tuple[int, ...]]:
        """All solutions that begin with the values a."""
        if len(a) == len(unknowns):
            yield a
            return
        for b in ((*a, v) for v in range(p)):
            if all(sum(val(x, b) * val(y, b) for x, y in zip(*c)) % p == 0
                   for c in last.get(len(a), [])):
                yield from extend(b)
    return unknowns, list(extend(()))


def check_encoding(system: System, p: int) -> bool:
    """The completions correspond one to one to the solutions in F_p, and in
    each completion every star carries the value of its variable."""
    names = sorted({v for eq in system for v in eq[1:]})
    unknowns, comps = all_completions(system, p)
    values = set()
    for c in comps:
        val: dict[str, set[int]] = {}
        for (key, (sign, x)), v in zip(unknowns, c):
            val.setdefault(x, set()).add(sign * v % p)
        if any(len(s) != 1 for s in val.values()):
            return False
        values.add(tuple(next(iter(val[x])) if x in val else 1 for x in names))

    def holds(eq: Equation, v: Mapping[str, int]) -> bool:
        if eq[0] == 'one':
            return v[eq[1]] % p == 1
        op, x, y, z = eq
        return ((v[x] + v[y]) if op == '+' else v[x] * v[y]) % p == v[z] % p
    true = {t for t in product(range(p), repeat=len(names))
            if all(holds(eq, dict(zip(names, t))) for eq in system)}
    return values == true and len(comps) == len(true)


SYSTEMS: dict[str, System] = {
    'x+y=z': [('+', 'x', 'y', 'z')],
    'xy=z': [('*', 'x', 'y', 'z')],
    'x^2=x': [('*', 'x', 'x', 'x')],
    '1+1=t, t t = s': [('one', 'e'), ('+', 'e', 'e', 't'), ('*', 't', 't', 's')],
    'x^2+1=0': [('one', 'e'), ('*', 'x', 'x', 'y'), ('+', 'y', 'e', 'z'),
                ('+', 'z', 'z', 'z')],
}

# ---------------------------------------------------------------- 3. diagonal


def partitions(N: int) -> Iterator[Partition]:
    S = range(1, 3 * N + 1)
    for A in combinations(S, N):
        rest = [i for i in S if i not in A]
        for B in combinations(rest, N):
            yield frozenset(A), frozenset(B), frozenset(i for i in rest if i not in B)


def forms(N: int) -> tuple[Form, Form, Form]:
    """Linear forms in w_0..w_3N: x_A, y_B and 2 z_C, as coefficient lists."""
    def x(A: Block) -> list[int]:
        return [0] + [int(i in A) for i in range(1, 3 * N + 1)]

    def y(B: Block) -> list[int]:
        return [1] + [int(i in B) for i in range(1, 3 * N + 1)]

    def z2(C: Block) -> list[int]:
        return [1] + [int(i not in C) for i in range(1, 3 * N + 1)]
    return x, y, z2


def next_prime(n: int) -> int:
    return next(m for m in count(n) if all(m % d for d in range(2, isqrt(m) + 1)))


def salem_spencer(M: int) -> list[int]:
    """Greedy set in {0..(M-1)//2} without three terms x + y = 2z, x, y, z distinct."""
    S: list[int] = []
    for n in range((M - 1) // 2 + 1):
        if all(2 * z - n not in S for z in S) and all((n + z) % 2 or (n + z) // 2 not in S
                                                      for z in S):
            S.append(n)
    return S


def check_diagonal_exact(N: int) -> tuple[bool, int, int, int, int, int]:
    D, parts = comb(2 * N, N), list(partitions(N))
    L = len(parts)
    M = next_prime(6 * D + 1)
    S = salem_spencer(M)
    x, y, z2 = forms(N)
    ok = L == comb(3 * N, N) * D and M <= 12 * D
    ok &= all([a + b for a, b in zip(x(A), y(B))] == z2(C) for A, B, C in parts)
    ok &= all((a + b - 2 * c) % M or a == b == c for a, b, c in product(S, repeat=3))
    shared = [(t, P, Q) for t in range(3)        # pairs of partitions sharing set number t
              for group in map_reduce(parts, itemgetter(t)).values()
              for P, Q in combinations(group, 2)]

    def independent(t: int, P: Partition, Q: Partition) -> bool:
        third = y(Q[1]) if t == 0 else x(Q[0])
        return rank_mod([x(P[0]), y(P[1]), third], M) == 3
    pairs = len(shared)
    ok &= all(starmap(independent, shared)) and 2 * pairs <= 3 * L * D
    return ok, L, D, M, len(S), pairs


def run_diagonal(N: int, seed: int) -> tuple[int, bool, int, int]:
    """The random construction of the proof. Returns the number of isolated
    partitions and whether the kept sets have the property of the lemma."""
    rng, D = random.Random(seed), comb(2 * N, N)
    M = next_prime(6 * D + 1)
    S, half = set(salem_spencer(M)), pow(2, -1, M)
    w = [rng.randrange(M) for _ in range(3 * N + 1)]
    surv = []
    for A, B, C in partitions(N):
        hx = sum(w[i] for i in A) % M
        hy = (w[0] + sum(w[i] for i in B)) % M
        hz = (w[0] + sum(w[i] for i in range(1, 3 * N + 1) if i not in C)) * half % M
        if hx in S and hy in S and hz in S:
            surv.append((A, B, C))
    uses = [Counter(blocks) for blocks in zip(*surv)]      # how often is each block used?
    iso = [P for P in surv if all(use[block] == 1 for use, block in zip(uses, P))]
    As, Bs, Cs = zip(*iso) if iso else ((), (), ())
    U = frozenset(range(1, 3 * N + 1))
    good = all((Ai | Bj | Cl == U and not (Ai & Bj or Ai & Cl or Bj & Cl)) == (i == j == l)
               for i, Ai in enumerate(As) for j, Bj in enumerate(Bs)
               for l, Cl in enumerate(Cs))
    return len(iso), good, M, len(S)


if __name__ == '__main__':
    for p, dims, n in ((2, (2, 2), 6), (2, (2, 3), 5), (2, (2, 2, 2), 4)):
        print('splitting F_%d^%s, all sets of <= %d terms: %d connected, %d violations, '
              '%d sharp' % ((p, 'x'.join(map(str, dims)), n) + check_splitting_exhaustive(p, dims, n)))
    rng = random.Random(7)
    for p, dims, size in ((2, (3, 3), 6), (3, (3, 3), 5), (3, (2, 2, 3), 5), (3, (2, 2, 2), 5)):
        print('splitting F_%d^%s, 30000 random families of %d: %d connected, %d violations, '
              '%d sharp' % ((p, 'x'.join(map(str, dims)), size)
                            + check_splitting_random(p, dims, size, 30000, rng)))
    print('rank 3 with I_3 corner iff last entry = row times column, F_2, F_3:',
          rank3_shape(2) and rank3_shape(3))
    for name, system in SYSTEMS.items():
        ps = (2, 3, 5, 7)
        print('encoding %s: completions = solutions over %s: %s'
              % (name, ','.join('F_%d' % p for p in ps),
                 all(check_encoding(system, p) for p in ps)))
    for N in (1, 2, 3):
        ok, L, D, M, s, pairs = check_diagonal_exact(N)
        print('diagonal N=%d: L=%d D=%d M=%d |S|=%d pairs=%d <= 3LD/2: exact facts %s'
              % (N, L, D, M, s, pairs, ok))
    for N, runs in ((3, 200), (4, 100)):
        D = comb(2 * N, N)
        res = [run_diagonal(N, seed) for seed in range(runs)]
        M, s = res[0][2], res[0][3]
        L = comb(3 * N, N) * D
        mean = sum(r[0] for r in res) / runs
        print('diagonal N=%d: mean isolated %.2f >= bound %.2f; output correct in all %d runs: %s'
              % (N, mean, L * s / M ** 2 * (1 - 3 * D / M), runs, all(r[1] for r in res)))
