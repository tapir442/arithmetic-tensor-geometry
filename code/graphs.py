# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

"""Independence numbers behind the Shannon capacity (Chapter 8, Section 4).

Exact computations: the maximum independent sets are found by exhaustive
branching. The Lovasz number of an odd cycle uses Lovasz's closed formula.
"""
from functools import reduce
from itertools import product
from math import cos, pi, sqrt

type Graph[V] = dict[V, set[V]]       # the set of neighbours of each vertex


def cycle(n: int) -> Graph[int]:
    """Adjacency sets of the n-cycle."""
    return {i: {(i + 1) % n, (i - 1) % n} for i in range(n)}


def disjoint_union[U, V](G: Graph[U], H: Graph[V]) -> Graph[tuple[int, U | V]]:
    out: Graph[tuple[int, U | V]] = {(0, u): {(0, v) for v in G[u]} for u in G}
    out.update({(1, u): {(1, v) for v in H[u]} for u in H})
    return out


def strong_product[U, V](G: Graph[U], H: Graph[V]) -> Graph[tuple[U, V]]:
    """Distinct pairs are adjacent if both coordinates are equal or adjacent."""
    return {(u, v): set(product(G[u] | {u}, H[v] | {v})) - {(u, v)}
            for u in G for v in H}


def alpha[V](G: Graph[V]) -> int:
    """Independence number, by branching on a vertex of largest degree."""
    def best(free: frozenset[V]) -> int:
        if not free:
            return 0
        v = max(free, key=lambda u: len(G[u] & free))
        if not G[v] & free:                       # no edges left
            return len(free)
        return max(1 + best(free - G[v] - {v}), best(free - {v}))
    return best(frozenset(G))


def clique_cover[V](G: Graph[V]) -> int:
    """Least number of cliques partitioning the vertices, by exhaustive search."""
    order = list(G)

    def search(bound: int, cliques: tuple[frozenset[V], ...]) -> int:
        """The smaller of bound and the least number of cliques that extend these."""
        if len(cliques) >= bound:
            return bound
        i = sum(map(len, cliques))                # the number of vertices placed so far
        if i == len(order):
            return len(cliques)
        v = order[i]
        joined = [cliques[:n] + (c | {v},) + cliques[n + 1:]
                  for n, c in enumerate(cliques) if c <= G[v]]
        return reduce(search, joined + [cliques + (frozenset({v}),)], bound)
    return search(len(order) + 1, ())


def theta_odd_cycle(n: int) -> float:
    """Lovasz's formula for the odd cycle C_n."""
    return n * cos(pi / n) / (1 + cos(pi / n))


if __name__ == '__main__':
    C5, C7, K1 = cycle(5), cycle(7), {0: set()}
    for name, C, n in (('C5', C5, 5), ('C7', C7, 7)):
        a1, a2 = alpha(C), alpha(strong_product(C, C))
        print('%s: alpha %d, alpha of the square %d, so %.4f <= capacity <= theta = %.4f'
              % (name, a1, a2, sqrt(a2), theta_odd_cycle(n)))
    P = strong_product(C5, C5)
    S = [(i, 2 * i % 5) for i in range(5)]
    print('(i, 2i) independent in C5 x C5:', all(v not in P[u] for u in S for v in S))
    G = disjoint_union(C5, K1)
    print('C5 + K1: alpha %d, alpha of the square %d, capacity sqrt5 + 1 = %.4f'
          % (alpha(G), alpha(strong_product(G, G)), sqrt(5) + 1))
    print('clique cover number: C5 %d, C5 x C5 %d' % (clique_cover(C5), clique_cover(P)))
