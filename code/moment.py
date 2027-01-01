# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

"""Moment polytopes of the W and GHZ tensors (Chapter 8, Section 3)."""
from collections.abc import Sequence
from typing import Any

import numpy as np

W = np.zeros((2, 2, 2))
W[0, 0, 1] = W[0, 1, 0] = W[1, 0, 0] = 1
G = np.zeros((2, 2, 2))
G[0, 0, 0] = G[1, 1, 1] = 1


def mu(S: np.ndarray) -> np.ndarray:
    """Smaller eigenvalues of the three reduced density matrices."""
    S = S / np.linalg.norm(S)
    flats = (np.moveaxis(S, i, 0).reshape(2, 4) for i in range(3))
    return np.array([np.linalg.eigvalsh(M @ M.conj().T)[0] for M in flats])


def random_in_orbit(T: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(A, B, C) T for random complex matrices of very different sizes."""
    for axis in range(3):
        A = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
        A = A @ np.diag(10 ** rng.uniform(-1, 1, 2))
        T = np.moveaxis(np.tensordot(A, T, (1, axis)), 0, axis)
    return T


def w_tensor_at(m: np.ndarray) -> np.ndarray:
    """A tensor x e111 + sum y_i e_i with mu = m, for m inside the tetrahedron."""
    d = m * (1 - m)                          # = t_i (t_j + t_k), t_i = |y_i|^2
    n = d.sum() / 2 - d                      # = t_j t_k
    t = np.sqrt(n.prod()) / n
    S = np.zeros((2, 2, 2))
    S[0, 0, 0] = np.sqrt(1 - t.sum())
    S[1, 0, 0], S[0, 1, 0], S[0, 0, 1] = np.sqrt(t)
    return S


def h(p: np.ndarray | float) -> Any:              # an array or a number, like p
    p = np.clip(p, 1e-300, 1)
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def functional_W(theta: Sequence[float], steps: int = 60) -> float:
    """F^theta(W), maximized over a grid in the tetrahedron."""
    g = np.arange(steps + 1) / (2 * steps)
    m = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
    s = m.sum(1)
    m = m[(s <= 1 + 1e-9) & (2 * m.max(1) <= s + 1e-9)]
    return 2 ** (h(m) @ np.array(theta)).max()


if __name__ == '__main__':
    rng = np.random.default_rng(1)
    pts = {name: np.array([mu(random_in_orbit(T, rng)) for _ in range(5000)])
           for name, T in (('G', G), ('W', W))}
    for name, m in pts.items():
        print('%s: polygon inequalities hold: %s, largest sum %.3f'
              % (name, bool((2 * m.max(1) <= m.sum(1) + 1e-9).all()), m.sum(1).max()))
    print('W: mu1 + mu2 + mu3 <= 1:', bool((pts['W'].sum(1) <= 1 + 1e-9).all()))
    corners = np.array([[0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]]) / 2
    inside = rng.dirichlet(np.ones(4), 2000) @ corners
    err = max(np.abs(mu(w_tensor_at(m)) - m).max() for m in inside)
    print('2000 random points of the tetrahedron are attained:', bool(err < 1e-6))
    for theta in ((1/3, 1/3, 1/3), (.5, .5, 0), (.5, .3, .2), (.4, .4, .2)):
        print('F^theta(W) for theta = (%.2f, %.2f, %.2f): %.4f'
              % (*theta, functional_W(theta)))
    print('2^h(1/3) = %.4f' % 2 ** h(1/3))
