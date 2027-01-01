# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

from itertools import product
import numpy as np

def rank_distribution(p: int) -> np.ndarray:
    """Count the 2x2x2 tensors over F_p of each rank (p prime)."""
    weights = np.array([p**n for n in range(8)])
    vectors = [v for v in product(range(p), repeat=2) if any(v)]
    rank_one = sorted({
        int(np.array([u[i]*v[j]*w[k] % p for i in (0, 1)
                      for j in (0, 1) for k in (0, 1)]) @ weights)
        for u in vectors for v in vectors for w in vectors})
    codes = np.array(rank_one)
    digits = (codes[:, None] // weights) % p      # entries of each tensor
    rank = np.full(p**8, 3, dtype=np.int8)        # 3 = not reached yet
    rank[0], rank[codes] = 0, 1
    for n in range(len(codes)):                   # all sums R + R'
        sums = ((digits[n] + digits[n+1:]) % p) @ weights
        rank[sums[rank[sums] > 2]] = 2
    return np.bincount(rank, minlength=4)         # max rank is 3

for p in (2, 3, 5):
    print(p, rank_distribution(p))
