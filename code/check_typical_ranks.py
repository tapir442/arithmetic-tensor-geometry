# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

"""Real binary cubics: Sylvester rank 2 or 3 versus the number of real roots (Chapter 6)."""
import numpy as np
from sympy import symbols, discriminant, Poly, binomial
rng = np.random.default_rng(0)
x, y = symbols('x y')
# Real binary cubic f = sum C(3,i) a_i x^(3-i) y^i. Sylvester: the kernel c of the
# catalecticant [[a0,a1,a2],[a1,a2,a3]] gives g(t) = c0 + c1 t + c2 t^2, and
# rank_R f = 2 iff g has two distinct real roots. Compare with the sign of disc(f).
agree, counts = 0, {2: 0, 3: 0}
N = 2000
for _ in range(N):
    a = rng.standard_normal(4)
    H = np.array([[a[0], a[1], a[2]], [a[1], a[2], a[3]]])
    c = np.linalg.svd(H)[2][-1]
    gdisc = c[1]**2 - 4*c[0]*c[2]
    rank = 2 if gdisc > 0 else 3
    f = sum(int(binomial(3, i)) * float(a[i]) * x**(3-i) * y**i for i in range(4))
    fdisc = discriminant(Poly(f.subs(y, 1), x))  # pyright: ignore[reportAttributeAccessIssue]
    three_real = fdisc > 0
    agree += (rank == 3) == bool(three_real)
    counts[rank] += 1
print('Sylvester rank 3  <=>  three real roots:', agree, 'of', N)
print('observed real ranks of random cubics:', counts, '(both 2 and 3 are typical)')
