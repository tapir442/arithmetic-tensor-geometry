# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

from sympy import *
import itertools, time
idx=list(itertools.product((1,2),repeat=3))
t={k:Symbol('t%d%d%d'%k) for k in idx}
X=symbols('x1 x2'); Y=symbols('y1 y2'); Z=symbols('z1 z2')
gens=list(X)+list(Y)+list(Z)+[t[k] for k in idx]
I=[t[(i,j,k)]-X[i-1]*Y[j-1]*Z[k-1] for (i,j,k) in idx]
t0=time.time()
G=groebner(I,*gens,order='lex')
E=[g for g in G.exprs if not (g.free_symbols & set(X+Y+Z))]
print(len(E),time.time()-t0); print(E)
# all quadrics? and is E a grevlex GB of itself
G2=groebner(E,*[t[k] for k in idx],order='grevlex'); print(len(G2.exprs), all(Poly(g).total_degree()==2 for g in G2.exprs))
# quartic catalecticant secant
a=symbols('a0:5'); u1,v1,u2,v2,l1,l2=symbols('u1 v1 u2 v2 l1 l2')
# f = sum l_s (u_s x + v_s y)^4 , a_i = coefficient/binom
P=[a[i]-(l1*u1**(4-i)*v1**i+l2*u2**(4-i)*v2**i) for i in range(5)]
t0=time.time()
G=groebner(P,l1,l2,u1,v1,u2,v2,*a,order='lex')
E=[g for g in G.exprs if g.free_symbols<=set(a)]
print(E, time.time()-t0)
print(factor(Matrix([[a[0],a[1],a[2]],[a[1],a[2],a[3]],[a[2],a[3],a[4]]]).det()))
