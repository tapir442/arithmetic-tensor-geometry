# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

from collections.abc import Sequence
from sympy import *
# Strassen
a11,a12,a21,a22,b11,b12,b21,b22=symbols('a11 a12 a21 a22 b11 b12 b21 b22')
M1=(a11+a22)*(b11+b22);M2=(a21+a22)*b11;M3=a11*(b12-b22);M4=a22*(b21-b11)
M5=(a11+a12)*b22;M6=(a21-a11)*(b11+b12);M7=(a12-a22)*(b21+b22)
C=Matrix([[M1+M4-M5+M7,M3+M5],[M2+M4,M1-M2+M3+M6]])
print('strassen', simplify(C-Matrix([[a11,a12],[a21,a22]])*Matrix([[b11,b12],[b21,b22]]))==zeros(2))
# hyperdet vs discriminant
t={(i,j,k):Symbol(f't{i}{j}{k}') for i in (1,2) for j in (1,2) for k in (1,2)}
T=lambda i,j,k:t[(i,j,k)]
Det=(T(1,1,1)**2*T(2,2,2)**2+T(1,1,2)**2*T(2,2,1)**2+T(1,2,1)**2*T(2,1,2)**2+T(2,1,1)**2*T(1,2,2)**2
 -2*(T(1,1,1)*T(1,1,2)*T(2,2,1)*T(2,2,2)+T(1,1,1)*T(1,2,1)*T(2,1,2)*T(2,2,2)+T(1,1,1)*T(1,2,2)*T(2,1,1)*T(2,2,2)
 +T(1,1,2)*T(1,2,1)*T(2,1,2)*T(2,2,1)+T(1,1,2)*T(1,2,2)*T(2,1,1)*T(2,2,1)+T(1,2,1)*T(1,2,2)*T(2,1,1)*T(2,1,2))
 +4*(T(1,1,1)*T(1,2,2)*T(2,1,2)*T(2,2,1)+T(1,1,2)*T(1,2,1)*T(2,1,1)*T(2,2,2)))
x,y=symbols('x y')
A=Matrix(2,2,lambda j,k:T(1,j+1,k+1));B=Matrix(2,2,lambda j,k:T(2,j+1,k+1))
p=Poly((x*A+y*B).det(),x,y)
al,be,ga=p.coeff_monomial(x**2),p.coeff_monomial(x*y),p.coeff_monomial(y**2)
print('hyperdet=disc', expand(Det-(be**2-4*al*ga))==0)
# symmetric in slicing direction?
B2=Matrix(2,2,lambda i,k:T(i+1,1,k+1)); B3=Matrix(2,2,lambda i,k:T(i+1,2,k+1))
p=Poly((x*B2+y*B3).det(),x,y)
print('other slicing', expand(Det-(p.coeff_monomial(x*y)**2-4*p.coeff_monomial(x**2)*p.coeff_monomial(y**2)))==0)
# complex decomposition of e1 x I + e2 x J
I_=I
def outer(u: Sequence[Expr|int], v: Sequence[Expr|int], w: Sequence[Expr|int]) -> dict[tuple[int, int, int], Expr|int]:
    return {(i+1,j+1,k+1):u[i]*v[j]*w[k] for i in range(2) for j in range(2) for k in range(2)}
r1=outer([1,I_],[1,-I_],[Rational(1,2),I_/2]); r2=outer([1,-I_],[1,I_],[Rational(1,2),-I_/2])
S={key:expand(r1[key]+r2[key]) for key in r1}
print('cdecomp',S)
# W limit
e=symbols('e')
w=outer([1,e],[1,e],[1,e]); w0=outer([1,0],[1,0],[1,0])
print('W',{k:limit((w[k]-w0[k])/e,e,0) for k in w})
# sylvester examples
print(expand(2*x**3-Rational(1,2)*((x+y)**3+(x-y)**3)), expand(((x+y)**3-(x-y)**3-2*y**3)/6))
print(expand(((x+I*y)**3+(x-I*y)**3)/2))
