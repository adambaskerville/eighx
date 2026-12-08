"""Rayleigh-Ritz for -u'' on [0,1] (natural BCs) in the raw monomial basis x^0..x^(n-1).

The overlap matrix is the Hilbert matrix (kappa ~ 1e90 at n = 60): hopeless in float64, yet the low
Ritz values converge to (k pi)^2 super-exponentially in n. Run: python examples/ritz_hilbert.py [n]
"""
import sys
import time
from fractions import Fraction

import mpmath
import numpy as np

import eighx

n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
S = np.array([[Fraction(1, i + j + 1) for j in range(n)] for i in range(n)], dtype=object)
H = np.array([[Fraction(i * j, i + j - 1) if i and j else Fraction(0) for j in range(n)] for i in range(n)], dtype=object)

t0 = time.perf_counter()
lam, X = eighx.eigh(eighx.Expansion.from_exact(H, 12), eighx.Expansion.from_exact(S, 12), bits=200)   # 12 parts ~ 636 bits of 1/(i+j+1)
print(f"n = {n}: {time.perf_counter() - t0:.2f} s")
mpmath.mp.prec = 300
for k, e in enumerate(lam[:5].to_mpmath()):
    print(f"  E_{k} = {mpmath.nstr(e, 45)}   |E - (k pi)^2| = {mpmath.nstr(abs(e - (k * mpmath.pi) ** 2), 3)}")
