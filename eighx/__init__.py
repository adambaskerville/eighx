"""eighx: high-precision symmetric eigenproblems and SPD solves for ill-conditioned matrices, on float64 BLAS.

    lam, X = eighx.eigh(A, B, bits=200)     # A x = lam B x, B positive definite of any condition number
    x = eighx.solve(A, b, bits=200)         # A symmetric positive definite of any condition number
    print(lam.to_str(40))

Inputs: float64 arrays (taken as exact) or object arrays of exact numbers (Fraction, int, str, mpmath, gmpy2).
Results are Expansions: convert with to_float, to_str, to_mpmath or to_fraction.
"""

from .core import Expansion
from .linalg import ConvergenceError, eigh, matmul, solve, whiten

__all__ = ["ConvergenceError", "Expansion", "eigh", "matmul", "solve", "whiten"]
__version__ = "0.1.1"
