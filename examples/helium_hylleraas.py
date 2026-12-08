"""Helium ground state in a raw (unwhitened) Schwartz/Hylleraas basis: H c = E S c with exact matrices.

flake, a helium code, avoids the ill-conditioning by whitening the basis in 3000-bit arithmetic.
Here its exact integrals are reused with the whitening switched off, so S is the raw, horribly conditioned
overlap matrix, and eighx solves the pencil directly. Needs gmpy2 and flake
importable.
Run: python examples/helium_hylleraas.py [order] [bits]
"""
import sys
import time

import mpmath
import numpy as np
from gmpy2 import mpfr
from scipy.linalg import eigh as eigh64

import eighx

try:
    from flake import exact
    from flake import operator as op
except ImportError:
    sys.exit("this example needs the flake helium code on the Python path")

order = int(sys.argv[1]) if len(sys.argv) > 1 else 10
bits = int(sys.argv[2]) if len(sys.argv) > 2 else 200
in_bits = 1500                                  # precision of the matrix entries (>> log2 kappa + bits)
REF = {10: "-2.9037243770330688610937582097696265981194798427448456057999396299272",    # flake, F10, N = 322
       14: "-2.9037243770341194484755398672492968777303856748057240963015067086772"}    # flake, F14, N = 744


def identity(g):
    m = np.empty(g.shape, dtype=object)
    m.fill(mpfr(0))
    for i in range(g.shape[0]):
        m[i, i] = mpfr(1)
    return m


op.inverse_cholesky = identity                  # switch flake's exact whitening off: raw basis functions

t0 = time.perf_counter()
th, ts = op.terms(op.H_PAIRS), op.terms(op.S_PAIRS)
rows = exact.radial_rows(order, 1)
coords = exact.angular_coords(order)
exact.set_bits(in_bits)
rad = op.radial_white(rows, sorted({k[0] for k in list(th) + list(ts)}))
op._angular_setup(order)
ang = {k: op._angular_term(k)[1] for k in sorted({k[1] for k in list(th) + list(ts)})}
basis = [(r, a) for a, (x, _) in enumerate(coords) for r, (l, _) in enumerate(rows) if l + x <= order]
ri, ai = np.array([r for r, _ in basis]), np.array([a for _, a in basis])


def assemble(terms):
    M = np.empty((len(basis),) * 2, dtype=object)
    M.fill(mpfr(0))
    for (rk, ak), c in terms.items():
        M = M + rad[rk][np.ix_(ri, ri)] * ang[ak][np.ix_(ai, ai)] * c
    return M


H, S = assemble(th), assemble(ts)
exact.LIMBS = in_bits // 53 + 1
Hx, Sx = (eighx.Expansion(np.moveaxis(exact.to_limbs(M), -1, 0)) for M in (H, S))
t1 = time.perf_counter()
print(f"F{order}: N = {len(basis)}, exact raw H, S at {in_bits} bits in {t1 - t0:.1f} s")

try:
    e64 = eigh64(Hx.to_float(), Sx.to_float(), eigvals_only=True)[0]
    print(f"  LAPACK float64 sygv:   E0 = {e64!r}")
except Exception as err:
    print(f"  LAPACK float64 sygv:   fails ({type(err).__name__}: {str(err)[:70]})")

lam, X = eighx.eigh(Hx, Sx, bits=bits)
mpmath.mp.prec = 400
E0 = lam[0].to_mpmath()[()]
print(f"  eighx ({bits} bits):  E0 = {mpmath.nstr(E0, 66)}   ({time.perf_counter() - t1:.1f} s)")
if order in REF:
    print(f"  flake reference:       E0 = {REF[order]}")
    print(f"  difference: {mpmath.nstr(abs(E0 - mpmath.mpf(REF[order])), 3)}")
print(f"  kappa(S) ~ 2^{eighx.whiten(Sx)[1]} (estimate from ||S|| ||W||^2)")
