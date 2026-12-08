"""LAPACK sygv vs eighx on the Harwell-Boeing BCSSTK/BCSSTM pencils (stored doubles taken as exact).

K x = lam M x when M is positive definite; otherwise M x = mu K x with B = K (mu = 1/lam, 0 for massless
dofs). Reference: eighx at 160 bits; eighx at 106 bits as a self-consistency check.
Run: python benchmarks/suitesparse.py <dir with bcsstkNN/ bcsstmNN/ folders> [first] [last]
"""
import sys
import time
import warnings
from pathlib import Path

import mpmath
import numpy as np
from scipy.io import mmread
from scipy.linalg import eigh as eigh64

import eighx

warnings.filterwarnings("ignore", category=DeprecationWarning)
mpmath.mp.prec = 300                                          # to_mpmath rounds at this precision
root = Path(sys.argv[1])
first, last = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (1, 13)


def load(name):
    return mmread(root / f"{name}/{name}.mtx").toarray().astype(np.float64)


def digits(err):
    return float(-np.log10(np.maximum(err, 1e-300)))


print("| pair | n | pencil | κ(B) | LAPACK: worst rel. err (digits) | LAPACK: smallest nonzero |eig| rel. err "
      "| eighx 106 vs 160: worst rel. diff | eighx 160-bit time |")
print("|---|---|---|---|---|---|---|---|")
for i in range(first, last + 1):
    K, M = load(f"bcsstk{i:02d}"), load(f"bcsstm{i:02d}")
    swap = np.linalg.eigvalsh(M)[0] <= 0
    A, B, label = (M, K, "M x = μ K x") if swap else (K, M, "K x = λ M x")
    wB = np.linalg.eigvalsh(B)
    n = A.shape[0]
    t0 = time.perf_counter()
    ref = eighx.eigh(A, B, bits=160)[0].to_mpmath()
    t_ref = time.perf_counter() - t0
    lo = eighx.eigh(A, B, bits=106)[0].to_mpmath()
    ref_f = np.array([float(x) for x in ref])
    lapack = eigh64(A, B, eigvals_only=True)
    scale = np.abs(ref_f).max()
    nz = np.abs(ref_f) > 1e-12 * scale                         # exclude the exact zeros (massless dofs)
    rel = np.abs(lapack - ref_f)[nz] / np.abs(ref_f[nz])
    small = np.argmin(np.where(nz, np.abs(ref_f), np.inf))
    rel_small = abs(lapack[small] - ref_f[small]) / abs(ref_f[small])
    self_rel = max(float(abs(a - b) / abs(b)) for a, b, z in zip(lo, ref, nz) if z)
    print(f"| {i:02d} | {n} | {label} | {wB[-1] / wB[0]:.1e} | {rel.max():.1e} ({digits(rel.max()):.1f}) "
          f"| {rel_small:.1e} ({digits(rel_small):.1f}) | {self_rel:.1e} | {t_ref:.1f} s |", flush=True)
