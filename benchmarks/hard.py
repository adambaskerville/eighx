"""Pencils where float64 LAPACK fails outright: kappa(B) >> 1/u, exact entries, independently known eigenvalues.

LAPACK sees the float64 rounding of each entry (what a float64 user has); eighx sees the exact entries.
Run: python benchmarks/hard.py > benchmarks/hard_results.md
"""
import math
import time
import warnings

import mpmath
import numpy as np
import scipy.linalg as sl

import eighx
from eighx.testing import exact_pencil, gauss_pencil

mpmath.mp.prec = 400
BITS = 106
CASES = [("legendre", n) for n in (10, 20, 40, 80)] + [("laguerre", n) for n in (20, 40, 80)] \
    + [("hermite", n) for n in (20, 40, 80)] + [("exact", s) for s in (50, 150, 300)]


def digits(got, ref):
    """Correct digits of the worst eigenvalue, relative to itself (0 if none)."""
    if len(got) != len(ref) or not all(mpmath.isfinite(g) for g in got):
        return 0.0
    err = max(abs(g - r) / abs(r) for g, r in zip(got, ref))
    return max(0.0, -float(mpmath.log10(err))) if err else 99.0


def lapack(A, B, ref):
    try:
        w = sl.eigh(A, B, eigvals_only=True)
        sygv = f"{digits([mpmath.mpf(x) for x in w], ref):.1f}"
    except (sl.LinAlgError, np.linalg.LinAlgError):
        sygv = "fails (B not PD)"
    w = sl.eig(A, B, right=False)
    bad = int(np.sum(~np.isfinite(w) | (np.abs(w.imag) > 1e-8 * np.abs(w))))
    qz = f"{digits([mpmath.mpf(float(x)) for x in np.sort(w.real)], ref):.1f}"
    return sygv, qz + (f", {bad} complex/inf" if bad else "")


print(f"| problem | n | κ(B), diagonally scaled | LAPACK sygv: digits | LAPACK QZ: digits | eighx {BITS} bits: digits | time |")
print("|---|---|---|---|---|---|---|")
for kind, k in CASES:
    if kind == "exact":
        A, B, ref = exact_pencil(64, k)
        ref, name, n = [mpmath.mpf(x.numerator) / x.denominator for x in ref], "Ozaki–Terao exact", 64
    else:
        A, B, ref = gauss_pencil(kind, k)
        name, n = f"Gauss–{kind.capitalize()} moments", k
    kbits = eighx.whiten(B)[1]
    sygv, qz = lapack(A.to_float(), B.to_float(), ref)
    t = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lam = eighx.eigh(A, B, bits=BITS, strict=False)[0]
    t = time.perf_counter() - t
    note = " (warned)" if caught else ""
    print(f"| {name} | {n} | ~1e{kbits * math.log10(2):.0f} | {sygv} | {qz} "
          f"| {digits(list(lam.to_mpmath()), ref):.1f}{note} | {t:.2f} s |", flush=True)
