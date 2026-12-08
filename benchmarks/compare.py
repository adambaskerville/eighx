"""Speed at equal accuracy: eighx against LAPACK, mpmath and python-flint on the problems eighx was tested on.

Every high-precision package must reach TARGET correct digits, measured normwise (max error / max |value|) against an
exact or independent reference. mpmath and flint run at p = 106 + log2 kappa + 32 bits, the precision a careful user
would pick to absorb the condition number, and again at 2p and 4p if short of the target; the time reported is that of
the first run that meets it. Building the input matrices is not timed. LAPACK runs once in float64 on the rounded
entries. Everything is single-threaded (set by the environment variables below).

Run: VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
         python benchmarks/compare.py [SuiteSparse dir] > benchmarks/compare_results.md
"""
import math
import os
import sys
import time
from fractions import Fraction

import flint
import mpmath
import numpy as np
import scipy.linalg as sl
from scipy.io import mmread

import eighx
from eighx.testing import exact_pencil, gauss_pencil

BITS, TARGET = 106, 30                     # 106 bits ~ 31.9 digits; allow two digits for constants
MPMATH_MAX_N, FLINT_MAX_N = 150, 450       # larger sizes take longer than this benchmark is worth (see notes)
DATA = sys.argv[1] if len(sys.argv) > 1 else None    # SuiteSparse bcsstkNN/ bcsstmNN/ folders; rows skipped if absent
mpmath.mp.prec = 1200


def mpf(x):
    return mpmath.mpf(x.numerator) / x.denominator if isinstance(x, Fraction) else mpmath.mpf(x)


def fractions(M):
    if isinstance(M, eighx.Expansion):
        return M.to_fraction()
    if np.asarray(M).dtype == object:
        return np.vectorize(Fraction, otypes=[object])(M)
    return np.vectorize(Fraction, otypes=[object])(np.asarray(M, dtype=float))


def floats(M):
    return M.to_float() if isinstance(M, eighx.Expansion) else np.asarray(M, dtype=float)


def digits(got, ref):
    got = [mpf(g) if not isinstance(g, mpmath.mpf) else g for g in got]
    if len(got) != len(ref) or not all(mpmath.isfinite(g) for g in got):
        return 0.0
    err = max(abs(g - r) for g, r in zip(got, ref)) / max(abs(r) for r in ref)
    return 99.0 if err == 0 else max(0.0, -float(mpmath.log10(err)))


# --- one solver call per package; each returns sorted eigenvalues or the solution vector ---------------------

def run_lapack(c):
    A = floats(c["A"])
    if c["kind"] == "solve":
        return list(sl.solve(A, floats(c["b"]), assume_a="pos"))
    if c["B"] is None:
        return sorted(np.linalg.eigvalsh(A))
    return sorted(sl.eigh(A, floats(c["B"]), eigvals_only=True))


def run_eighx(c):
    if c["kind"] == "solve":
        return list(eighx.solve(c["A"], c["b"], bits=BITS).to_mpmath())
    return list(eighx.eigh(c["A"], c["B"], bits=BITS)[0].to_mpmath())


def run_mpmath(c, p):
    with mpmath.workprec(p):
        mat = lambda M: mpmath.matrix([[mpf(x) for x in row] for row in M])
        A = mat(c["Af"])
        if c["kind"] == "solve":
            x = mpmath.cholesky_solve(A, mpmath.matrix([mpf(x) for x in c["bf"]]))
            return [+x[i] for i in range(len(x))]
        if c["B"] is not None:
            Li = mpmath.inverse(mpmath.cholesky(mat(c["Bf"])))
            A = Li * A * Li.T
            A = (A + A.T) / 2
        return sorted(mpmath.eigsy(A, eigvals_only=True))


def run_flint(c, p, approx=False):
    flint.ctx.prec = p
    q = lambda M: flint.fmpq_mat(M.shape[0], M.shape[1], [flint.fmpq(x.numerator, x.denominator) for x in M.flat])
    A = flint.arb_mat(q(c["Af"]))
    if c["kind"] == "solve":
        x = A.solve(flint.arb_mat(q(c["bf"].reshape(-1, 1))), algorithm="approx" if approx else None)
        return [mpmath.mpf(x[i, 0].mid().str(p // 3 + 20, radius=False)) for i in range(x.nrows())]
    if c["B"] is not None:
        # B^-1 A: python-flint has no generalised, symmetric or Cholesky routine
        A = flint.arb_mat(q(c["Bf"])).solve(A, algorithm="approx" if approx else None)
    if approx:                                                     # no error bounds, like eighx
        E = flint.acb_mat(A).eig(algorithm="approx")
    else:
        try:
            E = flint.acb_mat(A).eig()
        except ValueError:                                         # what flint's own message advises
            E = flint.acb_mat(A).eig(multiple=True)
    return sorted(mpmath.mpf(z.real.mid().str(p // 3 + 20, radius=False)) for z in E)


def run_flint_exact(c):
    q = lambda M: flint.fmpq_mat(M.shape[0], M.shape[1], [flint.fmpq(x.numerator, x.denominator) for x in M.flat])
    x = q(c["Af"]).solve(q(c["bf"].reshape(-1, 1)))
    return [mpmath.mpf(int(x[i, 0].p)) / int(x[i, 0].q) for i in range(x.nrows())]


def timed(f, *a):
    t = time.perf_counter()
    try:
        out = f(*a)
    except Exception as e:                                         # flint: eigenvalues not isolated; LAPACK: not PD
        return None, time.perf_counter() - t, type(e).__name__
    return out, time.perf_counter() - t, None


def escalate(f, c):
    p0 = BITS + c["kbits"] + 32
    best = 0.0
    for p in (p0, 2 * p0, 4 * p0):
        out, t, err = timed(f, c, p)
        d = digits(out, c["ref"]) if out is not None else 0.0
        best = max(best, d)
        if d >= TARGET:
            return f"{t:.2f} s ({p} bits)"
    return f"short of target ({best:.0f} digits at {4 * p0} bits)"


# --- the problems --------------------------------------------------------------------------------------------

def cases():
    rng = np.random.default_rng(1)
    for n in (100, 300):
        A = rng.standard_normal((n, n))
        A = A + A.T
        flint.ctx.prec = 600                     # the generator resumes after timed runs that change the precision
        ref = sorted(mpmath.mpf(z.real.mid().str(150, radius=False)) for z in flint.arb_mat(A.tolist()).eig())
        yield dict(name="random symmetric", n=n, kind="eig", A=A, B=None, ref=ref, note="ref: flint, 600 bits")
    n = 1000
    A = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    ref = [2 - 2 * mpmath.cos(k * mpmath.pi / (n + 1)) for k in range(1, n + 1)]
    yield dict(name="Toeplitz tridiag(−1, 2, −1)", n=n, kind="eig", A=A, B=None, ref=ref, note="exact")
    H = np.array([[Fraction(1, i + j + 1) for j in range(30)] for i in range(30)], dtype=object)
    flint.ctx.prec = 600
    ref = sorted(mpmath.mpf(z.real.mid().str(200, radius=False))
                 for z in flint.acb_mat(flint.arb_mat.hilbert(30, 30)).eig())
    yield dict(name="Hilbert matrix (graded spectrum)", n=30, kind="eig", A=eighx.Expansion.from_exact(H, 16), B=None,
               ref=ref, note="ref: flint, 600 bits")
    for kind, n in (("legendre", 40), ("legendre", 80), ("laguerre", 80)):
        A, B, nodes = gauss_pencil(kind, n)
        yield dict(name=f"Gauss–{kind.capitalize()} moment pencil", n=n, kind="gep", A=A, B=B, ref=nodes, note="exact")
    for n in (64, 256):
        A, B, ev = exact_pencil(n, 150)
        yield dict(name="exact pencil, κ(B) = 1e90", n=n, kind="gep", A=A, B=B, ref=[mpf(x) for x in ev], note="exact")
    for i in (3, 6) if DATA else ():
        K = mmread(f"{DATA}/bcsstk{i:02d}/bcsstk{i:02d}.mtx").toarray().astype(float)
        M = mmread(f"{DATA}/bcsstm{i:02d}/bcsstm{i:02d}.mtx").toarray().astype(float)
        A, B = (M, K) if np.linalg.eigvalsh(M)[0] <= 0 else (K, M)
        ref = list(eighx.eigh(A, B, bits=250)[0].to_mpmath())
        yield dict(name=f"SuiteSparse BCSSTK/M{i:02d}", n=A.shape[0], kind="gep", A=A, B=B, ref=ref,
                   note="ref: eighx, 250 bits")
    for n in (40, 100):
        H = np.array([[Fraction(1, i + j + 1) for j in range(n)] for i in range(n)], dtype=object)
        x = np.array([Fraction((-1) ** i * (i + 1)) for i in range(n)], dtype=object)
        yield dict(name="Hilbert system", n=n, kind="solve", A=eighx.Expansion.from_exact(H), b=H @ x, B=None,
                   ref=[mpf(v) for v in x], note="exact")
    _, B, _ = exact_pencil(256, 150)
    Bf = B.to_fraction()
    x = np.array([Fraction(i % 7 - 3, 5) for i in range(256)], dtype=object)
    yield dict(name="SPD system, κ = 1e90", n=256, kind="solve", A=B, b=Bf @ x, B=None, ref=[mpf(v) for v in x],
               note="exact")


print(f"| problem | n | κ | reference | LAPACK (float64) | eighx ({BITS} bits) | mpmath | flint, approx (no bounds) "
      f"| flint, rigorous | flint exact rational |")
print("|---|---|---|---|---|---|---|---|---|---|")
for c in cases():
    c["Af"] = fractions(c["A"])
    c["Bf"] = None if c["B"] is None else fractions(c["B"])
    c["bf"] = fractions(c["b"]) if c["kind"] == "solve" else None
    B = c["B"] if c["kind"] == "gep" else (c["A"] if c["kind"] == "solve" else None)
    c["kbits"] = eighx.whiten(B)[1] if B is not None else 0            # standard eigenvalues: normwise, no kappa loss
    kappa = f"1e{c['kbits'] * math.log10(2):.0f}" if B is not None else "—"

    out, t, err = timed(run_lapack, c)
    lapack = f"fails ({err})" if err else f"{t:.3f} s, {digits(out, c['ref']):.1f} digits"
    out, t, err = timed(run_eighx, c)
    ours = f"error ({err})" if err else f"{t:.2f} s, {digits(out, c['ref']):.1f} digits"
    mp = escalate(run_mpmath, c) if c["n"] <= MPMATH_MAX_N else "not run"
    fa = escalate(lambda c, p: run_flint(c, p, approx=True), c) if c["n"] <= FLINT_MAX_N else "not run"
    fl = escalate(run_flint, c) if c["n"] <= FLINT_MAX_N else "not run"
    ex = "—"
    if c["kind"] == "solve":
        out, t, err = timed(run_flint_exact, c)
        ex = f"error ({err})" if err else f"{t:.2f} s, {digits(out, c['ref']):.0f} digits"
    print(f"| {c['name']} | {c['n']} | {kappa} | {c['note']} | {lapack} | {ours} | {mp} | {fa} | {fl} | {ex} |", flush=True)
