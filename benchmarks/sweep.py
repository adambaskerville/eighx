"""Data for the README figures, written as CSV to stdout. Exact test pencils with known eigenvalues throughout.

    python benchmarks/sweep.py accuracy > benchmarks/sweep_accuracy.csv
    python benchmarks/sweep.py speed    > benchmarks/sweep_speed.csv

accuracy: n = 64, κ(B) = 4^span from 1e3 to 1e270. Correct digits (normwise: max error / max |λ|) of float64 LAPACK
          (`scipy.linalg.eigh(A, B)` on the rounded entries) and of eighx at 106 bits.
speed:    κ(B) = 1e90, n = 16 ... 1024. Time to 30 correct digits for eighx (106 bits), python-flint (approx mode,
          no bounds, through B^-1 A) and mpmath (Cholesky + eigsy, gmpy2 backend). flint and mpmath start at
          106 + log2 κ + 32 bits and double until they reach 30 digits. Building the inputs is not timed (mpmath's rounding to working precision is, and is negligible).
The speed sweep takes about 2.5 hours (mpmath at n = 1024 is about an hour). Run single-threaded: VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
"""
import sys
import time

import flint
import mpmath
import numpy as np
import scipy.linalg as sl

import eighx
from eighx.testing import exact_pencil

mpmath.mp.prec = 1200
TARGET = 30


def digits(got, ref):
    err = max(abs(mpmath.mpf(g) - r) for g, r in zip(got, ref)) / max(abs(r) for r in ref)
    return 99.0 if err == 0 else max(0.0, -float(mpmath.log10(err)))


def problem(n, span):
    A, B, ev = exact_pencil(n, span)
    return A, B, [mpmath.mpf(x.numerator) / x.denominator for x in ev]


def timed(f):
    t = time.perf_counter()
    out = f()
    return out, time.perf_counter() - t


def accuracy():
    print("log10_kappa,lapack_digits,lapack_error,eighx_digits,eighx_seconds", flush=True)
    for span in (5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 250, 300, 375, 450):
        A, B, ref = problem(64, span)
        try:
            d, e = digits(sorted(sl.eigh(A.to_float(), B.to_float(), eigvals_only=True)), ref), ""
        except np.linalg.LinAlgError:
            d, e = "", "not positive definite"
        lam, t = timed(lambda: eighx.eigh(A, B, bits=106)[0])
        print(f"{span * np.log10(4):.1f},{d},{e},{digits(lam.to_mpmath(), ref):.1f},{t:.2f}", flush=True)


def escalate(run, p0, ref):
    for p in (p0, 2 * p0, 4 * p0):
        out, t = timed(lambda: run(p))
        d = digits(out, ref)
        if d >= TARGET:
            return t, p, d
    return "", p, d


def speed(sizes=(16, 32, 64, 128, 256, 512, 1024), mpmath_max=1024, flint_max=1024):
    print("n,package,seconds,precision_bits,digits", flush=True)
    for n in sizes:
        A, B, ref = problem(n, 150)
        lam, t = timed(lambda: eighx.eigh(A, B, bits=106)[0])
        print(f"{n},eighx,{t:.3f},106,{digits(lam.to_mpmath(), ref):.1f}", flush=True)
        p0 = 106 + eighx.whiten(B)[1] + 32
        Af, Bf = A.to_fraction(), B.to_fraction()
        if n <= flint_max:
            q = lambda M: flint.fmpq_mat(n, n, [flint.fmpq(x.numerator, x.denominator) for x in M.flat])
            QA, QB = q(Af), q(Bf)

            def run_flint(p):
                flint.ctx.prec = p
                M = flint.arb_mat(QB).solve(flint.arb_mat(QA), algorithm="approx")
                E = flint.acb_mat(M).eig(algorithm="approx")
                return sorted(mpmath.mpf(z.real.mid().str(p // 3 + 20, radius=False)) for z in E)
            t, p, d = escalate(run_flint, p0, ref)
            print(f"{n},flint,{t if t == '' else f'{t:.3f}'},{p},{d:.1f}", flush=True)
        if n <= mpmath_max:
            def run_mpmath(p):
                with mpmath.workprec(p):
                    mat = lambda M: mpmath.matrix([[mpmath.mpf(x.numerator) / x.denominator for x in r] for r in M])
                    Ma, Mb = mat(Af), mat(Bf)                    # rounding to p bits: cheap next to the solve
                    Li = mpmath.inverse(mpmath.cholesky(Mb))
                    C = Li * Ma * Li.T
                    return sorted(mpmath.eigsy((C + C.T) / 2, eigvals_only=True))
            t, p, d = escalate(run_mpmath, p0, ref)
            print(f"{n},mpmath,{t if t == '' else f'{t:.3f}'},{p},{d:.1f}", flush=True)


if __name__ == "__main__":
    {"accuracy": accuracy, "speed": speed}[sys.argv[1]]()
