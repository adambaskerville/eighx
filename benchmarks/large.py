"""Large problems (n >= 512) with exact answers: one configuration per run, printed as a markdown row.

    large.py <package> <problem> <n>      package: eighx | flint | lapack;  problem: std | gep

std: dense A = Q diag(v) Q^T / n (Q Hadamard), exact eigenvalues v.
gep: exact pencil (A, B) with kappa(B) = 2^300 ~ 1e90, exact eigenvalues.
Target 30 correct digits, normwise. flint uses algorithm="approx" (no bounds, like eighx) through B^-1 A, at
106 + log2 kappa + 32 bits, doubled if short of the target. Thread count comes from the environment
(VECLIB_MAXIMUM_THREADS etc.); the row records it. Working set: peak of live NumPy arrays during the solve (eighx only; flint's C allocations are not
tracked). Process peak: maximum resident set size, which on macOS also counts freed memory the allocator keeps.
"""
import os
import resource
import tracemalloc
import sys
import time

import mpmath
import numpy as np
import scipy.linalg as sl

import eighx
from eighx.testing import exact_pencil, exact_standard

package, problem, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
BITS, TARGET = 106, 30
mpmath.mp.prec = 600
if problem == "gep":
    A, B, ev = exact_pencil(n, 150)
    kbits = eighx.whiten(B)[1] if package == "flint" else 300
else:
    (A, ev), B, kbits = exact_standard(n), None, 0
ref = [mpmath.mpf(x.numerator) / x.denominator for x in ev]


def digits(got):
    err = max(abs(g - r) for g, r in zip(got, ref)) / max(abs(r) for r in ref)
    return 99.0 if err == 0 else max(0.0, -float(mpmath.log10(err)))


def run(p=None):
    if package == "eighx":
        return list(eighx.eigh(A, B, bits=BITS)[0].to_mpmath())
    if package == "lapack":
        Af = A.to_float()
        w = np.linalg.eigvalsh(Af) if B is None else sl.eigh(Af, B.to_float(), eigvals_only=True)
        return [mpmath.mpf(x) for x in sorted(w)]
    import flint
    flint.ctx.prec = p
    M = flint.arb_mat(QA) if B is None else flint.arb_mat(QB).solve(flint.arb_mat(QA), algorithm="approx")
    return sorted(mpmath.mpf(z.real.mid().str(p // 3 + 20, radius=False)) for z in flint.acb_mat(M).eig(algorithm="approx"))


if package == "flint":                                    # exact inputs as fmpq matrices (not timed)
    import flint
    q = lambda M: flint.fmpq_mat(n, n, [flint.fmpq(x.numerator, x.denominator) for x in M.to_fraction().flat])
    QA, QB = q(A), (q(B) if B is not None else None)

threads = os.environ.get("VECLIB_MAXIMUM_THREADS", "all")
p0 = BITS + kbits + 32
for p in ((None,) if package != "flint" else (p0, 2 * p0)):
    tracemalloc.start()                               # NumPy arrays are tracked; flint's C memory is not
    t = time.perf_counter()
    try:
        got = run(p)
        d, note = digits(got), ""
    except Exception as e:
        d, note = 0.0, type(e).__name__
    t = time.perf_counter() - t
    work = tracemalloc.get_traced_memory()[1] / 2**30
    tracemalloc.stop()
    if d >= TARGET or package != "flint":
        break
mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30          # bytes on macOS
prec = f"{p} bits" if p else ("106 bits" if package == "eighx" else "float64")
work = f"{work:.2f} GB" if package == "eighx" else "n/a"
print(f"| {problem} | {n} | {package} | {threads} | {prec} | {t:.1f} s | {d:.1f} {note}| {work} | {mem:.1f} GB |", flush=True)
