# Speed at equal accuracy (2026-12-08)

Produced by `benchmarks/compare.py`; single-threaded throughout (Apple Accelerate BLAS limited to one thread;
mpmath 1.3 with the gmpy2 backend; python-flint 0.9). Target: 30 correct digits, measured normwise against an exact or
independent reference. mpmath and flint run at 106 + log2 κ + 32 bits, doubling up to 4× until they meet the
target; the time and precision shown are those of the first run that does. Input construction is not timed.
Absolute times in this run are ~1.5× those of an earlier run on a quieter machine; compare within a row.

- "flint, approx" uses `algorithm="approx"` (no error bounds), the like-for-like comparison with eighx, which
  returns no bounds either. "flint, rigorous" is flint's default, which returns guaranteed enclosures: a
  different product, slower and needing more precision to isolate eigenvalues.
- python-flint has no generalised, symmetric or Cholesky routine, so pencils go through B⁻¹A (LU) and its
  nonsymmetric `eig`. On SuiteSparse 03 the rigorous `eig` cannot enclose the 40-fold zero eigenvalue (with or
  without `multiple=True`; `nonstop=True` returns unbounded balls).
- "not run": n above the cap for that package (mpmath 150, flint 450). "exact": the exact rational solution.

| problem | n | κ | reference | LAPACK (float64) | eighx (106 bits) | mpmath | flint, approx (no bounds) | flint, rigorous | flint exact rational |
|---|---|---|---|---|---|---|---|---|---|
| random symmetric | 100 | — | ref: flint, 600 bits | 0.000 s, 14.4 digits | 0.04 s, 47.7 digits | 1.93 s (138 bits) | 0.34 s (138 bits) | 0.68 s (138 bits) | — |
| random symmetric | 300 | — | ref: flint, 600 bits | 0.004 s, 14.3 digits | 0.46 s, 48.4 digits | not run | 8.67 s (138 bits) | 17.32 s (138 bits) | — |
| Toeplitz tridiag(−1, 2, −1) | 1000 | — | exact | 0.086 s, 15.0 digits | 8.90 s, 48.5 digits | not run | not run | not run | — |
| Hilbert matrix (graded spectrum) | 30 | — | ref: flint, 600 bits | 0.000 s, 16.3 digits | 0.03 s, 36.2 digits | 0.07 s (138 bits) | 0.01 s (138 bits) | 0.12 s (276 bits) | — |
| Gauss–Legendre moment pencil | 40 | 1e59 | exact | fails (LinAlgError) | 0.10 s, 51.6 digits | 0.46 s (333 bits) | 0.10 s (333 bits) | 0.98 s (666 bits) | — |
| Gauss–Legendre moment pencil | 80 | 1e120 | exact | fails (LinAlgError) | 0.59 s, 55.2 digits | 3.08 s (537 bits) | 1.01 s (537 bits) | 17.64 s (2148 bits) | — |
| Gauss–Laguerre moment pencil | 80 | 1e75 | exact | fails (LinAlgError) | 0.28 s, 51.8 digits | 3.12 s (776 bits) | 1.88 s (776 bits) | 4.32 s (776 bits) | — |
| exact pencil, κ(B) = 1e90 | 64 | 1e91 | exact | fails (LinAlgError) | 0.20 s, 56.8 digits | 1.62 s (440 bits) | 0.42 s (440 bits) | 7.73 s (1760 bits) | — |
| exact pencil, κ(B) = 1e90 | 256 | 1e91 | exact | fails (LinAlgError) | 3.87 s, 53.5 digits | not run | 21.47 s (440 bits) | 121.32 s (880 bits) | — |
| SuiteSparse BCSSTK/M03 | 112 | 1e6 | ref: eighx, 250 bits | 0.001 s, 12.2 digits | 0.15 s, 41.3 digits | 6.18 s (158 bits) | 0.33 s (158 bits) | short of target (0 digits at 632 bits) | — |
| SuiteSparse BCSSTK/M06 | 420 | 1e5 | ref: eighx, 250 bits | 0.013 s, 14.1 digits | 2.41 s, 48.6 digits | not run | 23.25 s (153 bits) | 48.69 s (153 bits) | — |
| Hilbert system | 40 | 1e59 | exact | fails (LinAlgError) | 0.06 s, 50.7 digits | 0.03 s (333 bits) | 0.00 s (333 bits) | 0.01 s (333 bits) | 0.18 s, exact |
| Hilbert system | 100 | 1e150 | exact | fails (LinAlgError) | 0.87 s, 52.0 digits | 0.33 s (637 bits) | 0.04 s (637 bits) | 0.12 s (637 bits) | 2.05 s, exact |
| SPD system, κ = 1e90 | 256 | 1e91 | exact | fails (LinAlgError) | 2.44 s, 56.9 digits | not run | 0.29 s (440 bits) | 0.96 s (440 bits) | 0.11 s, exact |
