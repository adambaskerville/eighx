# eighx

Symmetric eigenproblems and positive definite linear systems that are too ill-conditioned for double precision, solved to the accuracy you ask for, using nothing but float64 matrix products.

```python
import eighx

lam, X = eighx.eigh(A, B, bits=200)   # A x = λ B x, B positive definite of any condition number
x = eighx.solve(A, b, bits=200)       # A symmetric positive definite of any condition number
print(lam.to_str(40))                 # eigenvalues as 40-digit strings
```

I designed eighx for one main purpose: the entries of your matrices are known beyond 16 digits (they are exact rationals, integers, closed-form integrals or high-precision numbers), but the condition number is far beyond 1e16, so LAPACK either refuses or returns noise. This is common with Gram, overlap and moment matrices of nearly dependent bases: Hylleraas and explicitly correlated bases in quantum mechanics, Hankel moment matrices for Gauss quadrature, monomial bases in Rayleigh–Ritz methods, and flat-limit kernel matrices.

The primary motivation came from my time as a PhD student where I spent a lot of time programming and calculating high precision quantum mechanical calculations where the Hamiltonian and Overlap matrix elements are often known exactly but their condition numbers are utterly horrendous.

The library is pure Python on NumPy, SciPy and mpmath, with no compiled code; the name is NumPy's `eigh`, extended: the same call, for the matrices it cannot handle.

![(a) correct digits against the condition number of B: LAPACK falls from 14 digits to 3 at 1e15 and fails beyond 1e16; eighx stays above the requested 32 digits up to 1e270. (b) time to 30 correct digits at kappa(B) = 1e90: n = 256, eighx 2.7 s, python-flint 14 s, mpmath 56 s; n = 1024, eighx 99 s, python-flint 865 s, mpmath 4331 s.](benchmarks/benchmarks.png)

## Install

```
pip install eighx
```

or from source, with the tests: `git clone <this repository> && cd eighx && pip install ".[test]"`.

Python 3.10 or later, NumPy >= 1.24, SciPy >= 1.10.

## Example: Gauss–Legendre nodes from moments

The nodes of an n-point Gauss rule are the eigenvalues of H₁c = xHc, where H = [m_{i+j}] and H₁ = [m_{i+j+1}] are Hankel matrices of the weight's moments. The moments alone determine the rule, but H is so ill-conditioned (about 1e59 at n = 40) that the route is hopeless in double precision.

```python
from fractions import Fraction
import numpy as np
import scipy.linalg
import eighx

n = 40
m = [Fraction(2, k + 1) if k % 2 == 0 else Fraction(0) for k in range(2 * n)]   # moments of 1 on [-1, 1]
H = np.array([[m[i + j] for j in range(n)] for i in range(n)], dtype=object)
H1 = np.array([[m[i + j + 1] for j in range(n)] for i in range(n)], dtype=object)

scipy.linalg.eigh(H1.astype(float), H.astype(float))
# LinAlgError: The leading minor of order 26 of B is not positive definite. ...

x, c = eighx.eigh(H1, H, bits=200)               # 0.1 s
print(x[-1].to_str(50))
# 0.99823770971055920034962270242058649233577038159505   (all 50 digits correct)
```

## What is in it

| | |
|---|---|
| `eigh(A, B=None, bits=106, maxit=30, strict=True)` | All eigenpairs of a symmetric A, or of the pencil (A, B) with B symmetric positive definite of any condition number. Eigenvalues ascending; eigenvectors with XᵀBX = I. |
| `solve(A, b, bits=106, maxit=30, strict=True)` | Ax = b for A symmetric positive definite of any condition number; b a vector or a matrix of right-hand sides. |
| `matmul(A, B, bits=106)` | A matrix product to the requested accuracy. |
| `whiten(B, bits=106)` | W with WᵀBW ≈ I for a positive definite B of any condition, and an estimate of log₂κ(B). |
| `Expansion` | The result type: an array of high-precision numbers. Index it like a NumPy array; convert with `to_float()`, `to_str(digits)`, `to_mpmath()` or `to_fraction()` (the last two exact). |
| `ConvergenceError` | Raised when refinement does not reach the requested accuracy. |
| `eighx.testing` | Test problems with exactly known answers: `exact_pencil` (κ(B) up to 1e300 and beyond), `exact_standard`, `gauss_pencil`. |

**Inputs** are float64 arrays, which are taken as exact, or object arrays of `Fraction`, `int`, decimal strings, mpmath `mpf` or gmpy2 `mpfr`, or an `Expansion`. Matrices must be real and exactly symmetric; eighx checks this, and checks for NaN, shapes and positive definiteness, raising a `ValueError` that says what is wrong. Values that are not binary fractions, like 1/3, are kept to about 3400 bits (64 float64 parts) by default. For large matrices, `eighx.Expansion.from_exact(M, parts=12)` keeps about 640 bits and uses a fifth of the memory; keep log₂κ + `bits` + 64 bits or so.

## What it does and does not do

- **Accuracy is normwise.** Eigenvalue errors are about 2^-bits · max|λ|, and solution errors about 2^-bits · max|x|. A small eigenvalue in a widely spread spectrum has fewer correct digits than the largest one; if it matters, ask for more bits.
- **Inputs are taken as exact.** A float64 matrix that carries rounding or measurement error is solved exactly as given. eighx cannot recover information the input does not contain.
- **Repeated eigenvalues.** Eigenvalues that agree to the requested accuracy are returned correctly;
  their eigenvectors are an orthonormal basis of the invariant subspace, not a particular choice within it.
- **No error bounds.** Results are computed, not verified. For guaranteed enclosures use [python-flint](https://github.com/flintlib/python-flint) (Arb), at a higher cost.


## How it works

* A high-precision number is held as an unevaluated sum of float64 values, and a matrix as a stack of float64 matrices. 
* Products use the Ozaki scheme [1]: each factor is cut into integer slices small enough that slice products are exact in float64, so every product is an ordinary `float64 @ float64` call to the BLAS NumPy already uses. 
* The pencil is scaled exactly by powers of two and whitened by an iterated, shifted Cholesky factorisation [2], which works however ill-conditioned B is. 
* Eigenpairs are then refined by Newton-type steps [3, 4], roughly doubling the correct bits per step, with the working precision chosen from the target and log₂κ(B). 
* Eigenvalues too close to separate at the working precision are handled as a cluster and solved recursively at their own scale. 
* Linear systems use the same whitening as a preconditioner for iterative refinement.

None of these ingredients are necessarily new; but eighx puts them together so that they work when κ(B) is far beyond 1e16, where no float64 starting point exists, with the precision chosen automatically which I think is very important.

## Performance

Single-threaded, Apple M-series laptop. Every package had to reach 30 correct digits (normwise, against exact or independent references), so this compares time, not accuracy. mpmath and flint ran at 106 + log₂κ + 32 bits, doubled until they met the target. "flint, approx" is python-flint's non-rigorous mode, the like-for-like comparison; flint has no generalised or symmetric eigensolver, so pencils went through B⁻¹A. Full tables and scripts are in [`benchmarks/`](benchmarks/). Times for the same problem vary by up to about 30% between runs, so the figure above and this table (separate runs) differ slightly.

| problem | n | κ | LAPACK | eighx | mpmath | flint, approx | flint, rigorous |
|---|---|---|---|---|---|---|---|
| Hilbert matrix (graded spectrum) | 30 | — | 16 digits | 0.03 s | 0.07 s | 0.01 s | 0.12 s |
| Gauss–Legendre moment pencil | 40 | 1e59 | fails | 0.10 s | 0.46 s | 0.10 s | 0.98 s |
| exact pencil | 64 | 1e91 | fails | 0.20 s | 1.6 s | 0.42 s | 7.7 s |
| random symmetric | 100 | — | 14 digits | 0.04 s | 1.9 s | 0.34 s | 0.68 s |
| Gauss–Legendre moment pencil | 80 | 1e120 | fails | 0.59 s | 3.1 s | 1.0 s | 18 s |
| exact pencil | 256 | 1e91 | fails | 3.9 s | — | 21 s | 121 s |
| SuiteSparse BCSSTK/M06 | 420 | 1e5 | 14 digits | 2.4 s | — | 23 s | 49 s |
| exact pencil | 1024 | 1e90 | fails | 116 s | — | 1350 s | — |
| Hilbert system (solve) | 100 | 1e150 | fails | 0.87 s | 0.33 s | 0.04 s | 0.12 s |

In short: for eigenproblems eighx is about as fast as flint's non-rigorous mode at small n, and from n ≈ 250 it is 5–12× faster on the pencils and 30–60× on standard problems (see [`benchmarks/large_results.md`](benchmarks/large_results.md)), because its work is float64 BLAS rather than multiprecision arithmetic. **For linear systems flint is faster**, and its exact rational solver faster still when the entries are rationals; eighx's `solve` is correct and shares the same inputs, but is not a reason on its own to choose it.

At n = 1024 the κ = 1e90 pencil takes 100–120 s and about 0.7 GB of working memory; at n = 2048, 11 minutes and 2.7 GB. Cost grows as n³ and roughly as the square of the precision.

## Tests

```
pip install ".[test]"
pytest tests
```

Every test checks against an answer obtained independently: exact eigenvalues by construction, closed forms (Toeplitz eigenvalues and eigenvectors), Gauss nodes and weights, exact rational solutions, or python-flint at 600 bits. The `examples/` folder has a Rayleigh–Ritz calculation in a monomial basis (κ ≈ 1e90) and the helium atom in a raw Hylleraas basis.

## References

1. K. Ozaki, T. Ogita, S. Oishi and S. M. Rump, Error-free transformations of matrix multiplication by
   using fast routines of matrix multiplication and its applications, *Numer. Algorithms* 59, 95–118 (2012).
2. T. Ogita and S. Oishi, Accurate and robust inverse Cholesky factorization, *Nonlinear Theory and Its
   Applications, IEICE* 3, 103–111 (2012).
3. T. Ogita and K. Aishima, Iterative refinement for symmetric eigenvalue decomposition, *Japan J.
   Indust. Appl. Math.* 35, 1007–1035 (2018).
4. Y. Uchino, K. Ozaki and T. Ogita, Acceleration of iterative refinement for symmetric eigenvalue
   decomposition, *IPSJ Trans. Advanced Computing Systems* 15(1), 1–12 (2022).
5. K. Ozaki and T. Terao, *Special Matrices* 13, 20250038 (2025), whose exact test pencils
   `eighx.testing.exact_pencil` extends to arbitrary condition numbers.

## Licence

MIT.
