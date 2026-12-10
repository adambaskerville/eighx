"""Symmetric and symmetric-definite eigenproblems to high precision: float64 LAPACK + Ozaki products.

B may be ill-conditioned far beyond 1/u: an iterated shifted Cholesky (Ogita & Oishi 2012) gives W with
W^T B W ~ I, the float64 eigenvectors of W^T A W give a start, and Ogita-Aishima refinement on the pencil
(RefSyGv, Uchino, Ozaki & Ogita 2022) takes it to the requested precision.
"""
from __future__ import annotations

import warnings

import mpmath
import numpy as np
from scipy.linalg import LinAlgError, cholesky, solve_triangular
from scipy.sparse.csgraph import connected_components

from .core import Expansion, as_matrix, asexpansion, renorm
from .core import matmul as _mm

_U = 2.0 ** -53


class ConvergenceError(RuntimeError):
    """Refinement did not reach the requested accuracy."""


def _fail(msg, strict):
    if strict:
        raise ConvergenceError(msg)
    warnings.warn(msg, stacklevel=3)


def _arg(M, name, ndim=2):
    """A public argument as raw parts (L, ...), with the checks a user deserves: real, finite, the right shape.
    float64 values are taken as exact; object arrays may hold Fraction, int, str, mpmath or gmpy2 numbers."""
    if isinstance(M, Expansion):
        P = M.parts
        if P.ndim != ndim + 1:
            raise ValueError(f"{name} must have {ndim} dimension(s), got shape {M.shape}")
    else:
        M = np.asarray(M)
        if np.iscomplexobj(M) or (M.dtype == object and any(isinstance(x, (complex, mpmath.mpc)) for x in M.flat)):
            raise TypeError(f"{name} is complex; eighx handles real matrices only")
        if M.dtype.kind not in "biuf" and M.dtype != object:
            raise TypeError(f"{name} has dtype {M.dtype}; pass real numbers")
        if M.ndim != ndim:
            raise ValueError(f"{name} must have {ndim} dimension(s), got shape {M.shape}")
        try:
            P = asexpansion(M)
        except (ValueError, TypeError, OverflowError, ArithmeticError) as e:
            raise ValueError(f"{name} contains a value that is not a finite real number ({e})") from None
    if 0 in P.shape[1:]:
        raise ValueError(f"{name} is empty")
    if not np.isfinite(P).all():
        raise ValueError(f"{name} contains NaN or infinity (or a value beyond the float64 range)")
    return P


def _symmetric(P, name):
    if P.shape[1] != P.shape[2]:
        raise ValueError(f"{name} must be square, got shape {P.shape[1:]}")
    d = renorm([*P, *(-P.transpose(0, 2, 1))], 1)[0]          # exact leading part of M - M^T
    if d.any():
        raise ValueError(f"{name} is not symmetric (max |{name} - {name}^T| = {np.abs(d).max():.1e}). eighx takes "
                         f"the entries as exact, so symmetrise it first if the asymmetry is rounding, e.g. "
                         f"({name} + {name}.T) / 2")
    return P


def _positive_int(v, name):
    if not float(v).is_integer() or v < 1:
        raise ValueError(f"{name} must be a positive integer, got {v!r}")
    return int(v)


def _t(X):
    return X.transpose(0, 2, 1)                      # a view: _mm cuts it into fresh digit arrays anyway


def _norm(M):
    """Frobenius norm, taken on a power-of-two scaled copy: NumPy squares the entries as they are, which overflows
    beyond ~1e154."""
    e = np.frexp(np.abs(M).max())[1]
    return np.ldexp(np.linalg.norm(np.ldexp(M, -e)), e)


def _log2_kappa(B0, W0):
    """~log2 kappa(B) from ||B|| ||W||^2 (Frobenius: a cheap upper estimate, only used to pick precision)."""
    return int(np.ceil(np.log2(_norm(B0)) + 2 * np.log2(_norm(W0)))) + 1


def _singular(name, kbits):
    return ValueError(f"{name} is singular, or too ill-conditioned for float64 expansions (kappa({name}) > 2^{kbits})")


def _whiten(B, bits: int = 106, maxit: int = 100, name: str = "B"):
    """W (expansion) with W^T B W = I to ~float64 accuracy, for symmetric positive definite B of any condition.

    Returns (W, kbits), kbits ~ log2 kappa(B). Products run at bits + kbits so that `bits` survive the
    cancellation in W^T B W. B is first scaled by powers of two (exact) to unit-order diagonal.
    """
    B = as_matrix(B)
    n = B.shape[-1]
    d = np.diag(B[0])
    if not (d > 0).all():
        raise ValueError(f"{name} is not positive definite (a diagonal entry is <= 0)")
    s = np.ldexp(1.0, -np.round(np.log2(d) / 2).astype(int))
    Bs = B * s[None, :, None] * s[None, None, :]
    I = np.eye(n)
    W, kbits, prev = I[None], 0, np.inf
    for _ in range(maxit):
        gb = bits + kbits + 32
        with np.errstate(over="ignore", invalid="ignore"):            # W ~ sqrt(kappa) may outgrow float64
            D = renorm(np.concatenate([_mm(_t(W), _mm(Bs, W, gb), gb), -I[None]]), 1)[0]   # W^T Bs W - I
        off = np.abs(D).max()
        if not np.isfinite(off):
            raise _singular(name, kbits)
        if off < 64 * n * _U or (off < 1e-8 and off > prev / 4):      # float64 level reached, or stagnating
            return W * s[None, :, None], kbits
        prev = off
        C = I + D
        try:
            R = cholesky(C) if off < 0.5 else None
        except LinAlgError:
            R = None
        if R is None:                                                 # still ill-conditioned: shift (Ogita-Oishi)
            try:
                R = cholesky(C + 4 * n * _U * np.abs(np.diag(C)).max() * I)
            except LinAlgError:
                raise ValueError(f"{name} is not positive definite (Cholesky fails even with a shift)") from None
        with np.errstate(over="ignore", invalid="ignore"):
            W = _mm(W, solve_triangular(R, I)[None], gb)
        if not np.isfinite(W[0]).all():
            raise _singular(name, kbits)
        kbits = max(kbits, _log2_kappa(Bs[0], W[0]))
    raise ConvergenceError(f"whiten did not converge in {maxit} iterations (||W^T B W - I|| = {off:.1e})")


def _rotate_clusters(X, S, R, lam, close, floor, gb, L, bits, maxit, strict) -> bool:
    """Split each cluster in place (in the spirit of Ogita & Aishima 2019): diagonalise its shifted block
    T = X_c^T (A - mu B) X_c = S_cc - mu (I - R_cc), formed as an expansion, and rotate X_c by its eigenvectors.

    The block is solved by _eigh itself. Its eigenvalues are far smaller than max|lam|, so the same absolute
    floor needs fewer bits, and the recursion resolves gaps the outer level cannot (graded spectra recurse
    again); its eigenvectors come back orthogonal to high precision, so the rotation keeps X B-orthonormal.
    The shift mu must be a high-precision eigenvalue and the subtraction exact: a float64 shift leaves a
    ~u|mu| diagonal that swamps the splitting. Blocks diagonal to within the floor are left alone."""
    _, labels = connected_components(close, directed=False)
    rotated = False
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        if idx.size < 2:
            continue
        m = idx.size
        mu = lam[:, idx[0]]                                   # expansion
        T = renorm(np.concatenate([S[:, idx[:, None], idx], -mu[:, None, None] * np.eye(m)[None],
                                   (mu[0] * R[np.ix_(idx, idx)])[None]]), L)
        T = renorm(np.concatenate([T, _t(T)]), L) / 2
        tmax = np.abs(T[0]).max()
        if np.abs(T[0] - np.diag(np.diag(T[0]))).max() <= floor:
            continue
        inner = max(53, bits - int(np.log2(floor * 2.0 ** bits / tmax)))     # same absolute floor
        V = _eigh(T, None, inner, maxit, strict)[1]
        X[:, :, idx] = _mm(X[:, :, idx], V, gb, L)
        rotated = True
    return rotated


def eigh(A, B=None, bits: int = 106, maxit: int = 30, strict: bool = True):
    """Eigenpairs of A x = lam B x (B = I if None) to ~bits bits; ascending, with X^T B X = I.

    A symmetric, B symmetric positive definite of any condition number. Matrices may be float64 arrays
    (taken as exact), Expansions, or object arrays of exact numbers (Fraction, int, str, mpmath, gmpy2).
    Returns (lam, X) as Expansions of shapes (n,) and (n, n). If refinement stalls or runs out of
    iterations, raises ConvergenceError; with strict=False it warns and returns the best result instead.

    Accuracy is normwise: eigenvalue errors are ~2^-bits max|lam|, so small eigenvalues of a widely spread
    spectrum carry fewer correct digits. Eigenvalues closer than that are a cluster: their eigenvalues are
    returned, but their eigenvectors are only some B-orthonormal basis of the cluster's invariant subspace.
    """
    A = _symmetric(_arg(A, "A"), "A")
    if B is not None:
        B = _symmetric(_arg(B, "B"), "B")
        if B.shape[1:] != A.shape[1:]:
            raise ValueError(f"A and B must have the same shape, got {A.shape[1:]} and {B.shape[1:]}")
    lam, X = _eigh(A, B, _positive_int(bits, "bits"), _positive_int(maxit, "maxit"), strict)
    return Expansion(lam), Expansion(X)


def _eigh(A, B, bits, maxit, strict):
    """eigh on raw parts; returns raw (lam, X)."""
    n = A.shape[-1]
    I = np.eye(n)
    s = np.ones(n)
    if B is None:
        kbits = 0
        X = np.linalg.eigh(A[0])[1][None]
    else:
        # Equilibrate the pencil (exact powers of two, eigenvalues unchanged) and refine in that frame:
        # Ozaki-I bounds each product by max|row| max|column|, so a pencil graded along the inner dimension
        # (moment matrices span factorials) would lose everything to that bound.
        s = _equilibrate(B)
        A = A * s[None, :, None] * s[None, None, :]
        B = B * s[None, :, None] * s[None, None, :]
        W, kbits = _whiten(B, bits)
        gb = bits + kbits + 32
        T = renorm(_mm(_t(W), _mm(A, W, gb), gb), 1)[0]
        X = _mm(W, np.linalg.eigh((T + T.T) / 2)[1][None], gb)
        del W                                       # L planes no longer needed
    gb = bits + kbits + 32                                  # ponytail: fixed precision; per-iteration schedule is C3
    L = gb // 53 + 1
    prev, last_rot = np.inf, 0
    for it in range(maxit):
        Xt = _t(X)
        BX = X if B is None else _mm(B, X, gb)
        R = renorm(np.concatenate([I[None], -_mm(Xt, BX, gb)]), 1)[0]             # I - X^T B X
        del BX
        S = _mm(Xt, _mm(A, X, gb), gb)                                           # X^T A X
        r, sd = np.diag(R), S[:, np.arange(n), np.arange(n)]
        lam = renorm(np.concatenate([sd, (sd[0] * r)[None], (sd[0] * r * r)[None]]), L)   # s_ii / (1 - r_ii)
        lf = lam[0]
        # Ogita-Aishima use ||A|| here; with ill-conditioned B, ||A|| can dwarf the spectrum, and the B-metric
        # norm of A, max|lam|, is the right scale.
        # Clusters: pairs within omega, pairs that agree to the requested accuracy (floor), and pairs whose
        # correction would be too large to be a Newton step (tau below). Inside a cluster only orthonormality is
        # refined (R/2); _rotate_clusters then splits clusters that are resolvable at the target precision.
        lmax = np.abs(lf).max()
        floor = 2.0 ** -bits * lmax
        omega = max(2 * (_norm(S[0] - np.diag(lf)) + lmax * np.linalg.norm(R)), floor)
        # gaps from the high-precision eigenvalues: float64 ones are off by an ulp when eigenvalues agree to
        # more than 16 digits, which ruins F / gap. Two components give relative accuracy ~u + u^2 lmax/|gap|;
        # pairs closer than 2^-40 lmax get the exact difference (a full (L, n, n) difference costs 2L planes)
        gap = (lam[0][None, :] - lam[0][:, None]) + (lam[1][None, :] - lam[1][:, None])
        i, j = np.nonzero(np.abs(gap) < 2.0 ** -40 * lmax)
        gap[i, j] = renorm(np.concatenate([lam[:, j], -lam[:, i]]), 1)[0]
        F = S[0] + lf[None, :] * R
        # a resolved pair's correction is of the order of the current error eps; one above sqrt(eps) is not a
        # valid first-order (Newton) step, so the pair is unresolved
        tau = min(1e-2, np.sqrt(max(omega / lmax, np.abs(R).max())))
        # F is accurate to ~2^-(bits + 32) lmax (gb carries the kbits lost to B), so F / gap meets the target only
        # for gaps above ~2^-28 lmax: closer pairs are left to _rotate_clusters, whose recursion resolves them
        resolv = 2.0 ** (bits + kbits + 4 - gb) * lmax
        close = (np.abs(gap) <= max(omega, resolv)) | (np.abs(F) > tau * np.abs(gap))
        close |= close.T                    # F is not symmetric: a half-clustered pair gets corrected twice
        E = np.where(close, R / 2, F / np.where(close, 1.0, gap))
        X = renorm([*X, *_mm(X, E[None], gb)], L)          # a list: no 2L-plane concatenated copy
        # The cluster block holds mu R with R rounded to float64, accurate only to u |R| |mu|: split clusters
        # only once X is B-orthonormal enough for that to sit below the target floor. A float64 rotation
        # breaks orthonormality to ~u again; the R/2 steps restore it quadratically in between.
        rotated = np.abs(R).max() * _U * lmax <= floor and _rotate_clusters(X, S, R, lam, close, floor, gb, L, bits, maxit, strict)
        err = np.abs(E).max()
        if rotated:
            last_rot = it
        if err < 2.0 ** -bits and not rotated:
            break
        if it - last_rot > 3 and err > prev / 2:        # a rotation resets |E| to ~u: judge only after it
            _fail(f"eigh: refinement stagnated at |E| = {err:.1e} (target 2^-{bits})", strict)
            break
        prev = err
    else:
        _fail(f"eigh: no convergence in {maxit} iterations (|E| = {err:.1e})", strict)
    order = np.lexsort(lam[::-1])                   # by the whole expansion: lam[0] ties for near-degenerate pairs
    return lam[:, order], X[:, :, order] * s[None, :, None]


def _equilibrate(B, name="B"):
    """Powers of two s with s_i^2 B_ii ~ 1 (exact scaling)."""
    d = np.diag(B[0])
    if not (d > 0).all():
        raise ValueError(f"{name} is not positive definite (a diagonal entry is <= 0)")
    return np.ldexp(1.0, -np.round(np.log2(d) / 2).astype(int))


def solve(A, b, bits: int = 106, maxit: int = 30, strict: bool = True):
    """x with A x = b to ~bits bits (normwise: |x - x_true| <~ 2^-bits max|x|), A symmetric positive definite of
    any condition number. b may be a vector or a matrix of right-hand sides; inputs as for eigh.

    W with W^T A W ~ I (iterated shifted Cholesky) gives A^-1 ~ W W^T to float64 level; iterative refinement
    with residuals formed at bits + log2 kappa(A) gains ~13 digits per step. Returns an Expansion.
    """
    A = _symmetric(_arg(A, "A"), "A")
    bits, maxit = _positive_int(bits, "bits"), _positive_int(maxit, "maxit")
    vector = np.ndim(b.parts if isinstance(b, Expansion) else np.asarray(b)) - isinstance(b, Expansion) == 1
    bp = _arg(b, "b", 1 if vector else 2)
    if vector:
        bp = bp[..., None]
    if bp.shape[1] != A.shape[1]:
        raise ValueError(f"b has {bp.shape[1]} rows but A is {A.shape[1]} x {A.shape[1]}")
    s = _equilibrate(A, "A")                                 # A x = b  <=>  (SAS)(S^-1 x) = S b
    As = A * s[None, :, None] * s[None, None, :]
    W, kbits = _whiten(As, bits, name="A")
    gb = bits + kbits + 32                              # residuals lose log2 kappa bits to cancellation
    L = gb // 53 + 1
    bs = renorm(bp * s[None, :, None], L)
    Wt = _t(W)
    # Converge in whitened coordinates, t = W^T r: there each step contracts by ||W^T A W - I|| ~ 1e-16, while the
    # Euclidean correction is not monotone (after one step the error lies along W's huge, near-null directions).
    # |x error| / |x| <= kappa(W) |t| / |t_0| with kappa(W) ~ sqrt(kappa(A)), hence the tolerance.
    tol = 2.0 ** -(bits + kbits // 2 + 4)
    y, r, t0, prev = np.zeros((1,) + bs.shape[1:]), bs, None, np.inf
    for _ in range(maxit):
        t = _mm(Wt, r, gb)
        t0 = t0 or max(np.abs(t[0]).max(), np.finfo(float).tiny)
        err = np.abs(t[0]).max() / t0
        if err < tol:
            break
        if err > prev / 2:
            _fail(f"solve: refinement stagnated at {err:.1e} (target {tol:.1e})", strict)
            break
        prev = err
        y = renorm(np.concatenate([y, _mm(W, t, gb)]), L)      # y += A^-1 r ~ W W^T r
        r = renorm(np.concatenate([bs, -_mm(As, y, gb)]), L)
    else:
        _fail(f"solve: no convergence in {maxit} iterations ({err:.1e})", strict)
    x = Expansion(y * s[None, :, None])
    return x[:, 0] if vector else x


def whiten(B, bits: int = 106):
    """W with W^T B W = I to about float64 accuracy, for B symmetric positive definite of any condition number,
    and an estimate of log2 kappa(B). Returns (Expansion, int)."""
    W, kbits = _whiten(_symmetric(_arg(B, "B"), "B"), _positive_int(bits, "bits"))
    return Expansion(W), kbits


def matmul(A, B, bits: int = 106):
    """A @ B to about `bits` bits relative to (row max of A)(column max of B). Returns an Expansion."""
    A, B = _arg(A, "A"), _arg(B, "B")
    if A.shape[2] != B.shape[1]:
        raise ValueError(f"shapes {A.shape[1:]} and {B.shape[1:]} do not align")
    return Expansion(_mm(A, B, _positive_int(bits, "bits")))
