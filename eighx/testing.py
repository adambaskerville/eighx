"""Test pencils A x = lam B x with exact entries, kappa(B) far beyond 1/u, and independently known eigenvalues."""
from fractions import Fraction
from math import factorial

import numpy as np

from .core import Expansion


def exact_pencil(n, span, seed=0):
    """A x = lam B x with exactly known eigenvalues and kappa(B) = 2^(2 span); n a power of two.

    The Ozaki-Terao (Special Matrices 2025) construction with Q Hadamard, E = diag(2^p):
    B = Q E^2 Q, M = Q E Q, A = M diag(v) M, eigenvalues n v. Built exactly (integers, fast Walsh-Hadamard
    transforms) and peeled into float64 parts, so unlike the float64 original it is not capped at
    kappa(B) ~ 1e12. Returns (A, B, eigenvalues as sorted Fractions).
    """
    rng = np.random.default_rng(seed)
    p = -np.round(np.linspace(0, span, n)).astype(int)
    rng.shuffle(p)
    v = [Fraction(float(x)) for x in rng.uniform(-1, 1, n)]
    K = max(x.denominator for x in v).bit_length() - 1           # v = vi 2^-K, E = Ei 2^-span
    Ei = np.array([1 << int(k + span) for k in p], dtype=object)
    vi = np.array([int(x * (1 << K)) for x in v], dtype=object)
    P = _qdq(vi)                                                  # Q diag(v) Q
    A = _qmq(Ei[:, None] * P * Ei[None, :])                       # Q E (Q diag(v) Q) E Q = M diag(v) M
    B = _qdq(Ei * Ei)
    return _parts(A, 2 * span + K), _parts(B, 2 * span), sorted(n * np.array(v, dtype=object))


def exact_standard(n, seed=0):
    """Dense symmetric A = Q diag(v) Q^T / n with Q Hadamard: exactly known eigenvalues v; n a power of two.
    Returns (A, eigenvalues as sorted Fractions)."""
    rng = np.random.default_rng(seed)
    v = [Fraction(float(x)) for x in rng.uniform(-1, 1, n)]
    K = max(x.denominator for x in v).bit_length() - 1
    vi = np.array([int(x * (1 << K)) for x in v], dtype=object)
    return _parts(_qdq(vi), K + n.bit_length() - 1), sorted(v)


def _fwht(X):
    """Q X for Sylvester-Hadamard Q, along axis 0 (exact on integer object arrays)."""
    n = X.shape[0]
    h = 1
    while h < n:
        Y = X.reshape(n // (2 * h), 2, h, -1)
        X = np.concatenate([Y[:, 0] + Y[:, 1], Y[:, 0] - Y[:, 1]], axis=1).reshape(X.shape)
        h *= 2
    return X


def _qmq(M):
    return _fwht(_fwht(M).T).T


def _qdq(d):
    D = np.zeros((len(d), len(d)), dtype=object)
    D[np.arange(len(d)), np.arange(len(d))] = d
    return _qmq(D)


def _parts(M, e):
    """Integer object matrix M times 2^-e as an Expansion (float64 parts until exact)."""
    to_float = np.vectorize(float, otypes=[np.float64])
    to_int = np.vectorize(int, otypes=[object])
    parts = []
    while True:
        c = to_float(M)                                           # int -> float rounds correctly
        parts.append(np.ldexp(c, -e))
        M = M - to_int(c)
        if not M.any():
            return Expansion(np.stack(parts))


def _moment(kind, k):
    if kind == "legendre":                      # dx on [0, 1]
        return Fraction(1, k + 1)
    if kind == "laguerre":                      # e^-x dx on [0, inf)
        return Fraction(factorial(k))
    if kind == "hermite":                       # e^-x^2 dx / sqrt(pi) on R
        return Fraction(0) if k % 2 else Fraction(factorial(k), 4 ** (k // 2) * factorial(k // 2))
    raise ValueError(kind)


def gauss_pencil(kind, n, L=16, prec=400):
    """Gauss quadrature from moments: H1 c = lam H c with Hankel H = [m_(i+j)], H1 = [m_(i+j+1)].

    (x - lam) p(x) orthogonal to all polynomials of degree < n forces lam to be a root of the degree-n
    orthogonal polynomial, so the eigenvalues are exactly the n Gauss nodes. The moment matrices are
    exponentially (Hilbert, for legendre) or faster (laguerre, hermite) ill-conditioned.
    Returns (H1, H, nodes): Expansions with at most L float64 parts, and nodes as sorted mpmath numbers at
    `prec` bits found by Newton on the orthogonal polynomial from NumPy's float64 nodes.
    """
    import mpmath
    m = [_moment(kind, k) for k in range(2 * n)]
    H = np.array([[m[i + j] for j in range(n)] for i in range(n)], dtype=object)
    H1 = np.array([[m[i + j + 1] for j in range(n)] for i in range(n)], dtype=object)
    leg, lag, her = np.polynomial.legendre, np.polynomial.laguerre, np.polynomial.hermite
    with mpmath.workprec(prec):
        f, x0 = {"legendre": (lambda x: mpmath.legendre(n, 2 * x - 1), (leg.leggauss(n)[0] + 1) / 2),
                 "laguerre": (lambda x: mpmath.laguerre(n, 0, x), lag.laggauss(n)[0]),
                 "hermite": (lambda x: mpmath.hermite(n, x), her.hermgauss(n)[0])}[kind]
        nodes = sorted(mpmath.findroot(f, mpmath.mpf(float(x)), verify=False) for x in x0)   # |f| ~ 1e100: no abs. tol
    assert all(a < b for a, b in zip(nodes, nodes[1:])), "Newton converged to a repeated root"
    return Expansion.from_exact(H1, L), Expansion.from_exact(H, L), nodes
