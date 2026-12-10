"""Float64 expansions and the error-free (Ozaki-I) matrix product.

An expansion is a float64 array of shape (L, *shape) whose value is the exact sum over axis 0,
largest component first. A plain float64 matrix is an expansion with L = 1.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np


def two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def renorm(terms, L: int) -> np.ndarray:
    """Stack of float64 terms (m, ...) -> L-component expansion of the same sum (tail dropped)."""
    t = list(terms)
    out = []
    for _ in range(L):
        if not t:
            out.append(np.zeros_like(out[0]))
            continue
        # error-free bottom-up VecSum passes until the tail cannot move the leading term by more than ~m ulps:
        # two passes suffice under mild cancellation, but differences of nearly equal expansions peel off one
        # cancelled level per pass, and stopping early leaves a zero or garbage leading term
        for _ in range(len(t) + 1):
            s = t[-1]
            for i in range(len(t) - 2, -1, -1):
                s, t[i + 1] = two_sum(t[i], s)
            t[0] = s
            if len(t) < 2 or np.all(sum(np.abs(x) for x in t[1:]) <= len(t) * 2.0 ** -53 * np.abs(s)):
                break
        out.append(t[0])
        t = t[1:]
    return np.stack(out)


def _ratio(v) -> tuple[int, int]:
    """An exact number as integers (p, q), q > 0."""
    if isinstance(v, (int, np.integer)):
        return int(v), 1
    if isinstance(v, Fraction):
        return v.numerator, v.denominator
    if isinstance(v, str):
        v = Fraction(v)
        return v.numerator, v.denominator
    if hasattr(v, "_mpf_"):                         # mpmath mpf: (sign, mantissa, exponent, bitcount)
        sign, m, e, _ = v._mpf_
        if not m and v:
            raise ValueError(f"{v} is not a finite number")
        m, e = (-int(m) if sign else int(m)), int(e)
        return (m << e, 1) if e >= 0 else (m, 1 << -e)
    p, q = v.as_integer_ratio() if hasattr(v, "as_integer_ratio") else Fraction(v).as_integer_ratio()
    return int(p), int(q)                           # gmpy2 gives mpz


_MASK = (1 << 53) - 1
_bits = np.frompyfunc(int.bit_length, 1, 1)
_scaled = np.frompyfunc(lambda p, q, s: (p << s) // q if s >= 0 else p // (q << -s), 3, 1)


def asexpansion(x, L: int | None = None) -> np.ndarray:
    """Exact numbers -> expansion of shape (L, *x.shape).

    Accepts float and integer arrays and object arrays of Fraction, int, str, mpmath mpf or gmpy2 mpfr. Each value
    p/q is scaled to an integer m = floor(p 2^s / q) of 53 L bits and cut into 53-bit slices, all values
    at once (as bytes, so each slice is one vectorised read); values that are finite binary fractions stop as soon as they are exact. Others, like 1/3,
    keep L parts (default 64, about 3400 bits).
    """
    x = np.asarray(x)
    if (x.dtype.kind in "iu" and x.size and max(-int(x.min()), int(x.max())) > 2 ** 53) or \
            (x.dtype.kind == "f" and np.finfo(x.dtype).nmant > 52):
        x = x.astype(object)          # wider than float64 (int64 beyond 2^53, long double): peel exactly below
    if x.dtype != object:
        return np.asarray(x, dtype=np.float64)[None]
    if x.size == 0:
        return np.zeros((1, *x.shape))
    L = L or 64
    p, q = (np.array(v, dtype=object) for v in zip(*map(_ratio, x.flat)))
    sign = np.where(p < 0, -1.0, 1.0)
    p = np.abs(p)
    s = (53 * L - 1) - (_bits(p) - _bits(q)).astype(np.int64)  # p/q 2^s lies in [2^(53L-2), 2^(53L))
    m = _scaled(p, q, s)
    nbytes = (53 * L + 7) // 8 + 8                              # + 8: room to read a whole word at the top
    B = np.frombuffer(b"".join(v.to_bytes(nbytes, "little") for v in m), np.uint8).reshape(-1, nbytes)
    nz = np.flatnonzero(B.any(axis=0))
    kmin = 8 * nz[0] // 53 if nz.size else L - 1               # slices below this are zero everywhere: exact
    parts = []
    for k in range(L - 1, kmin - 1, -1):                       # slice k holds bits [53k, 53k + 53) of m
        b0, r = divmod(53 * k, 8)
        w = np.ascontiguousarray(B[:, b0:b0 + 8]).view("<u8")[:, 0]
        c = ((w >> np.uint64(r)) & np.uint64(_MASK)).astype(np.float64)    # < 2^53: exact
        parts.append(sign * np.ldexp(c, 53 * k - s))
    # m has 53L - 1 or 53L bits, so the top slice holds the leading 51-53 bits and the rest never overlap it
    return np.stack(parts).reshape(len(parts), *x.shape)


def as_matrix(M) -> np.ndarray:
    """A matrix argument as raw parts: Expansion -> its parts; (n, m) float -> (1, n, m); (L, n, m) float kept;
    object arrays of exact numbers peeled."""
    if isinstance(M, Expansion):
        return M.parts
    M = np.asarray(M)
    if M.dtype == object:
        return asexpansion(M)
    M = M.astype(np.float64)
    return M[None] if M.ndim == 2 else M


def to_fraction(x: np.ndarray) -> np.ndarray:
    """Expansion parts -> object array of exact Fractions."""
    flat = x.reshape(x.shape[0], -1)
    out = np.array([sum((Fraction(float(c)) for c in flat[:, j]), Fraction(0)) for j in range(flat.shape[1])], dtype=object)
    return out.reshape(x.shape[1:])


def to_mpmath(x: np.ndarray) -> np.ndarray:
    """Expansion parts -> object array of mpmath mpf holding the exact value (not rounded to mp.prec)."""
    import mpmath
    out = np.empty(x.shape[1:], dtype=object)
    for i, f in np.ndenumerate(to_fraction(x)):
        num, den = f.numerator, f.denominator                  # den is a power of two
        with mpmath.workprec(max(53, num.bit_length())):
            out[i] = mpmath.mpf((num, 1 - den.bit_length()))
    return out


class Expansion:
    """An array of high-precision numbers, each the exact sum of float64 parts.

    `parts` has shape (L, *shape), largest part first. Index it like a NumPy array; convert with
    to_float (nearest float64), to_str, to_mpmath or to_fraction (both exact). np.asarray(x) gives
    the float64 values.
    """

    def __init__(self, parts):
        self.parts = np.asarray(parts, dtype=np.float64)

    @classmethod
    def from_exact(cls, values, parts: int | None = None) -> "Expansion":
        """From exact numbers (Fraction, int, str, mpmath mpf, gmpy2 mpfr, float). Values that are not finite
        binary fractions, like 1/3, are cut after `parts` float64 parts (53 bits each; default 64)."""
        return cls(asexpansion(values, parts))

    @property
    def shape(self):
        return self.parts.shape[1:]

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        return Expansion(self.parts[(slice(None),) + (key if isinstance(key, tuple) else (key,))])

    def to_float(self) -> np.ndarray:
        return renorm(self.parts, 1)[0]

    def to_fraction(self) -> np.ndarray:
        return to_fraction(self.parts)

    def to_mpmath(self) -> np.ndarray:
        return to_mpmath(self.parts)

    def to_str(self, digits: int = 30) -> np.ndarray:
        import mpmath
        return np.vectorize(lambda v: mpmath.nstr(v, digits), otypes=[object])(self.to_mpmath())

    def __array__(self, dtype=None, copy=None):
        a = self.to_float()
        return a if dtype is None else a.astype(dtype)

    def __float__(self):
        return float(self.to_float())

    def __repr__(self):
        import mpmath
        flat = self.parts.reshape(self.parts.shape[0], -1)
        digits = lambda i: mpmath.nstr(to_mpmath(flat[:, i:i + 1])[0], 20)     # only the entries NumPy shows
        body = np.array2string(np.arange(flat.shape[1]).reshape(self.shape), formatter={"int": digits},
                               threshold=20, edgeitems=3)
        return f"Expansion(shape={self.shape}, parts={self.parts.shape[0]})\n{body}"


_BLOCK_BYTES = 1 << 24        # ~16 MB per block of rows: bounds matmul's int64 and float64 work arrays


def _carry(D, beta):
    """Carry-normalise int64 digits (nd, ...) in place to balanced base 2^beta; D[0] absorbs the top carry."""
    for g in range(D.shape[0] - 1, 0, -1):
        c = (D[g] + (1 << (beta - 1))) >> beta
        D[g] -= c << beta
        D[g - 1] += c
    return D


def _digits(x, beta, nd):
    """Rows of expansion x (L, m, k) -> balanced int32 digits (nd, m, k), |digit| <= 2^(beta-1) + 1, and row
    exponents.

    Row i is scaled by 2^-e_i to |value| < 1/2 and represented as sum_s d[s] 2^(-beta(s+1)), truncated after
    nd digits. Each component is cut independently (r - rint(r) is exact), the digit sums are carried in
    int64, so no renormalisation is needed. Built in blocks of rows so the int64 sums stay small.
    """
    lead = np.abs(x[0]).max(axis=1, keepdims=True)
    e = np.frexp(np.where(lead > 0, lead, 1.0))[1] + 1        # |row| < 2^(e-1)
    m, k = x.shape[1:]
    out = np.empty((nd, m, k), dtype=np.int32)                # < 2^26: exact, half of int64
    step = 2.0 ** beta
    rows = max(1, _BLOCK_BYTES // (8 * nd * k))
    for i0 in range(0, m, rows):
        i1 = min(m, i0 + rows)
        D = np.zeros((nd, i1 - i0, k), dtype=np.int64)
        for c in x[:, i0:i1]:
            r = np.ldexp(c, -e[i0:i1])                         # exact, |r| < 1/2
            amax = np.abs(r).max()
            if amax == 0:
                continue
            s0 = max(0, int(-np.log2(amax) // beta) - 1)       # digits before s0 are zero everywhere
            r = np.ldexp(r, beta * s0)
            for s_ in range(s0, nd):
                r *= step
                d = np.rint(r)
                r -= d                                         # exact
                D[s_] += d.astype(np.int64)
                if not r.any():
                    break
        out[:, i0:i1] = _carry(D, beta)
    return out, e[:, 0]


def matmul(A, B, bits: int = 106, L: int | None = None) -> np.ndarray:
    """A @ B for expansions (or float64 matrices), to ~bits bits relative to (row max of A)(column max of B).

    Each operand row/column is cut into nd balanced digits of beta bits with k 2^(2 beta - 2) < 2^53, so every
    digit-pair GEMM is exact in float64; pairs below weight 2^-beta(nd+1) are skipped and the rest are
    summed exactly in int64 before one renormalisation. Returns an L-component expansion.
    """
    A, B = as_matrix(A), as_matrix(B)
    m, k = A.shape[1:]
    n = B.shape[2]
    beta = (54 - int(np.ceil(np.log2(max(k, 2))))) // 2
    nd = -(-bits // beta) + 1
    L = L or bits // 53 + 1
    Bd, eb = _digits(B.transpose(0, 2, 1), beta, nd)          # (nd, n, k) int32: the only full-size work array
    out = np.empty((L, m, n))
    rows = max(1, _BLOCK_BYTES // (8 * nd * max(k, n)))       # blocks of output rows bound everything else
    for i0 in range(0, m, rows):
        i1 = min(m, i0 + rows)
        out[:, i0:i1] = _matmul_rows(A[:, i0:i1], Bd, eb, beta, nd, L)
    return out


def _matmul_rows(A, Bd, eb, beta, nd, L):
    Ad, ea = _digits(A, beta, nd)
    m, k = Ad.shape[1:]
    n = Bd.shape[1]
    Af = Ad.reshape(nd * m, k).astype(np.float64)
    del Ad
    G = np.zeros((nd, m, n), dtype=np.int64)
    for t in range(nd):                                        # digit pairs s + t < nd, one batched GEMM per t
        ns = nd - t
        G[t:] += (Af[:ns * m] @ Bd[t].T.astype(np.float64)).reshape(ns, m, n).astype(np.int64)
    del Af
    _carry(G, beta)
    hi = (G[0] >> 26) << 26                                    # G[0] may exceed 2^53: split it exactly
    terms = [hi.astype(float), (G[0] - hi).astype(float)]
    for g in range(1, nd, 2):                                  # pack digit pairs: 2 beta + 1 <= 53 bits, exact
        P = G[g] << beta
        if g + 1 < nd:
            P += G[g + 1]
        terms.append(np.ldexp(P.astype(float), -beta * (g + 1)))
    del G
    scale = ea[:, None] + eb[None, :] - 2 * beta
    return renorm([np.ldexp(t, scale, out=t) for t in terms], L)
