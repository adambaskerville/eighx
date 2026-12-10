"""Checks with exact or independent answers. Run: .venv/bin/python -I tests/test_eighx.py"""
import warnings
from fractions import Fraction

import mpmath
import numpy as np
import pytest
from scipy.linalg import hadamard

import eighx
from eighx.core import renorm
from eighx.testing import exact_pencil, exact_standard, gauss_pencil

mpmath.mp.prec = 600


def hilbert(n):
    return np.array([[Fraction(1, i + j + 1) for j in range(n)] for i in range(n)], dtype=object)


def normwise(got, ref):
    """max |got - ref| / max |ref| for Expansions or sequences of exact numbers."""
    got = got.to_mpmath() if isinstance(got, eighx.Expansion) else got
    ref = [mpmath.mpf(x.numerator) / x.denominator if isinstance(x, Fraction) else mpmath.mpf(x) for x in ref]
    return float(max(abs(g - r) for g, r in zip(got, ref)) / max(abs(r) for r in ref))


def orthonormality(X, B, bits):
    """|X^T B X - I| with enough precision for the check itself (B=None: identity)."""
    BX = X if B is None else eighx.matmul(B, X, bits)
    G = eighx.matmul(eighx.Expansion(X.parts.transpose(0, 2, 1)), BX, bits).parts
    return np.abs(renorm(np.concatenate([G, -np.eye(G.shape[-1])[None]]), 1)[0]).max()


# --- products and representation ---------------------------------------------------------------------------

def test_matmul_against_exact():
    import random
    rng = random.Random(3)
    A = np.array([[Fraction(rng.randint(-10**30, 10**30), 3**40) for _ in range(17)] for _ in range(9)], dtype=object)
    B = np.array([[Fraction(rng.randint(-10**30, 10**30), 7**30) for _ in range(5)] for _ in range(17)], dtype=object)
    Ae, Be = eighx.Expansion.from_exact(A, 4), eighx.Expansion.from_exact(B, 4)
    exact = Ae.to_fraction() @ Be.to_fraction()
    C = eighx.matmul(Ae, Be, bits=200).to_fraction()
    scale = 17 * float(np.abs(Ae.to_float()).max()) * float(np.abs(Be.to_float()).max())
    err = max(abs(float(x)) for x in (C - exact).flat) / scale
    print(f"matmul: normwise error {err:.1e} (2^-200 = {2.0 ** -200:.1e})")
    assert err < 2.0 ** -195


def test_expansion_conversions():
    x = eighx.Expansion.from_exact(np.array([Fraction(1, 3), Fraction(-2, 7), 5], dtype=object), 6)
    assert x.shape == (3,) and len(x) == 3
    assert x[0].to_str(40) == "0.3333333333333333333333333333333333333333"
    assert abs(x.to_fraction()[1] + Fraction(2, 7)) < Fraction(1, 2 ** 300)
    assert x[2].to_fraction() == 5 and float(x[2]) == 5.0
    assert np.asarray(x).dtype == np.float64 and np.asarray(x)[0] == 1 / 3
    assert abs(x.to_mpmath()[0] - mpmath.mpf(1) / 3) < mpmath.mpf(2) ** -300     # exact, not rounded to mp.prec


def test_exact_inputs_of_every_kind():
    vals = [Fraction(1, 3), Fraction(-7, 11), 0, -2 ** 80 + 1, Fraction(3, 2 ** 900), Fraction(10 ** 300, 7), "0.1",
            "-1e-300", 1.5, np.float64(-2.25), np.int64(-3), mpmath.mpf(2) ** -70 - 1]
    exact = [Fraction(1, 3), Fraction(-7, 11), Fraction(0), Fraction(-2 ** 80 + 1), Fraction(3, 2 ** 900),
             Fraction(10 ** 300, 7), Fraction(1, 10), Fraction(-1, 10 ** 300), Fraction(3, 2), Fraction(-9, 4),
             Fraction(-3), Fraction(1, 2 ** 70) - 1]
    for L in (4, 12):
        got = eighx.Expansion.from_exact(np.array(vals, dtype=object), L)
        for g, e in zip(got.to_fraction(), exact):
            # relative 2^-(53L) unless the parts run into float64's underflow at 2^-1074
            assert abs(g - e) <= max(abs(e) * Fraction(1, 2 ** (53 * L - 2)), Fraction(1, 2 ** 1070)), (L, e)
            if e.denominator & (e.denominator - 1) == 0 and abs(e) > Fraction(1, 2 ** 900):
                assert g == e                                  # binary fractions that fit are exact
        assert (np.abs(got.parts[1:]).sum(axis=0) <= 2.0 ** -50 * np.abs(got.parts[0])).all()


def test_wide_integer_and_long_double_arrays():
    # int64 beyond 2^53 (what NumPy makes of a list of such Python ints) and long double are wider than float64:
    # rounding them would break "inputs are taken as exact"
    big = 2 ** 60 + 1
    assert eighx.eigh([[big, 0], [0, 1]])[0].to_fraction()[1] == big
    vals = np.array([2 ** 63 - 1, -2 ** 63 + 1, 3], dtype=np.int64)
    assert eighx.Expansion.from_exact(vals).to_fraction().tolist() == vals.tolist()
    assert eighx.Expansion.from_exact(np.array([2 ** 64 - 1], dtype=np.uint64)).to_fraction()[0] == 2 ** 64 - 1
    t = np.array([np.longdouble(1) / 3])
    assert eighx.Expansion.from_exact(t).to_fraction()[0] == Fraction(*t[0].as_integer_ratio())


def test_cancellation_and_ordering():
    # a - b cancels in its leading two components: renorm must still surface the difference
    a = eighx.Expansion.from_exact(np.array([Fraction(1, 3) + Fraction(1, 2**130)], dtype=object)).parts
    b = eighx.Expansion.from_exact(np.array([Fraction(1, 3)], dtype=object)).parts
    assert renorm(np.concatenate([a, -b]), 1)[0][0] == 2.0**-130
    # eigenvalues equal in float64 but not beyond: ascending order must use the whole expansion
    A = np.zeros((2, 2, 2))
    A[0] = np.eye(2)
    A[1, 0, 0] = 2.0**-80
    lam, _ = eighx.eigh(eighx.Expansion(A), bits=106)
    assert lam.parts[1, 1] == 2.0**-80 and lam.parts[1, 0] == 0, lam


# --- standard eigenproblems --------------------------------------------------------------------------------

def test_eigh_standard_vs_flint():
    flint = pytest.importorskip("flint")
    rng = np.random.default_rng(1)
    A = rng.standard_normal((50, 50))
    A = A + A.T
    lam, X = eighx.eigh(A, bits=200)
    flint.ctx.prec = 300
    ref = sorted(mpmath.mpf(z.real.mid().str(100, radius=False)) for z in flint.arb_mat(A.tolist()).eig())
    err = normwise(lam, ref)
    print(f"eigh, standard, n=50: error vs flint {err:.1e}")
    assert err < 2.0 ** -195


def test_toeplitz_eigenpairs():
    # tridiag(-1, 2, -1): lam_k = 2 - 2 cos(k pi/(n+1)), x_k(j) = sqrt(2/(n+1)) sin(j k pi/(n+1))
    n, bits = 64, 160
    A = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    lam, X = eighx.eigh(A, bits=bits)
    t = [k * mpmath.pi / (n + 1) for k in range(1, n + 1)]
    err = normwise(lam, [2 - 2 * mpmath.cos(x) for x in t])
    Xm, c = X.to_mpmath(), mpmath.sqrt(mpmath.mpf(2) / (n + 1))
    verr = max(abs(abs(Xm[j, k]) - abs(c * mpmath.sin((j + 1) * t[k]))) for j in range(n) for k in range(n))
    print(f"eigh, Toeplitz n={n}: eigenvalue error {err:.1e}, eigenvector error {float(verr):.1e}")
    assert err < 2.0 ** -(bits - 4) and verr < 2.0 ** -(bits - 10)


def test_repeated_and_near_repeated():
    # A = Q diag(v) Q^T / n, Q Hadamard: exact dyadic eigenvalues v, with a triple, a pair split by 2^-70
    # (resolvable at 106 bits) and a pair split by 2^-120 (a cluster at 106 bits)
    n, bits = 32, 106
    v = [Fraction(float(Fraction(k, 7))) for k in range(n)]            # dyadic
    v[3] = v[4] = v[5]
    v[10] = v[9] + Fraction(1, 2**70)
    v[20] = v[19] + Fraction(1, 2**120)
    Q = hadamard(n).astype(object)
    A = (Q * np.array(v, dtype=object)[None, :]) @ Q.T / n
    lam, X = eighx.eigh(A, bits=bits)
    err = normwise(lam, sorted(v))
    lf = lam.to_fraction()
    split = abs((lf[10] - lf[9]) * 2**70 - 1)
    orth = orthonormality(X, None, bits + 64)
    print(f"eigh, exact repeated/near-repeated n={n}: eigenvalue error {err:.1e}, 2^-70 split off by "
          f"{float(split):.1e} (relative), |X^T X - I| {orth:.1e}")
    assert err < 2.0 ** -(bits - 4) and split < 2.0 ** -20 and orth < 2.0 ** -(bits - 4)


def test_hilbert_graded_spectrum_vs_flint():
    # eigenvalues from 1.9 down to 1e-43: pairs too close for the working precision go to the recursive
    # cluster solve; accuracy is normwise
    flint = pytest.importorskip("flint")
    n, bits = 30, 106
    lam, _ = eighx.eigh(hilbert(n), bits=bits)
    flint.ctx.prec = 600
    ref = sorted(mpmath.mpf(z.real.mid().str(200, radius=False)) for z in flint.acb_mat(flint.arb_mat.hilbert(n, n)).eig())
    err = normwise(lam, ref)
    print(f"eigh, Hilbert n={n} (graded spectrum): normwise error vs flint {err:.1e}")
    assert err < 2.0 ** -(bits - 4)


def test_large_entries():
    # eigenvalues scale exactly with 2^k A; NumPy's norm squares entries as they are, and its overflow beyond ~1e154
    # once made every pair a cluster and recursed without end
    bits = 106
    A, exact = exact_standard(32)
    for k in (600, 900):
        lam = eighx.eigh(eighx.Expansion(np.ldexp(A.parts, k)), bits=bits)[0]
        err = normwise(lam, [x * 2 ** k for x in exact])
        print(f"eigh, exact standard n=32 scaled by 2^{k}: eigenvalue error {err:.1e}")
        assert err < 2.0 ** -(bits - 4)
    A, B, exact = exact_pencil(16, 50)
    lam = eighx.eigh(eighx.Expansion(np.ldexp(A.parts, 700)), B, bits=bits)[0]
    err = normwise(lam, [x * 2 ** 700 for x in exact])
    print(f"eigh, exact pencil n=16 with A scaled by 2^700: eigenvalue error {err:.1e}")
    assert err < 2.0 ** -(bits - 8)


# --- generalised eigenproblems -----------------------------------------------------------------------------

def check_exact_pencil(n, span, bits):
    A, B, exact = exact_pencil(n, span)
    lam, X = eighx.eigh(A, B, bits=bits)
    err = normwise(lam, exact)
    orth = orthonormality(X, B, bits + 2 * span + 64)      # the check must survive log2 kappa bits of cancellation
    print(f"eigh, exact pencil n={n}, kappa(B)=2^{2 * span} ~ 1e{2 * span * 0.30103:.0f}: "
          f"eigenvalue error {err:.1e}, |X^T B X - I| {orth:.1e} (target 2^-{bits} = {2.0 ** -bits:.1e})")
    assert err < 2.0 ** -(bits - 8) and orth < 2.0 ** -(bits - 8)


def test_exact_pencil_well_conditioned():
    check_exact_pencil(32, 10, 200)


def test_exact_pencil_kappa_1e60():
    check_exact_pencil(32, 100, 200)


def test_exact_pencil_kappa_1e180():
    check_exact_pencil(64, 300, 160)


def test_gauss_laguerre_moments():
    # moments k! grade the pencil along the inner dimension of every product: needs the equilibration in eigh
    A, B, nodes = gauss_pencil("laguerre", 40)
    got = eighx.eigh(A, B, bits=106)[0].to_mpmath()
    err = max(abs(g - r) / r for g, r in zip(got, nodes))
    print(f"eigh, Gauss-Laguerre moment pencil n=40: worst relative node error {float(err):.1e}")
    assert err < 2.0 ** -100


def test_gauss_legendre_weights_from_eigenvectors():
    # eigenvectors of H1 c = lam H c are the coefficients of p_k = pi_n / (x - x_k) with int p_k^2 = 1, so the
    # Gauss weight is 1 / p_k(x_k)^2; on [0, 1], w_k = (1 - t^2) / (n P_(n-1)(t))^2 with t = 2 x_k - 1
    n, bits = 20, 200
    A, B, nodes = gauss_pencil("legendre", n)
    lam, X = eighx.eigh(A, B, bits=bits)
    Xm, xs = X.to_mpmath(), lam.to_mpmath()
    w = [1 / mpmath.fsum(Xm[i, k] * xs[k] ** i for i in range(n)) ** 2 for k in range(n)]
    ref = [(1 - (2 * x - 1) ** 2) / (n * mpmath.legendre(n - 1, 2 * x - 1)) ** 2 for x in nodes]
    err = max(abs(a - b) / b for a, b in zip(w, ref))
    print(f"eigh, Gauss-Legendre n={n}: weights from eigenvectors, worst relative error {float(err):.1e}")
    assert err < 1e-40


# --- linear systems ----------------------------------------------------------------------------------------

def test_solve_hilbert_exact():
    # n = 100 (kappa ~ 1e150) needs convergence judged in whitened coordinates: the Euclidean correction is not
    # monotone there
    for n, bits in ((40, 106), (100, 106)):
        x_true = np.array([Fraction((-1) ** i * (i + 1)) for i in range(n)], dtype=object)
        b = hilbert(n) @ x_true
        x = eighx.solve(hilbert(n), b, bits=bits)
        err = normwise(x, x_true)
        print(f"solve, Hilbert n={n}: normwise error {err:.1e}")
        assert err < 2.0 ** -(bits - 4)


def test_solve_exact_pencil_matrix_rhs():
    _, B, _ = exact_pencil(64, 150)                         # kappa(B) = 2^300 ~ 1e90, dyadic entries
    Xt = np.array([[Fraction(i - 2 * j, 3) for j in range(3)] for i in range(64)], dtype=object)
    b = B.to_fraction() @ Xt
    x = eighx.solve(B, b, bits=160)
    err = max(normwise(x[:, j], Xt[:, j]) for j in range(3))
    print(f"solve, kappa 1e90, 3 right-hand sides: normwise error {err:.1e}")
    assert x.shape == (64, 3) and err < 2.0 ** -150


# --- failure behaviour -------------------------------------------------------------------------------------

def test_strict_raises_and_lenient_warns():
    A, B, _ = exact_pencil(32, 100)
    try:
        eighx.eigh(A, B, bits=200, maxit=1)
        raise AssertionError("expected ConvergenceError")
    except eighx.ConvergenceError:
        pass
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        eighx.eigh(A, B, bits=200, maxit=1, strict=False)
    assert caught and "no convergence" in str(caught[0].message)


# --- input checks --------------------------------------------------------------------------------------------

def raises(exc, f, match):
    try:
        f()
    except exc as e:
        assert match in str(e), str(e)
        return
    raise AssertionError(f"expected {exc.__name__} matching {match!r}")


def test_input_checks():
    I2, nan = np.eye(2), np.array([[np.nan, 0], [0, 1.0]])
    raises(ValueError, lambda: eighx.eigh(np.array([[1.0, 5.0], [0.0, 2.0]])), "not symmetric")
    raises(ValueError, lambda: eighx.eigh(np.ones((2, 3))), "square")
    raises(TypeError, lambda: eighx.eigh(np.array([[1, 1j], [-1j, 1]])), "complex")
    raises(TypeError, lambda: eighx.eigh(np.array([["1", "0"], ["0", "1"]])), "dtype")
    raises(ValueError, lambda: eighx.eigh(nan), "NaN")
    raises(ValueError, lambda: eighx.eigh(nan.astype(object)), "finite")
    raises(ValueError, lambda: eighx.eigh(np.array([[mpmath.inf, 0], [0, 1]], dtype=object)), "finite")
    raises(ValueError, lambda: eighx.eigh(np.zeros((0, 0))), "empty")
    raises(ValueError, lambda: eighx.eigh(np.zeros((2, 2, 2))), "dimension")
    raises(ValueError, lambda: eighx.eigh(I2, np.eye(3)), "same shape")
    raises(ValueError, lambda: eighx.eigh(I2, np.array([[1.0, 2], [2, 1]])), "B is not positive definite")
    raises(ValueError, lambda: eighx.eigh(I2, -I2), "B is not positive definite")
    raises(ValueError, lambda: eighx.eigh(I2, bits=0), "bits")
    raises(ValueError, lambda: eighx.eigh(I2, maxit=0), "maxit")
    raises(ValueError, lambda: eighx.solve(I2, [1.0, 2.0], maxit=0), "maxit")
    raises(ValueError, lambda: eighx.eigh(I2, np.ones((2, 2))), "B is singular")
    raises(ValueError, lambda: eighx.solve(np.ones((2, 2)), [1.0, 1.0]), "A is singular")
    raises(ValueError, lambda: eighx.solve(np.array([[1.0, 2], [2, 1]]), [1.0, 2.0]), "A is not positive definite")
    raises(ValueError, lambda: eighx.solve(I2, [1.0, 2.0, 3.0]), "rows")
    raises(ValueError, lambda: eighx.matmul(I2, np.eye(3)), "align")
    raises(ValueError, lambda: eighx.whiten(np.array([[1.0, 2], [2, 1]])), "not positive definite")
    # accepted forms: lists, integers, exact objects, Expansions
    assert eighx.eigh([[2, 1], [1, 2]])[0].to_float().tolist() == [1.0, 3.0]
    x = eighx.solve([[2, 1], [1, 2]], np.array([Fraction(1), Fraction(1)], dtype=object), bits=150)
    assert all(abs(v - Fraction(1, 3)) < Fraction(1, 2 ** 140) for v in x.to_fraction())


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            try:
                f()
            except pytest.skip.Exception as e:
                print(f"{name}: skipped ({e})")
    print("all checks passed")
