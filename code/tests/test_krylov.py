"""Unit tests for dtoed.krylov: CG with M_w, Lanczos, Gauss quadrature and prop:Dcrit(b)."""
import numpy as np
import pytest

from dtoed import krylov as kr
from dtoed import linop


@pytest.fixture
def rng():
    return np.random.default_rng(20261215)


# ----------------------------------------------------------------------------
# helpers (dense references)
# ----------------------------------------------------------------------------
def scaled_Ft(rng, p, n, rho0):
    """Gaussian p x n dictionary with max_i ||a_i||^2 = rho0, so b = 1 + s rho0 on W_s."""
    Ft = rng.standard_normal((p, n))
    return Ft * np.sqrt(rho0 / np.max(np.einsum("ij,ij->i", Ft, Ft)))


def designs(rng, p, s):
    """Designs on W_s: interior (two concentrations), sparse, and a vertex."""
    sp = np.zeros(p)
    idx = rng.choice(p, size=3, replace=False)
    sp[idx] = s * rng.dirichlet(np.ones(3))
    vx = np.zeros(p)
    vx[rng.integers(p)] = s
    return [s * rng.dirichlet(np.ones(p)), s * rng.dirichlet(0.3 * np.ones(p)), sp, vx]


def Mdense(Ft, w):
    M = np.eye(Ft.shape[1]) + (Ft.T * w) @ Ft
    return 0.5 * (M + M.T)


def quadform_log(M, V):
    """Exact y^T log(M) y for every column y of V."""
    lam, U = np.linalg.eigh(M)
    UV = U.T @ V
    return np.einsum("ij,i,ij->j", UV, np.log(lam), UV)


# ----------------------------------------------------------------------------
# conjugate gradients
# ----------------------------------------------------------------------------
def test_cg_block_and_vector_match_solve(rng):
    n, p = 40, 30
    Ft = scaled_Ft(rng, p, n, 10.0)
    w = rng.dirichlet(np.ones(p))
    F = linop.DenseForward(Ft)
    Mop = linop.MwOperator(F, w)
    B = rng.standard_normal((n, 5))
    B[:, 2] = 0.0                                   # a zero column costs nothing
    X, it = kr.cg_solve(Mop, B, tol=1e-12)
    Xref = np.linalg.solve(Mdense(Ft, w), B)
    assert X.shape == B.shape and it.shape == (5,)
    for c in (0, 1, 3, 4):
        assert np.linalg.norm(X[:, c] - Xref[:, c]) <= 1e-9 * np.linalg.norm(Xref[:, c])
        assert 1 <= it[c] <= n
    assert it[2] == 0 and np.all(X[:, 2] == 0)
    # each iteration applies Ft and Ft^T once to each unconverged column
    assert F.counter.snapshot() == (it.sum(), it.sum())
    # the block run equals the column-by-column runs (vector input: X (n,), iters int)
    for c in range(5):
        x, ic = kr.cg_solve(Mop, B[:, c], tol=1e-12)
        assert x.shape == (n,) and isinstance(ic, int)
        assert ic == it[c]
        assert np.allclose(x, X[:, c], rtol=1e-12, atol=1e-14)
    # a dense matrix works through @
    X2, it2 = kr.cg_solve(Mdense(Ft, w), B, tol=1e-12)
    assert np.allclose(X2, Xref, rtol=1e-9, atol=1e-12)


def test_cg_relative_residual_and_iterations(rng):
    n, p = 50, 40
    Ft = scaled_Ft(rng, p, n, 20.0)
    w = rng.dirichlet(np.ones(p))
    M = Mdense(Ft, w)
    B = rng.standard_normal((n, 3))
    prev = None
    for tol in (1e-3, 1e-6, 1e-9, 1e-12):
        X, it = kr.cg_solve(linop.MwOperator(linop.DenseForward(Ft), w), B, tol=tol)
        res = np.linalg.norm(B - M @ X, axis=0) / np.linalg.norm(B, axis=0)
        assert np.all(res <= 10 * tol)
        if prev is not None:
            assert np.all(it >= prev)
        prev = it


def test_cg_maxiter_warns(rng):
    n, p = 30, 30
    Ft = scaled_Ft(rng, p, n, 20.0)
    Mop = linop.MwOperator(linop.DenseForward(Ft), rng.dirichlet(np.ones(p)))
    with pytest.warns(RuntimeWarning, match="maxiter"):
        _, it = kr.cg_solve(Mop, rng.standard_normal((n, 2)), tol=1e-14, maxiter=2)
    assert np.all(it == 2)


# ----------------------------------------------------------------------------
# Lanczos
# ----------------------------------------------------------------------------
def test_lanczos_orthonormal_and_tridiagonal(rng):
    n, p, ell = 40, 40, 15
    Ft = scaled_Ft(rng, p, n, 10.0)
    M = Mdense(Ft, rng.dirichlet(np.ones(p)))
    v = rng.standard_normal(n)
    calls = []

    def apply(X):
        calls.append(X.shape[1])
        return M @ X

    V, a, b = kr.lanczos(apply, v, ell)
    assert V.shape == (n, ell) and a.shape == (ell,) and b.shape == (ell - 1,)
    assert sum(calls) == ell                        # one application per step
    assert np.linalg.norm(V.T @ V - np.eye(ell)) <= 1e-12
    assert np.allclose(V[:, 0], v / np.linalg.norm(v), atol=1e-15)
    T = kr.tridiag(a, b)
    assert np.linalg.norm(V.T @ M @ V - T) <= 1e-12 * np.linalg.norm(M, 2)
    assert np.all(b > 0)


def test_lanczos_breakdown_on_invariant_subspace(rng):
    n = 30
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    lam = np.linspace(1.0, 11.0, n)
    M = (U * lam) @ U.T
    v = U[:, [3, 11, 20]] @ rng.standard_normal(3)   # v in a 3-dimensional invariant subspace
    V, a, b = kr.lanczos(lambda X: M @ X, v, 10)
    assert V.shape == (n, 3) and a.shape == (3,) and b.shape == (2,)
    assert np.linalg.norm(V.T @ V - np.eye(3)) <= 1e-12
    # the 3-point Gauss rule is exact for a measure with 3 atoms
    exact = quadform_log(M, v[:, None])[0]
    assert kr.gauss_quadform(a, b, np.log, v @ v) == pytest.approx(exact, rel=1e-12)
    # ell > n: the Krylov space fills R^n and Lanczos stops at m <= n
    m_small = 12
    Ms = M[:m_small, :m_small]
    vs = rng.standard_normal(m_small)
    Vs, a_s, b_s = kr.lanczos(lambda X: Ms @ X, vs, m_small + 8)
    assert Vs.shape[1] <= m_small
    assert kr.gauss_quadform(a_s, b_s, np.log, vs @ vs) == pytest.approx(
        quadform_log(Ms, vs[:, None])[0], rel=1e-12)
    # a zero vector: no steps, value 0
    V0, a0, b0 = kr.lanczos(lambda X: M @ X, np.zeros(n), 5)
    assert V0.shape == (n, 0) and a0.size == 0 and b0.size == 0
    assert kr.gauss_quadform(a0, b0, np.log) == 0.0


def test_lanczos_mw_matches_lanczos_and_keeps_Ft_V(rng):
    n, p, ell = 35, 30, 10
    Ft = scaled_Ft(rng, p, n, 10.0)
    w = rng.dirichlet(np.ones(p))
    M = Mdense(Ft, w)
    F = linop.DenseForward(Ft)
    V0 = rng.standard_normal((n, 4))
    res = kr.lanczos_mw(F, w, V0, ell)
    assert np.all(res.m == ell) and not np.any(res.breakdown)
    # ell forward and ell - 1 adjoint solves per column: the last step needs only Ft v_ell
    assert F.counter.snapshot() == (4 * ell, 4 * (ell - 1))
    for c in range(4):
        V, a, b = kr.lanczos(lambda X: M @ X, V0[:, c], ell)
        ac, bc = res.tridiagonal(c)
        assert np.allclose(ac, a, rtol=1e-12) and np.allclose(bc, b, rtol=1e-10)
        assert np.allclose(res.V(c), V, atol=1e-10)
        assert np.allclose(res.FV[:ell, :, c].T, Ft @ res.V(c), atol=1e-13)
        assert res.norm2[c] == pytest.approx(V0[:, c] @ V0[:, c], rel=1e-14)


def test_lanczos_mw_breakdown_and_zero_columns(rng):
    n, p, s = 25, 20, 1.0
    Ft = scaled_Ft(rng, p, n, 5.0)
    F = linop.DenseForward(Ft)
    w = np.zeros(p)
    w[4] = s                       # vertex design: M_w = I + s a a^T, Krylov dimension <= 2
    V0 = rng.standard_normal((n, 3))
    V0[:, 1] = 0.0
    res = kr.lanczos_mw(F, w, V0, 8)
    assert list(res.m) == [2, 0, 2]
    assert list(res.breakdown) == [True, False, True]
    assert F.counter.snapshot() == (4, 4)          # m forward and m adjoint at breakdown
    M = Mdense(Ft, w)
    exact = quadform_log(M, V0)
    for c in (0, 2):
        val = kr.gauss_quadform(*res.tridiagonal(c), np.log, res.norm2[c])
        assert val == pytest.approx(exact[c], rel=1e-12)


# ----------------------------------------------------------------------------
# Gauss quadrature for log and the length of prop:Dcrit(b)
# ----------------------------------------------------------------------------
def test_gauss_quadform_log_exact_at_full_krylov(rng):
    n, p = 30, 40
    Ft = scaled_Ft(rng, p, n, 10.0)
    M = Mdense(Ft, rng.dirichlet(np.ones(p)))
    for v in (rng.standard_normal(n), rng.choice([-1.0, 1.0], size=n)):
        val = kr.lanczos_quadform(lambda X: M @ X, v, n)
        assert val == pytest.approx(quadform_log(M, v[:, None])[0], rel=1e-12)


@pytest.mark.parametrize("srho0", [2.0, 10.0, 20.0])
def test_gauss_error_within_prop_Dcrit_b(rng, srho0):
    """ell >= ell_required(b, eta) gives |error| <= eta ||v||^2 on W_s, b = 1 + s rho_0."""
    n, p, s = 60, 45, 1.0
    Ft = scaled_Ft(rng, p, n, srho0 / s)
    rho0 = np.max(np.einsum("ij,ij->i", Ft, Ft))
    b = 1.0 + s * rho0
    F = linop.DenseForward(Ft)
    V0 = np.column_stack([rng.standard_normal(n), rng.choice([-1.0, 1.0], size=n),
                          np.eye(n)[:, 0]])
    nrm2 = np.einsum("ij,ij->j", V0, V0)
    etas = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
    ells = [kr.ell_required(b, eta) for eta in etas]
    assert ells == sorted(ells) and ells[-1] < p + 1   # below the Krylov dimension p + 1
    for w in designs(rng, p, s):
        M = Mdense(Ft, w)
        assert np.linalg.eigvalsh(M).max() <= b * (1 + 1e-12)
        exact = quadform_log(M, V0)
        for eta, ell in zip(etas, ells):
            res = kr.lanczos_mw(F, w, V0, ell, keep_forward=False)
            for c in range(V0.shape[1]):
                val = kr.gauss_quadform(*res.tridiagonal(c), np.log, res.norm2[c])
                assert abs(val - exact[c]) <= eta * nrm2[c]


def test_gauss_error_decreases_with_ell(rng):
    """For log the Gauss rules decrease monotonically to v^T log(M) v (log is a Stieltjes-type
    integral of -1/(x + t), whose Gauss rules increase monotonically)."""
    n, p = 50, 50
    Ft = scaled_Ft(rng, p, n, 20.0)
    M = Mdense(Ft, rng.dirichlet(0.5 * np.ones(p)))
    v = rng.standard_normal(n)
    exact = quadform_log(M, v[:, None])[0]
    errs = np.array([kr.lanczos_quadform(lambda X: M @ X, v, ell) - exact
                     for ell in range(1, 31)])
    floor = 1e-13 * (v @ v)
    assert np.all(errs >= -floor)                    # the Gauss rule overestimates
    assert np.all(np.diff(errs) <= floor)            # and decreases with ell
    assert errs[0] > 1e-2 * (v @ v) and abs(errs[-1]) <= floor


def test_ell_required():
    for b in (1.5, 3.0, 11.0, 101.0):
        q = np.sqrt(2 * b - 1)
        Mb = np.log(2 * b + 1) + np.pi / 2
        prev = 0
        for eta in (1e-1, 1e-2, 1e-4, 1e-8, 1e-12):
            x = 0.5 + q / 4 * np.log(2 * q * Mb / eta)
            ell = kr.ell_required(b, eta)
            assert ell >= x and (ell - 1 < x or ell == 1)          # smallest such integer
            assert ell >= prev
            prev = ell
    assert kr.ell_required(1.0, 1e-8) == 1
    assert kr.ell_required(1.0001, 10.0) == 1
    # prop:Dcrit(d) example: b = 11, n + k = 1000, eta = eps / 4000. The note lists
    # 17, 20, 23, 25, 31 for eps = 1e-1..1e-6; the formula also gives 28 at eps = 1e-5.
    assert [kr.ell_required(11.0, e / 4000) for e in 10.0 ** -np.arange(1, 7)] == \
        [17, 20, 23, 25, 28, 31]
    with pytest.raises(ValueError):
        kr.ell_required(0.5, 1e-3)
    with pytest.raises(ValueError):
        kr.ell_required(2.0, 0.0)


# ----------------------------------------------------------------------------
# Divided differences and Daleckii--Krein
# ----------------------------------------------------------------------------
def test_log_divided_differences(rng):
    th = np.array([1.0, 1.0, 1.0 + 1e-13, 1.5, 2.0, 7.0, 7.0 * (1 + 1e-9)])
    D = kr.log_divided_differences(th)
    assert np.allclose(D, D.T, rtol=0, atol=0)
    for a in range(len(th)):
        for b in range(len(th)):
            x, y = th[a], th[b]
            if abs(x - y) > 1e-6 * x:
                ref = (np.log(x) - np.log(y)) / (x - y)
            else:                   # second-order expansion around the midpoint
                ref = 2.0 / (x + y)
            assert D[a, b] == pytest.approx(ref, rel=1e-12)
    G = kr.divided_differences(th, np.log, lambda x: 1.0 / x)
    assert np.allclose(G, D, rtol=1e-9)


def test_daleckii_krein_is_the_frechet_derivative(rng):
    n = 8
    A = rng.standard_normal((n, n))
    M = np.eye(n) + A @ A.T / n
    E = rng.standard_normal((n, n))
    E = E + E.T
    lam, U = np.linalg.eigh(M)

    def logm(X):
        mu, W = np.linalg.eigh(X)
        return (W * np.log(mu)) @ W.T

    h = 1e-5
    fd = (logm(M + h * E) - logm(M - h * E)) / (2 * h)
    L = kr.daleckii_krein(lam, U, E, kr.log_divided_differences(lam))
    assert np.allclose(L, fd, atol=1e-8)
    # self-adjointness in the trace inner product: <L[E], G> = <E, L[G]>
    Gm = rng.standard_normal((n, n))
    Gm = Gm + Gm.T
    LG = kr.daleckii_krein(lam, U, Gm, kr.log_divided_differences(lam))
    assert np.sum(L * Gm) == pytest.approx(np.sum(E * LG), rel=1e-12)
