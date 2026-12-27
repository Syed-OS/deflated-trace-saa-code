"""Data-space evaluation (dtoed.dataspace) against the dense reference objectives."""
import numpy as np
import pytest

from dtoed import dataspace as ds
from dtoed import optimizers as opt
from dtoed.estimators import DeflatedSAA_A


def _instance(seed, p=30, n=50, scale=1.0):
    rng = np.random.default_rng(seed)
    Ft = scale * rng.standard_normal((p, n)) / np.sqrt(n)
    return rng, Ft, Ft @ Ft.T


def _designs(rng, p, s=7.0):
    dense = rng.dirichlet(np.ones(p)) * s
    sparse = np.zeros(p)
    idx = rng.choice(p, 5, replace=False)
    sparse[idx] = rng.dirichlet(np.ones(5)) * s
    tiny = dense.copy()
    tiny[:4] = 1e-13
    vertex = np.zeros(p)
    vertex[3] = s
    return [dense, sparse, tiny, vertex, np.zeros(p)]


def _probes(rng, Ft, k, N):
    n = Ft.shape[1]
    Q = np.linalg.qr(rng.standard_normal((n, k)))[0] if k else np.zeros((n, 0))
    Z = rng.choice([-1.0, 1.0], size=(n, N))
    PZ = Z - Q @ (Q.T @ Z)
    Yb = np.hstack([Q, PZ / np.sqrt(N)])
    G = ds.G_from(Ft @ Q if k else None, Ft @ Z, Q.T @ Z if k else None, N)
    return Q, Z, Yb, G


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_phiA_matches_dense(seed):
    rng, Ft, K = _instance(seed)
    p, n = Ft.shape
    dense = opt.TraceInv(Ft, const=0.0)               # tr (I_n + Ft^T W Ft)^{-1}
    obj = ds.PhiA_DS(K, n)
    for w in _designs(rng, p):
        f0, g0, H0 = dense.value_grad_hess(w)
        f, g, H = obj.value_grad_hess(w)
        assert abs(f - f0) <= 1e-11 * n
        assert np.allclose(g, g0, rtol=1e-9, atol=1e-11)
        assert np.allclose(H, H0, rtol=1e-8, atol=1e-11)
        assert obj.value(w) == pytest.approx(f, abs=1e-12 * n)
        assert np.array_equal(obj.value_grad(w)[1], g)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_negphiD_matches_dense(seed):
    rng, Ft, K = _instance(seed, scale=3.0)
    p, n = Ft.shape
    dense = opt.LogDet(Ft)
    obj = ds.NegPhiD_DS(K)
    for w in _designs(rng, p):
        f0, g0, H0 = dense.value_grad_hess(w)
        f, g, H = obj.value_grad_hess(w)
        assert f == pytest.approx(f0, abs=1e-10)
        assert np.allclose(g, g0, rtol=1e-9, atol=1e-11)
        assert np.allclose(H, H0, rtol=1e-8, atol=1e-11)


@pytest.mark.parametrize("k,N", [(0, 5), (4, 6), (4, 1)])
def test_saa_matches_dense_and_matrix_free(k, N):
    rng, Ft, K = _instance(10 + k + N, scale=2.0)
    p, n = Ft.shape
    Q, Z, Yb, G = _probes(rng, Ft, k, N)
    dense = opt.TraceInv(Ft, Vfac=Yb, const=float(n - np.sum(Yb * Yb)))
    mf = DeflatedSAA_A(Ft, Q if k else None, Z, cg_tol=1e-13)
    obj = ds.SAA_A_DS(K, G, n)
    for w in _designs(rng, p):
        f0, g0, H0 = dense.value_grad_hess(w)
        f, g, H = obj.value_grad_hess(w)
        assert f == pytest.approx(f0, abs=1e-10)
        assert np.allclose(g, g0, rtol=1e-9, atol=1e-11)
        assert np.allclose(H, H0, rtol=1e-8, atol=1e-11)
        f1, g1 = mf.value_grad(w)
        assert f == pytest.approx(f1, abs=1e-9)
        assert np.allclose(g, g1, rtol=1e-7, atol=1e-10)


def test_zero_design_and_errors():
    rng, Ft, K = _instance(5)
    p, n = Ft.shape
    w = np.zeros(p)
    assert ds.PhiA_DS(K, n).value(w) == pytest.approx(n)
    assert ds.NegPhiD_DS(K).value(w) == 0.0
    f, g = ds.PhiA_DS(K, n).value_grad(w)
    assert np.allclose(g, -np.diag(K))                # -||a_i||^2 at w = 0
    with pytest.raises(ValueError):
        ds.PhiA_DS(K, n).value(-np.ones(p))
    with pytest.raises(ValueError):
        ds.SAA_A_DS(K, np.zeros((p + 1, 2)), n)
    with pytest.raises(ValueError):
        ds.G_from(None, None, None, 1)


def test_minimize_simplex_agrees_with_dense():
    rng, Ft, K = _instance(7, p=25, n=40, scale=2.0)
    p, n = Ft.shape
    s = 5.0
    r0 = opt.minimize_simplex(opt.TraceInv(Ft, const=0.0), p, s, tol=1e-12, maxit=200)
    r1 = opt.minimize_simplex(ds.PhiA_DS(K, n), p, s, tol=1e-12, maxit=200)
    assert r1.converged
    assert r1.f == pytest.approx(r0.f, abs=1e-10 * n)
    r2 = opt.minimize_simplex(ds.NegPhiD_DS(K), p, s, tol=1e-12, maxit=200)
    r3 = opt.minimize_simplex(opt.LogDet(Ft), p, s, tol=1e-12, maxit=200)
    assert r2.f == pytest.approx(r3.f, abs=1e-9)


def _dense_saa_D(Ft, w, Yb):
    """tr(V log M) and its exact gradient a_i^T L_log(M)[V] a_i by a full eigendecomposition."""
    from dtoed.krylov import daleckii_krein, log_divided_differences

    n = Ft.shape[1]
    M = np.eye(n) + (Ft.T * w) @ Ft
    th, U = np.linalg.eigh(M)
    V = Yb @ Yb.T
    val = float(np.sum((U.T @ V @ U).diagonal() * np.log(th)))
    Lv = daleckii_krein(th, U, V, log_divided_differences(th))
    return val, np.einsum("ij,jk,ik->i", Ft, Lv, Ft)


@pytest.mark.parametrize("k,N", [(0, 5), (4, 6), (3, 1)])
def test_saa_D_matches_dense(k, N):
    rng, Ft, K = _instance(20 + k + N, scale=2.0)
    p, n = Ft.shape
    Q, Z, Yb, G = _probes(rng, Ft, k, N)
    obj = ds.NegSAA_D_DS(K, G)
    for w in _designs(rng, p):
        v0, g0 = _dense_saa_D(Ft, w, Yb)
        f, g = obj.value_grad(w)
        assert -f == pytest.approx(v0, abs=1e-10)
        assert np.allclose(-g, g0, rtol=1e-8, atol=1e-9)
        assert obj.value(w) == f


def test_saa_D_matches_matrix_free_exact_quadrature():
    from dtoed.estimators import DeflatedSAA_D

    rng, Ft, K = _instance(31, p=20, n=30, scale=2.0)
    p, n = Ft.shape
    Q, Z, Yb, G = _probes(rng, Ft, 3, 4)
    mf = DeflatedSAA_D(Ft, Q, Z, ell=n)
    obj = ds.NegSAA_D_DS(K, G)
    for w in _designs(rng, p)[:3]:
        f0, g0 = mf.value_grad(w)
        f, g = obj.value_grad(w)
        assert f == pytest.approx(f0, abs=1e-9)
        assert np.allclose(g, g0, rtol=1e-6, atol=1e-8)


def test_saa_D_finite_differences():
    rng, Ft, K = _instance(41, scale=2.0)
    p, n = Ft.shape
    Q, Z, Yb, G = _probes(rng, Ft, 4, 3)
    obj = ds.NegSAA_D_DS(K, G)
    w = rng.dirichlet(np.ones(p)) * 6.0
    _, g = obj.value_grad(w)
    h = 1e-6
    for i in rng.choice(p, 6, replace=False):
        e = np.zeros(p)
        e[i] = h
        fd = (obj.value(w + e) - obj.value(w - e)) / (2 * h)
        assert fd == pytest.approx(g[i], rel=1e-6, abs=1e-8)


@pytest.mark.parametrize("k", [0, 4])
def test_a_posteriori_matches_certify(k):
    """Data-space certificate = certify.a_posteriori_A in the trivial reduced coordinates
    (L = Ft, V = I), and the exact FW gap = certify.true_gap_A."""
    from dtoed import certify

    rng, Ft, K = _instance(10 + k)
    p, n = Ft.shape
    s = 7.0
    Q, Z, _, _ = _probes(rng, Ft, k, 400)
    PZ = Z - Q @ (Q.T @ Z)
    for w in _designs(rng, p, s)[:4]:
        ref = certify.a_posteriori_A(Ft, w, s, Q, PZ, 0.05)
        got = ds.a_posteriori_A_DS(K, w, s, Ft @ Q if k else None, Ft @ PZ, 0.05)
        assert got.radius == ref.radius
        for a, b in ((got.grad_hat, ref.grad_hat), (got.upper, ref.upper),
                     (got.lower, ref.lower)):
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-13)
        assert got.bound == pytest.approx(ref.bound, rel=1e-10, abs=1e-12)
        assert got.gap_hat == pytest.approx(ref.gap_hat, rel=1e-10, abs=1e-12)
        assert ds.fw_gap_A_DS(K, w, s, n) == pytest.approx(certify.true_gap_A(Ft, w, s),
                                                           rel=1e-10, abs=1e-12)


def test_a_posteriori_covers_true_gap():
    """On fresh probes the certified bound dominates the exact FW gap (hence the excess)."""
    rng, Ft, K = _instance(20, p=40, n=60, scale=3.0)
    p, n = Ft.shape
    s = 5.0
    w = rng.dirichlet(np.ones(p)) * s
    gap = ds.fw_gap_A_DS(K, w, s, n)
    Q = np.linalg.qr(rng.standard_normal((n, 6)))[0]
    fails = 0
    for _ in range(40):
        Z = rng.choice([-1.0, 1.0], size=(n, 300))
        PZ = Z - Q @ (Q.T @ Z)
        if ds.a_posteriori_A_DS(K, w, s, Ft @ Q, Ft @ PZ, 0.05).bound < gap:
            fails += 1
    assert fails == 0
