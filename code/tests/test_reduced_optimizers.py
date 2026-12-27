"""Unit tests for dtoed.reduced (exact row-space reduction) and dtoed.optimizers."""
import numpy as np
import pytest
import scipy.linalg as sla

from dtoed import optimizers as opt
from dtoed import reduced as rd


@pytest.fixture
def rng():
    return np.random.default_rng(20261214)


def _instance(rng, p=30, n=45, decay=0.8):
    """Ft with decaying singular values and n > p (so the reduction is nontrivial)."""
    U, _ = np.linalg.qr(rng.standard_normal((p, p)))
    V, _ = np.linalg.qr(rng.standard_normal((n, p)))
    s = 3.0 * decay ** np.arange(p)
    return (U * s) @ V.T


# --- reduction ----------------------------------------------------------------
def test_reduction_preserves_A_and_D_criteria(rng):
    Ft = _instance(rng)
    p, n = Ft.shape
    red = rd.Reduced.from_Ft(Ft)
    assert np.allclose(red.L @ red.L.T, Ft @ Ft.T)
    for _ in range(5):
        w = rng.dirichlet(np.ones(p)) * 7.0
        H = (Ft.T * w) @ Ft
        PhiA = np.trace(np.linalg.inv(np.eye(n) + H))
        PhiD = np.linalg.slogdet(np.eye(n) + H)[1]
        fA = opt.TraceInv(red.L, const=n - red.r).value(w)
        fD = opt.LogDet(red.L).value(w)
        assert fA == pytest.approx(PhiA, rel=1e-12)
        assert -fD == pytest.approx(PhiD, rel=1e-12)


@pytest.mark.parametrize("kind", ["svd", "piv"])
def test_reduced_tails_and_probes_match_full_space(rng, kind):
    Ft = _instance(rng)
    p, n = Ft.shape
    red = rd.Reduced.from_Ft(Ft)
    k = 6
    Qt = red.Qt_svd(k) if kind == "svd" else red.Qt_piv(k)
    Q = red.V @ Qt                                            # n x k, orthonormal
    assert np.allclose(Q.T @ Q, np.eye(k))
    Pp = np.eye(n) - Q @ Q.T
    B = Ft @ Pp
    assert np.allclose(red.tails(Qt), np.sum(B * B, axis=1))
    # deflated estimator: full-space and reduced-space values agree probe by probe
    Z = rng.choice([-1.0, 1.0], size=(n, 8))
    w = rng.dirichlet(np.ones(p)) * 3.0
    H = (Ft.T * w) @ Ft
    gH = H @ np.linalg.inv(np.eye(n) + H)
    Zp = Pp @ Z
    full = np.trace(Q.T @ gH @ Q) + np.trace(Zp.T @ gH @ Zp) / Z.shape[1]
    M = (red.L.T * w) @ red.L
    gM = M @ np.linalg.inv(np.eye(red.r) + M)
    Zt = red.probes(Z, Qt)
    redv = np.trace(Qt.T @ gM @ Qt) + np.trace(Zt.T @ gM @ Zt) / Z.shape[1]
    assert redv == pytest.approx(full, rel=1e-11)


def test_rho_profiles_definitions_and_bounds(rng):
    Ft = _instance(rng, p=25, n=40, decay=0.85)
    red = rd.Reduced.from_Ft(Ft)
    prof = rd.rho_profiles(red, kmax=30)
    for k in range(0, 26):
        assert prof["svd"][k] == pytest.approx(red.tails(red.Qt_svd(k)).max(), rel=1e-10)
        assert prof["piv"][k] == pytest.approx(red.tails(red.Qt_piv(k)).max(), rel=1e-8,
                                               abs=1e-12)
        # sv2 bounds the SVD profile from above; mean_svd bounds every profile from below
        assert prof["svd"][k] <= prof["sv2"][k] * (1 + 1e-10) + 1e-14 or k == 0
        assert prof["mean_svd"][k] <= prof["svd"][k] * (1 + 1e-10) + 1e-14
        assert prof["mean_svd"][k] <= prof["piv"][k] * (1 + 1e-10) + 1e-14
    assert np.all(prof["svd"][25:] == 0) and np.all(prof["piv"][25:] == 0)


# --- objectives ---------------------------------------------------------------
@pytest.mark.parametrize("which", ["A", "AV", "D"])
def test_gradient_and_hessian_match_finite_differences(rng, which):
    p, r = 12, 7
    L = rng.standard_normal((p, r))
    if which == "A":
        obj = opt.TraceInv(L, const=1.0)
    elif which == "AV":
        G = rng.standard_normal((r, 3))
        obj = opt.TraceInv(L, V=G @ G.T)
    else:
        obj = opt.LogDet(L)
    w = rng.dirichlet(np.ones(p)) * 2.0
    f, g, Hm = obj.value_grad_hess(w)
    assert f == pytest.approx(obj.value(w), rel=1e-13)
    h = 1e-6
    for i in range(p):
        e = np.zeros(p)
        e[i] = h
        gp = obj.value_grad(w + e)[1]
        gm = obj.value_grad(w - e)[1]
        assert (obj.value(w + e) - obj.value(w - e)) / (2 * h) == pytest.approx(g[i], rel=1e-6,
                                                                                 abs=1e-9)
        assert np.allclose((gp - gm) / (2 * h), Hm[:, i], rtol=1e-5, atol=1e-8)
    assert np.min(np.linalg.eigvalsh(Hm)) > -1e-12           # convex objectives


def test_project_simplex(rng):
    for _ in range(20):
        v = rng.standard_normal(9) * 3
        x = opt.project_simplex(v, 2.5)
        assert x.min() >= 0 and x.sum() == pytest.approx(2.5)
        # optimality: x minimizes ||x - v|| over the simplex (check against random feasible y)
        for _ in range(20):
            y = rng.dirichlet(np.ones(9)) * 2.5
            assert np.linalg.norm(x - v) <= np.linalg.norm(y - v) + 1e-12


# --- optimizer ----------------------------------------------------------------
@pytest.mark.parametrize("crit", ["A", "D"])
@pytest.mark.parametrize("s", [1.0, 20.0])
def test_optimizer_certified_and_matches_cvxpy(rng, crit, s):
    cp = pytest.importorskip("cvxpy")
    p, n = 25, 15
    Ft = rng.standard_normal((p, n)) * (0.7 ** np.arange(n))
    red = rd.Reduced.from_Ft(Ft)
    obj = opt.TraceInv(red.L, const=n - red.r) if crit == "A" else opt.LogDet(red.L)
    res = opt.minimize_simplex(obj, p, s, tol=1e-11)
    assert res.converged
    assert res.w.min() >= 0 and res.w.sum() == pytest.approx(s, rel=1e-12)
    # the Frank--Wolfe gap certifies optimality
    f, g = obj.value_grad(res.w)
    assert opt.fw_gap(res.w, g, s) <= 1e-9 * max(1.0, abs(f))
    # independent reference: CVXPY + Clarabel on the full-space problem
    w = cp.Variable(p, nonneg=True)
    Hw = Ft.T @ cp.diag(w) @ Ft
    if crit == "A":
        expr = cp.matrix_frac(np.eye(n), np.eye(n) + Hw)
        prob = cp.Problem(cp.Minimize(expr), [cp.sum(w) == s])
    else:
        prob = cp.Problem(cp.Maximize(cp.log_det(np.eye(n) + Hw)), [cp.sum(w) == s])
    prob.solve(solver="CLARABEL")
    ref = prob.value if crit == "A" else -prob.value
    assert res.f <= ref + 1e-6 * max(1.0, abs(ref))


def test_frank_wolfe_reference_agrees(rng):
    p, r = 20, 8
    L = rng.standard_normal((p, r)) * (0.8 ** np.arange(r))
    obj = opt.TraceInv(L)
    a = opt.minimize_simplex(obj, p, 5.0)
    b = opt.frank_wolfe(obj, p, 5.0, iters=3000)
    assert b.f >= a.f - 1e-12                       # SQP is at least as good
    assert b.f - a.f <= b.gap + 1e-12               # FW gap brackets the optimum
