"""Tests for dtoed.tailopt against closed forms."""
import math

import numpy as np
import pytest

from dtoed import deflation as df
from dtoed import tailopt as to


def rho(L, W):
    return float(df.row_tails(L, W).max())


def test_three_lines_gap():
    """ex:two(i): rho_1^* = 3/4, alpha^* = 1/2; the cluster polish finds 3/4."""
    L = to.three_lines()
    d = to.fantope_dual(L, 1, 2000)
    assert d.lb <= 0.5 + 1e-12
    assert d.lb >= 0.5 - 1e-3
    W, r, _, _ = to.polish_cluster(L, d.u, 1, rng=np.random.default_rng(0))
    assert r == pytest.approx(0.75, abs=1e-6)
    # no line does better than 3/4
    for psi in np.linspace(0, math.pi, 721):
        w = np.array([[math.cos(psi)], [math.sin(psi)]])
        assert rho(L, w) >= 0.75 - 1e-12


@pytest.mark.parametrize("p,k,frac", [(20, 1, 0.9), (60, 3, 0.8)])
def test_outlier_closed_forms(p, k, frac):
    """ex:two(ii) and prop:svd: optimum, SVD ratio, greedy within 2, dual bound exact."""
    b = math.sqrt(frac * (p - k))
    big = 1e3
    L = to.outlier_instance(p, k, b, big=big)
    opt = 1.0 / (1.0 / b**2 + 1.0 + (k - 1) / big**2)
    Ws = np.linalg.svd(L, full_matrices=False)[2][:k].T
    assert rho(L, Ws) / opt == pytest.approx(1 + b**2 + (k - 1) * b**2 / big**2, rel=1e-9)
    Wq, _ = to.qrcp_basis(L, k)
    assert rho(L, Wq) / opt <= 2 + (k - 1) * b**2 / big**2 + 1e-9
    d = to.fantope_dual(L, k, 3000)
    assert d.lb <= opt * (1 + 1e-12)
    assert d.lb >= 0.99 * opt
    _, rc, _, _ = to.polish_cluster(L, d.u, k, rng=np.random.default_rng(1))
    assert rc == pytest.approx(opt, rel=1e-3)


def test_dual_bound_is_a_lower_bound_and_barycentre():
    """prop:dual(a)-(c): psi_k(u) <= rho(S) for every S; psi_k(1/p) = mean tail."""
    rng = np.random.default_rng(2)
    L = rng.standard_normal((30, 8)) * np.array([3, 2, 1.5, 1, 0.7, 0.5, 0.3, 0.2])
    k = 3
    sv = np.linalg.svd(L, compute_uv=False)
    p = L.shape[0]
    bary = float(np.sum(sv[k:] ** 2)) / p
    assert df.certified_dual_value(L, np.full(p, 1.0 / p), k) == pytest.approx(bary, rel=1e-10)
    d = to.fantope_dual(L, k, 500)
    for _ in range(50):
        W = np.linalg.qr(rng.standard_normal((8, k)))[0]
        assert rho(L, W) >= d.lb
    assert d.lb >= bary * (1 - 1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_group_half(seed):
    """lem:group: d groups, each of mass >= 1/2, partitioning all indices."""
    rng = np.random.default_rng(seed)
    m = int(rng.integers(3, 40))
    d = int(rng.integers(1, m))
    lam = rng.uniform(0, 1, m) ** rng.uniform(0.2, 4)
    lam = np.minimum(lam * d / lam.sum(), 1.0)
    while abs(lam.sum() - d) > 1e-12:              # restore the trace after clipping
        free = lam < 1
        lam[free] += (d - lam.sum()) / free.sum()
        lam = np.minimum(lam, 1.0)
    groups = to.group_half(lam, d)
    assert len(groups) == d
    assert sorted(i for g in groups for i in g) == list(range(m))
    assert all(lam[g].sum() >= 0.5 - 1e-12 for g in groups)


def test_rounding_bound():
    """thm:gap(a): the rounded subspace satisfies rho <= 4 ln(2pd/delta) max_i l_i^T X l_i."""
    rng = np.random.default_rng(3)
    L = rng.standard_normal((25, 7))
    k = 3
    d = to.fantope_dual(L, k, 400, keep_average=True)
    X = np.eye(7) - d.Pbar
    assert np.trace(X) == pytest.approx(7 - k)
    best, alpha_X, fac = to.round_fantope(L, X, k, rng)
    assert best <= fac * alpha_X


def test_eigengap_makes_weighted_svd_optimal():
    """prop:exact(a): with a gap at the dual optimum the weighted SVD meets the dual bound.

    Rows clustered near a k-dimensional subspace: the optimum is that subspace up to noise,
    the dual optimum has a clear gap, and the weighted SVD is certified within 1%."""
    rng = np.random.default_rng(4)
    k, r, p = 2, 6, 40
    B = np.linalg.qr(rng.standard_normal((r, k)))[0]
    L = rng.standard_normal((p, k)) @ B.T * 5 + 0.05 * rng.standard_normal((p, r))
    d = to.fantope_dual(L, k, 3000)
    _, _, gap = to.eig_window(L, d.u, k, 2)
    assert gap > 0.5
    W = to.weighted_basis(L, d.u, k)
    assert rho(L, W) <= 1.01 * d.lb


@pytest.mark.parametrize("simultaneous", [False, True])
def test_probe_certificate_coverage(simultaneous):
    """prop:probe(a)-(b): coverage >= 1 - delta (checked with a margin over 400 draws)."""
    rng = np.random.default_rng(5)
    L = rng.standard_normal((50, 10)) * np.linspace(2, 0.1, 10)
    W, _ = to.qrcp_basis(L, 3)
    true = rho(L, W)
    delta = 0.1
    hits = [to.tail_certificate(L, W, 20, delta, rng, simultaneous=simultaneous)[0] >= true
            for _ in range(400)]
    assert np.mean(hits) >= 1 - delta - 0.05


def test_compression_gap_single_row():
    """One row a, Q = e_1: W_s = {s}, and the gap is g(s||a||^2) - g(s a_1^2) exactly."""
    a = np.array([[2.0, 0.3]])
    W = np.array([[1.0], [0.0]])
    s = 3.0
    g = lambda x: x / (1 + x)  # noqa: E731
    f, _ = to.compression_gap(a, W, np.array([s]))
    assert abs(f - (g(s * 4.09) - g(s * 4.0))) < 1e-12


def test_compression_gap_gradient():
    rng = np.random.default_rng(6)
    L = rng.standard_normal((12, 5))
    W = np.linalg.qr(rng.standard_normal((5, 2)))[0]
    w = rng.uniform(0.1, 1.0, 12)
    f, grad = to.compression_gap(L, W, w)
    h = 1e-6
    for i in (0, 5, 11):
        e = np.zeros(12)
        e[i] = h
        fd = (to.compression_gap(L, W, w + e)[0] - to.compression_gap(L, W, w - e)[0]) / (2 * h)
        assert abs(fd - grad[i]) < 1e-6 * max(1.0, abs(fd))


@pytest.mark.parametrize("s", [1e-4, 1.0, 30.0])
def test_worst_gap_sandwich(s):
    """lower bound by ascent <= E(Q) <= U^*(B) (Frank--Wolfe certified) <= s rho; for s -> 0 the
    lower bound reaches s rho to first order (E(Q) = s rho + O(s^2))."""
    rng = np.random.default_rng(7)
    L = rng.standard_normal((30, 6)) * np.linspace(3, 0.3, 6)
    W, _ = to.qrcp_basis(L, 2)
    t = df.row_tails(L, W)
    starts = [np.ones(30), np.eye(30)[int(np.argmax(t))] + 1e-6]
    lb, w, _ = to.worst_gap_lb(L, W, s, starts)
    val, ub = to.tail_utility(L, W, s)
    assert -1e-12 <= lb <= ub * (1 + 1e-9) + 1e-12
    assert val <= ub + 1e-12
    assert ub <= s * t.max() * (1 + 1e-9)
    assert abs(w.sum() - s) < 1e-9 * s
    if s < 1e-3:
        assert lb >= 0.99 * s * t.max()


@pytest.mark.parametrize("s", [1e-3, 1.0, 30.0])
def test_tail_variance_chain(s):
    """Pointwise: Phi_A^Q(w) - Phi_A(w) <= tr(P_perp g(M(w))) <= tr g(B^T diag(w) B) (v1, prop:1);
    after maximization: E_lb <= R^* <= U^*(B) <= s rho, both maxima certified by Frank--Wolfe."""
    rng = np.random.default_rng(11)
    L = rng.standard_normal((25, 7)) * np.linspace(4, 0.2, 7)
    W, _ = to.qrcp_basis(L, 3)
    r, k = 7, 3
    Pp = np.eye(r) - W @ W.T
    B = L - (L @ W) @ W.T
    for _ in range(20):
        w = s * rng.dirichlet(np.ones(25) * 0.3)
        gap, _ = to.compression_gap(L, W, w)
        Mi = np.linalg.inv(np.eye(r) + (L.T * w) @ L)
        rv = (r - k) - np.trace(Pp @ Mi)
        uv = r - np.trace(np.linalg.inv(np.eye(r) + (B.T * w) @ B))
        assert gap <= rv + 1e-12 and rv <= uv + 1e-12
    t = df.row_tails(L, W)
    lb, _, _ = to.worst_gap_lb(L, W, s, [np.ones(25), np.eye(25)[int(np.argmax(t))] + 1e-6])
    rval, rub, wr = to.tail_variance(L, W, s)
    _, uub = to.tail_utility(L, W, s)
    assert lb <= rub * (1 + 1e-9) and rval <= rub + 1e-12
    assert rval <= uub * (1 + 1e-9)
    assert rub <= s * t.max() * (1 + 1e-6) + 1e-12
    assert abs(wr.sum() - s) < 1e-9 * s


def test_tail_variance_gradient():
    """The gradient of tr(P_perp g(M(w))) is ||P_perp (I + M)^{-1} l_i||^2 (finite differences)."""
    rng = np.random.default_rng(3)
    L = rng.standard_normal((12, 5))
    W, _ = to.qrcp_basis(L, 2)
    Pp = np.eye(5) - W @ W.T
    f = lambda w: 3 - np.trace(Pp @ np.linalg.inv(np.eye(5) + (L.T * w) @ L))  # noqa: E731
    w = rng.random(12)
    Mi = np.linalg.inv(np.eye(5) + (L.T * w) @ L)
    g = np.einsum("ij,ij->i", L @ Mi @ Pp, L @ Mi @ Pp)
    h = 1e-6
    fd = np.array([(f(w + h * e) - f(w - h * e)) / (2 * h) for e in np.eye(12)])
    assert np.allclose(fd, g, rtol=1e-5, atol=1e-8)


# --------------------------------------------------------------------------------------
# the D-criterion bracket (Step 7.2 uses it)
# --------------------------------------------------------------------------------------
def _logdet(A):
    return float(np.linalg.slogdet(A)[1])


def _trace_log_perp(L, W, w):
    r = L.shape[1]
    lam, V = np.linalg.eigh((L.T * w) @ L)
    Pp = np.eye(r) - W @ W.T
    return float(np.trace(Pp @ (V * np.log1p(np.maximum(lam, 0))) @ V.T))


def test_compression_gap_D_value_and_gradient():
    rng = np.random.default_rng(21)
    L = rng.standard_normal((14, 6)) * np.linspace(2, 0.3, 6)
    W = np.linalg.qr(rng.standard_normal((6, 2)))[0]
    w = rng.uniform(0.1, 1.0, 14)
    f, grad = to.compression_gap(L, W, w, crit="D")
    LW = L @ W
    ref = _logdet(np.eye(6) + (L.T * w) @ L) - _logdet(np.eye(2) + (LW.T * w) @ LW)
    assert f == pytest.approx(ref, rel=1e-12, abs=1e-12)
    assert f >= 0
    h = 1e-6
    for i in (0, 7, 13):
        e = np.zeros(14)
        e[i] = h
        fd = (to.compression_gap(L, W, w + e, "D")[0] - to.compression_gap(L, W, w - e, "D")[0]) / (2 * h)
        assert abs(fd - grad[i]) < 1e-6 * max(1.0, abs(fd))
    with pytest.raises(ValueError):
        to.compression_gap(L, W, w, crit="E")


def test_tail_variance_D_gradient_by_finite_differences():
    """The Daleckii--Krein gradient of tr(P_perp log(I + M(w)) P_perp)."""
    rng = np.random.default_rng(22)
    L = rng.standard_normal((16, 6)) * np.linspace(3, 0.2, 6)
    W = np.linalg.qr(rng.standard_normal((6, 2)))[0]
    w = rng.uniform(0.05, 1.0, 16)
    # reuse the objective through a one-step ascent call: evaluate the closure directly instead
    r = 6
    Pp = np.eye(r) - W @ W.T
    lam, V = np.linalg.eigh((L.T * w) @ L)
    G = to._dd_log1p(lam) * (V.T @ Pp @ V)
    grad = np.einsum("ij,jk,ik->i", L @ V, G, L @ V)
    h = 1e-6
    for i in (0, 9, 15):
        e = np.zeros(16)
        e[i] = h
        fd = (_trace_log_perp(L, W, w + e) - _trace_log_perp(L, W, w - e)) / (2 * h)
        assert abs(fd - grad[i]) < 1e-6 * max(1.0, abs(fd))


def test_dd_log1p_ties():
    lam = np.array([0.0, 1.0, 1.0 + 1e-13, 4.0])
    D = to._dd_log1p(lam)
    assert D[1, 2] == pytest.approx(1 / 2, rel=1e-9)
    assert D[0, 3] == pytest.approx(np.log(5) / 4, rel=1e-12)
    assert D[0, 0] == pytest.approx(1.0)


@pytest.mark.parametrize("s", [1e-3, 1.0, 30.0])
def test_D_chain(s):
    """Pointwise: U_D - U_D^Q <= tr(P_perp log(I+M) P_perp) <= log det(I + B^T W B) (v1, prop:1 for
    phi = log(1+x)); after maximization E_lb <= R^* <= U^*(B) <= s rho, certified."""
    rng = np.random.default_rng(23)
    L = rng.standard_normal((25, 7)) * np.linspace(4, 0.2, 7)
    W, _ = to.qrcp_basis(L, 3)
    B = L - (L @ W) @ W.T
    for _ in range(20):
        w = s * rng.dirichlet(np.ones(25) * 0.3)
        gap, _ = to.compression_gap(L, W, w, "D")
        rv = _trace_log_perp(L, W, w)
        uv = _logdet(np.eye(7) + (B.T * w) @ B)
        assert -1e-12 <= gap <= rv + 1e-12 and rv <= uv + 1e-12
    t = df.row_tails(L, W)
    lb, _, _ = to.worst_gap_lb(L, W, s, [np.ones(25), np.eye(25)[int(np.argmax(t))] + 1e-6],
                               crit="D")
    rval, rub, wr = to.tail_variance(L, W, s, crit="D")
    uval, uub = to.tail_utility(L, W, s, crit="D")
    assert lb <= rub * (1 + 1e-9) and rval <= rub + 1e-12
    assert rval <= uub * (1 + 1e-9) and uval <= uub + 1e-12
    assert uub <= s * t.max() * (1 + 1e-6) + 1e-12
    assert abs(wr.sum() - s) < 1e-9 * s
