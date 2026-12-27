"""Unit tests for dtoed.certify (the a posteriori certificate of the Phase 5 note, thm:cert)."""
import math

import numpy as np
import pytest

from dtoed import certify as cf
from dtoed import optimizers as opt
from dtoed import reduced as rd


@pytest.fixture
def rng():
    return np.random.default_rng(20261214)


def _instance(rng, p=24, n=40, decay=0.75):
    U, _ = np.linalg.qr(rng.standard_normal((p, p)))
    V, _ = np.linalg.qr(rng.standard_normal((n, p)))
    s = 3.0 * decay ** np.arange(p)
    return rd.Reduced.from_Ft((U * s) @ V.T)


def _rademacher(rng, n, N):
    return rng.choice(np.array([-1.0, 1.0]), size=(n, N))


def _full_grad(red, w):
    """||u_i||^2 = a_i^T M(w)^{-2} a_i, computed in the full n-dimensional space."""
    Ft = red.L @ red.V.T
    M = np.eye(red.n) + (Ft.T * w) @ Ft
    U = np.linalg.solve(M, Ft.T)
    return np.sum(U * U, axis=0)


def test_r_level_and_spending():
    assert cf.r_level(4.0, 100) == pytest.approx(2 * 0.2 + 0.08)
    d = [cf.spending(j, 0.05) for j in range(1, 200001)]
    assert sum(d) == pytest.approx(0.05, rel=1e-4)
    assert all(a > b for a, b in zip(d, d[1:]))


def test_true_gap_matches_full_space(rng):
    red = _instance(rng)
    s = 6.0
    for _ in range(3):
        w = rng.dirichlet(np.ones(red.p)) * s
        g = _full_grad(red, w)
        assert cf.true_gap_A(red.L, w, s) == pytest.approx(s * g.max() - w @ g, rel=1e-10)


@pytest.mark.parametrize("k", [0, 3, 8])
def test_gradient_estimate_is_unbiased(rng, k):
    red = _instance(rng)
    s = 6.0
    w = rng.dirichlet(np.ones(red.p)) * s
    Qt = red.Qt_svd(k)
    g = _full_grad(red, w)
    reps, Np = 400, 50
    acc = np.zeros(red.p)
    for _ in range(reps):
        Zt = red.probes(_rademacher(rng, red.n, Np), Qt)
        acc += cf.a_posteriori_A(red.L, w, s, Qt, Zt, 0.1).grad_hat
    est = acc / reps
    # the exact deflated part is reproduced; the rest averages to ||c_i||^2
    assert np.max(np.abs(est - g) / g) < 0.05


def test_coverage_and_tightness(rng):
    red = _instance(rng)
    s, delta, Np = 6.0, 0.2, 200
    wstar = opt.minimize_simplex(opt.TraceInv(red.L, const=float(red.n - red.r)),
                                 red.p, s, tol=1e-12, maxit=300).w
    f = opt.TraceInv(red.L, const=float(red.n - red.r))
    phistar = f.value(wstar)
    fails = 0
    trials = 300
    for t in range(trials):
        k = (0, 2, 6)[t % 3]
        Qt = red.Qt_svd(k)
        w = rng.dirichlet(np.ones(red.p) * 0.3) * s
        Zt = red.probes(_rademacher(rng, red.n, Np), Qt)
        c = cf.a_posteriori_A(red.L, w, s, Qt, Zt, delta)
        gap = cf.true_gap_A(red.L, w, s)
        excess = f.value(w) - phistar
        assert gap >= excess - 1e-10            # convexity: the gap bounds the excess
        g = _full_grad(red, w)
        on_event = np.all(c.lower <= g + 1e-12) and np.all(g <= c.upper + 1e-12)
        if not on_event:
            fails += 1
            continue
        assert c.bound >= gap - 1e-10           # thm:cert(b)
        # thm:cert(c): tightness, with omega_i = ||c_i||^2 = ||u_i||^2 - ||Q^T u_i||^2
        Pu = red.L @ np.linalg.solve(np.eye(red.r) + (red.L.T * w) @ red.L, Qt) if k else 0.0
        om = g - (np.sum(Pu * Pu, axis=1) if k else 0.0)
        r = c.radius
        assert c.bound <= gap + 2 * r / (1 - r) * s * om.max() + 2 * r / (1 + r) * (w @ om) + 1e-10
    # the event has probability >= 1 - delta; allow a generous binomial margin
    assert fails <= trials * delta


def test_radius_at_least_one_gives_infinite_bound(rng):
    red = _instance(rng)
    w = np.full(red.p, 1.0)
    Zt = red.probes(_rademacher(rng, red.n, 2), red.Qt_svd(0))
    c = cf.a_posteriori_A(red.L, w, float(red.p), red.Qt_svd(0), Zt, 0.05)
    assert c.radius >= 1 and math.isinf(c.bound)
