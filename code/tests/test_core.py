"""Unit tests for dtoed.criteria / deflation / estimators / benchmarks."""
import itertools

import numpy as np
import pytest

from dtoed import benchmarks as bm
from dtoed import criteria as cr
from dtoed import deflation as dfl
from dtoed import estimators as est


@pytest.fixture
def rng():
    return np.random.default_rng(20261214)


def test_hessian_is_sum_of_outer_products(rng):
    Ft = rng.standard_normal((7, 5))
    w = rng.random(7)
    H = sum(w[i] * np.outer(Ft[i], Ft[i]) for i in range(7))
    assert np.allclose(cr.hessian(Ft, w), H)


@pytest.mark.parametrize("phi,slope", [(cr.G, 1.0), (cr.LOG1P, 1.0), (cr.shifted(0.2), 5.0),
                                       (cr.power_density(0.75), 1 / 0.75)])
def test_admissible_representation_and_slope(phi, slope):
    x = np.array([0.0, 1e-3, 0.3, 1.0, 7.0, 150.0])
    if phi.f_closed is not None:
        assert np.allclose(phi(x), phi.from_representation(x), rtol=1e-9, atol=1e-12)
    assert phi.slope == pytest.approx(slope, rel=1e-9)
    # concavity bound phi(x) <= slope * x
    assert np.all(phi(x) <= slope * x + 1e-12)


def test_atoms_plus_density_counted_once():
    # unit atom at 1 plus unit density on [1, 2]: phi(x) = x/(x+1) + x log((x+2)/(x+1))
    phi = cr.Admissible("mixed", atoms=((1.0, 1.0),), density=lambda t: 1.0, support=(1.0, 2.0))
    x = 0.01
    exact = x / (x + 1) + x * np.log((x + 2) / (x + 1))
    assert phi.from_representation(x)[0] == pytest.approx(exact, rel=1e-9)
    assert exact == pytest.approx(0.016782834, rel=1e-7)
    # atom (0.25, 1) plus density t on (0, 1): int t^{-3/2} d nu = 8 + 2
    psi = cr.Admissible("mixed-pow", atoms=((0.25, 1.0),), density=lambda t: t,
                        support=(0.0, 1.0), power_exponent=1.0)
    assert psi.tail_integral_c() == pytest.approx(10.0, rel=1e-8)


def test_mixture_closed_form():
    m = cr.mixture([(2.0, cr.G), (0.5, cr.shifted(0.1))], beta=0.3)
    x = np.linspace(0, 20, 9)
    assert np.allclose(m(x), m.from_representation(x))
    assert m.slope == pytest.approx(0.3 + 2.0 + 0.5 / 0.1)


def test_Q_constructions(rng):
    Ft = bm.decaying(30, 12, rng, alpha=1.0)
    for Q in (dfl.Q_svd(Ft, 4), dfl.Q_piv(Ft, 4), dfl.Q_random(12, 4, rng)):
        assert np.allclose(Q.T @ Q, np.eye(4), atol=1e-12)
    # pivoted QR: the first k pivot rows lie in range(Q), so their tails vanish
    import scipy.linalg as sla
    _, _, piv = sla.qr(Ft.T, mode="economic", pivoting=True)
    tl = dfl.tails(Ft, dfl.Q_piv(Ft, 4))
    assert np.all(tl[piv[:4]] < 1e-24)
    # SVD minimizes the sum of tails (Eckart-Young), so sum(tails_svd) <= sum(tails_piv)
    assert dfl.tails(Ft, dfl.Q_svd(Ft, 4)).sum() <= tl.sum() + 1e-12


def test_estimator_exactly_unbiased_by_enumeration(rng):
    n, p, k = 6, 5, 2
    Ft = rng.standard_normal((p, n))
    w = bm.dirichlet(p, 2.0, rng)
    Q = dfl.Q_random(n, k, rng)
    Z = np.array(list(itertools.product([-1.0, 1.0], repeat=n))).T  # all 2^n probes
    for phi in (cr.G, cr.LOG1P):
        assert est.U_hat(Ft, w, Q, Z, phi) == pytest.approx(cr.U(Ft, w, phi), rel=1e-12)


def test_error_identity(rng):
    n, p, k, N = 9, 6, 3, 4
    Ft = rng.standard_normal((p, n))
    w = bm.dirichlet(p, 3.0, rng)
    Q = dfl.Q_random(n, k, rng)
    Z = est.rademacher(n, N, rng)
    Pp = np.eye(n) - Q @ Q.T
    for phi in (cr.G, cr.LOG1P, cr.shifted(0.05)):
        R = Pp @ cr.matfun(cr.hessian(Ft, w), phi) @ Pp
        lhs = est.U_hat(Ft, w, Q, Z, phi) - cr.U(Ft, w, phi)
        assert lhs == pytest.approx(np.trace(est.E_N(Z) @ R), abs=1e-11)


def test_q_tilde_matches_definition(rng):
    B = rng.standard_normal((5, 8))
    Z = est.rademacher(8, 3, rng)
    E = est.E_N(Z)
    K = np.array([[B[i] @ E @ B[j] / np.linalg.norm(B[i]) / np.linalg.norm(B[j])
                   for j in range(5)] for i in range(5)])
    assert est.q_tilde(B, Z) == pytest.approx(np.max(np.abs(K)))
    assert est.q_tilde_of(B, E) == pytest.approx(np.max(np.abs(K)))


def test_N_required():
    for a in (0.01, 0.1, 0.5, 1.0, 3.0):
        for tp in (1.0, 10.0, 37.3):
            N = est.N_required(a, tp)
            r = lambda N: 2 * np.sqrt(tp / N) + 2 * tp / N  # noqa: E731
            assert r(N) <= a and (N == 1 or r(N - 1) > a)
            if a <= 1:
                assert N <= np.ceil((4 + 2 * np.sqrt(3)) * tp / a**2)


def test_r_N_levels():
    for p in (1, 5, 100):
        for delta in (0.01, 0.5):
            assert est.tp_level(p, delta) <= est.t_level(p, delta)
            for N in (1, 10, 1000):
                assert est.r_N(N, p, delta) <= est.r_N_v1(N, p, delta)


def test_Q_guard():
    rng = np.random.default_rng(0)
    Ft = rng.standard_normal((3, 10))
    import pytest
    with pytest.raises(ValueError):
        dfl.Q_svd(Ft, 4)
    with pytest.raises(ValueError):
        dfl.Q_piv(Ft, 4)