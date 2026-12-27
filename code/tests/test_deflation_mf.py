"""Unit tests for the matrix-free deflation bases of dtoed.deflation (Step 7.1).

Each basis is compared with its dense reference, and every solve count with the formula in
its docstring:
  Q_rsvd_mf          (power + 1) ell forward + (power + 1) ell adjoint, ell = min(k + o, p, n)
  Q_sketch_pivot_mf  ell + k forward (ell without Ft Q) + k adjoint
  Q_piv_mf           p adjoint
"""
import numpy as np
import pytest
import scipy.linalg as sla

from dtoed import benchmarks as bm
from dtoed import deflation as df
from dtoed import linop
from dtoed import operators as op
from dtoed import reduced as rd
from dtoed import tailopt as to


@pytest.fixture
def rng():
    return np.random.default_rng(20261215)


def _sin_max_angle(A, B):
    return float(np.sin(sla.subspace_angles(A, B).max()))


def _low_rank(rng, p, n, r, decay=0.6):
    U = np.linalg.qr(rng.standard_normal((p, r)))[0]
    V = np.linalg.qr(rng.standard_normal((n, r)))[0]
    return (U * decay ** np.arange(r)) @ V.T


class _FixedDraw:
    """Stands in for a generator in tailopt.sketch_pivot: returns a prescribed sketch."""

    def __init__(self, M):
        self.M = M

    def standard_normal(self, shape):
        assert tuple(shape) == self.M.shape
        return self.M


# --- randomized SVD -----------------------------------------------------------------------
@pytest.mark.parametrize("alpha,k,tol", [(2.0, 3, 1e-3), (2.0, 8, 2e-2), (3.0, 8, 2e-3),
                                         (3.0, 15, 5e-2)])
def test_rsvd_close_to_svd(rng, alpha, k, tol):
    Ft = bm.decaying(60, 80, rng, alpha=alpha)
    F = linop.DenseForward(Ft)
    Q, FQ = df.Q_rsvd_mf(F, k, rng=np.random.default_rng(1))
    Qs = df.Q_svd(Ft, k)
    assert Q.shape == (80, k) and FQ.shape == (60, k)
    assert np.allclose(Q.T @ Q, np.eye(k), atol=1e-13)
    assert np.allclose(FQ, Ft @ Q, rtol=0, atol=1e-13 * np.abs(Ft).max())
    assert _sin_max_angle(Q, Qs) < tol
    ratio = df.rho(Ft, Q) / df.rho(Ft, Qs)
    assert 0.9 < ratio < 1.1


@pytest.mark.parametrize("power", [0, 1, 2])
@pytest.mark.parametrize("k,oversample", [(5, 10), (12, 0), (4, 3)])
def test_rsvd_exact_when_rank_within_sketch(rng, power, k, oversample):
    r = min(k + oversample, 12)
    Ft = _low_rank(rng, 40, 50, r)
    F = linop.DenseForward(Ft)
    Q, FQ = df.Q_rsvd_mf(F, k, oversample=oversample, power=power,
                         rng=np.random.default_rng(2))
    Qs = df.Q_svd(Ft, k)
    assert np.abs(Q @ Q.T - Qs @ Qs.T).max() < 1e-10
    assert df.rho(Ft, Q) == pytest.approx(df.rho(Ft, Qs), rel=1e-9, abs=1e-14)
    assert np.allclose(FQ, Ft @ Q, rtol=0, atol=1e-13)
    ell = k + oversample
    assert F.counter.snapshot() == ((power + 1) * ell, (power + 1) * ell)
    assert F.counter.total == (2 * power + 2) * ell


def test_rsvd_sketch_capped_and_k_zero(rng):
    Ft = rng.standard_normal((9, 30))
    F = linop.DenseForward(Ft)
    Q, FQ = df.Q_rsvd_mf(F, 6, oversample=10, power=1, rng=rng)   # ell = min(16, 9, 30) = 9
    assert F.counter.snapshot() == (2 * 9, 2 * 9)
    assert np.abs(Q @ Q.T - df.Q_svd(Ft, 6) @ df.Q_svd(Ft, 6).T).max() < 1e-10
    F.counter.reset()
    Q0, FQ0 = df.Q_rsvd_mf(F, 0, rng=rng)
    assert Q0.shape == (30, 0) and FQ0.shape == (9, 0) and F.counter.total == 0
    with pytest.raises(ValueError):
        df.Q_rsvd_mf(F, 10, rng=rng)


def test_rsvd_on_pde_operator():
    # p = 48, n = 196; the spectrum decays slowly at this size (sigma_16 / sigma_1 ~ 0.09)
    kw = dict(N=14, kappa=1e-1, n_sensors_side=4, obs_times=(0.1, 0.2, 0.3), dt=0.02,
              sigma=0.02)
    F = op.pde_forward(**kw)
    Ft = op.build_testbed(**kw).Ft
    k, o = 8, 10
    Q, FQ = df.Q_rsvd_mf(F, k, oversample=o, power=1, rng=np.random.default_rng(3))
    Qs = df.Q_svd(Ft, k)
    assert np.allclose(Q.T @ Q, np.eye(k), atol=1e-13)
    assert np.abs(FQ - Ft @ Q).max() < 1e-12 * np.abs(Ft).max()
    assert _sin_max_angle(Q, Qs) < 0.05
    assert df.rho(Ft, Q) / df.rho(Ft, Qs) == pytest.approx(1.0, abs=0.02)
    assert F.counter.snapshot() == (2 * (k + o), 2 * (k + o))
    # a sketch as large as p (ell = min(k + o, p, n) = p) captures range Ft^T exactly
    F.counter.reset()
    Q, _ = df.Q_rsvd_mf(F, k, oversample=100, power=0, rng=np.random.default_rng(4))
    assert np.abs(Q @ Q.T - Qs @ Qs.T).max() < 1e-9
    assert F.counter.snapshot() == (F.p, F.p)


# --- sketch-then-pivot --------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(5))
def test_sketch_pivot_same_draw_on_reduced_factor(rng, seed):
    """F = DenseForward(L): the same generator state gives the same pivots and basis."""
    L = bm.decaying(50, 12, rng, alpha=1.0)
    k, ell = 5, 15
    W, piv = to.sketch_pivot(L, k, ell, np.random.default_rng(seed))
    F = linop.DenseForward(L)
    Q, FQ, piv_mf = df.Q_sketch_pivot_mf(F, k, ell, np.random.default_rng(seed))
    assert np.array_equal(piv_mf, piv)
    assert np.allclose(np.abs(np.sum(Q * W, axis=0)), 1.0, atol=1e-12)   # same columns up to sign
    assert np.allclose(FQ, L @ Q, rtol=0, atol=1e-14)
    assert F.counter.snapshot() == (ell + k, k)


@pytest.mark.parametrize("seed", range(5))
def test_sketch_pivot_full_space_agrees_through_V(rng, seed):
    """Ft = L V^T with n > r: pivots agree with tailopt.sketch_pivot(L) for Omega_r = Omega V,
    and span Q = V span W."""
    Ft = bm.decaying(50, 70, rng, alpha=1.0)
    red = rd.Reduced.from_Ft(Ft)
    k, ell = 6, 16
    Om = np.random.default_rng(seed).standard_normal((ell, Ft.shape[1]))
    W, piv = to.sketch_pivot(red.L, k, ell, _FixedDraw(Om @ red.V))
    F = linop.DenseForward(Ft)
    Q, FQ, piv_mf = df.Q_sketch_pivot_mf(F, k, ell, np.random.default_rng(seed))
    assert np.array_equal(piv_mf, piv)
    VW = red.V @ W
    assert np.abs(Q @ Q.T - VW @ VW.T).max() < 1e-12
    assert np.allclose(df.tails(Ft, Q), df.row_tails(red.L, W), rtol=1e-9, atol=1e-14)
    assert np.allclose(FQ, Ft @ Q, rtol=0, atol=1e-14)
    assert np.allclose(Q.T @ Q, np.eye(k), atol=1e-13)
    assert F.counter.snapshot() == (ell + k, k)


def test_sketch_pivot_counts_without_FQ_and_errors(rng):
    Ft = bm.decaying(30, 40, rng, alpha=1.0)
    F = linop.DenseForward(Ft)
    Q, FQ, piv = df.Q_sketch_pivot_mf(F, 4, 9, rng, with_FQ=False)
    assert FQ is None and Q.shape == (40, 4) and len(set(piv.tolist())) == 4
    assert F.counter.snapshot() == (9, 4)
    # the basis spans the chosen rows exactly
    A = Ft[piv].T
    assert np.abs(A - Q @ (Q.T @ A)).max() < 1e-13
    assert np.allclose(df.tails(Ft, Q)[piv], 0.0, atol=1e-14)
    with pytest.raises(ValueError):
        df.Q_sketch_pivot_mf(F, 5, 4, rng)
    F.counter.reset()
    Q0, FQ0, piv0 = df.Q_sketch_pivot_mf(F, 0, 5, rng)
    assert Q0.shape == (40, 0) and FQ0.shape == (30, 0) and len(piv0) == 0
    assert F.counter.total == 0


# --- exact greedy pivoting ----------------------------------------------------------------
@pytest.mark.parametrize("k", [1, 5, 12])
def test_piv_mf_equals_dense_piv(rng, k):
    Ft = bm.decaying(25, 40, rng, alpha=1.0)
    F = linop.DenseForward(Ft)
    Q, FQ = df.Q_piv_mf(F, k)
    Qd = df.Q_piv(Ft, k)
    assert np.abs(Q @ Q.T - Qd @ Qd.T).max() < 1e-12
    assert np.allclose(df.tails(Ft, Q), df.tails(Ft, Qd), rtol=1e-10, atol=1e-15)
    assert np.allclose(FQ, Ft @ Q, rtol=0, atol=1e-14)
    assert F.counter.snapshot() == (0, 25)


def test_piv_mf_k_zero_is_free(rng):
    F = linop.DenseForward(rng.standard_normal((7, 9)))
    Q, FQ = df.Q_piv_mf(F, 0)
    assert Q.shape == (9, 0) and FQ.shape == (7, 0) and F.counter.total == 0
