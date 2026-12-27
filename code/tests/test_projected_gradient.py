"""Unit tests for optimizers.projected_gradient (spectral projected gradient on W_s)."""
import numpy as np
import pytest

from dtoed import optimizers as opt


@pytest.fixture
def rng():
    return np.random.default_rng(20261215)


class _FirstOrder:
    """Wraps an objective, exposing only value and value_grad, and records every point."""

    def __init__(self, obj):
        self._obj = obj
        self.points = []

    def value(self, w):
        self.points.append(np.array(w))
        return self._obj.value(w)

    def value_grad(self, w):
        self.points.append(np.array(w))
        return self._obj.value_grad(w)


def _objective(crit, L):
    return opt.TraceInv(L, const=2.0) if crit == "A" else opt.LogDet(L)


@pytest.mark.parametrize("crit", ["A", "D"])
@pytest.mark.parametrize("s", [1.0, 10.0, 100.0])
@pytest.mark.parametrize("shape", [(20, 5), (32, 7), (40, 10)])
def test_reaches_sqp_optimum(rng, crit, s, shape):
    p, r = shape
    L = rng.standard_normal((p, r)) * (0.8 ** np.arange(r))
    obj = _objective(crit, L)
    ref = opt.minimize_simplex(obj, p, s)
    assert ref.gap <= 1e-10 * max(1.0, abs(ref.f))
    wrapped = _FirstOrder(obj)
    assert not hasattr(wrapped, "value_grad_hess")
    res = opt.projected_gradient(wrapped, p, s)
    assert res.converged
    assert res.gap <= 1e-9 * max(1.0, abs(res.f))
    assert abs(res.f - ref.f) <= 1e-8 * max(1.0, abs(ref.f))
    # both values are within their certified gaps of the same optimum
    assert abs(res.f - ref.f) <= max(res.gap, ref.gap) + 1e-13 * max(1.0, abs(ref.f))
    # the returned values are those of the objective at the returned weights
    f, g = obj.value_grad(res.w)
    assert res.f == pytest.approx(f, rel=1e-14)
    assert res.gap == pytest.approx(opt.fw_gap(res.w, g, s), rel=1e-12, abs=1e-15)
    # every point evaluated (iterates and line-search trials) lies in W_s
    P = np.array(wrapped.points)
    assert P.min() >= 0.0
    assert np.allclose(P.sum(axis=1), s, rtol=1e-12)
    # history: one entry per iterate, evaluation counts consistent
    assert len(res.history) == res.iters + 1
    assert res.history[-1][4] == len(wrapped.points)


@pytest.mark.parametrize("crit", ["A", "D"])
def test_fw_gap_certifies_every_iterate(rng, crit):
    p, r, s = 30, 8, 5.0
    L = rng.standard_normal((p, r)) * (0.75 ** np.arange(r))
    obj = _objective(crit, L)
    ref = opt.minimize_simplex(obj, p, s)
    assert ref.gap <= 1e-10 * max(1.0, abs(ref.f))
    # f* <= ref.f, so f - f* <= gap implies f - ref.f <= gap, for every iterate
    res = opt.projected_gradient(obj, p, s, tol=1e-10)
    assert res.converged and len(res.history) > 3
    fuzz = 1e-13 * max(1.0, abs(ref.f))
    for it, f, gap, support, nfev in res.history:
        assert f - ref.f <= gap + fuzz
        assert f - ref.f >= -ref.gap - fuzz            # and no iterate beats the optimum
    assert res.history[0][2] > 1e3 * res.gap           # the certificate was not trivial


def test_starting_point_step_and_iteration_limit(rng):
    p, r, s = 25, 6, 3.0
    L = rng.standard_normal((p, r))
    obj = opt.TraceInv(L)
    ref = opt.minimize_simplex(obj, p, s)
    # an infeasible start is projected onto W_s; an explicit first step is used
    w0 = rng.standard_normal(p)
    res = opt.projected_gradient(obj, p, s, w0=w0, step0=0.1)
    assert res.converged and abs(res.f - ref.f) <= 1e-8 * max(1.0, abs(ref.f))
    assert res.w.min() >= 0 and res.w.sum() == pytest.approx(s, rel=1e-12)
    # a vertex start
    w0 = np.zeros(p)
    w0[3] = s
    res = opt.projected_gradient(obj, p, s, w0=w0)
    assert res.converged and abs(res.f - ref.f) <= 1e-8 * max(1.0, abs(ref.f))
    # the iteration limit is respected and reported as not converged
    res = opt.projected_gradient(obj, p, s, iters=2, tol=0.0)
    assert not res.converged and res.iters == 2 and len(res.history) == 3
    assert res.f <= res.history[0][1]


def test_single_candidate_is_trivially_optimal(rng):
    L = rng.standard_normal((1, 4))
    res = opt.projected_gradient(opt.LogDet(L), 1, 2.0)
    assert res.converged and res.iters == 0 and res.w.tolist() == [2.0]
