"""Unit tests for operators.PDEForward: the matrix-free Ft equals the assembled one."""
import numpy as np
import pytest

from dtoed import linop
from dtoed import operators as op


@pytest.fixture
def rng():
    return np.random.default_rng(20261215)


def _setup(N=12, rannacher=2, sensors=None, steps=(5, 2, 9), sigma=0.05):
    g = op.Grid(N)
    model = op.AdvectionDiffusion(g, kappa=1e-2, dt=0.02, rannacher=rannacher)
    prior = op.BilaplacianPrior(g, ell=0.25)
    sens = op.sensors_grid(g, 3) if sensors is None else np.asarray(sensors)
    F = op.PDEForward(model, prior, sens, list(steps), sigma)
    tb = op.assemble_Ft(model, prior, sens, list(steps), sigma)
    return F, tb


def _relerr(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


@pytest.mark.parametrize("rannacher", [0, 2])
@pytest.mark.parametrize("N", [10, 16])
def test_matvec_and_rmatvec_equal_assembled(rng, rannacher, N):
    F, tb = _setup(N=N, rannacher=rannacher)
    assert (F.p, F.n) == tb.Ft.shape
    assert F.obs_steps == tb.obs_steps
    assert np.array_equal(F.row_sensor, tb.row_sensor)
    assert np.array_equal(F.row_time, tb.row_time)
    x, X = rng.standard_normal(F.n), rng.standard_normal((F.n, 4))
    y, Y = rng.standard_normal(F.p), rng.standard_normal((F.p, 3))
    assert F.matvec(x).shape == (F.p,)
    assert F.rmatvec(y).shape == (F.n,)
    assert _relerr(F.matvec(x), tb.Ft @ x) < 1e-12
    assert _relerr(F.matvec(X), tb.Ft @ X) < 1e-12
    assert _relerr(F.rmatvec(y), tb.Ft.T @ y) < 1e-12
    assert _relerr(F.rmatvec(Y), tb.Ft.T @ Y) < 1e-12
    # a vector and the same vector as a one-column block give the same result
    assert np.allclose(F.matvec(x[:, None])[:, 0], F.matvec(x), rtol=0, atol=1e-14 *
                       np.abs(F.matvec(x)).max())


def test_whole_operator_both_ways(rng):
    F, tb = _setup(N=10)
    assert _relerr(F.matvec(np.eye(F.n)), tb.Ft) < 1e-12
    assert _relerr(F.rmatvec(np.eye(F.p)).T, tb.Ft) < 1e-12
    assert F.counter.snapshot() == (F.n, F.p)


def test_adjoint_identity(rng):
    F, _ = _setup(N=14, steps=(3, 11))
    for _ in range(5):
        x, y = rng.standard_normal(F.n), rng.standard_normal(F.p)
        Fx, Fty = F.matvec(x), F.rmatvec(y)
        assert abs(Fx @ y - x @ Fty) <= 1e-12 * np.linalg.norm(Fx) * np.linalg.norm(y)


def test_counters_per_column(rng):
    F, _ = _setup(N=10)
    F.matvec(rng.standard_normal(F.n))
    F.matvec(rng.standard_normal((F.n, 3)))
    F.rmatvec(rng.standard_normal((F.p, 4)))
    F.rmatvec(rng.standard_normal(F.p))
    assert F.counter.snapshot() == (4, 5)
    F.matvec(np.zeros((F.n, 0)))
    assert F.counter.snapshot() == (4, 5)
    F.counter.reset()
    assert F.counter.total == 0


def test_is_forward_operator_and_mw_operator_works(rng):
    F, tb = _setup(N=10)
    assert isinstance(F, linop.ForwardOperator)
    w = rng.random(F.p)
    X = rng.standard_normal((F.n, 2))
    M = np.eye(F.n) + tb.Ft.T @ (w[:, None] * tb.Ft)
    assert _relerr(linop.MwOperator(F, w) @ X, M @ X) < 1e-12
    assert F.counter.snapshot() == (2, 2)


def test_repeated_sensors_and_unsorted_steps(rng):
    g = op.Grid(10)
    sens = [5, 37, 5, 80]                       # a repeated sensor: two equal rows per time
    F, tb = _setup(N=10, sensors=sens, steps=(7, 1, 4))
    assert F.obs_steps == [1, 4, 7]
    Y = rng.standard_normal((F.p, 2))
    assert _relerr(F.rmatvec(Y), tb.Ft.T @ Y) < 1e-12
    Fx = F.matvec(rng.standard_normal(g.n))
    assert np.array_equal(Fx[0::4], Fx[2::4])


def test_rejects_bad_input():
    F, _ = _setup(N=10)
    with pytest.raises(ValueError):
        F.matvec(np.ones(F.n + 1))
    with pytest.raises(ValueError):
        F.rmatvec(np.ones((F.p + 1, 2)))
    g = op.Grid(10)
    model = op.AdvectionDiffusion(g, kappa=1e-2, dt=0.02)
    prior = op.BilaplacianPrior(g)
    with pytest.raises(ValueError):
        op.PDEForward(model, prior, [3, 4], [2, 2], 0.1)     # repeated observation step
    with pytest.raises(ValueError):
        op.PDEForward(model, prior, [3, 4], [0, 2], 0.1)     # step 0
    with pytest.raises(ValueError):
        op.PDEForward(model, op.BilaplacianPrior(op.Grid(8)), [3, 4], [2], 0.1)


def test_pde_forward_matches_build_testbed(rng):
    kw = dict(N=12, kappa=1e-2, n_sensors_side=3, obs_times=(0.04, 0.1, 0.2), dt=0.02,
              sigma=0.02)
    F = op.pde_forward(**kw)
    tb = op.build_testbed(**kw)
    assert isinstance(F, op.PDEForward)
    assert (F.p, F.n) == tb.Ft.shape
    X = rng.standard_normal((F.n, 3))
    Y = rng.standard_normal((F.p, 2))
    assert _relerr(F.matvec(X), tb.Ft @ X) < 1e-12
    assert _relerr(F.rmatvec(Y), tb.Ft.T @ Y) < 1e-12
    assert [b.tolist() for b in F.sensor_blocks()] == [b.tolist() for b in tb.sensor_blocks()]
