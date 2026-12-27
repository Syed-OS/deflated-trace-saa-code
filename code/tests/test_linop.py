"""Unit tests for dtoed.linop: the operator protocol, solve counting and M_w."""
import numpy as np
import pytest

from dtoed import linop


@pytest.fixture
def rng():
    return np.random.default_rng(20261215)


def test_dense_forward_is_a_forward_operator(rng):
    F = linop.DenseForward(rng.standard_normal((6, 9)))
    assert isinstance(F, linop.ForwardOperator)
    assert (F.p, F.n) == (6, 9)


def test_counts_are_per_column(rng):
    F = linop.DenseForward(rng.standard_normal((6, 9)))
    F.matvec(rng.standard_normal(9))
    F.matvec(rng.standard_normal((9, 4)))
    F.rmatvec(rng.standard_normal((6, 3)))
    assert F.counter.snapshot() == (5, 3)
    assert F.counter.total == 8
    F.counter.reset()
    assert F.counter.snapshot() == (0, 0)


def test_matvec_and_adjoint(rng):
    A = rng.standard_normal((6, 9))
    F = linop.DenseForward(A)
    x, y = rng.standard_normal(9), rng.standard_normal(6)
    assert np.allclose(F.matvec(x), A @ x)
    assert F.matvec(x) @ y == pytest.approx(x @ F.rmatvec(y), rel=1e-13)


@pytest.mark.parametrize("cols", [None, 1, 5])
def test_Mw_operator(rng, cols):
    A = rng.standard_normal((7, 10))
    w = rng.random(7)
    F = linop.DenseForward(A)
    M = np.eye(10) + A.T @ np.diag(w) @ A
    X = rng.standard_normal(10) if cols is None else rng.standard_normal((10, cols))
    Mop = linop.MwOperator(F, w)
    assert np.allclose(Mop @ X, M @ X, atol=1e-13)
    b = 1 if cols is None else cols
    assert F.counter.snapshot() == (b, b)   # one forward and one adjoint solve per column


def test_Mw_rejects_wrong_weights(rng):
    F = linop.DenseForward(rng.standard_normal((7, 10)))
    with pytest.raises(ValueError):
        linop.MwOperator(F, np.ones(6))
