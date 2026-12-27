"""Unit tests for dtoed.deflation (certified tail-optimal deflation)."""
import numpy as np
import pytest

from dtoed import deflation as df


@pytest.fixture
def rng():
    return np.random.default_rng(20261214)


def test_lower_bound_exact_for_orthonormal_rows(rng):
    # p = r orthonormal rows: rho_k^* = (p - k) / p, attained by symmetry
    p = 10
    L = np.linalg.qr(rng.standard_normal((p, p)))[0]
    for k in (0, 3, 7):
        lb, _ = df.tail_lower_bound(L, k)
        assert lb == pytest.approx((p - k) / p, rel=1e-10)


def test_lower_bound_below_every_basis_and_near_sdp(rng):
    cp = pytest.importorskip("cvxpy")
    p, r = 30, 12
    L = rng.standard_normal((p, r)) * (0.8 ** np.arange(r))
    for k in (2, 5):
        lb, u = df.tail_lower_bound(L, k, iters=400)
        # valid: below the tails of SVD, weighted SVD and random bases
        Ws = np.linalg.svd(L, full_matrices=False)[2][:k].T
        assert lb <= df.row_tails(L, Ws).max() + 1e-12
        assert lb <= df.row_tails(L, df.weighted_svd(L, k, u)).max() + 1e-12
        for _ in range(20):
            Wr = np.linalg.qr(rng.standard_normal((r, k)))[0]
            assert lb <= df.row_tails(L, Wr).max() + 1e-12
        # close to the SDP value of the Fantope relaxation (which it cannot exceed)
        X = cp.Variable((r, r), symmetric=True)
        t = cp.Variable()
        cons = [X >> 0, np.eye(r) - X >> 0, cp.trace(X) == r - k]
        cons += [L[i] @ X @ L[i] <= t for i in range(p)]
        cp.Problem(cp.Minimize(t), cons).solve(solver="CLARABEL")
        sdp = float(t.value)
        assert lb <= sdp * (1 + 1e-6) + 1e-9
        assert lb >= 0.97 * sdp


def test_tail_optimal_certificate_and_fallback(rng):
    p, r = 40, 15
    L = rng.standard_normal((p, r)) * (0.75 ** np.arange(r))
    res = df.tail_optimal(L, 4)
    assert res.W.shape == (r, 4)
    assert np.allclose(res.W.T @ res.W, np.eye(4), atol=1e-10)
    assert res.rho == pytest.approx(df.row_tails(L, res.W).max())
    assert res.rho <= res.rho_svd + 1e-12            # never worse than the SVD basis
    assert 1.0 - 1e-9 <= res.ratio < np.inf


def test_certified_value_survives_tiny_tails(rng):
    # graded columns: tails near 1e-12 of the row norms, where trace - top-k eigenvalues
    # loses its accuracy; the SVD-based certificate must stay below every basis's tail and
    # close to the tail of the optimal basis for diagonal-dominant cases
    p, r, k = 60, 20, 8
    L = rng.standard_normal((p, r)) * (10.0 ** -np.arange(r))
    lb, u = df.tail_lower_bound(L, k, iters=300)
    Ws = np.eye(r)[:, :k]
    rho_s = df.row_tails(L, Ws).max()
    assert 0 < lb <= rho_s
    assert lb > 1e-3 * rho_s          # nonvacuous at relative size 1e-16 of rho_0
    exact = np.einsum("ij,ij->i", L[:, k:], L[:, k:]).max()
    assert rho_s == pytest.approx(exact, rel=1e-12)
