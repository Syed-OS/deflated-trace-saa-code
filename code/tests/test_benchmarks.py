"""Unit tests for the Step 7.2 generators in dtoed.benchmarks."""
import numpy as np
import pytest

from dtoed import benchmarks as bm
from dtoed import deflation as dfl


@pytest.fixture
def rng():
    return np.random.default_rng(20261215)


@pytest.mark.parametrize("kind", ["poly", "exp", "step"])
@pytest.mark.parametrize("mu", [0.0, 0.5, 1.0])
def test_controlled_has_exact_spectrum(rng, kind, mu):
    sig = bm.spectrum(12, kind, alpha=0.7)
    Ft = bm.controlled(40, 25, rng, sig, mu=mu)
    assert np.allclose(np.linalg.svd(Ft, compute_uv=False)[:12], sig, rtol=1e-12, atol=1e-14)
    assert np.linalg.matrix_rank(Ft) == 12


def test_coherent_basis_is_orthonormal_and_interpolates(rng):
    for mu in (0.0, 0.3, 0.9, 1.0):
        U = bm.coherent_basis(50, 10, rng, mu)
        assert np.allclose(U.T @ U, np.eye(10), atol=1e-12)
    U1 = bm.coherent_basis(50, 10, rng, 1.0)
    assert bm.tail_coherence(U1, 4) == pytest.approx(50 / 6)        # the maximum p/(r-k)


def test_tail_coherence_grows_with_mu(rng):
    """Averaged over draws, the tail coherence (and with it the SVD tail at fixed spectrum)
    increases from the Haar end to the coordinate end."""
    p, r, k = 60, 12, 4
    sig = bm.spectrum(r, "poly", alpha=1.0)
    co, tails = [], []
    for mu in (0.0, 0.5, 0.9, 1.0):
        c, t = [], []
        for _ in range(20):
            U = bm.coherent_basis(p, r, rng, mu)
            c.append(bm.tail_coherence(U, k))
            Ft = (U * sig) @ np.linalg.qr(rng.standard_normal((30, r)))[0].T
            t.append(dfl.rho(Ft, dfl.Q_svd(Ft, k)))
        co.append(np.mean(c))
        tails.append(np.mean(t))
    assert np.all(np.diff(co) > 0) and np.all(np.diff(tails) > 0)
    assert co[0] >= 1.0
    # the SVD tail is between the spread value sum_{j>k} sigma_j^2 / p * coherence and sigma_{k+1}^2
    assert tails[-1] == pytest.approx(sig[k] ** 2)


def test_controlled_rescaling_and_family(rng):
    Ft = bm.controlled_family(30, 20, rng, "exp", alpha=0.5, mu=0.2, rho0=3.0)
    assert np.max(np.einsum("ij,ij->i", Ft, Ft)) == pytest.approx(3.0)
    assert "controlled" in bm.FAMILIES
    with pytest.raises(ValueError):
        bm.spectrum(5, "nope")
    with pytest.raises(ValueError):
        bm.coherent_basis(5, 3, rng, 1.5)
