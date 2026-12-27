"""Unit tests for dtoed.operators (Phase 3 PDE testbed)."""
import numpy as np
import pytest
from scipy.special import kv

from dtoed import operators as op


@pytest.fixture
def rng():
    return np.random.default_rng(20261214)


# --- spatial operators ------------------------------------------------------
@pytest.mark.parametrize("N", [1, 2, 7])
def test_laplacian_symmetric_conservative_and_matches_cosine_spectrum(N):
    g = op.Grid(N)
    L = op.laplacian(g).toarray()
    assert np.allclose(L, L.T)
    assert np.allclose(L @ np.ones(g.n), 0.0, atol=1e-10)
    # eigenvalues of the Neumann 5-point Laplacian: -(4/h^2)(sin^2(pi a/2N) + sin^2(pi b/2N))
    s = np.sin(np.pi * np.arange(N) / (2 * N)) ** 2
    exact = np.sort((-4 / g.h**2 * np.add.outer(s, s)).ravel())
    assert np.allclose(np.sort(np.linalg.eigvalsh(L)), exact, atol=1e-8 * N**2)


def test_face_velocities_divergence_free_and_second_order():
    for N in (8, 16):
        g = op.Grid(N)
        ux, vy = op.face_velocities(g)
        # net outward flux of every cell vanishes (boundary normal velocity is zero)
        div = np.zeros((N, N))
        div[:, :-1] += ux
        div[:, 1:] -= ux
        div[:-1, :] += vy
        div[1:, :] -= vy
        assert np.abs(div).max() < 1e-12
    # face-averaged velocity vs point value of psi_y at the face midpoint: O(h^2)
    errs = []
    for N in (16, 32, 64):
        g = op.Grid(N)
        ux, _ = op.face_velocities(g)
        xf = (np.arange(1, N)) * g.h
        yc = (np.arange(N) + 0.5) * g.h
        exact = np.pi * np.sin(np.pi * xf)[None, :] * np.cos(np.pi * yc)[:, None]
        errs.append(np.abs(ux - exact).max())
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(rates > 1.9)


def test_advection_is_skew_symmetric_and_conservative():
    g = op.Grid(9)
    C = op.advection(g).toarray()
    assert np.abs(C + C.T).max() < 1e-12
    assert np.abs(C.T @ np.ones(g.n)).max() < 1e-12  # mass conservation
    assert np.abs(np.diag(C)).max() < 1e-12


def test_boundary_faces_counts():
    g = op.Grid(4)
    B = op.boundary_faces(g).diagonal().reshape(4, 4)
    assert B[0, 0] == B[3, 3] == B[0, 3] == B[3, 0] == 2
    assert B[0, 1] == B[2, 3] == 1 and B[1, 1] == B[2, 2] == 0


# --- time stepping ----------------------------------------------------------
def test_time_stepping_conserves_mass_and_is_stable(rng):
    g = op.Grid(12)
    model = op.AdvectionDiffusion(g, kappa=1e-2, dt=0.02)
    u0 = rng.standard_normal(g.n)
    u = model.forward(u0, [1, 3, 40])
    for v in u:
        assert v.sum() == pytest.approx(u0.sum(), abs=1e-10)
    norms = [np.linalg.norm(u0)] + [np.linalg.norm(v) for v in u]
    assert all(b <= a * (1 + 1e-12) for a, b in zip(norms, norms[1:]))


def test_pure_advection_crank_nicolson_conserves_energy(rng):
    g = op.Grid(10)
    model = op.AdvectionDiffusion(g, kappa=0.0, dt=0.05, rannacher=0)
    u0 = rng.standard_normal(g.n)
    (u,) = model.forward(u0, [20])
    assert np.linalg.norm(u) == pytest.approx(np.linalg.norm(u0), rel=1e-10)


def test_rannacher_startup_damps_stiff_modes():
    """Highest Neumann cosine mode: an exact eigenvector when there is no advection.

    dt |lambda| / 2 ~ 16.4, so CN multiplies it by about -0.885 per step; the start-up
    multiplies it by about (1 + 16.4)^-4 ~ 1e-5 first.
    """
    N = 64
    g = op.Grid(N)
    v = np.cos(np.pi * (N - 1) * (np.arange(N) + 0.5) / N)
    checker = np.outer(v, v).ravel()
    lam = -0.1 * 2 * 4 / g.h**2 * np.sin(np.pi * (N - 1) / (2 * N)) ** 2
    z = 0.5 * 0.01 * lam
    plain = op.AdvectionDiffusion(g, kappa=0.1, dt=0.01, speed=0.0, rannacher=0)
    ran = op.AdvectionDiffusion(g, kappa=0.1, dt=0.01, speed=0.0, rannacher=2)
    (up,) = plain.forward(checker, [10])
    (ur,) = ran.forward(checker, [10])
    assert np.allclose(up, ((1 + z) / (1 - z)) ** 10 * checker)
    assert np.allclose(ur, (1 - z) ** -4 * ((1 + z) / (1 - z)) ** 8 * checker)
    assert np.linalg.norm(up) > 0.25 * np.linalg.norm(checker)
    assert np.linalg.norm(ur) < 1e-4 * np.linalg.norm(checker)


# --- prior --------------------------------------------------------------------
def test_prior_normalization_symmetry_and_robin_uniformity():
    g = op.Grid(24)
    for robin in (False, True):
        pr = op.BilaplacianPrior(g, ell=0.2, robin=robin)
        S = pr.sqrt_apply(np.eye(g.n))
        assert np.allclose(S, S.T, atol=1e-12 * np.abs(S).max())
        var = np.sum(S * S, axis=0)
        assert var[g.cell_of(0.5, 0.5)] == pytest.approx(1.0, rel=1e-10)
        if robin:
            assert 0.85 < var.min() and var.max() < 1.01
        else:
            assert var.max() > 2.0  # Neumann boundary inflation, the reason for Robin


def test_prior_correlation_matches_matern():
    g = op.Grid(40)
    ell = 0.2
    pr = op.BilaplacianPrior(g, ell=ell)
    c = g.cell_of(0.5, 0.5)
    ctr = g.centers()

    def cov_col(idx):
        e = np.zeros(g.n)
        e[idx] = 1.0
        return pr.sqrt_apply(pr.sqrt_apply(e))

    col = cov_col(c)
    kap = np.sqrt(8.0) / ell
    for r in (0.1, 0.2, 0.3):
        j = g.cell_of(ctr[c, 0] + r, ctr[c, 1])
        corr = col[j] / np.sqrt(col[c] * cov_col(j)[j])
        assert corr == pytest.approx(kap * r * kv(1, kap * r), abs=0.03)


# --- explicit operator --------------------------------------------------------
@pytest.mark.parametrize("rannacher", [0, 2])
def test_assembled_operator_matches_forward_solves(rng, rannacher):
    g = op.Grid(14)
    model = op.AdvectionDiffusion(g, kappa=1e-2, dt=0.02, rannacher=rannacher)
    prior = op.BilaplacianPrior(g, ell=0.25)
    sens = op.sensors_grid(g, 4)
    steps = [7, 1, 2, 20]  # unsorted on purpose
    sigma = 0.05
    tb = op.assemble_Ft(model, prior, sens, steps, sigma)
    assert tb.obs_steps == sorted(steps)
    assert tb.Ft.shape == (len(sens) * len(steps), g.n)
    X = rng.standard_normal((g.n, 3))
    states = model.forward(prior.sqrt_apply(X), tb.obs_steps)
    Y = np.vstack([st[sens] for st in states]) / sigma  # time-major rows
    assert np.allclose(tb.Ft @ X, Y, rtol=1e-11, atol=1e-11 * np.abs(Y).max())
    assert np.array_equal(tb.row_time, np.repeat(np.arange(4), len(sens)))
    blocks = tb.sensor_blocks()
    assert len(blocks) == len(sens) and all(len(b) == 4 for b in blocks)
    assert np.array_equal(np.sort(np.concatenate(blocks)), np.arange(tb.p))


def test_sensor_placement():
    g = op.Grid(30)
    s = op.sensors_grid(g, 5, margin=0.1)
    assert len(np.unique(s)) == 25
    ctr = g.centers()[s]
    assert ctr.min() >= 0.1 - g.h and ctr.max() <= 0.9 + g.h
    r = op.sensors_random(g, 40, np.random.default_rng(1))
    assert len(np.unique(r)) == 40


def test_diffusivity_orders_spectral_decay():
    """Smaller kappa keeps more information: the normalized spectrum decays more slowly."""
    tails = []
    for kappa in (1e-1, 1e-2, 1e-3):
        tb = op.build_testbed(N=20, kappa=kappa, n_sensors_side=6, obs_times=(0.2, 0.4),
                              dt=0.02)
        ev = np.linalg.svd(tb.Ft, compute_uv=False) ** 2
        tails.append(ev[20] / ev[0])
    assert tails[0] < tails[1] < tails[2]


def test_assemble_Ft_rejects_repeated_steps():
    """A repeated observation step used to leave the earlier rows zero; it is now an error."""
    from dtoed import operators as op
    grid = op.Grid(8)
    model = op.AdvectionDiffusion(grid, kappa=0.1, dt=0.05)
    prior = op.BilaplacianPrior(grid)
    with pytest.raises(ValueError):
        op.assemble_Ft(model, prior, op.sensors_grid(grid, 2), [3, 3], 0.01)
