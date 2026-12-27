"""Matrix-free objectives of dtoed.estimators against their dense references.

DeflatedSAA_A (CG), DeflatedSAA_D (Lanczos quadrature, Krylov gradient) and
compressed_objective: values and gradients, finite differences, exact unbiasedness by
enumeration, convexity, solve counts (lem:evalcost, prop:Dcrit) and use in Frank--Wolfe.
"""
import itertools

import numpy as np
import pytest

from dtoed import criteria as cr
from dtoed import estimators as est
from dtoed import krylov as kr
from dtoed import linop
from dtoed import optimizers as opt


@pytest.fixture
def rng():
    return np.random.default_rng(20261215)


# ----------------------------------------------------------------------------
# helpers (dense references)
# ----------------------------------------------------------------------------
def scaled_Ft(rng, p, n, rho0):
    """Gaussian p x n dictionary with max_i ||a_i||^2 = rho0, so b = 1 + s rho0 on W_s."""
    Ft = rng.standard_normal((p, n))
    return Ft * np.sqrt(rho0 / np.max(np.einsum("ij,ij->i", Ft, Ft)))


def problem(rng, n=30, p=24, k=4, N=6, s=1.0, srho0=10.0):
    Ft = scaled_Ft(rng, p, n, srho0 / s)
    Q = np.linalg.svd(Ft)[2][:k].T.copy()            # top-k right singular vectors
    Z = rng.choice(np.array([-1.0, 1.0]), size=(n, N))
    return Ft, Q, Z


def designs(rng, p, s, count=3):
    """Interior designs on W_s, a sparse one and a vertex."""
    ws = [s * rng.dirichlet(np.ones(p) * c) for c in (1.0, 0.3, 3.0)[:count]]
    sp = np.zeros(p)
    idx = rng.choice(p, size=3, replace=False)
    sp[idx] = s * rng.dirichlet(np.ones(3))
    vx = np.zeros(p)
    vx[rng.integers(p)] = s
    return ws + [sp, vx]


def VN_of(Q, Z):
    n = Q.shape[0]
    Pp = np.eye(n) - Q @ Q.T
    return Q @ Q.T + Pp @ Z @ Z.T @ Pp / Z.shape[1]


def Mdense(Ft, w):
    M = np.eye(Ft.shape[1]) + (Ft.T * w) @ Ft
    return 0.5 * (M + M.T)


def dense_A(Ft, w, Q, Z):
    """n - U_hat(G) and its gradient -a_i^T M^{-1} V_N M^{-1} a_i."""
    n = Ft.shape[1]
    G = Ft @ np.linalg.inv(Mdense(Ft, w))
    return n - est.U_hat(Ft, w, Q, Z, cr.G), -np.einsum("ij,jk,ik->i", G, VN_of(Q, Z), G)


def dense_D(Ft, w, Q, Z):
    """-U_hat(LOG1P) and its exact gradient -a_i^T L_log(M)[V_N] a_i (Daleckii--Krein)."""
    lam, U = np.linalg.eigh(Mdense(Ft, w))
    th = lam[:, None]
    tl = lam[None, :]
    close = np.abs(th - tl) <= 1e-8 * th
    D = np.where(close, 2.0 / (th + tl), (np.log(th) - np.log(tl)) / np.where(close, 1.0, th - tl))
    L = U @ (D * (U.T @ VN_of(Q, Z) @ U)) @ U.T
    return -est.U_hat(Ft, w, Q, Z, cr.LOG1P), -np.einsum("ij,jk,ik->i", Ft, L, Ft)


def feasible_direction(rng, w, h):
    """Random d with 1^T d = 0 and ||d|| = 1, supported where w_i > 100 h, so that
    w +- h d stays in W_s."""
    on = w > 100 * h
    assert on.sum() >= 2
    d = np.zeros(len(w))
    d[on] = rng.standard_normal(on.sum())
    d[on] -= d[on].mean()
    d /= np.linalg.norm(d)
    assert np.all(w - h * np.abs(d) >= 0) and abs(d.sum()) < 1e-14
    return d


def central_fd(f, w, d, h):
    return (f(w + h * d) - f(w - h * d)) / (2 * h)


# ----------------------------------------------------------------------------
# DeflatedSAA_A
# ----------------------------------------------------------------------------
def test_A_matches_dense_reference(rng):
    Ft, Q, Z = problem(rng)
    n, p = Ft.shape[1], Ft.shape[0]
    obj = est.DeflatedSAA_A(linop.DenseForward(Ft), Q, Z, cg_tol=1e-10)
    VN = VN_of(Q, Z)
    assert obj.trV == pytest.approx(np.trace(VN), rel=1e-13)
    ref_obj = opt.TraceInv(Ft, V=VN, const=n - np.trace(VN))   # dense reduced objective
    for w in designs(rng, p, 1.0):
        f, g = obj.value_grad(w)
        fr, gr = dense_A(Ft, w, Q, Z)
        assert f == pytest.approx(fr, rel=1e-12, abs=1e-12)
        assert np.max(np.abs(g - gr)) <= 1e-8 * np.max(np.abs(gr))
        assert obj.value(w) == pytest.approx(f, rel=1e-14)
        f2, g2 = ref_obj.value_grad(w)
        assert f2 == pytest.approx(fr, rel=1e-11)
        assert np.allclose(g2, gr, rtol=1e-9, atol=1e-12)


def test_A_without_probes_or_without_deflation(rng):
    Ft, Q, Z = problem(rng, n=20, p=16, k=3, N=5)
    n = Ft.shape[1]
    w = rng.dirichlet(np.ones(Ft.shape[0]))
    Minv = np.linalg.inv(Mdense(Ft, w))
    # N = 0: V_N = QQ^T
    f0 = est.DeflatedSAA_A(Ft, Q, None).value(w)
    assert f0 == pytest.approx(n - Q.shape[1] + np.trace(Q.T @ Minv @ Q), rel=1e-12)
    # k = 0: plain shared-probe estimator
    fz = est.DeflatedSAA_A(Ft, None, Z).value(w)
    assert fz == pytest.approx(n - est.U_hat(Ft, w, np.zeros((n, 0)), Z, cr.G), rel=1e-12)


def test_A_finite_differences(rng):
    Ft, Q, Z = problem(rng)
    p = Ft.shape[0]
    obj = est.DeflatedSAA_A(Ft, Q, Z, cg_tol=1e-12)
    h = 1e-5
    for w in designs(rng, p, 1.0)[:3]:
        _, g = obj.value_grad(w)
        for _ in range(3):
            d = feasible_direction(rng, w, h)
            fd = central_fd(obj.value, w, d, h)
            assert abs(fd - g @ d) <= 1e-7 * np.linalg.norm(g)


def test_A_value_error_is_quadratic_in_cg_tol(rng):
    """CG errs in the M_w-norm: the value undershoots by at most cg_tol^2 tr V_N."""
    Ft, Q, Z = problem(rng)
    w = rng.dirichlet(np.ones(Ft.shape[0]))
    fr, gr = dense_A(Ft, w, Q, Z)
    for tol in (1e-2, 1e-4):
        obj = est.DeflatedSAA_A(Ft, Q, Z, cg_tol=tol)
        f, g = obj.value_grad(w)
        assert -tol ** 2 * obj.trV * (1 + 1e-8) <= f - fr <= 1e-12
        assert np.max(np.abs(g - gr)) <= 100 * tol * np.max(np.abs(gr))


def test_A_solve_counts(rng):
    Ft, Q, Z = problem(rng)
    k, N = Q.shape[1], Z.shape[1]
    F = linop.DenseForward(Ft)
    obj = est.DeflatedSAA_A(F, Q, Z)
    assert F.counter.snapshot() == (0, 0)            # P_perp Z costs no solves
    w = rng.dirichlet(np.ones(Ft.shape[0]))
    obj.value_grad(w)
    it = obj.last_cg_iters
    assert it.shape == (k + N,) and np.all(it >= 1)
    # lem:evalcost(a): sum_c (2 n_c + 1) = (k+N)(gamma+1) with gamma = 2 n_CG
    assert F.counter.snapshot() == (it.sum() + k + N, it.sum())
    assert obj.last_solves == (it.sum() + k + N, it.sum())
    F.counter.reset()
    obj.value(w)
    it = obj.last_cg_iters
    assert F.counter.snapshot() == (it.sum(), it.sum()) == obj.last_solves


# ----------------------------------------------------------------------------
# DeflatedSAA_D
# ----------------------------------------------------------------------------
def test_D_value_matches_dense_reference(rng):
    s = 1.0
    Ft, Q, Z = problem(rng, s=s)
    n, p = Ft.shape[1], Ft.shape[0]
    k = Q.shape[1]
    F = linop.DenseForward(Ft)
    b = 1.0 + s * np.max(np.einsum("ij,ij->i", Ft, Ft))
    full = est.DeflatedSAA_D(F, Q, Z, ell=n)
    trV = np.trace(VN_of(Q, Z))
    for w in designs(rng, p, s):
        fr, _ = dense_D(Ft, w, Q, Z)
        assert full.value(w) == pytest.approx(fr, rel=1e-12, abs=1e-12)
        # prop:Dcrit(b): ell >= ell_required(b, eta) => error <= eta tr V_N <= eta (n + k)
        for eta in (1e-3, 1e-6):
            obj = est.DeflatedSAA_D(F, Q, Z, ell=kr.ell_required(b, eta))
            err = abs(obj.value(w) - fr)
            assert err <= eta * trV <= eta * (n + k)


def test_D_gradient_exact_at_full_krylov_space(rng):
    Ft, Q, Z = problem(rng)
    n, p = Ft.shape[1], Ft.shape[0]
    obj = est.DeflatedSAA_D(Ft, Q, Z, ell=n)
    for w in designs(rng, p, 1.0):
        f, g = obj.value_grad(w)
        fr, gr = dense_D(Ft, w, Q, Z)
        assert f == pytest.approx(fr, rel=1e-12, abs=1e-12)
        assert np.max(np.abs(g - gr)) <= 1e-8 * np.max(np.abs(gr))
    # the dense reference gradient itself, by finite differences of -U_hat(LOG1P)
    w = rng.dirichlet(np.ones(p))
    _, gr = dense_D(Ft, w, Q, Z)
    h = 1e-5
    d = feasible_direction(rng, w, h)
    fd = central_fd(lambda u: -est.U_hat(Ft, u, Q, Z, cr.LOG1P), w, d, h)
    assert abs(fd - gr @ d) <= 1e-8 * np.linalg.norm(gr)


def test_D_errors_decrease_with_ell(rng):
    Ft, Q, Z = problem(rng)
    p = Ft.shape[0]
    w = rng.dirichlet(np.ones(p))
    fr, gr = dense_D(Ft, w, Q, Z)
    verr, gerr = [], []
    for ell in (2, 3, 4, 6, 8):
        f, g = est.DeflatedSAA_D(Ft, Q, Z, ell).value_grad(w)
        verr.append(abs(f - fr))
        gerr.append(np.max(np.abs(g - gr)) / np.max(np.abs(gr)))
    assert np.all(np.diff(verr) < 0) and np.all(np.diff(gerr) < 0)
    assert verr[-1] < 1e-8 * verr[0] and gerr[-1] < 1e-4 * gerr[0]


def test_D_finite_differences(rng):
    """Central differences of the computed value against the Krylov gradient: to FD accuracy
    at the full Krylov space; at moderate ell, within the Krylov gradient error."""
    Ft, Q, Z = problem(rng)
    n, p = Ft.shape[1], Ft.shape[0]
    h = 1e-5
    for w in designs(rng, p, 1.0)[:2]:
        _, gr = dense_D(Ft, w, Q, Z)
        for ell in (4, 6, 8, n):
            obj = est.DeflatedSAA_D(Ft, Q, Z, ell)
            _, g = obj.value_grad(w)
            gerr = np.linalg.norm(g - gr)
            for _ in range(2):
                d = feasible_direction(rng, w, h)
                fd = central_fd(obj.value, w, d, h)
                assert abs(fd - g @ d) <= 10 * gerr + 1e-8 * np.linalg.norm(g)
            if ell == n:
                assert gerr <= 1e-9 * np.linalg.norm(gr)


def test_D_solve_counts(rng):
    Ft, Q, Z = problem(rng)
    n = Ft.shape[1]
    k, N = Q.shape[1], Z.shape[1]
    F = linop.DenseForward(Ft)
    w = rng.dirichlet(np.ones(Ft.shape[0]))
    ell = 5                                          # below the Krylov dimension: no breakdown
    obj = est.DeflatedSAA_D(F, Q, Z, ell)
    for call in (obj.value_grad, obj.value):        # the gradient costs no extra solves
        F.counter.reset()
        call(w)
        assert np.all(obj.last_steps == ell) and not np.any(obj.last_breakdown)
        assert F.counter.snapshot() == ((k + N) * ell, (k + N) * (ell - 1)) == obj.last_solves
    # ell beyond the Krylov dimension: every column breaks down after m <= n steps
    big = est.DeflatedSAA_D(F, Q, Z, n + 5)
    F.counter.reset()
    big.value_grad(w)
    m = big.last_steps
    assert np.all(big.last_breakdown) and np.all(m <= n)
    assert F.counter.snapshot() == (m.sum(), m.sum())
    assert m.sum() <= (k + N) * (n + 5)


# ----------------------------------------------------------------------------
# Exact unbiasedness by enumeration (N = 1, all 2^n sign vectors)
# ----------------------------------------------------------------------------
def test_unbiased_by_enumeration(rng):
    n, p, k = 8, 6, 2
    Ft = scaled_Ft(rng, p, n, 5.0)
    Q = np.linalg.qr(rng.standard_normal((n, k)))[0]
    w = rng.dirichlet(np.ones(p))
    M = Mdense(Ft, w)
    Minv = np.linalg.inv(M)
    F = linop.DenseForward(Ft)
    fa, ga, fd_, gd = 0.0, np.zeros(p), 0.0, np.zeros(p)
    signs = list(itertools.product([-1.0, 1.0], repeat=n))
    for z in signs:
        z = np.array(z)[:, None]
        f, g = est.DeflatedSAA_A(F, Q, z, cg_tol=1e-13).value_grad(w)
        fa += f
        ga += g
        f, g = est.DeflatedSAA_D(F, Q, z, ell=n).value_grad(w)
        fd_ += f
        gd += g
    m = len(signs)
    assert fa / m == pytest.approx(np.trace(Minv), rel=1e-10)              # Phi_A
    assert np.allclose(ga / m, -np.einsum("ij,ij->i", Ft @ Minv, Ft @ Minv), rtol=1e-9)
    assert -fd_ / m == pytest.approx(np.linalg.slogdet(M)[1], rel=1e-10)   # Phi_D
    assert np.allclose(gd / m, -np.einsum("ij,ij->i", Ft @ Minv, Ft), rtol=1e-9)
    # the average of the N = 1 estimators is the estimator with all 2^n probes
    Zall = np.array(signs).T
    assert est.DeflatedSAA_A(F, Q, Zall).value(w) == pytest.approx(fa / m, rel=1e-12)


# ----------------------------------------------------------------------------
# Convexity (midpoint inequality on W_s)
# ----------------------------------------------------------------------------
def test_convexity_midpoint(rng):
    s = 1.0
    Ft, Q, Z = problem(rng, n=20, p=16, k=3, N=4, s=s)
    n, p = Ft.shape[1], Ft.shape[0]
    objs = {
        "A": est.DeflatedSAA_A(Ft, Q, Z, cg_tol=1e-12),
        "D": est.DeflatedSAA_D(Ft, Q, Z, ell=n),
        "compressed A": est.compressed_objective(Ft, Q, "A"),
        "compressed D": est.compressed_objective(Ft, Q, "D"),
    }
    pairs = []
    for _ in range(25):
        conc = rng.choice([0.2, 1.0, 5.0])
        pairs.append((s * rng.dirichlet(conc * np.ones(p)), s * rng.dirichlet(conc * np.ones(p))))
    for name, obj in objs.items():
        gaps = []
        for u, v in pairs:
            fu, fv, fm = obj.value(u), obj.value(v), obj.value(0.5 * (u + v))
            gaps.append(0.5 * (fu + fv) - fm)
            assert gaps[-1] >= -1e-11 * (1 + abs(fm)), name
        assert max(gaps) > 1e-6, name                 # strictly convex along these segments


# ----------------------------------------------------------------------------
# Compressed objectives
# ----------------------------------------------------------------------------
def test_compressed_objective_values_and_counts(rng):
    Ft, Q, Z = problem(rng)
    n, p, k = Ft.shape[1], Ft.shape[0], Q.shape[1]
    F = linop.DenseForward(Ft)
    objA = est.compressed_objective(F, Q, "A")
    assert F.counter.snapshot() == (k, 0)
    objD = est.compressed_objective(F, Q, "d")
    assert F.counter.snapshot() == (2 * k, 0)
    for w in designs(rng, p, 1.0):
        # n - k + tr (I + Q^T H Q)^{-1} = n - tr g(Q^T H Q);  -log det(I + Q^T H Q)
        assert objA.value(w) == pytest.approx(n - cr.U_Q(Ft, w, Q, cr.G), rel=1e-12)
        assert objD.value(w) == pytest.approx(-cr.U_Q(Ft, w, Q, cr.LOG1P), rel=1e-12)
        objA.value_grad_hess(w)
        objD.value_grad_hess(w)
    assert F.counter.snapshot() == (2 * k, 0)        # evaluations are free of solves
    with pytest.raises(ValueError):
        est.compressed_objective(F, Q, "E")


# ----------------------------------------------------------------------------
# Use in an optimizer
# ----------------------------------------------------------------------------
def test_frank_wolfe_with_matrix_free_objectives(rng):
    s = 1.0
    Ft, Q, Z = problem(rng, s=s)
    n, p = Ft.shape[1], Ft.shape[0]
    objA = est.DeflatedSAA_A(Ft, Q, Z, cg_tol=1e-12)
    res = opt.frank_wolfe(objA, p, s, iters=10)
    assert res.f < res.history[0][1]
    assert np.isfinite(res.gap) and res.gap >= -1e-12
    assert res.w.min() >= 0 and res.w.sum() == pytest.approx(s, rel=1e-12)
    # the same iterates as Frank--Wolfe on the dense reference objective
    VN = VN_of(Q, Z)
    ref = opt.frank_wolfe(opt.TraceInv(Ft, V=VN, const=n - np.trace(VN)), p, s, iters=10)
    assert np.allclose(res.w, ref.w, atol=1e-8)
    assert res.f == pytest.approx(ref.f, rel=1e-10)
    # the D objective plugs in too
    resD = opt.frank_wolfe(est.DeflatedSAA_D(Ft, Q, Z, ell=n), p, s, iters=5)
    assert resD.f < resD.history[0][1] and np.isfinite(resD.gap)
