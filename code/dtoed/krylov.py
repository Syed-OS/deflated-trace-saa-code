"""Krylov methods with M_w = I + Ft^T diag(w) Ft (Phase 7, Step 7.1).

Conjugate gradients solve with M_w (the A-criterion, lem:evalcost(a) of the trade-off note);
Lanczos and Gauss quadrature integrate log against the spectral measure of M_w at a vector
(the D-criterion, prop:Dcrit(b)). Operators are anything with ``.apply(X)`` or ``@`` (CG), or a
callable ``apply(X)`` (Lanczos); blocks X have shape (n, b).

* ``cg_solve(Mop, B, tol, maxiter)``      conjugate gradients for every column of B at once: one
                                          application of Mop to the block of unconverged columns
                                          per iteration; returns X and the per-column iteration
                                          counts (= applications of Mop to that column)
* ``lanczos(apply, v, ell, reorth)``      ell-step Lanczos with full reorthogonalization, stopping
                                          early at breakdown; returns V (n x m), alpha (m),
                                          beta (m-1), m <= ell
* ``lanczos_mw(F, w, V0, ell)``           independent Lanczos runs with M_w from every column of
                                          V0, in lockstep (one block application per step). It
                                          keeps Ft V_m, and its last step needs only Ft: ell
                                          forward and ell-1 adjoint solves per column
* ``BlockLanczos``                        the result of ``lanczos_mw``
* ``tridiag(alpha, beta)``                T_m as a dense matrix
* ``gauss_quadform(alpha, beta, f, vnorm2)``  ||v||^2 e_1^T f(T_m) e_1 (the m-point Gauss rule)
* ``lanczos_quadform(apply, v, ell, f)``  the two above together
* ``divided_differences(theta, f, df)``   first divided differences f[theta_a, theta_b]
* ``log_divided_differences(theta)``      the same for f = log, free of cancellation
* ``daleckii_krein(theta, U, E, D)``      Frechet derivative L_f(T)[E] = U (D o (U^T E U)) U^T
* ``ell_required(b, eta)``                smallest ell >= 1/2 + (q/4) log(2 q M_b / eta),
                                          q = sqrt(2b - 1), M_b = log(2b + 1) + pi/2
                                          (prop:Dcrit(b); b = 1 + s rho_0)
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np
import scipy.linalg as sla

Array = np.ndarray


# ----------------------------------------------------------------------------
# Conjugate gradients
# ----------------------------------------------------------------------------
def _applier(Mop) -> Callable[[Array], Array]:
    if hasattr(Mop, "apply"):
        return Mop.apply
    if callable(Mop):
        return Mop
    return lambda X: Mop @ X


def cg_solve(Mop, B: Array, tol: float = 1e-10, maxiter: int | None = None):
    """Conjugate gradients for Mop X = B, Mop symmetric positive definite (an object with
    ``.apply(X)``, e.g. ``linop.MwOperator``, a callable, or a matrix used through ``@``).

    All columns run simultaneously: each iteration applies Mop once to the block of columns
    that have not converged (at scale one block application is one PDE sweep). Column c stops
    when its recursively updated residual satisfies ||r_c|| <= tol ||b_c||. The start is
    X = 0, so a zero column costs nothing.

    Returns ``(X, iters)``. ``iters[c]`` is the number of iterations of column c, which equals
    the number of applications of Mop to column c. For a vector B (shape (n,)), X has shape
    (n,) and ``iters`` is an int; for a block (n, b), ``iters`` has shape (b,).
    ``maxiter`` defaults to 10 n; a column that reaches it raises a RuntimeWarning.
    """
    apply = _applier(Mop)
    B = np.asarray(B, dtype=float)
    vec = B.ndim == 1
    B2 = B[:, None] if vec else B
    n, nb = B2.shape
    maxiter = 10 * n if maxiter is None else int(maxiter)
    X = np.zeros((n, nb))
    R = B2.copy()
    P = R.copy()
    rr = np.einsum("ij,ij->j", R, R)
    target = tol * np.sqrt(rr)                      # tol ||b_c|| (r_0 = b_c)
    iters = np.zeros(nb, dtype=int)
    active = np.sqrt(rr) > target                   # False for zero columns
    while np.any(active):
        idx = np.flatnonzero(active)
        Pa = P[:, idx]
        APa = apply(Pa)
        pAp = np.einsum("ij,ij->j", Pa, APa)
        a = rr[idx] / pAp
        X[:, idx] += Pa * a
        Ra = R[:, idx] - APa * a
        rr_new = np.einsum("ij,ij->j", Ra, Ra)
        iters[idx] += 1
        P[:, idx] = Ra + Pa * (rr_new / rr[idx])
        R[:, idx] = Ra
        rr[idx] = rr_new
        done = np.sqrt(rr_new) <= target[idx]
        stuck = (~done) & (iters[idx] >= maxiter)
        if np.any(stuck):
            warnings.warn(f"cg_solve: {int(stuck.sum())} column(s) reached maxiter={maxiter} "
                          "without converging", RuntimeWarning, stacklevel=2)
        active[idx[done | stuck]] = False
    if vec:
        return X[:, 0], int(iters[0])
    return X, iters


# ----------------------------------------------------------------------------
# Lanczos
# ----------------------------------------------------------------------------
@dataclass
class BlockLanczos:
    """Independent Lanczos runs, one per column c of a block V0, run in lockstep.

    Column c took ``m[c]`` steps (0 for a zero column). Its tridiagonal T_m has diagonal
    ``alpha[:m, c]`` and off-diagonal ``beta[:m-1, c]``; ``breakdown[c]`` is True when its
    Krylov space was found invariant before ``ell`` steps. ``basis[j, :, c]`` is its j-th
    Lanczos vector, ``norm2[c] = ||V0[:, c]||^2``, and ``FV[j, :, c] = Ft basis[j, :, c]``
    when the forward images were kept (``lanczos_mw``).
    """

    alpha: Array          # (ell, b)
    beta: Array           # (ell, b)
    m: Array              # (b,)
    breakdown: Array      # (b,) bool
    norm2: Array          # (b,)
    basis: Array          # (ell, n, b)
    FV: Array | None = None   # (ell, p, b)

    def tridiagonal(self, c: int) -> tuple[Array, Array]:
        """(alpha, beta) of T_m for column c."""
        m = int(self.m[c])
        return self.alpha[:m, c].copy(), self.beta[:max(m - 1, 0), c].copy()

    def V(self, c: int) -> Array:
        """The Lanczos basis V_m (n x m) of column c."""
        return self.basis[: int(self.m[c]), :, c].T.copy()


def _lanczos_core(forward: Callable[[Array], Array], finish: Callable[[Array, Array], Array],
                  rayleigh: Callable[[Array, Array], Array], V0: Array, ell: int,
                  reorth: bool = True, tol: float = 1e-12,
                  keep_forward: bool = False) -> BlockLanczos:
    """Lockstep Lanczos for the columns of V0 with an operator split in two stages.

    ``forward(X)`` is the first stage on the block X of current Lanczos vectors,
    ``rayleigh(X, FX)`` returns diag(X^T M X) from it and ``finish(X, FX)`` returns M X. The
    last step (j = ell) calls only ``forward`` and ``rayleigh``: alpha_ell needs no residual.
    For a plain operator, forward = apply and finish returns its second argument. A column
    stops at breakdown, when the residual after reorthogonalization is at most
    ``tol * ||M v_j||``.
    """
    V0 = np.asarray(V0, dtype=float)
    if V0.ndim != 2:
        raise ValueError("V0 must have shape (n, b)")
    ell = int(ell)
    if ell < 1:
        raise ValueError(f"ell must be >= 1, got {ell}")
    n, nb = V0.shape
    norm2 = np.einsum("ij,ij->j", V0, V0)
    norm = np.sqrt(norm2)
    basis = np.zeros((ell, n, nb))
    alpha = np.zeros((ell, nb))
    beta = np.zeros((ell, nb))
    m = np.zeros(nb, dtype=int)
    broke = np.zeros(nb, dtype=bool)
    FV = None
    active = norm > 0
    basis[0][:, active] = V0[:, active] / norm[active]
    for j in range(ell):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        X = basis[j][:, idx]
        FX = forward(X)
        if keep_forward:
            if FV is None:
                FV = np.zeros((ell, FX.shape[0], nb))
            FV[j][:, idx] = FX
        a = rayleigh(X, FX)
        alpha[j, idx] = a
        m[idx] = j + 1
        if j == ell - 1:
            break
        MX = finish(X, FX)
        R = MX - X * a
        if j > 0:
            R -= basis[j - 1][:, idx] * beta[j - 1, idx]
        if reorth:                      # two passes of classical Gram--Schmidt
            Bj = basis[: j + 1][:, :, idx]
            for _ in range(2):
                R -= np.einsum("jnc,jc->nc", Bj, np.einsum("jnc,nc->jc", Bj, R))
        bnorm = np.sqrt(np.einsum("ij,ij->j", R, R))
        stop = bnorm <= tol * np.sqrt(np.einsum("ij,ij->j", MX, MX))
        go = ~stop
        beta[j, idx[go]] = bnorm[go]
        basis[j + 1][:, idx[go]] = R[:, go] / bnorm[go]
        broke[idx[stop]] = True
        active[idx[stop]] = False
    return BlockLanczos(alpha=alpha, beta=beta, m=m, breakdown=broke, norm2=norm2,
                        basis=basis, FV=FV)


def lanczos(apply: Callable[[Array], Array], v: Array, ell: int, reorth: bool = True,
            tol: float = 1e-12) -> tuple[Array, Array, Array]:
    """ell-step Lanczos for the symmetric operator ``apply`` started at v.

    Full reorthogonalization (two Gram--Schmidt passes against all previous vectors) when
    ``reorth``. If the Krylov space is invariant after m < ell steps (breakdown: residual at
    most ``tol ||M v_m||``), it stops there. Returns ``(V, alpha, beta)``: V is n x m with
    orthonormal columns and V[:, 0] = v/||v||, and T_m = V^T M V = tridiag(beta, alpha, beta),
    alpha of length m, beta of length m - 1. Uses exactly m applications of ``apply`` (to
    single vectors of shape (n, 1)). A zero v gives m = 0.
    """
    v = np.asarray(v, dtype=float).reshape(-1)
    res = _lanczos_core(apply, lambda X, MX: MX, lambda X, MX: np.einsum("ij,ij->j", X, MX),
                        v[:, None], ell, reorth=reorth, tol=tol)
    a, b = res.tridiagonal(0)
    return res.V(0), a, b


def lanczos_mw(F, w: Array, V0: Array, ell: int, reorth: bool = True, tol: float = 1e-12,
               keep_forward: bool = True) -> BlockLanczos:
    """Lanczos with M_w = I + Ft^T diag(w) Ft from every column of V0 (n x b), in lockstep.

    ``F`` is a ``linop.ForwardOperator``. Step j applies Ft to the block of current Lanczos
    vectors (one forward solve per column), reads alpha_j = ||v_j||^2 + (Ft v_j)^T W (Ft v_j)
    from it, and, unless j = ell, applies Ft^T to form M_w v_j (one adjoint solve per column).
    So a column that runs all ell steps costs ell forward and ell - 1 adjoint solves (the
    Golub--Kahan count 2 ell - 1 of prop:Dcrit(c)); a column that breaks down after m < ell
    steps costs m forward and m adjoint solves. With ``keep_forward`` the result stores
    FV[j] = Ft v_j: the rows of Ft V_m are the vectors V_m^T a_i.
    """
    w = np.asarray(w, dtype=float)
    if w.shape != (F.p,):
        raise ValueError(f"w has shape {w.shape}, expected ({F.p},)")

    def finish(X, FX):
        return X + F.rmatvec(w[:, None] * FX)

    def rayleigh(X, FX):
        return np.einsum("ij,ij->j", X, X) + np.einsum("i,ij,ij->j", w, FX, FX)

    res = _lanczos_core(F.matvec, finish, rayleigh, V0, ell, reorth=reorth, tol=tol,
                        keep_forward=keep_forward)
    if keep_forward and res.FV is None:      # every column of V0 was zero
        res.FV = np.zeros((int(ell), F.p, V0.shape[1]))
    return res


# ----------------------------------------------------------------------------
# Gauss quadrature
# ----------------------------------------------------------------------------
def tridiag(alpha: Array, beta: Array) -> Array:
    """The symmetric tridiagonal matrix with diagonal alpha and off-diagonal beta."""
    alpha = np.asarray(alpha, dtype=float)
    beta = np.asarray(beta, dtype=float)
    return np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)


def tridiag_eigh(alpha: Array, beta: Array) -> tuple[Array, Array]:
    """Eigen-decomposition T_m = U diag(theta) U^T of the Lanczos tridiagonal."""
    alpha = np.asarray(alpha, dtype=float)
    beta = np.asarray(beta, dtype=float)
    if alpha.size == 1:
        return alpha.copy(), np.ones((1, 1))
    return sla.eigh_tridiagonal(alpha, beta)


def gauss_quadform(alpha: Array, beta: Array, f: Callable[[Array], Array],
                   vnorm2: float = 1.0) -> float:
    """||v||^2 e_1^T f(T_m) e_1 = ||v||^2 sum_a U_{1a}^2 f(theta_a): the m-point Gauss rule
    for int f d mu_v, mu_v the spectral measure of M at v (prop:Dcrit(b)). ``vnorm2`` is
    ||v||^2; f is a scalar function applied to the eigenvalues theta of T_m."""
    if np.size(alpha) == 0:
        return 0.0
    theta, U = tridiag_eigh(alpha, beta)
    return float(vnorm2 * np.sum(U[0] ** 2 * f(theta)))


def lanczos_quadform(apply: Callable[[Array], Array], v: Array, ell: int,
                     f: Callable[[Array], Array] = np.log, reorth: bool = True) -> float:
    """v^T f(M) v by ell-step Lanczos (Gauss) quadrature started at v."""
    v = np.asarray(v, dtype=float).reshape(-1)
    _, a, b = lanczos(apply, v, ell, reorth=reorth)
    return gauss_quadform(a, b, f, float(v @ v))


# ----------------------------------------------------------------------------
# Frechet derivatives of spectral functions (Daleckii--Krein)
# ----------------------------------------------------------------------------
def divided_differences(theta: Array, f: Callable[[Array], Array],
                        df: Callable[[Array], Array], rtol: float = 1e-5) -> Array:
    """D_ab = (f(theta_a) - f(theta_b)) / (theta_a - theta_b), and f' at the midpoint when
    |theta_a - theta_b| <= rtol max(|theta_a|, |theta_b|) (near-ties, including a = b).
    With rtol ~ eps^(1/3) the cancellation and midpoint errors are both O(eps^(2/3))
    relative; ``log_divided_differences`` is exact to rounding for f = log."""
    theta = np.asarray(theta, dtype=float)
    ft = f(theta)
    dth = theta[:, None] - theta[None, :]
    scale = np.maximum(np.abs(theta)[:, None], np.abs(theta)[None, :])
    close = np.abs(dth) <= rtol * scale
    D = np.empty_like(dth)
    far = ~close
    D[far] = (ft[:, None] - ft[None, :])[far] / dth[far]
    mid = 0.5 * (theta[:, None] + theta[None, :])
    D[close] = df(mid[close])
    return 0.5 * (D + D.T)


def log_divided_differences(theta: Array) -> Array:
    """(log a - log b) / (a - b) for a, b > 0, as log1p(t) / (a - b) with t = (a - b)/b
    (relative accuracy a few ulps, including near-ties), and 1/a for a = b."""
    theta = np.asarray(theta, dtype=float)
    a = theta[:, None]
    b = theta[None, :]
    d = a - b
    tie = d == 0
    dd = np.where(tie, 1.0, d)
    D = np.where(tie, 1.0 / np.broadcast_to(a, d.shape), np.log1p(dd / b) / dd)
    return 0.5 * (D + D.T)


def daleckii_krein(theta: Array, U: Array, E: Array, D: Array) -> Array:
    """L_f(T)[E] = U (D o (U^T E U)) U^T for T = U diag(theta) U^T, D the divided
    differences of f at theta (``divided_differences``, ``log_divided_differences``)."""
    return U @ (D * (U.T @ E @ U)) @ U.T


# ----------------------------------------------------------------------------
# Quadrature length
# ----------------------------------------------------------------------------
def ell_required(b: float, eta: float) -> int:
    """Smallest integer ell >= 1 with ell >= 1/2 + (q/4) log(2 q M_b / eta), where
    q = sqrt(2b - 1) and M_b = log(2b + 1) + pi/2 (prop:Dcrit(b)).

    If the spectrum of M_w lies in [1, b] (b = 1 + s rho_0 on W_s), the ell-step Gauss rule
    for v^T log(M_w) v then errs by at most eta ||v||^2.
    """
    b = float(b)
    eta = float(eta)
    if not b >= 1.0:
        raise ValueError(f"b must be >= 1, got {b}")
    if not eta > 0.0:
        raise ValueError(f"eta must be > 0, got {eta}")
    if b == 1.0:            # M_w = I: one node integrates log exactly
        return 1
    q = math.sqrt(2.0 * b - 1.0)
    Mb = math.log(2.0 * b + 1.0) + math.pi / 2.0
    x = 0.5 + 0.25 * q * math.log(2.0 * q * Mb / eta)
    return max(1, math.ceil(x))
