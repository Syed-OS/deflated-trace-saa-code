"""Deflated shared-probe estimators.

* ``rademacher(n, N, rng)``      probe matrix Z, shape (n, N)
* ``E_N(Z)``                     (1/N) Z Z^T - I
* ``U_hat(Ft, w, Q, Z, phi)``    tr(Q^T phi(H) Q) + (1/N) sum zhat^T phi(H) zhat
* ``q_tilde(B, Z)``              max_{i,j} |b_i^T E_N b_j| / (||b_i|| ||b_j||)
* ``r_N(N, p, delta)``           2 sqrt(t'/N) + 2t'/N,  t' = log(p(p+1)/delta)  (D-015)
* ``N_required(a, tp)``          smallest N with 2 sqrt(tp/N) + 2tp/N <= a (Corollary A-N)
* ``r_N_v1``, ``t_level``        the first-draft level sqrt(6t/N) + 2t/N, t = log(2p^2/delta)

Matrix-free objectives for minimization over W_s (Step 7.1; F a ``linop.ForwardOperator`` or
an explicit p x n array, solves counted on F.counter; lem:evalcost, prop:Dcrit of the
trade-off note):

* ``compressed_objective(F, Q, criterion)``  "A": n - k + tr(I + (FQ)^T W FQ)^{-1}, "D":
                                 -log det(I + (FQ)^T W FQ), FQ = Ft Q (k forward solves, once)
* ``DeflatedSAA_A(F, Q, Z, cg_tol)``  hat Phi_A = n - tr V_N + tr(V_N M_w^{-1}) by CG
* ``DeflatedSAA_D(F, Q, Z, ell)``     -hat Phi_D = -tr(V_N log M_w) by ell-step Lanczos
                                 quadrature; Krylov-approximate gradient at no extra solves
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .criteria import hessian, psd_eigh

Array = np.ndarray


def rademacher(n: int, N: int, rng: np.random.Generator) -> Array:
    return rng.choice(np.array([-1.0, 1.0]), size=(n, N))


def E_N(Z: Array) -> Array:
    n, N = Z.shape
    return (Z @ Z.T) / N - np.eye(n)


def U_hat(Ft: Array, w: Array, Q: Array, Z: Array, phi: Callable[[Array], Array]) -> float:
    """Deflated shared-probe estimate of tr phi(H(w)) (dense reference version)."""
    lam, V = psd_eigh(hessian(Ft, w))
    F = (V * phi(lam)) @ V.T
    Zh = Z - Q @ (Q.T @ Z) if Q.shape[1] else Z
    det = float(np.einsum("ij,ij->", Q, F @ Q)) if Q.shape[1] else 0.0
    sto = float(np.einsum("ij,ij->", Zh, F @ Zh)) / Z.shape[1]
    return det + sto


def pair_distortions(B: Array, Z: Array) -> Array:
    """K_ij = b_i^T E_N b_j for rows b_i of B (shape (p, n))."""
    BZ = B @ Z
    return (BZ @ BZ.T) / Z.shape[1] - B @ B.T


def q_tilde(B: Array, Z: Array) -> float:
    nrm = np.linalg.norm(B, axis=1)
    keep = nrm > 0
    if not np.any(keep):
        return 0.0
    K = pair_distortions(B[keep], Z)
    return float(np.max(np.abs(K / np.outer(nrm[keep], nrm[keep]))))


def q_tilde_of(B: Array, E: Array) -> float:
    """q~(E) for an arbitrary symmetric E."""
    nrm = np.linalg.norm(B, axis=1)
    keep = nrm > 0
    if not np.any(keep):
        return 0.0
    Bk = B[keep]
    K = Bk @ E @ Bk.T
    return float(np.max(np.abs(K / np.outer(nrm[keep], nrm[keep]))))


def t_level(p: int, delta: float) -> float:
    """t = log(2 p^2 / delta) (first-draft pair lemma; notation v1.1)."""
    return float(np.log(2.0 * p * p / delta))


def tp_level(p: int, delta: float) -> float:
    """t' = log(p (p + 1) / delta): one event per unordered pair (notation v1.4)."""
    return float(np.log(p * (p + 1.0) / delta))


def r_N(N: int, p: int, delta: float) -> float:
    """r_N = 2 sqrt(t'/N) + 2 t'/N, so that P(q~ > r_N) <= delta (Lemma pairs, D-015)."""
    tp = tp_level(p, delta)
    return float(2.0 * np.sqrt(tp / N) + 2.0 * tp / N)


def r_N_v1(N: int, p: int, delta: float) -> float:
    """First-draft level sqrt(6t/N) + 2t/N (valid, larger than r_N)."""
    t = t_level(p, delta)
    return float(np.sqrt(6.0 * t / N) + 2.0 * t / N)


def N_required(a: float, tp: float) -> int:
    """Smallest integer N with 2 sqrt(tp/N) + 2 tp/N <= a, i.e.
    ceil(tp (1 + sqrt(1 + 2a))^2 / a^2) (Corollary A-N)."""
    N = int(np.ceil(tp * (1.0 + np.sqrt(1.0 + 2.0 * a)) ** 2 / (a * a)))
    # guard against roundoff at the boundary
    while N > 1 and 2.0 * np.sqrt(tp / (N - 1)) + 2.0 * tp / (N - 1) <= a:
        N -= 1
    while 2.0 * np.sqrt(tp / N) + 2.0 * tp / N > a:
        N += 1
    return N


# ----------------------------------------------------------------------------
# Matrix-free objectives (Phase 7, Step 7.1). One application of Ft or Ft^T to one vector
# is one solve (the unit c_F of def:cost in the trade-off note); F.counter counts them.
# ----------------------------------------------------------------------------
from . import krylov  # noqa: E402
from .linop import DenseForward, MwOperator  # noqa: E402


def _as_forward(F):
    """A ``linop.ForwardOperator``; an explicit p x n array is wrapped in ``DenseForward``."""
    if hasattr(F, "matvec") and hasattr(F, "rmatvec"):
        return F
    return DenseForward(np.asarray(F, dtype=float))


def _probe_block(Q: Array | None, Z: Array | None, n: int) -> tuple[Array, Array, Array]:
    """(Q, Z, Yb) with Yb = [Q, P_perp Z / sqrt(N)] (n x (k + N)), so that V_N = Yb Yb^T.
    P_perp Z = Z - Q (Q^T Z) costs no solves. Q or Z may be None (k = 0 or N = 0)."""
    Q = np.zeros((n, 0)) if Q is None else np.asarray(Q, dtype=float)
    Z = np.zeros((n, 0)) if Z is None else np.asarray(Z, dtype=float)
    if Q.ndim != 2 or Q.shape[0] != n:
        raise ValueError(f"Q has shape {Q.shape}, expected ({n}, k)")
    if Z.ndim != 2 or Z.shape[0] != n:
        raise ValueError(f"Z has shape {Z.shape}, expected ({n}, N)")
    k, N = Q.shape[1], Z.shape[1]
    PZ = Z - Q @ (Q.T @ Z) if k else Z.copy()
    if N:
        PZ /= np.sqrt(N)
    return Q, Z, np.hstack([Q, PZ])


def compressed_objective(F, Q: Array, criterion: str = "A"):
    """The compressed objective with deflation basis Q (n x k), written for minimization:

    * ``"A"``: n - k + tr (I + (FQ)^T W FQ)^{-1}, returned as ``optimizers.TraceInv(FQ,
      const=n - k)``;
    * ``"D"``: -log det (I + (FQ)^T W FQ), returned as ``optimizers.LogDet(FQ)``,

    with FQ = Ft Q (p x k). Forming FQ costs k forward solves, counted on F.counter here;
    every evaluation after that (value, gradient, Hessian) is free of solves
    (lem:evalcost(b)).
    """
    from .optimizers import LogDet, TraceInv

    F = _as_forward(F)
    Q = np.asarray(Q, dtype=float)
    crit = str(criterion).upper()
    if crit not in ("A", "D"):
        raise ValueError(f"criterion must be 'A' or 'D', got {criterion!r}")
    FQ = F.matvec(Q)
    if crit == "A":
        return TraceInv(FQ, const=float(F.n - Q.shape[1]))
    return LogDet(FQ)


class DeflatedSAA_A:
    """Deflated shared-probe SAA objective for the A-criterion, matrix-free (minimized):

        hat Phi_A(w) = n - tr V_N + tr(V_N M_w^{-1}),  V_N = QQ^T + (1/N) P_perp Z Z^T P_perp,

    which equals n - U_hat(Ft, w, Q, Z, G) of the dense reference. Implemented as in the
    proof of lem:evalcost(a). Yb = [Q, P_perp Z / sqrt(N)] (so V_N = Yb Yb^T) is formed once
    here, without solves. Each evaluation computes Y = M_w^{-1} Yb by conjugate gradients
    (``krylov.cg_solve``, relative residual ``cg_tol``, all k + N columns together) and

        value  = n - tr V_N + tr(Yb^T Y),
        grad_i = -||(Ft Y)_{i,:}||^2 = -a_i^T M_w^{-1} V_N M_w^{-1} a_i.

    Solve counts of one call, with n_c the CG iterations of column c (``last_cg_iters``):

    * ``value``:      forward = adjoint = sum_c n_c;
    * ``value_grad``: forward = sum_c n_c + (k + N), adjoint = sum_c n_c,

    so value_grad costs sum_c (2 n_c + 1) c_F, i.e. (k + N)(gamma + 1) c_F with gamma = 2 n_CG
    when every column takes n_CG iterations (lem:evalcost(a)). ``last_solves`` holds
    (forward, adjoint) of the last call, measured on F.counter.

    Accuracy: CG minimizes the M_w-norm error, so y^T x_c (x_c the CG iterate for column y)
    undershoots y^T M_w^{-1} y by ||e_c||_{M_w}^2 <= ||r_c||^2 <= cg_tol^2 ||y||^2. Hence the
    value errs by at most cg_tol^2 tr V_N (up to rounding); the gradient error is O(cg_tol).
    """

    def __init__(self, F, Q: Array | None, Z: Array | None, cg_tol: float = 1e-10,
                 cg_maxiter: int | None = None):
        self.F = _as_forward(F)
        self.n, self.p = self.F.n, self.F.p
        self.Q, self.Z, self.Yb = _probe_block(Q, Z, self.n)
        self.k, self.N = self.Q.shape[1], self.Z.shape[1]
        self.trV = float(np.einsum("ij,ij->", self.Yb, self.Yb))       # tr V_N = ||Yb||_F^2
        self.cg_tol = float(cg_tol)
        self.cg_maxiter = cg_maxiter
        self.last_cg_iters: Array = np.zeros(self.Yb.shape[1], dtype=int)
        self.last_solves: tuple[int, int] = (0, 0)
        self.n_evals = 0

    def _solve(self, w: Array) -> Array:
        Y, iters = krylov.cg_solve(MwOperator(self.F, w), self.Yb, tol=self.cg_tol,
                                   maxiter=self.cg_maxiter)
        self.last_cg_iters = np.atleast_1d(iters)
        return Y

    def value(self, w: Array) -> float:
        c0 = self.F.counter.snapshot()
        Y = self._solve(w)
        f = float(self.n - self.trV + np.einsum("ij,ij->", self.Yb, Y))
        c1 = self.F.counter.snapshot()
        self.last_solves = (c1[0] - c0[0], c1[1] - c0[1])
        self.n_evals += 1
        return f

    def value_grad(self, w: Array) -> tuple[float, Array]:
        c0 = self.F.counter.snapshot()
        Y = self._solve(w)
        f = float(self.n - self.trV + np.einsum("ij,ij->", self.Yb, Y))
        FY = self.F.matvec(Y)                                  # k + N forward solves
        g = -np.einsum("ij,ij->i", FY, FY)
        c1 = self.F.counter.snapshot()
        self.last_solves = (c1[0] - c0[0], c1[1] - c0[1])
        self.n_evals += 1
        return f, g


class DeflatedSAA_D:
    """Deflated shared-probe SAA objective for the D-criterion, matrix-free, written for
    minimization:

        f(w) = -hat Phi_D(w),  hat Phi_D(w) = tr(V_N log M_w) = sum_y y^T log(M_w) y,

    the sum over the k + N columns y of Yb = [Q, P_perp Z / sqrt(N)]; hat Phi_D equals
    U_hat(Ft, w, Q, Z, LOG1P) of the dense reference. Each quadratic form is computed by
    ell-step Lanczos (Gauss) quadrature started at y, ||y||^2 e_1^T log(T_m) e_1, with all
    k + N runs in lockstep (``krylov.lanczos_mw``). If ell >= ``krylov.ell_required(b, eta)``
    with b = 1 + s rho_0, every form errs by at most eta ||y||^2 on W_s (prop:Dcrit(b)), so
    the value errs by at most eta tr V_N <= eta (n + k).

    Gradient (a Krylov approximation). For one form, d/dw_i y^T log(M_w) y
    = a_i^T L_log(M_w)[y y^T] a_i, where L_log is the Frechet derivative of log (self-adjoint
    in the trace inner product). We use

        L_log(M_w)[y y^T] ~ V_m L_log(T_m)[||y||^2 e_1 e_1^T] V_m^T,

    so d/dw_i ~ (V_m^T a_i)^T K (V_m^T a_i) with K = L_log(T_m)[||y||^2 e_1 e_1^T], computed
    by Daleckii--Krein on T_m = U diag(theta) U^T (``krylov.log_divided_differences``). The
    vectors V_m^T a_i are the rows of Ft V_m, which Lanczos already computed when it applied
    M_w to each Lanczos vector; so the gradient costs no solves. This is neither the exact
    gradient of hat Phi_D nor that of the computed (quadrature) value. It is exact, to
    rounding, when the Krylov space is invariant (breakdown, e.g. ell >= n), and it converges
    as ell grows, at about half the exponential rate of the value: with m steps the
    approximation is exact when log is replaced by a polynomial of degree <= m, the Gauss
    value for degree <= 2m - 1. So ``ell_required(b, eta)`` controls the value, not the
    gradient; in the tests a gradient accurate to about eta took about twice as many steps
    as a value accurate to eta (a heuristic, not a bound).

    Solve counts of one call (``value`` and ``value_grad`` alike), with m_c the Lanczos steps
    of column c (``last_steps``): forward = sum_c m_c, adjoint = sum_c (m_c - 1) over the
    columns that ran all ell steps plus sum_c m_c over those that broke down (m_c < ell).
    Without breakdown this is (k + N) ell forward and (k + N)(ell - 1) adjoint solves, i.e.
    (k + N)(2 ell - 1) c_F (the Golub--Kahan count of prop:Dcrit(c); def:cost(iii) charges
    2 ell). ``last_solves`` holds (forward, adjoint) of the last call, measured on F.counter.
    """

    def __init__(self, F, Q: Array | None, Z: Array | None, ell: int, reorth: bool = True,
                 breakdown_tol: float = 1e-12):
        self.F = _as_forward(F)
        self.n, self.p = self.F.n, self.F.p
        self.Q, self.Z, self.Yb = _probe_block(Q, Z, self.n)
        self.k, self.N = self.Q.shape[1], self.Z.shape[1]
        self.ell = int(ell)
        if self.ell < 1:
            raise ValueError(f"ell must be >= 1, got {ell}")
        self.reorth = bool(reorth)
        self.breakdown_tol = float(breakdown_tol)
        self.last_steps: Array = np.zeros(self.Yb.shape[1], dtype=int)
        self.last_breakdown: Array = np.zeros(self.Yb.shape[1], dtype=bool)
        self.last_solves: tuple[int, int] = (0, 0)
        self.n_evals = 0

    def _evaluate(self, w: Array, grad: bool) -> tuple[float, Array | None]:
        c0 = self.F.counter.snapshot()
        res = krylov.lanczos_mw(self.F, w, self.Yb, self.ell, reorth=self.reorth,
                                tol=self.breakdown_tol, keep_forward=grad)
        val = 0.0
        g = np.zeros(self.p) if grad else None
        for c in range(self.Yb.shape[1]):
            m = int(res.m[c])
            if m == 0:                                        # zero column: contributes 0
                continue
            theta, U = krylov.tridiag_eigh(*res.tridiagonal(c))
            u = U[0]                                          # U^T e_1
            val += res.norm2[c] * float(np.sum(u * u * np.log(theta)))
            if grad:
                D = krylov.log_divided_differences(theta)
                Gu = (res.FV[:m, :, c].T @ U) * u             # rows (V_m^T a_i)^T U diag(u)
                g += res.norm2[c] * np.einsum("ia,ia->i", Gu @ D, Gu)
        self.last_steps = res.m.copy()
        self.last_breakdown = res.breakdown.copy()
        c1 = self.F.counter.snapshot()
        self.last_solves = (c1[0] - c0[0], c1[1] - c0[1])
        self.n_evals += 1
        return -val, (-g if grad else None)

    def value(self, w: Array) -> float:
        return self._evaluate(w, grad=False)[0]

    def value_grad(self, w: Array) -> tuple[float, Array]:
        return self._evaluate(w, grad=True)
