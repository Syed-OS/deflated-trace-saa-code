"""Exact evaluation in data space (Phase 7, Step 7.3).

At scale (n ~ 1e5, p in the thousands) the criteria and the shared-probe estimators are
evaluated exactly, to rounding, from

    K = Ft Ft^T  (p x p)      and      G = Ft Yb  (p x q),  Yb = [Q, P_perp Z / sqrt(N)],

with no PDE solve after K and G are formed. Write S = supp w, m = |S|, D = diag(w_S)^{1/2},
X = D K_{S,:} (m x p, column i is x_i = D K_{S,i}), A = I_m + D K_SS D, U = A^{-1} X, and
P = (I + Ft^T W Ft)^{-1} = I - Ft_S^T D A^{-1} D Ft_S (Woodbury). Then, with a_i the rows of Ft:

* a_i^T P a_j        = K_ij - x_i^T u_j                      (B1 = K - X^T U)
* (P a_i)^T (P a_j)  = K_ij - x_i^T u_j - u_i^T u_j          (B2 = K - X^T U - U^T U)
* Phi_A(w) = tr P = n - m + tr A^{-1};   grad_i = -||P a_i||^2 = -(B2)_ii
* Phi_D(w) = log det A;                  d/dw_i = a_i^T P a_i = (B1)_ii
* hat Phi_A(w) = n - tr V_N + tr(V_N P) = n - tr(Bt^T A^{-1} Bt),   Bt = D G_S,
  grad_i = -||R_i||^2,  R = G - X^T A^{-1} Bt  (row i is a_i^T P Yb).

The Hessians are those of ``optimizers.TraceInv`` / ``LogDet`` written with B1, B2 and R:
2 B1 o B2 (exact A), B1 o B1 (D), 2 B1 o (R R^T) (estimator). Every class below is written for
minimization and has ``value``, ``value_grad`` and ``value_grad_hess``, so it can be passed to
``optimizers.minimize_simplex``, ``frank_wolfe`` or ``projected_gradient``.

* ``PhiA_DS(K, n)``          exact A-criterion Phi_A = tr (I + H(w))^{-1}
* ``NegPhiD_DS(K)``          minus the exact D-criterion, -log det (I + H(w))
* ``SAA_A_DS(K, G, n)``      the deflated shared-probe A estimator hat Phi_A; G = Ft Yb
* ``NegSAA_D_DS(K, G)``      minus the deflated shared-probe D estimator, -tr(V_N log(I + H(w)))
* ``G_from(FtQ, FtZ, QtZ, N)``  G from Ft Q, Ft Z and Q^T Z: Ft P_perp Z = Ft Z - (Ft Q)(Q^T Z)
                              (Q orthonormal)
* ``a_posteriori_A_DS(K, w, s, FtQ, FtPZ, delta)``  the a posteriori certificate of
  ``certify.a_posteriori_A`` (thm:cert) in data space: with fresh probes Z' (n x N'),
  ||u_i||^2 = ||Q^T P a_i||^2 + ||P_perp P a_i||^2, the first part exact (row i of
  R(Ft Q)), the second estimated by (1/N') ||row i of R(Ft P_perp Z')||^2, where
  R(G) = G - X^T A^{-1} D G_S as above

The cost of one evaluation is O(m^2 p + m^3) flops (plus O(m p q) for the estimator), where
m is the support size, never a PDE solve.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

Array = np.ndarray


class _Core:
    """Support quantities at one design w (see the module docstring)."""

    def __init__(self, K: Array, w: Array):
        w = np.asarray(w, dtype=float)
        if np.any(w < 0):
            raise ValueError("weights must be nonnegative")
        self.S = np.flatnonzero(w > 0)
        self.m = self.S.size
        d = np.sqrt(w[self.S])
        self.d = d
        self.X = d[:, None] * K[self.S, :]                        # m x p
        A = d[:, None] * K[np.ix_(self.S, self.S)] * d[None, :]
        A[np.diag_indices_from(A)] += 1.0
        self.A = A
        self.cho = sla.cho_factor(A, lower=True, check_finite=False) if self.m else None

    def solve(self, B: Array) -> Array:
        if self.m == 0:
            return np.zeros_like(B)
        return sla.cho_solve(self.cho, B, check_finite=False)

    def logdet(self) -> float:
        if self.m == 0:
            return 0.0
        return float(2.0 * np.sum(np.log(np.diag(self.cho[0]))))

    def trace_inv(self) -> float:
        if self.m == 0:
            return 0.0
        Li = sla.solve_triangular(self.cho[0], np.eye(self.m), lower=True, check_finite=False)
        return float(np.einsum("ij,ij->", Li, Li))


class PhiA_DS:
    """Phi_A(w) = tr (I_n + Ft^T W Ft)^{-1} = n - m + tr A^{-1}, from K = Ft Ft^T."""

    def __init__(self, K: Array, n: int):
        self.K = np.asarray(K, dtype=float)
        self.n = int(n)
        self.p = self.K.shape[0]
        self.Kdiag = np.diag(self.K).copy()

    def value(self, w: Array) -> float:
        c = _Core(self.K, w)
        return float(self.n - c.m + c.trace_inv())

    def _grad_parts(self, c: _Core):
        U = c.solve(c.X)
        xu = np.einsum("ij,ij->j", c.X, U)
        uu = np.einsum("ij,ij->j", U, U)
        return U, -(self.Kdiag - xu - uu)

    def value_grad(self, w: Array):
        c = _Core(self.K, w)
        f = float(self.n - c.m + c.trace_inv())
        _, g = self._grad_parts(c)
        return f, g

    def value_grad_hess(self, w: Array):
        c = _Core(self.K, w)
        f = float(self.n - c.m + c.trace_inv())
        U, g = self._grad_parts(c)
        B1 = self.K - c.X.T @ U
        B2 = B1 - U.T @ U
        return f, g, 2.0 * B1 * B2


class NegPhiD_DS:
    """-Phi_D(w) = -log det (I_n + Ft^T W Ft) = -log det A, from K = Ft Ft^T."""

    def __init__(self, K: Array):
        self.K = np.asarray(K, dtype=float)
        self.p = self.K.shape[0]
        self.Kdiag = np.diag(self.K).copy()

    def value(self, w: Array) -> float:
        return -_Core(self.K, w).logdet()

    def value_grad(self, w: Array):
        c = _Core(self.K, w)
        U = c.solve(c.X)
        g = -(self.Kdiag - np.einsum("ij,ij->j", c.X, U))
        return -c.logdet(), g

    def value_grad_hess(self, w: Array):
        c = _Core(self.K, w)
        U = c.solve(c.X)
        B1 = self.K - c.X.T @ U
        return -c.logdet(), -np.diag(B1).copy(), B1 * B1


class SAA_A_DS:
    """hat Phi_A(w) = n - tr V_N + tr(V_N P) = n - tr(Bt^T A^{-1} Bt), Bt = D G_S, with
    G = Ft Yb (p x q) and V_N = Yb Yb^T. Equals ``estimators.DeflatedSAA_A`` and the dense
    ``optimizers.TraceInv(Ft, Vfac=Yb, const=n - ||Yb||_F^2)``."""

    def __init__(self, K: Array, G: Array, n: int):
        self.K = np.asarray(K, dtype=float)
        self.G = np.asarray(G, dtype=float)
        self.n = int(n)
        self.p = self.K.shape[0]
        if self.G.shape[0] != self.p:
            raise ValueError(f"G has {self.G.shape[0]} rows, expected {self.p}")

    def _parts(self, w: Array):
        c = _Core(self.K, w)
        Bt = c.d[:, None] * self.G[c.S, :]                          # m x q
        AiBt = c.solve(Bt)
        f = float(self.n - np.einsum("ij,ij->", Bt, AiBt))
        return c, AiBt, f

    def value(self, w: Array) -> float:
        return self._parts(w)[2]

    def value_grad(self, w: Array):
        c, AiBt, f = self._parts(w)
        R = self.G - c.X.T @ AiBt
        return f, -np.einsum("ij,ij->i", R, R)

    def value_grad_hess(self, w: Array):
        c, AiBt, f = self._parts(w)
        R = self.G - c.X.T @ AiBt
        U = c.solve(c.X)
        B1 = self.K - c.X.T @ U
        return f, -np.einsum("ij,ij->i", R, R), 2.0 * B1 * (R @ R.T)


def G_from(FtQ: Array | None, FtZ: Array | None, QtZ: Array | None, N: int) -> Array:
    """G = Ft [Q, P_perp Z / sqrt(N)] from Ft Q (p x k), Ft Z (p x N) and Q^T Z (k x N):
    Ft P_perp Z = Ft Z - (Ft Q)(Q^T Z). Either block may be None (k = 0 or N = 0)."""
    blocks = []
    if FtQ is not None and FtQ.shape[1]:
        blocks.append(np.asarray(FtQ, dtype=float))
    if FtZ is not None and FtZ.shape[1]:
        FZ = np.asarray(FtZ, dtype=float)
        if FtQ is not None and FtQ.shape[1]:
            FZ = FZ - FtQ @ QtZ
        blocks.append(FZ / np.sqrt(N))
    if not blocks:
        raise ValueError("G needs Q or Z")
    return np.hstack(blocks)


def _h(lam: Array) -> Array:
    """h(x) = log(1 + x) / x, with h(0) = 1."""
    lam = np.asarray(lam, dtype=float)
    out = np.ones_like(lam)
    nz = lam > 1e-300
    out[nz] = np.log1p(lam[nz]) / lam[nz]
    return out


class NegSAA_D_DS:
    """f(w) = -hat Phi_D(w) = -tr(V_N log M_w), M_w = I + Ft^T W Ft, V_N = Yb Yb^T, from K and
    G = Ft Yb. Equals ``estimators.DeflatedSAA_D`` at ell = n (exact quadrature).

    With B = D Ft_S (m x n), C = B B^T = D K_SS D = Qc diag(lam) Qc^T and h(x) = log(1+x)/x:

    * value: log M = B^T h(C) B, so hat Phi_D = tr(Bt^T h(C) Bt), Bt = B Yb = D G_S.
    * gradient: d/dw_i tr(V log M) = a_i^T L_log(M)[V] a_i (Frechet derivative, Daleckii--Krein).
      The eigenvectors of M with eigenvalue 1 + lam_j > 1 are e_j = B^T q_j / sqrt(lam_j); on
      their orthogonal complement M = I. With alpha_i = E^T a_i = lam^{-1/2} Qc^T x_i,
      Phi = E^T Yb = lam^{-1/2} Qc^T Bt and psi_i = Yb^T (I - E E^T) a_i = G_i^T - Phi^T alpha_i:

          a_i^T L[V] a_i = alpha_i^T (Dl o Phi Phi^T) alpha_i + 2 alpha_i^T diag(h(lam)) Phi psi_i
                           + ||psi_i||^2,

      where Dl are the divided differences of log at the 1 + lam_j (``krylov``), h(lam_j) is
      the divided difference between 1 + lam_j and 1, and log'(1) = 1 on the complement.
    * Directions with lam_j <= ``lam_floor`` are put in the complement (eigenvalue 1 instead
      of 1 + lam_j), which keeps lam^{-1/2} bounded. This changes the gradient by O(lam_floor)
      relative; the value is computed with every lam_j.

    No Hessian: use ``optimizers.projected_gradient`` or ``frank_wolfe``.
    """

    def __init__(self, K: Array, G: Array, lam_floor: float = 1e-10):
        self.K = np.asarray(K, dtype=float)
        self.G = np.asarray(G, dtype=float)
        self.p = self.K.shape[0]
        if self.G.shape[0] != self.p:
            raise ValueError(f"G has {self.G.shape[0]} rows, expected {self.p}")
        self.lam_floor = float(lam_floor)

    def _eig(self, w: Array):
        w = np.asarray(w, dtype=float)
        if np.any(w < 0):
            raise ValueError("weights must be nonnegative")
        S = np.flatnonzero(w > 0)
        d = np.sqrt(w[S])
        C = d[:, None] * self.K[np.ix_(S, S)] * d[None, :]
        lam, Qc = np.linalg.eigh(C) if S.size else (np.zeros(0), np.zeros((0, 0)))
        lam = np.maximum(lam, 0.0)
        Bt = d[:, None] * self.G[S, :]
        T = Qc.T @ Bt                                             # m x q
        val = float(np.sum(_h(lam) * np.einsum("ij,ij->i", T, T)))
        return S, d, lam, Qc, T, val

    def value(self, w: Array) -> float:
        return -self._eig(w)[5]

    def value_grad(self, w: Array):
        from .krylov import log_divided_differences

        S, d, lam, Qc, T, val = self._eig(w)
        keep = lam > self.lam_floor
        lk = lam[keep]
        sq = np.sqrt(lk)
        X = d[:, None] * self.K[S, :]                             # m x p
        alpha = (Qc[:, keep].T @ X) / sq[:, None]                 # m' x p
        Phi = T[keep] / sq[:, None]                               # m' x q
        Psi = self.G.T - Phi.T @ alpha                            # q x p
        Dl = log_divided_differences(1.0 + lk)
        t1 = np.einsum("ji,ji->i", alpha, (Dl * (Phi @ Phi.T)) @ alpha)
        t2 = 2.0 * np.einsum("ji,ji->i", alpha, _h(lk)[:, None] * (Phi @ Psi))
        t3 = np.einsum("ji,ji->i", Psi, Psi)
        return -val, -(t1 + t2 + t3)


def a_posteriori_A_DS(K: Array, w: Array, s: float, FtQ: Array | None, FtPZ: Array,
                      delta: float):
    """The a posteriori certificate of ``certify.a_posteriori_A`` in data space.

    FtQ = Ft Q (p x k, Q orthonormal; None or k = 0 for no deflation) and FtPZ = Ft P_perp Z'
    (p x N') for fresh Rademacher probes Z' that are independent of w. Valid with probability
    at least 1 - delta (pair lemma and a union bound over i, as in ``certify``). Returns a
    ``certify.Certificate``; its bound dominates Phi_A(w) - min_{W_s} Phi_A on that event.
    Cost: no solve, O(m^2 p + m p (k + N')) flops once Ft Q and Ft P_perp Z' are formed.
    """
    from .certify import Certificate, r_level

    K = np.asarray(K, dtype=float)
    p = K.shape[0]
    c = _Core(K, w)

    def rows_sq(G):
        G = np.asarray(G, dtype=float)
        R = G - c.X.T @ c.solve(c.d[:, None] * G[c.S, :])
        return np.einsum("ij,ij->i", R, R)

    gQ = rows_sq(FtQ) if FtQ is not None and FtQ.shape[1] else np.zeros(p)
    Np = FtPZ.shape[1]
    gS = rows_sq(FtPZ) / Np
    rad = r_level(np.log(2.0 * p / delta), Np)
    grad_hat = gQ + gS
    upper = np.full(p, np.inf) if rad >= 1.0 else gQ + gS / (1.0 - rad)
    lower = gQ + gS / (1.0 + rad)
    w = np.asarray(w, dtype=float)
    return Certificate(bound=float(s * upper.max() - w @ lower),
                       gap_hat=float(s * grad_hat.max() - w @ grad_hat), radius=rad,
                       grad_hat=grad_hat, upper=upper, lower=lower)


def fw_gap_A_DS(K: Array, w: Array, s: float, n: int) -> float:
    """Exact Frank--Wolfe gap of Phi_A at w over W_s (an upper bound on its excess)."""
    _, g = PhiA_DS(K, n).value_grad(w)
    return float(np.asarray(w, dtype=float) @ g - s * g.min())

