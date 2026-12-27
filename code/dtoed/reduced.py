"""Exact reduction of the OED problem to the row space of Ft.

Write the thin SVD Ft = U S V^T (V: n x r). Every quantity in the project depends on Ft
only through the Gram matrix G = Ft Ft^T, apart from probes, which enter through V^T z.
Replacing Ft by the p x r factor L = U S therefore changes nothing:

* H(w) = V (L^T W L) V^T, so tr phi(H(w)) = tr phi(L^T W L) for phi(0) = 0;
* a deflation basis Q inside range(V) (truncated SVD, or pivoted QR on the rows) is
  Q = V Qt, the tails are ||b_i|| = ||(I - Qt Qt^T) l_i||, and Ft Q = L Qt;
* the deflated estimator tr(V_N phi(H)) with V_N = P + (1/N) sum (P_perp z)(P_perp z)^T
  equals tr(Vt phi(L^T W L)) with Vt = Qt Qt^T + (1/N) sum zt zt^T and
  zt = (I - Qt Qt^T) V^T z.

All exact objectives, designs and certificates of Phase 3 are computed in this r-space.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla

Array = np.ndarray


@dataclass
class Reduced:
    L: Array      # p x r, L L^T = Ft Ft^T
    V: Array      # n x r, orthonormal right singular vectors of Ft
    sv: Array     # singular values of Ft (length r, descending)
    n: int        # parameter dimension of the original problem

    @classmethod
    def from_Ft(cls, Ft: Array) -> "Reduced":
        U, s, Vt = np.linalg.svd(Ft, full_matrices=False)
        return cls(L=U * s, V=Vt.T, sv=s, n=Ft.shape[1])

    @property
    def p(self) -> int:
        return self.L.shape[0]

    @property
    def r(self) -> int:
        return self.L.shape[1]

    # -- deflation bases in reduced coordinates ---------------------------------
    def Qt_svd(self, k: int) -> Array:
        """Truncated-SVD deflation: the first k coordinate vectors."""
        return np.eye(self.r)[:, :k]

    def Qt_piv(self, k: int) -> Array:
        """Column-pivoted QR on Ft^T (equivalently on L^T: V is an isometry)."""
        if k == 0:
            return np.zeros((self.r, 0))
        Qf, _, _ = sla.qr(self.L.T, mode="economic", pivoting=True)
        return Qf[:, :k].copy()

    def tails(self, Qt: Array) -> Array:
        """||b_i||^2 = ||(I - Qt Qt^T) l_i||^2 for every row."""
        B = self.L - (self.L @ Qt) @ Qt.T if Qt.shape[1] else self.L
        return np.einsum("ij,ij->i", B, B)

    def probes(self, Z: Array, Qt: Array) -> Array:
        """zt = (I - Qt Qt^T) V^T z for the columns of an n x N probe matrix Z."""
        Zt = self.V.T @ Z
        return Zt - Qt @ (Qt.T @ Zt) if Qt.shape[1] else Zt


def rho_profiles(red: Reduced, kmax: int) -> dict[str, Array]:
    """rho_k for k = 0..kmax under truncated SVD and pivoted QR, plus reference curves.

    * ``svd``: max_i sum_{j>k} L_ij^2 (L = U S has the SVD coordinates as columns);
    * ``piv``: R_{k+1,k+1}^2 of column-pivoted QR of L^T; with Businger--Golub pivoting
      this is the largest residual column norm after k steps, i.e. rho_k exactly;
    * ``sv2``: sigma_{k+1}^2, an upper bound for the SVD profile (rows of U have norm <= 1);
    * ``mean_svd``: sum_{j>k} sigma_j^2 / p. The SVD subspace minimizes the total tail
      sum_i ||b_i||^2 = ||Ft P_perp||_F^2 over all rank-k subspaces, and rho_k is at least
      the mean tail, so this is a lower bound for rho_k of *every* rank-k deflation.
    """
    L2 = red.L**2
    rev = np.cumsum(L2[:, ::-1], axis=1)[:, ::-1]           # rev[:, j] = sum_{j' >= j}
    rev = np.concatenate([rev, np.zeros((red.p, 1))], axis=1)
    K = np.arange(kmax + 1)
    Kc = np.minimum(K, red.r)
    svd = rev[:, Kc].max(axis=0)
    _, R, _ = sla.qr(red.L.T, mode="economic", pivoting=True)
    d = np.abs(np.diag(R)) ** 2
    d = np.concatenate([d, np.zeros(max(0, kmax + 1 - len(d)))])
    piv = d[K]
    piv[0] = np.einsum("ij,ij->i", red.L, red.L).max()      # rho_0 (diag(R)[0] equals it)
    sv2 = np.concatenate([red.sv**2, np.zeros(max(0, kmax + 1 - red.r))])[K]
    tail_total = np.concatenate([np.cumsum((red.sv**2)[::-1])[::-1], [0.0]])
    mean_svd = tail_total[Kc] / red.p
    return {"k": K, "svd": svd, "piv": piv, "sv2": sv2, "mean_svd": mean_svd}
