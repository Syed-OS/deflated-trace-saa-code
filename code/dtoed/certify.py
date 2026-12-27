"""A posteriori certificates for the excess of a design (Phase 5, Step 5.5).

The certificate bounds Phi(w) - min Phi at a *given* design w (for instance the SAA
minimizer, or the compressed optimum) with fresh probes, independent of w:

* the true gradient is d_i Phi_A(w) = -||u_i||^2, u_i = M(w)^{-1} a_i, and
  ||u_i||^2 = ||Q^T u_i||^2 + ||c_i||^2 with c_i = P_perp u_i;
* the first part is exact (k solves); the second is estimated by c_i^T S' c_i with
  S' = (1/N') sum z z^T over fresh Rademacher probes (N' solves) -- unbiased;
* on the event |c_i^T E' c_i| <= r ||c_i||^2 for all i (probability >= 1 - delta by the
  pair lemma and a union bound, r = r(log(2p/delta)) at N'), the convexity bound
  Phi(w) - Phi_* <= sum_i w_i d_i Phi - s min_i d_i Phi is dominated by the certificate.

Everything here is a dense reference implementation in the reduced coordinates of
``dtoed.reduced`` (L: p x r, Qt: r x k, probes zt in R^r).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla

Array = np.ndarray


def r_level(x: float, N: int) -> float:
    """r(x) = 2 sqrt(x/N) + 2x/N (pair lemma level)."""
    return float(2.0 * np.sqrt(x / N) + 2.0 * x / N)


@dataclass
class Certificate:
    bound: float          # certified upper bound on Phi_A(w) - Phi_*
    gap_hat: float        # plug-in estimate of the true Frank-Wolfe gap at w
    radius: float         # r at N' and delta
    grad_hat: Array       # estimated ||u_i||^2
    upper: Array          # certified upper bounds on ||u_i||^2
    lower: Array          # certified lower bounds on ||u_i||^2


def a_posteriori_A(L: Array, w: Array, s: float, Qt: Array, Zt: Array, delta: float) -> Certificate:
    """Certificate for the A-criterion at design w with fresh probes Zt (r x N', already
    projected: Zt = (I - Qt Qt^T) V^T z).  Valid with probability >= 1 - delta whenever w is
    independent of Zt.  Returns bound = +inf if r >= 1."""
    p, r = L.shape
    Np = Zt.shape[1]
    M = (L.T * w) @ L
    M[np.diag_indices_from(M)] += 1.0
    cf = sla.cho_factor(M, lower=True, check_finite=False)
    # exact deflated part: ||Q^T M^{-1} a_i||^2 = ||(M^{-1} Qt)^T l_i||^2
    if Qt.shape[1]:
        YQ = sla.cho_solve(cf, Qt, check_finite=False)          # r x k
        gQ = np.sum((L @ YQ) ** 2, axis=1)
    else:
        gQ = np.zeros(p)
    # stochastic part: c_i^T S' c_i = (1/N') sum_l (l_i^T M^{-1} zt_l)^2
    YZ = sla.cho_solve(cf, Zt, check_finite=False)               # r x N'
    gS = np.sum((L @ YZ) ** 2, axis=1) / Np
    rad = r_level(np.log(2.0 * p / delta), Np)
    grad_hat = gQ + gS
    if rad >= 1.0:
        upper = np.full(p, np.inf)
    else:
        upper = gQ + gS / (1.0 - rad)
    lower = gQ + gS / (1.0 + rad)
    gap_hat = float(s * grad_hat.max() - w @ grad_hat)
    bound = float(s * upper.max() - w @ lower)
    return Certificate(bound=bound, gap_hat=gap_hat, radius=rad, grad_hat=grad_hat,
                       upper=upper, lower=lower)


def true_gap_A(L: Array, w: Array, s: float) -> float:
    """Exact Frank-Wolfe gap of Phi_A at w (reference; costs p solves)."""
    M = (L.T * w) @ L
    M[np.diag_indices_from(M)] += 1.0
    U = sla.cho_solve(sla.cho_factor(M, lower=True), L.T).T      # p x r, rows u_i
    g = np.sum(U * U, axis=1)
    return float(s * g.max() - w @ g)


def spending(j: int, delta: float) -> float:
    """Error-spending level delta_j = 6 delta / (pi^2 j^2), j = 1, 2, ...; sum_j delta_j = delta."""
    return float(6.0 * delta / (np.pi ** 2 * j * j))
