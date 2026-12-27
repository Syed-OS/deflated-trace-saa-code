"""Deflation subspaces Q and column tails (notation section 3).

* ``Q_svd(Ft, k)``      top-k right singular vectors of Ft
* ``Q_piv(Ft, k)``      orthonormal basis of the first k pivots of column-pivoted QR
                        on Ft^T (greedy max-residual selection of rows a_i)
* ``Q_random(n, k, rng)`` Haar-random orthonormal basis (for verification)
* ``tails(Ft, Q)``      ||b_i||^2 = ||(I - QQ^T) a_i||^2, i = 1..p
* ``rho(Ft, Q)``        rho_k = max_i ||b_i||^2
* ``tail_mass(Ft, Q, w)``  T(w) = sum_i w_i ||b_i||^2
"""
from __future__ import annotations

import numpy as np
import scipy.linalg as sla

Array = np.ndarray


def _check_k(Ft: Array, k: int) -> None:
    if k > min(Ft.shape):
        raise ValueError(f"k={k} exceeds min(p, n)={min(Ft.shape)}; the SVD and pivoted "
                         "subspaces have at most that many columns")


def Q_svd(Ft: Array, k: int) -> Array:
    n = Ft.shape[1]
    if k == 0:
        return np.zeros((n, 0))
    _check_k(Ft, k)
    _, _, Vt = np.linalg.svd(Ft, full_matrices=False)
    return Vt[:k].T.copy()


def Q_piv(Ft: Array, k: int) -> Array:
    n = Ft.shape[1]
    if k == 0:
        return np.zeros((n, 0))
    _check_k(Ft, k)
    Qf, _, piv = sla.qr(Ft.T, mode="economic", pivoting=True)
    return Qf[:, :k].copy()


def Q_random(n: int, k: int, rng: np.random.Generator) -> Array:
    if k == 0:
        return np.zeros((n, 0))
    Z = rng.standard_normal((n, k))
    Qf, R = np.linalg.qr(Z)
    return Qf * np.sign(np.diag(R))


def project_out(Ft: Array, Q: Array) -> Array:
    """B = Ft (I - QQ^T): rows b_i^T."""
    if Q.shape[1] == 0:
        return Ft.copy()
    return Ft - (Ft @ Q) @ Q.T


def tails(Ft: Array, Q: Array) -> Array:
    B = project_out(Ft, Q)
    return np.einsum("ij,ij->i", B, B)


def rho(Ft: Array, Q: Array) -> float:
    return float(np.max(tails(Ft, Q)))


def tail_mass(Ft: Array, Q: Array, w: Array) -> float:
    return float(np.dot(np.asarray(w, dtype=float), tails(Ft, Q)))


# ---------------------------------------------------------------------------
# Certified tail-optimal deflation (Phase 3.3)
# ---------------------------------------------------------------------------
# The column tail of a rank-k subspace S for the rows l_i of a factor L (e.g. the reduced
# factor of dtoed.reduced, or Ft itself) is rho(S) = max_i ||(I - P_S) l_i||^2. The
# tail-optimal value rho_k^* = min_{dim S = k} rho(S) is a minimax problem (the
# l_infinity subspace-approximation / outer-radius problem of computational geometry).
#
# * tail_lower_bound: for every u in the simplex,
#       rho_k^* >= min_S sum_i u_i ||(I - P_S) l_i||^2
#                = sum of the r - k smallest eigenvalues of L^T diag(u) L   (Ky Fan),
#   so every u certifies a lower bound (the dual of the Fantope relaxation
#   min{max_i l_i^T X l_i : 0 <= X <= I, tr X = r - k}). The concave dual is maximized by
#   exponentiated supergradient ascent; the best value seen is returned, so the bound is
#   valid however far the ascent is from its maximum.
# * weighted_svd: top-k eigenvectors of L^T diag(u) L for the dual weights u. Its tail
#   divided by the lower bound certifies its suboptimality factor, instance by instance.
import math  # noqa: E402
from dataclasses import dataclass  # noqa: E402


def row_tails(L: Array, W: Array) -> Array:
    """||(I - W W^T) l_i||^2 for an orthonormal r x k basis W.

    Computed from the residual rows, not as ||l_i||^2 - ||W^T l_i||^2: the difference loses
    about eps ||l_i||^2 to cancellation, which matters once the tail is 1e-12 ||l_i||^2."""
    if W.shape[1] == 0:
        return np.einsum("ij,ij->i", L, L)
    R = L - (L @ W) @ W.T
    return np.einsum("ij,ij->i", R, R)


def _top_k(M: Array, k: int):
    r = M.shape[0]
    if k == 0:
        return np.zeros(0), np.zeros((r, 0))
    return sla.eigh(M, subset_by_index=[r - k, r - 1])


def certified_dual_value(L: Array, u: Array, k: int) -> float:
    """A lower bound, rigorous in floating point, on f(u) / sum(u), where f(u) is the sum of
    the r - k smallest eigenvalues of L^T diag(u) L, i.e. sum_{j > k} sigma_j(A)^2 for
    A = diag(u)^{1/2} L.

    The singular values of A are used instead of the eigenvalues of A^T A: a backward-stable
    SVD returns each sigma_j to within an absolute error c eps sigma_1, so small sigma_j^2 keep
    their accuracy, whereas the eigenvalues of A^T A carry an absolute error of order
    eps sigma_1^2. Margins: forming A perturbs it by at most 2 eps ||A||_F
    <= 2 sqrt(r) eps sigma_1; the SVD by at most c eps sigma_1, with c = 10 max(p, r) (well
    above the LAPACK bound); Weyl's inequality then bounds |sigma_j - computed sigma_j| by
    delta = (2 sqrt(r) + c) eps sigma_1 (1.01 for rounding in sigma_1 itself). The final
    sum and the normalization by sum(u) get a relative margin (2r + 2p) eps."""
    p, r = L.shape
    if k >= min(p, r):
        return 0.0
    u = np.asarray(u, float)
    eps = np.finfo(float).eps
    sv = sla.svdvals(np.sqrt(u)[:, None] * L)
    delta = 1.01 * (2 * math.sqrt(r) + 10 * max(p, r)) * eps * sv[0]
    low = np.maximum(sv[k:] - delta, 0.0)
    val = float(np.sum(low * low)) / float(np.sum(u))
    return max(val * (1 - (2 * r + 2 * p) * eps), 0.0)


def tail_lower_bound(L: Array, k: int, iters: int = 300, u0: Array | None = None):
    """Certified lower bound on rho_k^*, and the dual weights attaining it: (lb, u).

    The ascent itself uses eigenvalues of L^T diag(u) L (cheap); the value returned is
    re-evaluated at the best weights by certified_dual_value, so it is a lower bound on
    rho_k^* also after rounding."""
    p, r = L.shape
    if k >= r:
        return 0.0, np.full(p, 1.0 / p)
    nrm2 = np.einsum("ij,ij->i", L, L)
    u = np.full(p, 1.0 / p) if u0 is None else np.asarray(u0, float) / np.sum(u0)
    best, ubest = -math.inf, u.copy()
    for _ in range(iters):
        M = (L.T * u) @ L
        lam, Wt = _top_k(M, k)
        f = float(np.trace(M) - lam.sum())          # sum of the r - k smallest eigenvalues
        if f > best:
            best, ubest = f, u.copy()
        LW = L @ Wt
        g = nrm2 - np.einsum("ij,ij->i", LW, LW)    # supergradient (ascent only)
        spread = g.max() - g.min()
        if spread <= 0:
            break
        eta = math.sqrt(2 * math.log(p) / iters) / spread
        z = np.log(np.maximum(u, 1e-300)) + eta * (g - g.max())
        u = np.exp(z - z.max())
        u /= u.sum()
    return certified_dual_value(L, ubest, k), ubest


def weighted_svd(L: Array, k: int, u: Array) -> Array:
    """Orthonormal r x k basis: the top-k eigenvectors of L^T diag(u) L."""
    return _top_k((L.T * u) @ L, k)[1]


@dataclass
class TailOptimal:
    W: Array            # r x k orthonormal basis
    rho: float          # its column tail
    lower: float        # certified lower bound on rho_k^*
    rho_svd: float      # tail of the truncated SVD basis, for reference

    @property
    def ratio(self) -> float:
        """rho / lower: certified bound on the suboptimality factor of W."""
        return self.rho / self.lower if self.lower > 0 else math.inf


def tail_optimal(L: Array, k: int, iters: int = 300) -> TailOptimal:
    """Weighted-SVD basis with its certificate; the SVD basis is kept if it is better."""
    lb, u = tail_lower_bound(L, k, iters)
    W = weighted_svd(L, k, u)
    rho_w = float(row_tails(L, W).max())
    Ws = np.linalg.svd(L, full_matrices=False)[2][:k].T
    rho_s = float(row_tails(L, Ws).max())
    if rho_s < rho_w:
        W, rho_w = Ws, rho_s
    return TailOptimal(W=W, rho=rho_w, lower=lb, rho_svd=rho_s)


# ---------------------------------------------------------------------------
# Matrix-free bases (Phase 7, Step 7.1)
# ---------------------------------------------------------------------------
# Each function below touches Ft only through a linop.ForwardOperator F (F.matvec = Ft X,
# F.rmatvec = Ft^T Y), and every application to one vector is one solve (c_F, trade-off note
# def:cost), counted in F.counter. The solve counts stated in the docstrings are exact and
# are checked against the counter in tests/test_deflation_mf.py.
#
# * Q_rsvd_mf          randomized range finder + Rayleigh--Ritz: the truncated SVD,
#                      (2 power + 2) min(k + oversample, p, n) solves
# * Q_sketch_pivot_mf  sketch-then-pivot (tail note, prop:xgl): ell + k solves, + k for Ft Q
# * Q_piv_mf           exact greedy pivoting (Businger--Golub) on the rows: p adjoint solves
def _check_k_mf(F, k: int) -> None:
    if k < 0 or k > min(F.p, F.n):
        raise ValueError(f"k={k} must lie in [0, min(p, n)] = [0, {min(F.p, F.n)}]")


def Q_rsvd_mf(F, k: int, oversample: int = 10, power: int = 1,
              rng: np.random.Generator | None = None) -> tuple[Array, Array]:
    """Top-k right singular subspace of Ft by a randomized range finder; returns (Q, FQ).

    With ell = min(k + oversample, p, n) and Omega Gaussian p x ell:

        Y = (Ft^T Ft)^power Ft^T Omega        (orthonormalized after every application),
        B = Ft Qy,  B = U S V^T  (thin SVD),  Q = Qy V[:, :k],  FQ = B V[:, :k] = Ft Q.

    Q (n x k) has orthonormal columns; FQ (p x k) comes from B at no extra solve.
    range(Y) lies in range(Ft^T); when rank(Ft) <= ell the two are equal (almost surely),
    and Rayleigh--Ritz then returns the exact top-k right singular subspace (in exact
    arithmetic, if sigma_k > sigma_{k+1}). The sketch is capped at min(p, n) columns.

    Solve cost (exact, counted): ell (power + 1) adjoint and ell (power + 1) forward solves,
    i.e. (2 power + 2) ell in total; for power = 1 this is 4 (k + oversample), c_Q ~ 4 per
    basis vector up to the oversampling (def:cost(ii)). k = 0 costs nothing.
    """
    _check_k_mf(F, k)
    n, p = F.n, F.p
    if k == 0:
        return np.zeros((n, 0)), np.zeros((p, 0))
    if power < 0 or oversample < 0:
        raise ValueError("power and oversample must be nonnegative")
    rng = np.random.default_rng() if rng is None else rng
    ell = min(k + oversample, p, n)
    Om = rng.standard_normal((p, ell))
    Qy = np.linalg.qr(F.rmatvec(Om))[0]                   # n x ell, ell adjoint solves
    for _ in range(power):
        Z = np.linalg.qr(F.matvec(Qy))[0]                 # p x ell, ell forward solves
        Qy = np.linalg.qr(F.rmatvec(Z))[0]                # n x ell, ell adjoint solves
    B = F.matvec(Qy)                                      # p x ell, ell forward solves
    _, _, Vt = np.linalg.svd(B, full_matrices=False)
    Vk = Vt[:k].T
    return Qy @ Vk, B @ Vk


def Q_sketch_pivot_mf(F, k: int, ell: int, rng: np.random.Generator | None = None,
                      with_FQ: bool = True) -> tuple[Array, Array | None, Array]:
    """Sketch-then-pivot (tail note, prop:xgl), matrix-free; returns (Q, FQ, piv).

    * S = Ft Omega^T (p x ell) with Omega ell x n Gaussian: ell forward solves. Column i of
      S^T = Omega Ft^T is the sketched row Omega a_i.
    * Column-pivoted QR (Businger--Golub) on S^T (ell x p): the first k pivots piv.
    * A_k = Ft^T E_k, E_k = [e_{piv_1}, ..., e_{piv_k}] (the chosen rows a_i): k adjoint
      solves; Q = orthonormal factor of the thin QR of A_k (n x k).
    * FQ = Ft Q: k forward solves if ``with_FQ`` (else FQ is None).

    Solve cost (exact, counted): ell forward + k adjoint, plus k forward for FQ, i.e.
    ell + 2k in total (ell + k without FQ). Requires k <= ell (beyond ell the sketch has no
    information and the pivots would be arbitrary).

    Agreement with ``tailopt.sketch_pivot(L, k, ell, rng)``, which draws Omega_r (ell x r
    Gaussian) and pivots on Omega_r L^T for the reduced factor L = Ft V (V: n x r right
    singular vectors, so a_i = V l_i): here the columns of S^T are Omega a_i = (Omega V) l_i.
    Hence
    (a) the pivots coincide whenever Omega_r = Omega V, and then span Q = V span W for the
        basis W that sketch_pivot returns. As Omega V is again ell x r Gaussian (V has
        orthonormal columns), the two pivot sequences have the same distribution;
    (b) for F = DenseForward(L) (so n = r) the same generator state draws the same Omega
        (shape (ell, r) in both), so the pivots and the basis agree, up to rounding in
        forming the sketch (which could only matter at a near-tie in the pivoting).
    """
    _check_k_mf(F, k)
    n, p = F.n, F.p
    if k == 0:
        return np.zeros((n, 0)), (np.zeros((p, 0)) if with_FQ else None), np.zeros(0, int)
    if ell < k:
        raise ValueError(f"sketch size ell={ell} is smaller than k={k}")
    rng = np.random.default_rng() if rng is None else rng
    Om = rng.standard_normal((ell, n))                    # as tailopt.sketch_pivot, with r -> n
    S = F.matvec(Om.T)                                    # p x ell, ell forward solves
    _, _, piv = sla.qr(S.T, mode="economic", pivoting=True)
    piv = piv[:k]
    E = np.zeros((p, k))
    E[piv, np.arange(k)] = 1.0
    Ak = F.rmatvec(E)                                     # n x k, k adjoint solves
    Q = np.linalg.qr(Ak)[0]
    FQ = F.matvec(Q) if with_FQ else None                 # p x k, k forward solves
    return Q, FQ, piv


def Q_piv_mf(F, k: int) -> tuple[Array, Array]:
    """Exact greedy pivoting on the rows a_i (the data-space baseline); returns (Q, FQ).

    Forms Ft^T = F.rmatvec(I_p) as one block of p columns (p adjoint solves) and calls the dense
    ``Q_piv``; FQ = Ft Q is then a dense product (no solve). Exact greedy needs every
    residual norm, i.e. all the rows, so its cost does not depend on k.

    Solve cost (exact, counted): p adjoint solves (none for k = 0).
    """
    _check_k_mf(F, k)
    n, p = F.n, F.p
    if k == 0:
        return np.zeros((n, 0)), np.zeros((p, 0))
    Ft = F.rmatvec(np.eye(p)).T                           # p x n, p adjoint solves
    Q = Q_piv(Ft, k)
    return Q, Ft @ Q
