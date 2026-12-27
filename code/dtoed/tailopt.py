"""Tail-optimal deflation (Phase 6): the Fantope dual, primal heuristics, sketches, certificates.

Everything acts on a factor L (p x r) whose rows l_i are the candidate measurement vectors in
reduced coordinates (dtoed.reduced), or on Ft itself. For an orthonormal r x k basis W the
column tails are t_i(W) = ||(I - W W^T) l_i||^2 and rho(W) = max_i t_i(W); the tail-optimal value
is rho_k^* = min over k-dimensional subspaces (the squared Kolmogorov k-width of {l_i}).

* fantope_dual       exponentiated supergradient ascent on phi_k(u) = sum of the r-k smallest
                     eigenvalues of M(u) = L^T diag(u) L (u in the simplex); returns a certified
                     lower bound on rho_k^*, the best weights, and the average of the primal
                     projectors (an approximate Fantope solution X = I - Pbar);
* eig_window         eigenvalues of M(u) around position k, and the relative eigengap;
* polish             local minimization of a soft maximum of the tails over a Grassmannian, either
                     over all of R^r or inside a near-tied eigenvalue cluster of M(u)
                     (the only freedom left at an exact dual optimum, see the tail note);
* group_half, round_fantope
                     the randomized rounding of a Fantope point (Varadarajan et al. 2007, with
                     Hoeffding's inequality): max_i ||(I-P_S) l_i||^2 <= 4 log(2 p d / delta) *
                     max_i l_i^T X l_i with probability >= 1 - delta, d = r - k;
* sketch_pivot       column-pivoted QR on a Gaussian sketch Omega L^T (ell x p): ell forward
                     solves and k adjoint solves in the matrix-free setting;
* rp_cholesky        randomly pivoted Cholesky on L L^T (pivot ~ residual diagonal);
* tail_certificate   an upper bound on rho(W) from ell Gaussian probes, valid with probability
                     >= 1 - delta: max_i (1/ell) sum_l (l_i^T (I - WW^T) z_l)^2 / q, where q is the
                     delta/p quantile of chi^2_ell / ell (all tails at once), or the delta quantile
                     (the maximum only, no union bound);
* compression_gap, worst_gap_lb, tail_utility, tail_variance
                     the true worst-case compression error E(Q) over W_s: a lower bound by local
                     ascent, and the upper bounds R^*(Q) and U^*(B) (concave, each with a
                     Frank--Wolfe certificate). ``crit="A"`` (phi = x/(1+x), the default) or
                     ``crit="D"`` (phi = log(1+x)): E(Q) <= R^*(Q) <= U^*(B_Q) <= s rho_k(Q) for both
                     (tail note, prop:twosided and rem:twosharp; L_phi = 1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
from scipy.stats import chi2

from .deflation import certified_dual_value, row_tails

Array = np.ndarray


# ---------------------------------------------------------------------------------------
# the dual
# ---------------------------------------------------------------------------------------
@dataclass
class DualResult:
    lb: float           # certified lower bound on rho_k^* (rounding margins included)
    u: Array            # weights attaining it (simplex)
    f: float            # phi_k(u) as computed (no margin)
    Pbar: Array | None  # average of the primal projectors W_t W_t^T (r x r), if requested
    iters: int


def _top(M: Array, k: int):
    r = M.shape[0]
    if k == 0:
        return np.zeros(0), np.zeros((r, 0))
    return sla.eigh(M, subset_by_index=[r - k, r - 1])


def fantope_dual(L: Array, k: int, iters: int = 1000, u0: Array | None = None,
                 keep_average: bool = False) -> DualResult:
    """Maximize phi_k over the simplex by exponentiated supergradient (mirror) ascent.

    The supergradient at u is the tail vector of the top-k eigenspace of M(u) (Danskin). The step
    is the textbook one, sqrt(2 log p / iters) / spread, with spread the current range of the
    supergradient. The best iterate is kept, and its value is re-evaluated by
    deflation.certified_dual_value, so the bound is valid in floating point however far the
    ascent is from the maximum. With keep_average the r x r average of the projectors onto the
    top-k eigenspaces is returned: I - Pbar lies in the Fantope {0 <= X <= I, tr X = r - k}."""
    p, r = L.shape
    if k >= r:
        return DualResult(0.0, np.full(p, 1.0 / p), 0.0, None, 0)
    nrm2 = np.einsum("ij,ij->i", L, L)
    u = np.full(p, 1.0 / p) if u0 is None else np.asarray(u0, float) / np.sum(u0)
    best, ubest = -math.inf, u.copy()
    Pbar = np.zeros((r, r)) if keep_average else None
    for t in range(iters):
        M = (L.T * u) @ L
        lam, Wt = _top(M, k)
        f = float(np.trace(M) - lam.sum())
        if f > best:
            best, ubest = f, u.copy()
        if keep_average:
            Pbar += Wt @ Wt.T
        g = row_tails(L, Wt)
        spread = g.max() - g.min()
        if spread <= 0:
            break
        eta = math.sqrt(2 * math.log(p) / iters) / spread
        z = np.log(np.maximum(u, 1e-300)) + eta * (g - g.max())
        u = np.exp(z - z.max())
        u /= u.sum()
    if keep_average:
        Pbar /= (t + 1)
    return DualResult(certified_dual_value(L, ubest, k), ubest, best, Pbar, t + 1)


def eig_window(L: Array, u: Array, k: int, half: int = 10):
    """Eigenvalues lam_1 >= ... of M(u) at positions max(1,k-half+1)..min(r,k+half), their
    indices (1-based), and the relative eigengap (lam_k - lam_{k+1}) / lam_k."""
    r = L.shape[1]
    M = (L.T * u) @ L
    lo, hi = max(1, k - half + 1), min(r, k + half)
    # eigh returns ascending order; position j (descending) is ascending index r - j
    lam = sla.eigh(M, eigvals_only=True, subset_by_index=[r - hi, r - lo])[::-1]
    idx = np.arange(lo, hi + 1)
    lk = lam[idx == k][0]
    lk1 = lam[idx == k + 1][0] if k + 1 <= r else 0.0
    gap = (lk - lk1) / lk if lk > 0 else 0.0
    return lam, idx, float(gap)


# ---------------------------------------------------------------------------------------
# primal heuristics
# ---------------------------------------------------------------------------------------
def weighted_basis(L: Array, u: Array, k: int) -> Array:
    """Top-k eigenvectors of M(u) (the weighted SVD), r x k."""
    return _top((L.T * u) @ L, k)[1]


def _softmax_tails(R0: Array, Y: Array, C: Array, Z: Array, beta: float):
    """Tails t_i = ||R0_i - (Y Z)_i (C Z)^T||^2 (rows of R0 orthogonal to C's complement part),
    their soft maximum, and the Euclidean gradient of the soft maximum with respect to Z."""
    YZ = Y @ Z                                   # p x a
    Res = R0 - YZ @ (C @ Z).T                     # p x r residual rows
    t = np.einsum("ij,ij->i", Res, Res)
    tm = t.max()
    e = np.exp(beta * (t - tm))
    S = e.sum()
    f = tm + math.log(S) / beta
    pi = e / S
    G = -2.0 * Y.T @ (pi[:, None] * YZ)          # d f / d Z, using C^T R0_i = y_i
    return f, t, G


def polish(L: Array, W_fixed: Array, C: Array, Z0: Array, sweeps=(20.0, 60.0, 200.0, 1000.0),
           iters: int = 150) -> tuple[Array, float]:
    """Minimize max_i t_i over subspaces W = [W_fixed, C Z], Z in the Stiefel manifold St(m, a).

    C (r x m, orthonormal, orthogonal to W_fixed) spans the free directions. The max is smoothed
    by a soft maximum with parameter beta = c / max t (continuation over the values c in sweeps);
    each stage takes Riemannian gradient steps with QR retraction and Armijo backtracking. The best
    basis seen (by the true maximum) is returned with its maximum tail."""
    if W_fixed.shape[1]:
        R0 = L - (L @ W_fixed) @ W_fixed.T
    else:
        R0 = L.copy()
    Y = L @ C                                     # = R0 @ C since C is orthogonal to W_fixed
    Z = np.linalg.qr(Z0)[0]

    def basis(Zc):
        return np.hstack([W_fixed, C @ Zc])

    best_t = float(row_tails(L, basis(Z)).max())
    best_Z = Z.copy()
    for c in sweeps:
        beta = c / max(best_t, 1e-300)
        f, t, G = _softmax_tails(R0, Y, C, Z, beta)
        eta = 1.0 / max(2.0 * np.einsum("ij,ij->", Y, Y) / Y.shape[0], 1e-300)
        for _ in range(iters):
            Gr = G - Z @ (Z.T @ G)
            gn2 = float(np.sum(Gr * Gr))
            if gn2 <= 1e-30 * max(f * f, 1e-300):
                break
            while True:
                Zn = np.linalg.qr(Z - eta * Gr)[0]
                fn, tn, Gn = _softmax_tails(R0, Y, C, Zn, beta)
                if fn <= f - 1e-4 * eta * gn2 or eta < 1e-30:
                    break
                eta *= 0.5
            if fn > f:
                break
            Z, f, t, G = Zn, fn, tn, Gn
            eta *= 2.0
            if t.max() < best_t:
                best_t, best_Z = float(t.max()), Z.copy()
    W = basis(best_Z)
    return W, float(row_tails(L, W).max())


def polish_cluster(L: Array, u: Array, k: int, rel_tol: float = 0.05, max_m: int = 60,
                   restarts: int = 8, rng: np.random.Generator | None = None):
    """Polish inside the near-tied cluster of M(u) around the k-th eigenvalue.

    The cluster is the maximal run of consecutive eigenvalues containing positions k and k+1 in
    which neighbours differ by at most rel_tol * lam_k (capped at max_m members). The top
    eigenvectors above the cluster are kept; a subspace of the cluster span of the right
    dimension is optimized from the weighted-SVD start and from random starts.
    Returns (W, rho, cluster size m, number a of free directions)."""
    rng = np.random.default_rng(0) if rng is None else rng
    r = L.shape[1]
    M = (L.T * u) @ L
    hi = min(r, k + max_m)
    lam, V = sla.eigh(M, subset_by_index=[r - hi, r - 1])
    lam, V = lam[::-1], V[:, ::-1]                # descending, positions 1..hi
    lk = lam[k - 1]
    lo_j, hi_j = k - 1, min(k, hi - 1)            # 0-based positions of lam_k, lam_{k+1}
    while lo_j > 0 and lam[lo_j - 1] - lam[lo_j] <= rel_tol * lk and k - lo_j < max_m // 2:
        lo_j -= 1
    while hi_j + 1 < hi and lam[hi_j] - lam[hi_j + 1] <= rel_tol * lk and hi_j - k < max_m // 2:
        hi_j += 1
    if lam[k - 1] - lam[min(k, hi - 1)] > rel_tol * lk:   # no near-tie at the cut
        W = V[:, :k]
        return W, float(row_tails(L, W).max()), 0, 0
    W_fixed = V[:, :lo_j]
    C = V[:, lo_j:hi_j + 1]
    m, a = C.shape[1], k - lo_j
    starts = [np.eye(m)[:, :a]] + [rng.standard_normal((m, a)) for _ in range(restarts)]
    best_W, best = None, math.inf
    for Z0 in starts:
        W, rho = polish(L, W_fixed, C, Z0)
        if rho < best:
            best_W, best = W, rho
    return best_W, best, m, a


def polish_full(L: Array, W0: Array, iters: int = 100, jitter: float = 1e-3,
                rng: np.random.Generator | None = None) -> tuple[Array, float]:
    """Local polish over the whole Grassmannian Gr(k, r), started near W0.

    The start is perturbed by jitter * (Gaussian): a basis orthogonal to a group of maximal rows
    is a stationary point of each of their tails (e.g. the outlier instance), and the perturbation
    moves off it. The unperturbed W0 is returned if the polish does not improve on it."""
    r, k = W0.shape
    rng = np.random.default_rng(0) if rng is None else rng
    rho0 = float(row_tails(L, W0).max())
    Z0 = W0 + jitter * rng.standard_normal(W0.shape)
    W, rho = polish(L, np.zeros((r, 0)), np.eye(r), Z0, iters=iters)
    return (W, rho) if rho < rho0 else (W0, rho0)


def group_half(lam: Array, d: int) -> list[list[int]]:
    """Partition indices of lam (entries in [0, 1], sum = d) into d groups, each of sum >= 1/2.

    Entries >= 1/2 form singletons (if there are at least d of them, the first d-1 are singletons
    and the rest form the last group). The others are packed next-fit into groups that are
    closed once their sum reaches 1/2; each closed group has sum < 1, so at least d - t groups
    close, and the surplus is merged into the last one (proof in the tail note)."""
    lam = np.clip(np.asarray(lam, float), 0.0, 1.0)
    order = np.argsort(-lam)
    big = [int(j) for j in order if lam[j] >= 0.5]
    small = [int(j) for j in order if lam[j] < 0.5 and lam[j] > 0]
    if len(big) >= d:
        groups = [[j] for j in big[:d - 1]] + [big[d - 1:] + small]
        return groups
    groups = [[j] for j in big]
    need = d - len(big)
    closed, cur, acc = [], [], 0.0
    for j in small:
        cur.append(j)
        acc += lam[j]
        if acc >= 0.5:
            closed.append(cur)
            cur, acc = [], 0.0
    tol = 1e-9 * max(d, 1)
    if len(closed) < need:      # only possible through rounding in the sum: absorb the rest
        if cur and closed:
            closed[-1].extend(cur)
            cur = []
        if len(closed) < need:
            raise ValueError("lam does not sum to d within rounding")
    head, tail = closed[:need - 1], closed[need - 1:]
    last = [j for g in tail for j in g] + cur
    groups += head + [last]
    for g in groups:
        assert lam[g].sum() >= 0.5 - tol, "group sum below 1/2"
    return groups


def round_fantope(L: Array, X: Array, k: int, rng: np.random.Generator, draws: int = 20):
    """Randomized rounding of a Fantope point X (0 <= X <= I, tr X = r - k) to a k-dimensional
    subspace. Returns (best max tail, alpha_X = max_i l_i^T X l_i, a priori factor at delta=1/2).
    """
    p, r = L.shape
    d = r - k
    lam, Vx = np.linalg.eigh((X + X.T) / 2)
    lam = np.clip(lam, 0.0, 1.0)
    lam *= d / lam.sum()
    lam = np.minimum(lam, 1.0)
    groups = group_half(lam, d)
    LV = L @ Vx                                   # p x r: <l_i, v_j>
    alpha_X = float(np.max(np.einsum("ij,j,ij->i", LV, lam, LV)))
    best = math.inf
    for _ in range(draws):
        tails = np.zeros(p)
        for g in groups:
            sgn = rng.choice([-1.0, 1.0], size=len(g))
            cg = np.sqrt(lam[g]) * sgn
            tails += (LV[:, g] @ cg) ** 2 / lam[g].sum()
        best = min(best, float(tails.max()))
    return best, alpha_X, 4 * math.log(2 * p * d / 0.5)


# ---------------------------------------------------------------------------------------
# pivoting and sketching
# ---------------------------------------------------------------------------------------
def qrcp_basis(L: Array, k: int) -> tuple[Array, Array]:
    """Greedy (Businger--Golub) pivots on the rows of L and the orthonormal basis they span."""
    _, _, piv = sla.qr(L.T, mode="economic", pivoting=True)
    piv = piv[:k]
    return np.linalg.qr(L[piv].T)[0], piv


def sketch_pivot(L: Array, k: int, ell: int, rng: np.random.Generator) -> tuple[Array, Array]:
    """Column-pivoted QR on the Gaussian sketch Omega L^T (ell x p); basis = orth of the chosen rows.

    Matrix-free cost: ell applications of Ft (the sketch, Ft Omega^T), then k of Ft^T (the chosen
    rows a_i = Ft^T e_i)."""
    p, r = L.shape
    Om = rng.standard_normal((ell, r))
    Ysk = Om @ L.T
    _, _, piv = sla.qr(Ysk, mode="economic", pivoting=True)
    piv = piv[:k]
    return np.linalg.qr(L[piv].T)[0], piv


def rp_cholesky(L: Array, k: int, rng: np.random.Generator) -> tuple[Array, Array]:
    """Randomly pivoted Cholesky on L L^T: pivot i with probability proportional to its tail."""
    p, r = L.shape
    R = L.copy()
    d = np.einsum("ij,ij->i", R, R)
    Q = np.zeros((r, k))
    piv = []
    for j in range(k):
        s = d.sum()
        if s <= 0:
            break
        i = int(rng.choice(p, p=d / s))
        q = R[i] / np.linalg.norm(R[i])
        q -= Q[:, :j] @ (Q[:, :j].T @ q)          # reorthogonalize
        q /= np.linalg.norm(q)
        Q[:, j] = q
        R -= np.outer(R @ q, q)
        d = np.maximum(np.einsum("ij,ij->i", R, R), 0.0)
        piv.append(i)
    return Q, np.array(piv)


def tail_certificate(L: Array, W: Array, ell: int, delta: float, rng: np.random.Generator,
                     simultaneous: bool = True):
    """Upper bound on rho(W) = max_i ||(I - WW^T) l_i||^2 from ell Gaussian probes.

    With z_l ~ N(0, I_r) (in the matrix-free setting: z ~ N(0, I_n), projected by I - QQ^T and
    mapped by one forward solve each), T_i = (1/ell) sum_l (l_i^T (I - WW^T) z_l)^2 is
    ||b_i||^2 chi^2_ell / ell (tail note, prop:probe).

    * simultaneous=True: q is the delta/p quantile of chi^2_ell / ell. The event
      T_i >= q ||b_i||^2 for all i has probability >= 1 - delta (union bound), and on it every
      tail is bounded, ||b_i||^2 <= T_i / q; in particular rho(W) <= max_i T_i / q.
    * simultaneous=False: q is the delta quantile. The row i* attaining rho(W) does not depend
      on the probes, so P(T_{i*} >= q rho(W)) = 1 - delta, and rho(W) <= max_i T_i / q with
      probability >= 1 - delta. No union bound; only the maximum is certified.

    Returns (bound, T)."""
    p, r = L.shape
    Z = rng.standard_normal((r, ell))
    if W.shape[1]:
        Z = Z - W @ (W.T @ Z)
    T = np.mean((L @ Z) ** 2, axis=1)
    q = chi2.ppf(delta / p if simultaneous else delta, ell) / ell
    return float(T.max() / q), T


# ---------------------------------------------------------------------------------------
# the true worst-case compression error (A-criterion)
# ---------------------------------------------------------------------------------------
def _crit(crit: str) -> str:
    if crit not in ("A", "D"):
        raise ValueError(f"crit must be 'A' or 'D', not {crit!r}")
    return crit


def _dd_log1p(lam: Array) -> Array:
    """Divided differences D_ab = (log1p(lam_a) - log1p(lam_b)) / (lam_a - lam_b), with the
    derivative 1/(1 + lam_a) on (near-)ties: the Daleckii--Krein matrix of log(1 + x)."""
    la, lb = lam[:, None], lam[None, :]
    diff = la - lb
    tie = np.abs(diff) <= 1e-10 * (1.0 + np.abs(la) + np.abs(lb))
    with np.errstate(divide="ignore", invalid="ignore"):
        D = (np.log1p(la) - np.log1p(lb)) / diff
    deriv = 2.0 / (2.0 + la + lb)          # 1/(1 + midpoint), exact to second order on ties
    return np.where(tie, deriv, D)


def compression_gap(L: Array, W: Array, w: Array, crit: str = "A") -> tuple[float, Array]:
    """U_phi(w) - U_phi^Q(w) and its gradient in w (v1, prop:1; nonnegative).

    crit "D": log det(I_r + M) - log det(I_k + W^T M W), gradient
    l_i^T (I + M)^{-1} l_i - (W^T l_i)^T (I + W^T M W)^{-1} (W^T l_i).
    crit "A": as below."""
    if _crit(crit) == "D":
        r, k = W.shape
        Cm = sla.cho_factor(np.eye(r) + (L.T * w) @ L, lower=True)
        LW = L @ W
        Ck = sla.cho_factor(np.eye(k) + (LW.T * w) @ LW, lower=True)
        f = 2.0 * float(np.sum(np.log(np.diag(Cm[0]))) - np.sum(np.log(np.diag(Ck[0]))))
        g = (np.einsum("ij,ji->i", L, sla.cho_solve(Cm, L.T))
             - np.einsum("ij,ji->i", LW, sla.cho_solve(Ck, LW.T)))
        return f, g
    return _compression_gap_A(L, W, w)


def _compression_gap_A(L: Array, W: Array, w: Array) -> tuple[float, Array]:
    """Phi_A^Q(w) - Phi_A(w) = tr(I_k + W^T M W)^{-1} + (r - k) - tr(I_r + M)^{-1}, M = L^T diag(w) L,
    in reduced coordinates (the n - r directions outside range Ft^T cancel), and its gradient
    l_i^T (I + M)^{-2} l_i - (W^T l_i)^T (I + W^T M W)^{-2} (W^T l_i). Nonnegative (v1, prop:1)."""
    r, k = W.shape
    Mi = np.linalg.inv(np.eye(r) + (L.T * w) @ L)
    LW = L @ W
    Ai = np.linalg.inv(np.eye(k) + (LW.T * w) @ LW)
    X, Y = L @ Mi, LW @ Ai
    f = float(np.trace(Ai) + (r - k) - np.trace(Mi))
    return f, np.einsum("ij,ij->i", X, X) - np.einsum("ij,ij->i", Y, Y)


def _eg_ascent(fun, u0: Array, s: float, iters: int, tol: float = 1e-12):
    """Monotone exponentiated-gradient ascent of fun(s u) over the simplex (u), with a
    backtracking step. fun returns (value, gradient in w). Returns (best value, u, gradient)."""
    u = np.maximum(u0, 1e-300)
    u = u / u.sum()
    f, g = fun(s * u)
    eta = 1.0
    for _ in range(iters):
        scale = max(float(np.abs(g).max()) * s, 1e-300)
        while True:
            z = np.log(u) + eta * s * g / scale
            un = np.exp(z - z.max())
            un = np.maximum(un / un.sum(), 1e-300)
            fn, gn = fun(s * un)
            if fn >= f or eta < 1e-8:
                break
            eta *= 0.5
        if fn < f:
            break
        gain = fn - f
        u, f, g = un, fn, gn
        eta *= 1.5
        if gain <= tol * max(abs(f), 1e-300):
            break
    return f, u, g


def worst_gap_lb(L: Array, W: Array, s: float, starts: list[Array], iters: int = 300,
                 crit: str = "A"):
    """A lower bound on E(Q) = max over W_s of (U_phi - U_phi^Q) (for A: Phi_A^Q - Phi_A): the best
    value reached by local ascent from the given starting weights (the objective is a difference
    of concave functions, so this is only a lower bound). Returns (value, weights w = s u, values
    per start)."""
    _crit(crit)
    vals, best, wbest = [], -math.inf, None
    for u0 in starts:
        f, u, _ = _eg_ascent(lambda w: compression_gap(L, W, w, crit), u0, s, iters)
        vals.append(f)
        if f > best:
            best, wbest = f, s * u
    return best, wbest, vals


def tail_utility(L: Array, W: Array, s: float, iters: int = 500, crit: str = "A"):
    """U^*(B) = max over W_s of tr g(B^T diag(w) B), g(x) = x / (1 + x), for the tail rows
    b_i = (I - WW^T) l_i: the A-utility of the best design on the tails alone. It bounds
    E(Q) from above (v1, prop:1: Phi_A^Q - Phi_A <= tr g(Q_perp^T H Q_perp)). The objective is
    concave; the returned upper bound adds the Frank--Wolfe gap, so it is rigorous up to rounding.
    crit "D" maximizes log det(I + B^T diag(w) B) instead. Returns (value reached, upper bound)."""
    B = L - (L @ W) @ W.T
    r = L.shape[1]

    def fun(w):
        Mi = np.linalg.inv(np.eye(r) + (B.T * w) @ B)
        X = B @ Mi
        return float(r - np.trace(Mi)), np.einsum("ij,ij->i", X, X)

    def fun_D(w):                     # log det(I + B^T W B), gradient b_i^T (I + .)^{-1} b_i
        C = sla.cho_factor(np.eye(r) + (B.T * w) @ B, lower=True)
        return (2.0 * float(np.sum(np.log(np.diag(C[0])))),
                np.einsum("ij,ji->i", B, sla.cho_solve(C, B.T)))

    if _crit(crit) == "D":
        fun = fun_D

    t = np.einsum("ij,ij->i", B, B)
    best = -math.inf
    for u0 in (np.ones(len(t)), np.exp(5 * t / max(t.max(), 1e-300))):
        f, u, g = _eg_ascent(fun, u0, s, iters)
        if f > best:
            best, gap = f, s * float(g.max()) - s * float(u @ g)
    return best, best + max(gap, 0.0)


def tail_variance(L: Array, W: Array, s: float, iters: int = 500, crit: str = "A"):
    """R^*(Q) = max over W_s of tr((I - WW^T) g(M(w))), M(w) = L^T diag(w) L, g(x) = x / (1 + x):
    the posterior-variance reduction (A-criterion) in the discarded directions at the worst
    design. By v1, prop:1, Phi_A^Q(w) - Phi_A(w) <= tr R_g(w), the integrand here, so
    E(Q) <= R^*(Q); and R^*(Q) <= U^*(B) (tail_utility) by the trace inequality behind prop:1.
    g is operator concave, so the objective is concave in w; the returned upper bound adds the
    Frank--Wolfe gap. Unlike U^*(B) it needs the full rows. crit "D" maximizes
    tr(P_perp log(I + M(w)) P_perp) instead, concave because log(1 + x) is operator concave, with
    the gradient l_i^T L_log1p(M)[P_perp] l_i (Daleckii--Krein). Returns (value reached, upper bound,
    weights w = s u reaching the value)."""
    r, k = L.shape[1], W.shape[1]
    Pp = np.eye(r) - W @ W.T

    def fun(w):
        Mi = np.linalg.inv(np.eye(r) + (L.T * w) @ L)
        X = L @ (Mi @ Pp)                         # row i: (P_perp Mi l_i)^T
        return float((r - k) - np.trace(Pp @ Mi)), np.einsum("ij,ij->i", X, X)

    def fun_D(w):
        # tr(P_perp log(I + M) P_perp); gradient l_i^T L_log1p(M)[P_perp] l_i by Daleckii--Krein
        lam, V = np.linalg.eigh((L.T * w) @ L)
        lam = np.maximum(lam, 0.0)
        PV = V.T @ Pp @ V
        LV = L @ V
        G = _dd_log1p(lam) * PV
        return (float(np.einsum("ii,i->", PV, np.log1p(lam))),
                np.einsum("ij,jk,ik->i", LV, G, LV))

    if _crit(crit) == "D":
        fun = fun_D

    t = row_tails(L, W)
    best, wbest = -math.inf, None
    for u0 in (np.ones(len(t)), np.exp(5 * t / max(t.max(), 1e-300))):
        f, u, g = _eg_ascent(fun, u0, s, iters)
        if f > best:
            best, wbest = f, s * u
            gap = s * float(g.max()) - s * float(u @ g)
    return best, best + max(gap, 0.0), wbest


# ---------------------------------------------------------------------------------------
# examples
# ---------------------------------------------------------------------------------------
def outlier_instance(p: int, k: int, b: float, c: float = 1.0, big: float = 1e3) -> Array:
    """p rows in R^{k+1}: k-1 rows big * e_j (j = 3..k+1), p-k rows c e_1, one row b e_2.

    For b^2 < (p-k) c^2 the truncated SVD keeps e_1 (and the big directions) and leaves the
    outlier's tail b^2, while the line at angle arctan(b/c) from e_1 gives tail
    b^2 c^2 / (b^2 + c^2): the ratio is at least 1 + b^2 / c^2, close to p - k + 1."""
    n = k + 1
    L = np.zeros((p, n))
    for j in range(k - 1):
        L[j, 2 + j] = big
    L[k - 1:p - 1, 0] = c
    L[p - 1, 1] = b
    return L


def three_lines() -> Array:
    """Three unit vectors at 0, 60 and 120 degrees in R^2 (k = 1): rho_1^* = 3/4, alpha^* = 1/2,
    and M(u) = I/2 at the uniform dual optimum (a tie)."""
    ang = np.deg2rad([0.0, 60.0, 120.0])
    return np.stack([np.cos(ang), np.sin(ang)], axis=1)
