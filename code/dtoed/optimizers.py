"""Design optimization on the simplex W_s = {w >= 0, 1^T w = s}.

Objectives (all convex in w, written for *minimization*) act on a p x r factor L, with
M(w) = L^T W L:

* ``TraceInv(L, V, const)``: f(w) = const + tr(V (I + M)^{-1}), V PSD (V = I if omitted).
  - exact A-criterion: Phi_A = (n - r) + tr (I + M)^{-1}           (L = reduced factor);
  - compressed A-criterion: n - k + tr (I + Qt^T M Qt)^{-1}           (L -> L Qt);
  - deflated SAA estimator: n - tr Vt + tr(Vt (I + M)^{-1})            (V -> Vt).
* ``LogDet(L)``: f(w) = -log det(I + M)  (D-criterion; equals Phi_D for the reduced factor).

Gradients and Hessians (Y = L (I + M)^{-1}, i.e. rows l_i^T (I+M)^{-1}):
  TraceInv: grad_i = -(Y V Y^T)_ii,  Hess = 2 (Y L^T) o (Y V Y^T)   (Schur products, PSD);
  LogDet:   grad_i = -(Y L^T)_ii,    Hess = (Y L^T) o (Y L^T).

``minimize_simplex`` is a sequential-QP (projected Newton) method: at each iterate it
solves the QP  min g^T d + d^T Hess d / 2  over  {w + d in W_s}  with Clarabel (interior
point), then backtracks along d. The Frank--Wolfe gap  g^T w - s min_i g_i  bounds
f(w) - min f from above (convexity) and is the stopping certificate. ``frank_wolfe`` is
kept as a slow but simple reference.

``projected_gradient`` is the first-order method for objectives without a Hessian (the
matrix-free estimators): spectral projected gradient (Barzilai--Borwein step, Birgin,
Martinez and Raydan 2000) with a nonmonotone Armijo search along the projection arc
w(t) = P_{W_s}(w - t g). It uses only ``value`` and ``value_grad`` and stops on the same
Frank--Wolfe gap.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

Array = np.ndarray


# ---------------------------------------------------------------------------
# Objectives
# ---------------------------------------------------------------------------
@dataclass
class TraceInv:
    L: Array
    V: Array | None = None      # r x r PSD, or None for the identity
    const: float = 0.0
    Vfac: Array | None = None   # optional factor with V = Vfac Vfac^T (faster)

    def _core(self, w: Array):
        L = self.L
        M = (L.T * w) @ L
        M[np.diag_indices_from(M)] += 1.0
        C = sla.cho_factor(M, lower=True, check_finite=False)
        Y = sla.cho_solve(C, L.T, check_finite=False).T          # p x r
        return C, Y

    def value(self, w: Array) -> float:
        C, Y = self._core(w)
        Xi = sla.cho_solve(C, np.eye(self.L.shape[1]), check_finite=False)
        if self.V is None and self.Vfac is None:
            return float(self.const + np.trace(Xi))
        if self.Vfac is not None:
            return float(self.const + np.einsum("ij,ij->", self.Vfac, Xi @ self.Vfac))
        return float(self.const + np.einsum("ij,ji->", self.V, Xi))

    def _YVY(self, Y: Array) -> Array:
        if self.V is None and self.Vfac is None:
            return Y @ Y.T
        if self.Vfac is not None:
            T = Y @ self.Vfac
            return T @ T.T
        return Y @ self.V @ Y.T

    def value_grad(self, w: Array):
        C, Y = self._core(w)
        f = self.value(w)
        if self.V is None and self.Vfac is None:
            g = -np.einsum("ij,ij->i", Y, Y)
        elif self.Vfac is not None:
            T = Y @ self.Vfac
            g = -np.einsum("ij,ij->i", T, T)
        else:
            g = -np.einsum("ij,ij->i", Y @ self.V, Y)
        return f, g

    def value_grad_hess(self, w: Array):
        C, Y = self._core(w)
        f = self.value(w)
        B2 = self._YVY(Y)
        g = -np.diag(B2).copy()
        B1 = Y @ self.L.T
        return f, g, 2.0 * B1 * B2


@dataclass
class LogDet:
    L: Array
    const: float = 0.0

    def _core(self, w: Array):
        L = self.L
        M = (L.T * w) @ L
        M[np.diag_indices_from(M)] += 1.0
        C = sla.cho_factor(M, lower=True, check_finite=False)
        return C

    def value(self, w: Array) -> float:
        C = self._core(w)
        return float(self.const - 2.0 * np.sum(np.log(np.diag(C[0]))))

    def value_grad(self, w: Array):
        C = self._core(w)
        Y = sla.cho_solve(C, self.L.T, check_finite=False).T
        f = float(self.const - 2.0 * np.sum(np.log(np.diag(C[0]))))
        return f, -np.einsum("ij,ij->i", Y, self.L)

    def value_grad_hess(self, w: Array):
        C = self._core(w)
        Y = sla.cho_solve(C, self.L.T, check_finite=False).T
        f = float(self.const - 2.0 * np.sum(np.log(np.diag(C[0]))))
        B1 = Y @ self.L.T
        return f, -np.diag(B1).copy(), B1 * B1


# ---------------------------------------------------------------------------
# Simplex utilities
# ---------------------------------------------------------------------------
def project_simplex(v: Array, s: float) -> Array:
    """Euclidean projection onto {w >= 0, 1^T w = s}."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - s
    ind = np.arange(1, len(v) + 1)
    cond = u - css / ind > 0
    rho = ind[cond][-1]
    theta = css[cond][-1] / rho
    return np.maximum(v - theta, 0.0)


def fw_gap(w: Array, g: Array, s: float) -> float:
    """Frank--Wolfe gap g^T w - s min g >= f(w) - min_{W_s} f for convex f."""
    return float(g @ w - s * g.min())


@dataclass
class Result:
    w: Array
    f: float
    gap: float
    iters: int
    converged: bool
    history: list = field(default_factory=list)


def _qp_direction(w: Array, g: Array, Hm: Array, s: float, reg: float) -> Array:
    """Solve min g^T d + d^T H d / 2 s.t. w + d >= 0, 1^T d = 0 with Clarabel."""
    import clarabel

    p = len(w)
    H = Hm + reg * np.eye(p)
    P = sp.csc_matrix(np.triu(H))
    A = sp.vstack([sp.csc_matrix(np.ones((1, p))), -sp.identity(p, format="csc")]).tocsc()
    b = np.concatenate([[0.0], w])
    cones = [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(p)]
    st = clarabel.DefaultSettings()
    st.verbose = False
    st.tol_gap_abs = st.tol_gap_rel = 1e-12
    st.tol_feas = 1e-12
    st.max_iter = 200
    sol = clarabel.DefaultSolver(P, g, A, b, cones, st).solve()
    d = np.asarray(sol.x)
    # Restore exact feasibility of w + d and remove the interior-point residue on the
    # inactive coordinates. The residue (~1e-13 per coordinate) times the gradient excess
    # g_i - min g (order one) can exceed the Newton decrease near the optimum and make
    # g^T d spuriously positive.
    wn = np.maximum(w + d, 0.0)
    wn[wn < 1e-10 * s / p] = 0.0
    wn *= s / wn.sum()
    return wn - w


def minimize_simplex(obj, p: int, s: float, w0: Array | None = None, tol: float = 1e-11,
                     maxit: int = 100, verbose: bool = False) -> Result:
    """Sequential QP with exact Hessian and backtracking; stops on the Frank--Wolfe gap.

    ``tol`` is relative: stop when gap <= tol * max(1, |f|).
    """
    w = np.full(p, s / p) if w0 is None else np.asarray(w0, float).copy()
    hist = []
    f, g, Hm = obj.value_grad_hess(w)
    for it in range(maxit):
        gap = fw_gap(w, g, s)
        hist.append((it, f, gap, int(np.sum(w > 1e-12 * s))))
        if verbose:
            print(f"  it {it:3d}  f={f:.15e}  gap={gap:.3e}  support={hist[-1][3]}")
        if gap <= tol * max(1.0, abs(f)):
            return Result(w, f, gap, it, True, hist)
        reg = 1e-14 * max(1.0, np.trace(Hm) / p)
        d = _qp_direction(w, g, Hm, s, reg)
        slope = float(g @ d)
        if not slope < 0:  # numerical failure of the QP: Frank--Wolfe step instead
            d = -w.copy()
            d[np.argmin(g)] += s
            slope = float(g @ d)
        t = 1.0
        fuzz = 1e-14 * max(1.0, abs(f))  # rounding level of f: near the optimum the
        while True:                       # predicted decrease is below it
            wn = w + t * d
            fn = obj.value(wn)
            if fn <= f + 1e-4 * t * slope + fuzz or t < 1e-12:
                break
            t *= 0.5
        w = np.maximum(wn, 0.0)
        w[w < 1e-10 * s / p] = 0.0  # interior-point residue
        w *= s / w.sum()
        f, g, Hm = obj.value_grad_hess(w)
    gap = fw_gap(w, g, s)
    hist.append((maxit, f, gap, int(np.sum(w > 1e-12 * s))))
    return Result(w, f, gap, maxit, gap <= tol * max(1.0, abs(f)), hist)


def frank_wolfe(obj, p: int, s: float, w0: Array | None = None, iters: int = 200,
                tol: float = 0.0) -> Result:
    """Plain Frank--Wolfe with backtracking (reference method; sublinear convergence)."""
    w = np.full(p, s / p) if w0 is None else np.asarray(w0, float).copy()
    hist = []
    for it in range(iters):
        f, g = obj.value_grad(w)
        gap = fw_gap(w, g, s)
        hist.append((it, f, gap))
        if gap <= tol * max(1.0, abs(f)):
            return Result(w, f, gap, it, True, hist)
        d = -w.copy()
        d[np.argmin(g)] += s
        t = 1.0                     # w + t d stays in W_s only for t <= 1
        slope = float(g @ d)
        while t > 1e-14:
            if obj.value(w + t * d) <= f + 1e-4 * t * slope:
                break
            t *= 0.5
        w = w + t * d
    f, g = obj.value_grad(w)
    return Result(w, f, fw_gap(w, g, s), iters, False, hist)


def projected_gradient(obj, p: int, s: float, w0: Array | None = None, iters: int = 500,
                       tol: float = 1e-9, step0: float | None = None,
                       memory: int = 10) -> Result:
    """Spectral projected gradient on W_s; needs only ``obj.value`` and ``obj.value_grad``.

    Iteration (Birgin, Martinez and Raydan 2000, the projection-arc variant):

    * trial points on the projection arc w(t) = P(w - t g), P the Euclidean projection onto
      W_s, starting from the spectral step t = lam and halving t;
    * nonmonotone Armijo acceptance (Grippo, Lampariello and Lucidi):
      f(w(t)) <= max(last ``memory`` values of f) + 1e-4 g^T (w(t) - w) + fuzz, where
      fuzz = 1e-14 max(1, |f|) is the rounding level of f (near the optimum the predicted
      decrease falls below it);
    * Barzilai--Borwein step lam = d^T d / d^T y (d = w_new - w, y = g_new - g), clipped to
      [1e-30, 1e30]; if d^T y <= 0 (no curvature along d) the step is multiplied by 10.
      The first step is ``step0``, or 1 / ||P(w0 - g0) - w0||_inf by default.

    Every iterate and every trial point lies in W_s (up to rounding in the projection).
    Stops when the Frank--Wolfe gap g^T w - s min g, an upper bound on f(w) - min f for
    convex f, is <= tol * max(1, |f|). ``history`` holds (it, f, gap, support size,
    objective evaluations so far) for every iterate, where each call of ``value`` or
    ``value_grad`` counts as one evaluation; ``Result.iters`` is the number of accepted
    steps. The method returns unconverged after ``iters`` steps, or earlier if the line
    search cannot make progress (the trial point equals w, or the step falls below 1e-30).
    """
    lam_min, lam_max = 1e-30, 1e30
    w = np.full(p, s / p) if w0 is None else project_simplex(np.asarray(w0, float), s)
    f, g = obj.value_grad(w)
    nfev = 1
    if step0 is None:
        d0 = float(np.abs(project_simplex(w - g, s) - w).max())
        lam = 1.0 / d0 if d0 > 0 else 1.0
    else:
        lam = float(step0)
    lam = min(max(lam, lam_min), lam_max)
    fvals = [f]
    hist = []
    it = 0
    while True:
        gap = fw_gap(w, g, s)
        hist.append((it, f, gap, int(np.sum(w > 0)), nfev))
        if gap <= tol * max(1.0, abs(f)):
            return Result(w, f, gap, it, True, hist)
        if it >= iters:
            break
        fref = max(fvals[-memory:])
        fuzz = 1e-14 * max(1.0, abs(f))
        t, first, ok = lam, True, False
        while t >= lam_min:
            wt = project_simplex(w - t * g, s)
            dw = wt - w
            if not np.any(dw):
                break
            slope = float(g @ dw)
            if first:
                ft, gt = obj.value_grad(wt)
            else:
                ft, gt = obj.value(wt), None
            nfev += 1
            first = False
            if ft <= fref + 1e-4 * slope + fuzz:
                ok = True
                break
            t *= 0.5
        if not ok:
            break
        if gt is None:
            ft, gt = obj.value_grad(wt)
            nfev += 1
        y = gt - g
        dy = float(dw @ y)
        lam = float(dw @ dw) / dy if dy > 0 else 10.0 * lam
        lam = min(max(lam, lam_min), lam_max)
        w, f, g = wt, ft, gt
        fvals.append(f)
        it += 1
    return Result(w, f, gap, it, False, hist)
