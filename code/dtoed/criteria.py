"""Design criteria U_phi(w) = tr phi(H(w)) for admissible phi.

Names follow the notation of the papers:

* ``hessian(Ft, w)``           H(w) = Ft^T diag(w) Ft = sum_i w_i a_i a_i^T
* ``Admissible``               phi(x) = beta x + int x/(x+tau) d nu(tau), with
                               phi'(0+) = beta + int tau^{-1} d nu
* ``U(Ft, w, phi)``            tr phi(H(w))
* ``U_Q(Ft, w, Q, phi)``       tr phi(Q^T H(w) Q)
* ``D_eff(Ft, w)``             tr g(H(w)),  g(x) = x/(1+x)

Everything here is dense linear algebra for small and moderate n (exact
reference computations, verification, synthetic experiments). Matrix-free
versions for PDE operators live in ``operators``/``estimators``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy import integrate

Array = np.ndarray


# ----------------------------------------------------------------------------
# Dense helpers
# ----------------------------------------------------------------------------
def hessian(Ft: Array, w: Array) -> Array:
    """H(w) = Ft^T diag(w) Ft, symmetrized. Ft has shape (p, n)."""
    H = (Ft.T * np.asarray(w, dtype=float)) @ Ft
    return 0.5 * (H + H.T)


def psd_eigh(A: Array) -> tuple[Array, Array]:
    """Eigen-decomposition of a symmetric PSD matrix; tiny negative eigenvalues
    produced by roundoff are clipped to zero (the matrices here are PSD by
    construction)."""
    lam, V = np.linalg.eigh(0.5 * (A + A.T))
    return np.clip(lam, 0.0, None), V


def matfun(A: Array, f: Callable[[Array], Array]) -> Array:
    """f(A) by the spectral calculus for symmetric PSD A."""
    lam, V = psd_eigh(A)
    return (V * f(lam)) @ V.T


def g(x: Array) -> Array:
    """g(x) = x / (1 + x)."""
    x = np.asarray(x, dtype=float)
    return x / (1.0 + x)


# ----------------------------------------------------------------------------
# Admissible functions (operator monotone, phi(0) = 0, finite slope at 0)
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Admissible:
    """An admissible criterion given by its representing pair (beta, nu).

    nu = sum of point masses ``atoms`` = ((tau_1, m_1), ...) plus an absolutely
    continuous part with density ``density(tau)`` on the interval ``support``
    (possibly with an infinite upper end). ``f`` evaluates phi on x >= 0; if it
    is omitted, phi is evaluated from the representation by quadrature.
    """

    name: str
    beta: float = 0.0
    atoms: tuple[tuple[float, float], ...] = ()
    density: Callable[[float], float] | None = None
    support: tuple[float, float] = (0.0, np.inf)
    f_closed: Callable[[Array], Array] | None = field(default=None, compare=False)
    #: if the density is exactly tau**a on (0, hi), its exponent a (used for an
    #: exact substitution in quadratures and for divergence tests at tau = 0)
    power_exponent: float | None = None

    # -- the function -------------------------------------------------------
    def __call__(self, x: Array) -> Array:
        if self.f_closed is not None:
            return self.f_closed(np.asarray(x, dtype=float))
        return self.from_representation(x)

    def from_representation(self, x: Array) -> Array:
        """beta x + int x/(x+tau) d nu(tau), by quadrature for the density part."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        out = self.beta * x
        for tau, m in self.atoms:
            out = out + m * x / (x + tau)
        if self.density is not None:
            lo, hi = self.support
            dens = self.density
            vals = []
            for xi in x:
                if xi == 0.0:
                    vals.append(0.0)
                    continue
                vals.append(self.nu_integral(lambda t, xi=xi: xi / (xi + t), scale=xi,
                                             include_atoms=False))
            out = out + np.array(vals)
        return out

    # -- integrals against nu ------------------------------------------------
    def nu_integral(self, h: Callable[[float], float], scale: float = 1.0,
                    epsabs: float = 1e-14, epsrel: float = 1e-11,
                    include_atoms: bool = True) -> float:
        """int h(tau) d nu(tau) over atoms + density (the density part only if
        ``include_atoms`` is False). ``scale`` is a breakpoint hint (where h changes
        fastest, e.g. tau ~ x for h = x/(x + tau)). For an exact power density
        tau**a on (0, hi) the substitution tau = hi u**(1/(a+1)) removes the
        singularity at 0."""
        val = sum(m * h(tau) for tau, m in self.atoms) if include_atoms else 0.0
        if self.density is None:
            return float(val)
        lo, hi = self.support
        a = self.power_exponent
        if a is not None and lo == 0.0 and np.isfinite(hi):
            # int_0^hi h(t) t^a dt = hi^(a+1)/(a+1) int_0^1 h(hi u^(1/(a+1))) du
            c = hi ** (a + 1) / (a + 1)
            q = 1.0 / (a + 1)
            us = (min(scale, hi) / hi) ** (a + 1)
            pts = [p for p in (us, 1e-12, 1e-8, 1e-4) if 0 < p < 1]
            v, _ = integrate.quad(lambda u: h(hi * u ** q), 0.0, 1.0, limit=500,
                                  epsabs=epsabs, epsrel=epsrel, points=pts or None)
            return float(val + c * v)
        dens = self.density
        f = lambda t: h(t) * dens(t)  # noqa: E731
        cuts = sorted({lo, hi} | {c for c in (scale, 10 * scale, 0.1 * scale, 1.0)
                                  if lo < c < hi})
        tot = 0.0
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            v, _ = integrate.quad(f, c0, c1, limit=500, epsabs=epsabs, epsrel=epsrel)
            tot += v
        return float(val + tot)

    # -- slope at zero ------------------------------------------------------
    @property
    def slope(self) -> float:
        """phi'(0+) = beta + int tau^{-1} d nu."""
        if (self.density is not None and self.power_exponent is not None
                and self.support[0] == 0.0 and self.power_exponent <= 0.0):
            return np.inf
        return self.beta + self.nu_integral(lambda t: 1.0 / t)

    # -- the shift-integrated dimension term of Theorem B --------------------
    def Lambda(self, D_tau: Callable[[float], float]) -> float:
        """Lambda_phi(w) = int tau^{-1} min{D_tau, sqrt(D_tau)} d nu(tau), given
        tau -> D_tau(w)."""
        h = lambda tau: min(D_tau(tau), np.sqrt(D_tau(tau))) / tau  # noqa: E731
        s = sum(m * h(tau) for tau, m in self.atoms)
        if self.density is not None:
            lo, hi = self.support
            val, _ = integrate.quad(lambda t: h(t) * self.density(t), lo, hi,
                                    limit=400, epsabs=1e-12, epsrel=1e-9)
            s += val
        return s

    def nu_mass_below_one(self) -> float:
        m = sum(mm for tau, mm in self.atoms if tau < 1.0)
        if self.density is not None:
            lo, hi = self.support
            if lo < 1.0:
                val, _ = integrate.quad(self.density, lo, min(hi, 1.0), limit=400)
                m += val
        return m

    def tail_integral_c(self) -> float:
        """int_[1,inf) tau^{-1} d nu + int_(0,1) tau^{-3/2} d nu (Lemma Lambda (iv)(c));
        may be +inf. Divergence at tau = 0 is detected exactly for power densities
        (``power_exponent``); for other densities with support reaching 0 the
        quadrature result is returned as is."""
        a = self.power_exponent
        if self.density is not None and a is not None and self.support[0] == 0.0:
            if a - 1.5 <= -1.0:
                return np.inf
            return self.nu_integral(lambda t: 1.0 / t if t >= 1.0 else t ** -1.5)
        s = sum(m / tau if tau >= 1.0 else m * tau ** -1.5 for tau, m in self.atoms)
        if self.density is not None:
            lo, hi = self.support
            if hi > 1.0:
                val, _ = integrate.quad(lambda t: self.density(t) / t, max(lo, 1.0), hi, limit=400)
                s += val
            if lo < 1.0:
                val, _ = integrate.quad(lambda t: self.density(t) * t ** -1.5, lo, min(hi, 1.0),
                                        limit=400)
                s += val
        return s


G = Admissible("g", atoms=((1.0, 1.0),), f_closed=g)
LOG1P = Admissible("log1p", density=lambda t: 1.0 / t, support=(1.0, np.inf),
                   f_closed=np.log1p)


def shifted(tau0: float) -> Admissible:
    """phi(x) = x / (x + tau0) = g(x / tau0); slope 1/tau0."""
    return Admissible(f"shift({tau0:g})", atoms=((tau0, 1.0),),
                      f_closed=lambda x: x / (x + tau0))


def power_density(gamma: float) -> Admissible:
    """d nu = tau^gamma d tau on (0, 1); admissible iff gamma > 0 (slope 1/gamma).
    The integral bound of Lemma Lambda (iv)(c) is finite iff gamma > 1/2.

    Closed form (Euler integral): phi(x) = 2F1(1, gamma+1; gamma+2; -1/x) / (gamma+1).
    """
    from scipy.special import hyp2f1

    def f(x):
        x = np.asarray(x, dtype=float)
        out = np.zeros_like(x)
        pos = x > 0
        out[pos] = hyp2f1(1.0, gamma + 1.0, gamma + 2.0, -1.0 / x[pos]) / (gamma + 1.0)
        return out

    return Admissible(f"pow({gamma:g})", density=lambda t: t ** gamma, support=(0.0, 1.0),
                      f_closed=f, power_exponent=gamma)


def mixture(parts: Sequence[tuple[float, Admissible]], beta: float = 0.0,
            name: str = "mixture") -> Admissible:
    """beta x + sum_j c_j phi_j(x) for atomic-only parts (closed form kept)."""
    atoms = []
    for c, ph in parts:
        if ph.density is not None:
            raise ValueError("mixture() supports atomic parts only")
        atoms += [(tau, c * m) for tau, m in ph.atoms]
        beta += c * ph.beta
    atoms_t = tuple(atoms)
    b = beta
    return Admissible(name, beta=b, atoms=atoms_t,
                      f_closed=lambda x: b * x + sum(m * x / (x + tau) for tau, m in atoms_t))


# ----------------------------------------------------------------------------
# Criteria
# ----------------------------------------------------------------------------
def U(Ft: Array, w: Array, phi: Callable[[Array], Array]) -> float:
    """U_phi(w) = tr phi(H(w))."""
    lam, _ = psd_eigh(hessian(Ft, w))
    return float(np.sum(phi(lam)))


def U_Q(Ft: Array, w: Array, Q: Array, phi: Callable[[Array], Array]) -> float:
    """Compressed utility tr phi(Q^T H(w) Q) (k x k)."""
    if Q.shape[1] == 0:
        return 0.0
    A = Ft @ Q                      # rows Q^T a_i
    lam, _ = psd_eigh((A.T * np.asarray(w, dtype=float)) @ A)
    return float(np.sum(phi(lam)))


def D_eff(Ft: Array, w: Array) -> float:
    """Effective dimension D(w) = tr g(H(w))."""
    return U(Ft, w, g)


def phi_A(Ft: Array, w: Array) -> float:
    """Whitened A-criterion tr (I + H(w))^{-1} = n - D(w)."""
    return Ft.shape[1] - D_eff(Ft, w)


def phi_D(Ft: Array, w: Array) -> float:
    """D-criterion log det (I + H(w))."""
    return U(Ft, w, np.log1p)


# ----------------------------------------------------------------------------
# Push-through representation and the deterministic core
# ----------------------------------------------------------------------------
def slope_deficit(phi: Admissible, lam: Array, slope: float | None = None) -> Array:
    """d_phi(lambda) = phi'(0+) - phi(lambda)/lambda, with d_phi(0) = 0."""
    sl = phi.slope if slope is None else slope
    lam = np.asarray(lam, dtype=float)
    out = np.zeros_like(lam)
    pos = lam > 0
    out[pos] = sl - phi(lam[pos]) / lam[pos]
    return out


def A_phi(Ft: Array, w: Array, phi: Admissible, slope: float | None = None) -> Array:
    """A_phi(w) = W^{1/2} psi_phi(X X^T) W^{1/2}, X = W^{1/2} Ft, psi(y) = phi(y)/y,
    so that P_perp phi(H) P_perp = B^T A_phi B (Lemma push)."""
    sl = phi.slope if slope is None else slope
    sw = np.sqrt(np.asarray(w, dtype=float))
    X = sw[:, None] * Ft
    mu, U = psd_eigh(X @ X.T)
    psi = np.full_like(mu, sl)
    pos = mu > 0
    psi[pos] = phi(mu[pos]) / mu[pos]
    return sw[:, None] * ((U * psi) @ U.T) * sw[None, :]


def Lambda_phi(lam: Array, phi: Admissible, slope: float | None = None) -> float:
    """Lambda_phi(w) = min{ ||d_phi(H)||_F, tr d_phi(H) } from the eigenvalues of H(w)."""
    d = slope_deficit(phi, lam, slope)
    return float(min(np.sqrt(np.sum(d * d)), np.sum(d)))
