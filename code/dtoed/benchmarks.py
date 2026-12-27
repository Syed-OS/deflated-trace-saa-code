"""Synthetic dictionaries (proposal section 6; plan Step 2.4) and design samplers.

Each generator returns Ft of shape (p, n) (rows a_i^T) scaled so that
max_i ||a_i||^2 = rho0. Families:

* ``gaussian``     i.i.d. N(0,1) entries
* ``decaying``     U diag(j^{-alpha}) V^T with Haar U, V (singular-value decay)
* ``coherent``     rows clustered around a few random directions (coherent,
                   rotated): singular values and column tails can differ a lot
* ``aligned``      rows close to scaled coordinate vectors (coordinate-aligned)
* ``spiky_tail``   decaying spectrum plus a few rows orthogonal to the leading
                   singular subspace (a column-tail profile that SVD misses)
* ``controlled``   U diag(sigma) V^T with the singular values exactly ``sigma`` and the
                   column-tail profile set independently by a coherence parameter mu:
                   mu = 0 is Haar U ("rotated": every row sees every mode), mu = 1 puts
                   mode j on one row ("coordinate-aligned"); ``controlled_family`` wraps it
                   with a named spectrum (Step 7.2)
* ``spectrum``     named singular-value profiles: poly j^-alpha, exp e^{-alpha (j-1)},
                   step (r_lead ones, then a floor)
* ``tail_coherence``  p max_i sum_{j>k} U_ij^2 / (r - k), in [1, p/(r-k)]: 1 when the tail
                   modes are spread evenly over the rows, p/(r-k) when one row carries them

Design samplers on W_s: ``dirichlet``, ``sparse``, ``vertex``.
"""
from __future__ import annotations

import numpy as np

Array = np.ndarray


def _scale(Ft: Array, rho0: float) -> Array:
    m = np.max(np.einsum("ij,ij->i", Ft, Ft))
    return Ft * np.sqrt(rho0 / m)


def _haar(m: int, r: int, rng: np.random.Generator) -> Array:
    Qf, R = np.linalg.qr(rng.standard_normal((m, r)))
    return Qf * np.sign(np.diag(R))


def gaussian(p: int, n: int, rng: np.random.Generator, rho0: float = 1.0) -> Array:
    return _scale(rng.standard_normal((p, n)), rho0)


def decaying(p: int, n: int, rng: np.random.Generator, alpha: float = 1.0,
             rho0: float = 1.0) -> Array:
    r = min(p, n)
    sig = np.arange(1, r + 1, dtype=float) ** (-alpha)
    return _scale(_haar(p, r, rng) @ np.diag(sig) @ _haar(n, r, rng).T, rho0)


def coherent(p: int, n: int, rng: np.random.Generator, clusters: int = 3,
             spread: float = 0.05, rho0: float = 1.0) -> Array:
    centers = rng.standard_normal((clusters, n))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    lab = rng.integers(0, clusters, size=p)
    Ft = centers[lab] * rng.uniform(0.5, 1.0, size=(p, 1)) + spread * rng.standard_normal((p, n)) / np.sqrt(n)
    return _scale(Ft, rho0)


def aligned(p: int, n: int, rng: np.random.Generator, noise: float = 0.05,
            rho0: float = 1.0) -> Array:
    idx = rng.integers(0, n, size=p)
    Ft = np.zeros((p, n))
    Ft[np.arange(p), idx] = rng.uniform(0.3, 1.0, size=p)
    Ft += noise * rng.standard_normal((p, n)) / np.sqrt(n)
    return _scale(Ft, rho0)


def spiky_tail(p: int, n: int, rng: np.random.Generator, alpha: float = 1.5,
               spikes: int = 3, spike_norm: float = 0.5, rho0: float = 1.0) -> Array:
    Ft = decaying(p, n, rng, alpha=alpha, rho0=1.0)
    _, _, Vt = np.linalg.svd(Ft, full_matrices=False)
    lead = Vt[: max(1, min(p, n) // 3)].T
    for i in rng.choice(p, size=min(spikes, p), replace=False):
        v = rng.standard_normal(n)
        v -= lead @ (lead.T @ v)
        Ft[i] = spike_norm * v / np.linalg.norm(v)
    return _scale(Ft, rho0)


def spectrum(r: int, kind: str = "poly", alpha: float = 1.0, r_lead: int = 5,
             floor: float = 1e-2) -> Array:
    """Singular values sigma_1 >= ... >= sigma_r > 0 with sigma_1 = 1."""
    j = np.arange(1, r + 1, dtype=float)
    if kind == "poly":
        return j ** (-alpha)
    if kind == "exp":
        return np.exp(-alpha * (j - 1))
    if kind == "step":
        return np.where(j <= r_lead, 1.0, floor)
    raise ValueError(f"unknown spectrum {kind!r}")


def coherent_basis(p: int, r: int, rng: np.random.Generator, mu: float) -> Array:
    """Orthonormal p x r basis between Haar (mu = 0) and r distinct coordinate vectors
    (mu = 1): the orthonormalized blend (1 - mu) G + mu E with the same draw of G and E."""
    if not 0.0 <= mu <= 1.0:
        raise ValueError("mu must lie in [0, 1]")
    if r > p:
        raise ValueError("r must not exceed p")
    G = _haar(p, r, rng)
    E = np.zeros((p, r))
    E[rng.choice(p, size=r, replace=False), np.arange(r)] = 1.0
    if mu == 1.0:
        return E
    Qf, R = np.linalg.qr((1.0 - mu) * G + mu * E)
    return Qf * np.sign(np.diag(R))


def controlled(p: int, n: int, rng: np.random.Generator, sigma: Array, mu: float = 0.0,
               rho0: float | None = None) -> Array:
    """Ft = U diag(sigma) V^T with U = coherent_basis(p, r, rng, mu) and Haar V (n x r).

    The singular values are exactly ``sigma`` (r = len(sigma) <= min(p, n)), and the row
    tails of the truncated SVD are rho_k(Q_svd) = max_i sum_{j>k} sigma_j^2 U_ij^2, so mu
    moves the column-tail profile without touching the spectrum. With ``rho0`` the matrix is
    rescaled to max_i ||a_i||^2 = rho0 (which rescales sigma by a common factor)."""
    sigma = np.asarray(sigma, dtype=float)
    r = len(sigma)
    if r > min(p, n):
        raise ValueError("len(sigma) must not exceed min(p, n)")
    U = coherent_basis(p, r, rng, mu)
    Ft = (U * sigma) @ _haar(n, r, rng).T
    return Ft if rho0 is None else _scale(Ft, rho0)


def controlled_family(p: int, n: int, rng: np.random.Generator, kind: str = "poly",
                      alpha: float = 1.0, mu: float = 0.0, rho0: float = 1.0) -> Array:
    """``controlled`` with a named spectrum of length min(p, n), scaled to rho0."""
    return controlled(p, n, rng, spectrum(min(p, n), kind, alpha), mu=mu, rho0=rho0)


def tail_coherence(U: Array, k: int) -> float:
    """p max_i sum_{j>k} U_ij^2 / (r - k) for an orthonormal p x r basis U, 0 <= k < r."""
    p, r = U.shape
    if not 0 <= k < r:
        raise ValueError("need 0 <= k < r")
    return float(p * np.max(np.einsum("ij,ij->i", U[:, k:], U[:, k:])) / (r - k))


FAMILIES = {"gaussian": gaussian, "decaying": decaying, "coherent": coherent,
            "aligned": aligned, "spiky_tail": spiky_tail, "controlled": controlled_family}


# ----------------------------------------------------------------------------
# Designs on W_s
# ----------------------------------------------------------------------------
def dirichlet(p: int, s: float, rng: np.random.Generator, conc: float = 1.0,
              size: int | None = None) -> Array:
    return s * rng.dirichlet(np.full(p, conc), size=size)


def sparse(p: int, s: float, rng: np.random.Generator, support: int = 3) -> Array:
    w = np.zeros(p)
    idx = rng.choice(p, size=min(support, p), replace=False)
    w[idx] = rng.dirichlet(np.ones(len(idx)))
    return s * w


def vertex(p: int, s: float, i: int) -> Array:
    w = np.zeros(p)
    w[i] = s
    return w
