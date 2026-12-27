"""Matrix-free access to the prior-preconditioned forward operator Ft (Phase 7, Step 7.1).

The cost unit c_F of the trade-off note (def:cost) is one application of Ft or Ft^T to one
vector: one forward or one adjoint PDE solve over the observation window. Every operator here
counts these applications, column by column, so that experiments report solve counts measured
by the code rather than predicted by the cost model.

* ``SolveCounter``      forward and adjoint counts
* ``ForwardOperator``   the protocol: ``n``, ``p``, ``matvec(X) = Ft X``, ``rmatvec(Y) = Ft^T Y``,
                        ``counter``
* ``DenseForward(Ft)``  an explicit p x n matrix (also the reduced factor L, p x r, of
                        lem:forms(c) of the tail note, where n -> r)
* ``MwOperator(F, w)``  M_w = I + Ft^T diag(w) Ft. One application costs one forward and one
                        adjoint solve per column (def:cost(i): gamma = 2 n_CG).

The matrix-free PDE operator lives in ``operators.PDEForward``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

Array = np.ndarray


@dataclass
class SolveCounter:
    """Applications of Ft (forward) and Ft^T (adjoint) to single vectors."""

    forward: int = 0
    adjoint: int = 0

    @property
    def total(self) -> int:
        return self.forward + self.adjoint

    def reset(self) -> None:
        self.forward = 0
        self.adjoint = 0

    def snapshot(self) -> tuple[int, int]:
        return self.forward, self.adjoint


def ncols(X: Array) -> int:
    """Number of vectors in X: 1 for a 1-D array, else its column count."""
    return 1 if X.ndim == 1 else X.shape[1]


@runtime_checkable
class ForwardOperator(Protocol):
    n: int
    p: int
    counter: SolveCounter

    def matvec(self, X: Array) -> Array:
        """Ft X for X of shape (n,) or (n, b); counts b forward solves."""

    def rmatvec(self, Y: Array) -> Array:
        """Ft^T Y for Y of shape (p,) or (p, b); counts b adjoint solves."""


@dataclass
class DenseForward:
    """An explicit operator. ``Ft`` is p x n (or the reduced factor L, p x r)."""

    Ft: Array
    counter: SolveCounter = field(default_factory=SolveCounter)

    def __post_init__(self):
        self.Ft = np.asarray(self.Ft, dtype=float)
        self.p, self.n = self.Ft.shape

    def matvec(self, X: Array) -> Array:
        self.counter.forward += ncols(X)
        return self.Ft @ X

    def rmatvec(self, Y: Array) -> Array:
        self.counter.adjoint += ncols(Y)
        return self.Ft.T @ Y

    def dense(self) -> Array:
        return self.Ft


@dataclass
class MwOperator:
    """M_w = I + Ft^T diag(w) Ft, applied matrix-free (symmetric positive definite, spectrum in
    [1, 1 + s rho_0] on W_s)."""

    F: ForwardOperator
    w: Array

    def __post_init__(self):
        self.w = np.asarray(self.w, dtype=float)
        if self.w.shape != (self.F.p,):
            raise ValueError(f"w has shape {self.w.shape}, expected ({self.F.p},)")
        self.n = self.F.n

    def __matmul__(self, X: Array) -> Array:
        return self.apply(X)

    def apply(self, X: Array) -> Array:
        FX = self.F.matvec(X)
        WFX = self.w * FX if FX.ndim == 1 else self.w[:, None] * FX
        return X + self.F.rmatvec(WFX)
