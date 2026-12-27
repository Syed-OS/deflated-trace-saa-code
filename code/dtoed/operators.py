"""Forward maps, priors and the explicit prior-preconditioned forward operator.

Phase 3 testbed (timeline Step 3.2): Bayesian inversion for the initial condition of
2D advection--diffusion on the unit square,

    u_t + div(v u) - kappa Laplace(u) = 0   in (0,1)^2 x (0,T],
    no-flux boundary conditions,             u(., 0) = m,

observed at point sensors at a few times, with a bilaplacian (Matern, nu = 1) prior
and white noise. Everything is assembled explicitly at testbed size, so exact
objectives and exact optimal designs are available.

Discretization
--------------
* Cell-centred finite volumes on an N x N grid, h = 1/N, n = N^2 unknowns (cell
  averages), lexicographic ordering ``idx = i + N*j`` (i: x-index, j: y-index).
* Diffusion: the 5-point flux Laplacian with zero flux through the boundary.
  Symmetric negative semidefinite; constants span its kernel.
* Advection: v = curl(psi) with psi = sin(pi x) sin(pi y), evaluated as differences of
  psi at cell corners, so the face velocities are exactly divergence free and vanish
  on the boundary. Central (skew-symmetric) fluxes: the advection matrix C satisfies
  C^T = -C, so -C + kappa L has eigenvalues in the closed left half plane and no
  numerical diffusion is added (important for small kappa).
* Time: Crank--Nicolson with step dt and Rannacher start-up: the first ``rannacher``
  steps (default 2) are each replaced by two backward-Euler half steps. Plain CN does
  not damp stiff diffusive modes (amplification -> -1), which leaves a spurious,
  mesh-dependent plateau in the spectrum of the parameter-to-observable map when the
  initial condition is rough; the start-up removes it at no loss of order. Observation
  times are multiples of dt.

Inverse problem
---------------
* Prior: m ~ N(0, Gpr) with Gpr = c^2 h^-2 A^-2, A = delta I - gamma L + (beta/h) B (the
  white-noise discretization of (delta - gamma Laplace) m = xi, cell averages of white
  noise having variance h^-2), with the Robin condition gamma dm/dn + beta m = 0,
  beta = sqrt(delta gamma)/1.42 (Daon and Stadler, 2018), which removes most of the
  variance inflation of the Neumann condition near the boundary; B is diagonal with the
  number of boundary faces of each cell. c normalizes the pointwise prior variance at
  the domain centre to ``prior_var``. Correlation length ell = sqrt(8 gamma/delta)
  (Matern nu = 1, d = 2).
* Noise: Gnoise = sigma^2 I.
* Prior-preconditioned forward operator: Ft = sigma^-1 F Gpr^{1/2} with
  Gpr^{1/2} = c h^-1 A^-1 (symmetric), so H(w) = Ft^T W Ft is the prior-preconditioned
  data-misfit Hessian of the project's notation (rows of Ft are the a_i). The mass
  matrix is h^2 I, a multiple of the identity, so Euclidean and L^2 spectra agree.
* Ft is assembled by the discrete adjoint: one backward sweep with all p rows as
  simultaneous right-hand sides, then one solve with A.

Candidates are (sensor, time) pairs, one row of Ft each (rank-one terms, as in the
theory). ``sensor_blocks`` maps rows to sensors for block (per-sensor) designs.

Matrix-free operator (Step 7.1)
-------------------------------
* ``PDEForward(model, prior, sensors, obs_steps, sigma)``: the same Ft as ``assemble_Ft``
  (same row order), applied without assembling it, implementing ``linop.ForwardOperator``.
  ``matvec`` is a forward sweep (u0 = Gpr^{1/2} x, time stepping, sensor values at the
  observation steps), ``rmatvec`` the adjoint sweep followed by Gpr^{1/2}. Each column of
  the argument counts as one forward or one adjoint solve in ``counter``.
* ``pde_forward(N, kappa, ...)``: ``PDEForward`` with the configuration of
  ``build_testbed`` (same parameters and defaults); nothing is assembled.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

Array = np.ndarray


# ---------------------------------------------------------------------------
# Grid and discrete operators
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Grid:
    N: int

    @property
    def n(self) -> int:
        return self.N * self.N

    @property
    def h(self) -> float:
        return 1.0 / self.N

    def centers(self) -> Array:
        """(n, 2) array of cell centres in lexicographic order idx = i + N j."""
        c = (np.arange(self.N) + 0.5) * self.h
        X, Y = np.meshgrid(c, c, indexing="xy")  # X[j, i] = x_i
        return np.column_stack([X.ravel(), Y.ravel()])

    def index(self, i: int, j: int) -> int:
        return i + self.N * j

    def cell_of(self, x: float, y: float) -> int:
        i = min(int(x * self.N), self.N - 1)
        j = min(int(y * self.N), self.N - 1)
        return self.index(i, j)


def laplacian(grid: Grid) -> sp.csr_matrix:
    """Cell-centred 5-point flux Laplacian with zero boundary flux (symmetric NSD)."""
    N, h = grid.N, grid.h
    e = np.ones(N)
    D = sp.diags([e[:-1], -np.r_[1.0, 2 * np.ones(N - 2), 1.0], e[:-1]], [-1, 0, 1]) if N > 1 \
        else sp.csr_matrix((1, 1))
    I = sp.identity(N, format="csr")
    return ((sp.kron(I, D) + sp.kron(D, I)) / h**2).tocsr()


def boundary_faces(grid: Grid) -> sp.dia_matrix:
    """Diagonal matrix with the number of boundary faces of each cell (0, 1 or 2)."""
    N = grid.N
    e = np.zeros(N)
    e[0] += 1.0
    e[-1] += 1.0
    cnt = np.add.outer(e, e).ravel()  # [j, i] -> e_j + e_i, lexicographic i + N j
    return sp.diags(cnt)


def streamfunction(x: Array, y: Array) -> Array:
    return np.sin(np.pi * x) * np.sin(np.pi * y)


def face_velocities(grid: Grid, speed: float = 1.0, psi=streamfunction) -> tuple[Array, Array]:
    """Normal velocities on interior faces from corner values of psi (exactly div-free).

    Returns (ux, vy): ux[j, i] is the x-velocity on the face between cells (i, j) and
    (i+1, j), shape (N, N-1); vy[j, i] the y-velocity between (i, j) and (i, j+1),
    shape (N-1, N). With v = (psi_y, -psi_x) the flux through a face is the difference
    of psi at its end points divided by h.
    """
    N, h = grid.N, grid.h
    xc = np.arange(N + 1) * h  # corner coordinates
    Pc = psi(xc[None, :], xc[:, None])  # Pc[j, i] = psi(x_i, y_j) at corners
    # x-face between (i, j) and (i+1, j): corners (i+1, j) and (i+1, j+1)
    ux = speed * (Pc[1:, 1:-1] - Pc[:-1, 1:-1]) / h
    # y-face between (i, j) and (i, j+1): corners (i, j+1) and (i+1, j+1)
    vy = -speed * (Pc[1:-1, 1:] - Pc[1:-1, :-1]) / h
    return ux, vy


def advection(grid: Grid, speed: float = 1.0, psi=streamfunction) -> sp.csr_matrix:
    """Central-flux discretization C of div(v u): (C u)_c = h^-1 sum_f v_f,out (u_c + u_nb)/2.

    For exactly divergence-free face velocities C is skew-symmetric.
    """
    N, h = grid.N, grid.h
    ux, vy = face_velocities(grid, speed, psi)
    rows, cols, vals = [], [], []
    for j in range(N):
        for i in range(N - 1):
            a, b = grid.index(i, j), grid.index(i + 1, j)
            f = ux[j, i] / (2 * h)  # outward from a, inward to b
            rows += [a, a, b, b]
            cols += [a, b, b, a]
            vals += [f, f, -f, -f]
    for j in range(N - 1):
        for i in range(N):
            a, b = grid.index(i, j), grid.index(i, j + 1)
            f = vy[j, i] / (2 * h)
            rows += [a, a, b, b]
            cols += [a, b, b, a]
            vals += [f, f, -f, -f]
    C = sp.csr_matrix((vals, (rows, cols)), shape=(grid.n, grid.n))
    C.sum_duplicates()
    return C


# ---------------------------------------------------------------------------
# Time stepping
# ---------------------------------------------------------------------------
@dataclass
class AdvectionDiffusion:
    """Crank--Nicolson for u_t = A u, A = -C + kappa L, with Rannacher start-up.

    Step k (1-based) is S_k = (I - dt/2 A)^-2 for k <= ``rannacher`` (two backward-Euler
    half steps) and S_k = (I - dt/2 A)^-1 (I + dt/2 A) afterwards. Both use the same
    factorization.
    """

    grid: Grid
    kappa: float
    dt: float = 0.01
    speed: float = 1.0
    rannacher: int = 2
    A: sp.csr_matrix = field(init=False, repr=False)

    def __post_init__(self):
        L = laplacian(self.grid)
        C = advection(self.grid, self.speed)
        self.A = (-C + self.kappa * L).tocsc()
        I = sp.identity(self.grid.n, format="csc")
        self._Lhs = (I - 0.5 * self.dt * self.A).tocsc()
        self._Rhs = (I + 0.5 * self.dt * self.A).tocsc()
        self._lu = spla.splu(self._Lhs)
        # the adjoint factors Lhs^T separately: SuperLU's transposed solve (trans="T") is
        # about 3.5x slower than a plain solve at n ~ 1e5 (measured, D-031); the results
        # agree to rounding
        self._luT = spla.splu(self._Lhs.T.tocsc())

    def step(self, U: Array, k: int) -> Array:
        """Forward step number k >= 1: S_k U (U may have several columns)."""
        if k <= self.rannacher:
            return self._lu.solve(self._lu.solve(U))
        return self._lu.solve(self._Rhs @ U)

    def step_adjoint(self, Z: Array, k: int) -> Array:
        """Adjoint of step number k: S_k^T Z."""
        if k <= self.rannacher:
            return self._luT.solve(self._luT.solve(Z))
        return self._Rhs.T @ self._luT.solve(Z)

    def forward(self, m: Array, steps: list[int]) -> list[Array]:
        """States after each number of steps in ``steps`` (sorted, >= 1)."""
        out, u, k = [], np.array(m, dtype=float), 0
        for target in steps:
            while k < target:
                k += 1
                u = self.step(u, k)
            out.append(u.copy())
        return out


# ---------------------------------------------------------------------------
# Prior
# ---------------------------------------------------------------------------
@dataclass
class BilaplacianPrior:
    """Gpr = c^2 h^-2 A^-2, A = delta I - gamma L + (beta/h) B; variance ``prior_var`` at the centre.

    ``robin=False`` gives the plain Neumann operator (beta = 0).
    """

    grid: Grid
    ell: float = 0.2          # correlation length sqrt(8 gamma/delta)
    gamma: float = 0.05
    prior_var: float = 1.0
    robin: bool = True
    A: sp.csc_matrix = field(init=False, repr=False)
    c: float = field(init=False)

    def __post_init__(self):
        self.delta = 8.0 * self.gamma / self.ell**2
        self.beta = np.sqrt(self.delta * self.gamma) / 1.42 if self.robin else 0.0
        L = laplacian(self.grid)
        self.A = (self.delta * sp.identity(self.grid.n) - self.gamma * L
                  + (self.beta / self.grid.h) * boundary_faces(self.grid)).tocsc()
        self._lu = spla.splu(self.A)
        e = np.zeros(self.grid.n)
        e[self.grid.cell_of(0.5, 0.5)] = 1.0
        v = self._lu.solve(e) / self.grid.h  # Gpr^{1/2} e with c = 1
        self.c = float(np.sqrt(self.prior_var / (v @ v)))

    def sqrt_apply(self, X: Array) -> Array:
        """Gpr^{1/2} X = c h^-1 A^-1 X (symmetric square root)."""
        return self.c * self._lu.solve(X) / self.grid.h

    def sample(self, rng: np.random.Generator, size: int = 1) -> Array:
        return self.sqrt_apply(rng.standard_normal((self.grid.n, size)))


# ---------------------------------------------------------------------------
# Sensors and the explicit operator
# ---------------------------------------------------------------------------
def sensors_grid(grid: Grid, m: int, margin: float = 0.05) -> Array:
    """Cell indices of an m x m regular array of sensor locations in [margin, 1-margin]^2."""
    t = np.linspace(margin, 1 - margin, m)
    return np.array([grid.cell_of(x, y) for y in t for x in t], dtype=int)


def sensors_random(grid: Grid, count: int, rng: np.random.Generator,
                   margin: float = 0.05) -> Array:
    """``count`` distinct random cells with centres in [margin, 1-margin]^2."""
    ctr = grid.centers()
    ok = np.flatnonzero(np.all((ctr >= margin) & (ctr <= 1 - margin), axis=1))
    return np.sort(rng.choice(ok, size=count, replace=False))


@dataclass
class Testbed:
    """Explicit prior-preconditioned forward operator Ft (p x n) and its metadata."""

    Ft: Array
    grid: Grid
    kappa: float
    sensors: Array          # cell indices, length n_s
    obs_steps: list[int]    # time steps of the observations
    dt: float
    sigma: float
    row_sensor: Array       # sensor index (0..n_s-1) of each row
    row_time: Array         # observation-time index of each row

    @property
    def p(self) -> int:
        return self.Ft.shape[0]

    @property
    def n(self) -> int:
        return self.Ft.shape[1]

    def sensor_blocks(self) -> list[Array]:
        return [np.flatnonzero(self.row_sensor == s) for s in range(len(self.sensors))]


def assemble_Ft(model: AdvectionDiffusion, prior: BilaplacianPrior, sensors: Array,
                obs_steps: list[int], sigma: float) -> Testbed:
    """Ft = sigma^-1 F Gpr^{1/2} by one adjoint sweep with all rows at once.

    Row r = (sensor s, time l) observes the cell average at ``sensors[s]`` after
    ``obs_steps[l]`` steps. Rows are ordered time-major: r = l * n_s + s.
    """
    obs_steps = sorted(int(k) for k in obs_steps)
    if obs_steps[0] < 1:
        raise ValueError("observation times must be positive multiples of dt")
    if len(set(obs_steps)) != len(obs_steps):
        # the sweep below injects one block of rows per step, so a repeated step would leave
        # the earlier block's rows zero
        raise ValueError("repeated observation steps are not supported")
    n, ns, nt = model.grid.n, len(sensors), len(obs_steps)
    p = ns * nt
    Z = np.zeros((n, p))
    J = obs_steps[-1]
    active = 0  # columns with index < active*ns are nonzero
    by_step = {k: l for l, k in enumerate(obs_steps)}
    order = sorted(range(nt), key=lambda l: -obs_steps[l])  # latest first
    # columns are filled from the latest time backwards; keep them contiguous by
    # processing a permuted copy and undoing the permutation at the end
    perm_cols = np.concatenate([np.arange(l * ns, (l + 1) * ns) for l in order])
    Zp = np.zeros((n, p))
    for k in range(J, 0, -1):
        if k in by_step:
            l = by_step[k]
            pos = order.index(l)
            Zp[sensors, pos * ns + np.arange(ns)] = 1.0
            active = pos + 1
        cols = slice(0, active * ns)
        Zp[:, cols] = model.step_adjoint(Zp[:, cols], k)
    Z[:, perm_cols] = Zp
    FtT = prior.sqrt_apply(Z) / sigma  # Gpr^{1/2} F^T / sigma  (n x p)
    row_sensor = np.tile(np.arange(ns), nt)
    row_time = np.repeat(np.arange(nt), ns)
    return Testbed(Ft=np.ascontiguousarray(FtT.T), grid=model.grid, kappa=model.kappa,
                   sensors=np.asarray(sensors), obs_steps=obs_steps, dt=model.dt,
                   sigma=sigma, row_sensor=row_sensor, row_time=row_time)


def build_testbed(N: int = 50, kappa: float = 1e-2, n_sensors_side: int = 15,
                  obs_times: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0), dt: float = 0.01,
                  sigma: float = 0.01, ell: float = 0.2, speed: float = 1.0,
                  sensors: Array | None = None, rannacher: int = 2,
                  robin: bool = True) -> Testbed:
    """Convenience constructor with the default testbed configuration."""
    grid = Grid(N)
    model = AdvectionDiffusion(grid, kappa=kappa, dt=dt, speed=speed, rannacher=rannacher)
    prior = BilaplacianPrior(grid, ell=ell, robin=robin)
    if sensors is None:
        sensors = sensors_grid(grid, n_sensors_side)
    steps = [int(round(t / dt)) for t in obs_times]
    return assemble_Ft(model, prior, sensors, steps, sigma)


# ---------------------------------------------------------------------------
# Matrix-free operator (Step 7.1)
# ---------------------------------------------------------------------------
from .linop import SolveCounter, ncols  # noqa: E402


@dataclass
class PDEForward:
    """Ft = sigma^-1 F Gpr^{1/2}, applied matrix-free (``linop.ForwardOperator``).

    The operator is the one ``assemble_Ft(model, prior, sensors, obs_steps, sigma)``
    assembles, with the same row order: row r = l * n_s + s observes the cell value at
    ``sensors[s]`` after ``obs_steps[l]`` steps (time-major, steps sorted ascending).

    * ``matvec(X)``: u0 = Gpr^{1/2} X, then the steps S_1, ..., S_J (J = last observation
      step) on all columns at once; the sensor values are recorded at each observation
      step and divided by sigma. One forward solve per column of X.
    * ``rmatvec(Y)``: the adjoint sweep k = J, ..., 1: at an observation step k the rows of
      Y for that time are added at the sensor cells, then S_k^T is applied; finally
      Gpr^{1/2} (symmetric) and division by sigma. One adjoint solve per column of Y.

    Both accept a vector or a block of columns (shape (n,) / (n, b), resp. (p,) / (p, b)).
    Repeated sensors are allowed (their rows coincide). Repeated observation steps are
    rejected: ``assemble_Ft`` keeps only the last of equal steps (the earlier rows come
    out zero), so no operator with repeated steps would match it.
    """

    model: AdvectionDiffusion
    prior: BilaplacianPrior
    sensors: Array
    obs_steps: list[int]
    sigma: float
    counter: SolveCounter = field(default_factory=SolveCounter)
    n: int = field(init=False)
    p: int = field(init=False)
    row_sensor: Array = field(init=False, repr=False)
    row_time: Array = field(init=False, repr=False)

    def __post_init__(self):
        if self.prior.grid.n != self.model.grid.n:
            raise ValueError("model and prior live on different grids")
        self.sensors = np.asarray(self.sensors, dtype=int).ravel()
        steps = sorted(int(k) for k in self.obs_steps)
        if not steps or steps[0] < 1:
            raise ValueError("observation times must be positive multiples of dt")
        if len(set(steps)) != len(steps):
            raise ValueError("repeated observation steps are not supported")
        self.obs_steps = steps
        self.sigma = float(self.sigma)
        self.n = self.model.grid.n
        ns, nt = len(self.sensors), len(steps)
        self.p = ns * nt
        self.row_sensor = np.tile(np.arange(ns), nt)
        self.row_time = np.repeat(np.arange(nt), ns)

    @property
    def grid(self) -> Grid:
        return self.model.grid

    def sensor_blocks(self) -> list[Array]:
        return [np.flatnonzero(self.row_sensor == s) for s in range(len(self.sensors))]

    def matvec(self, X: Array) -> Array:
        """Ft X for X of shape (n,) or (n, b); counts b forward solves."""
        X = np.asarray(X, dtype=float)
        if X.ndim not in (1, 2) or X.shape[0] != self.n:
            raise ValueError(f"X has shape {X.shape}, expected ({self.n},) or ({self.n}, b)")
        self.counter.forward += ncols(X)
        X2 = X.reshape(self.n, -1)
        b = X2.shape[1]
        ns, nt = len(self.sensors), len(self.obs_steps)
        out = np.empty((nt, ns, b))
        if b:
            U = self.prior.sqrt_apply(X2)
            k = 0
            for l, target in enumerate(self.obs_steps):
                while k < target:
                    k += 1
                    U = self.model.step(U, k)
                out[l] = U[self.sensors]
        out = out.reshape(self.p, b) / self.sigma
        return out[:, 0] if X.ndim == 1 else out

    def rmatvec(self, Y: Array) -> Array:
        """Ft^T Y for Y of shape (p,) or (p, b); counts b adjoint solves."""
        Y = np.asarray(Y, dtype=float)
        if Y.ndim not in (1, 2) or Y.shape[0] != self.p:
            raise ValueError(f"Y has shape {Y.shape}, expected ({self.p},) or ({self.p}, b)")
        self.counter.adjoint += ncols(Y)
        Y2 = Y.reshape(self.p, -1)
        b = Y2.shape[1]
        ns, nt = len(self.sensors), len(self.obs_steps)
        Z = np.zeros((self.n, b))
        if b:
            Yr = Y2.reshape(nt, ns, b)
            by_step = {k: l for l, k in enumerate(self.obs_steps)}
            for k in range(self.obs_steps[-1], 0, -1):
                if k in by_step:
                    np.add.at(Z, self.sensors, Yr[by_step[k]])   # repeated sensors add up
                Z = self.model.step_adjoint(Z, k)
            Z = self.prior.sqrt_apply(Z) / self.sigma
        return Z[:, 0] if Y.ndim == 1 else Z


def pde_forward(N: int = 50, kappa: float = 1e-2, n_sensors_side: int = 15,
                obs_times: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0), dt: float = 0.01,
                sigma: float = 0.01, ell: float = 0.2, speed: float = 1.0,
                sensors: Array | None = None, rannacher: int = 2,
                robin: bool = True) -> PDEForward:
    """``PDEForward`` with the configuration of ``build_testbed`` (same parameters and
    defaults), without assembling Ft."""
    grid = Grid(N)
    model = AdvectionDiffusion(grid, kappa=kappa, dt=dt, speed=speed, rannacher=rannacher)
    prior = BilaplacianPrior(grid, ell=ell, robin=robin)
    if sensors is None:
        sensors = sensors_grid(grid, n_sensors_side)
    steps = [int(round(t / dt)) for t in obs_times]
    return PDEForward(model, prior, sensors, steps, sigma)
