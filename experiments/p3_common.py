"""Shared loader for the Phase 3 testbeds (config in configs/p3_testbeds.json).

``load(kappa, N=None, dt=None)`` returns the operators.Testbed, building it once and
caching Ft under experiments/cache/ (git-ignored; rebuilt deterministically: the testbed
involves no randomness).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))

from dtoed import operators as op  # noqa: E402

CONFIG = json.loads((HERE / "configs" / "p3_testbeds.json").read_text())
CACHE = HERE / "cache"


def _name(kappa: float, N: int, dt: float) -> str:
    return f"ad_N{N}_k{kappa:g}_dt{dt:g}"


def load(kappa: float, N: int | None = None, dt: float | None = None) -> op.Testbed:
    c = CONFIG
    N = c["N"] if N is None else N
    dt = c["dt"] if dt is None else dt
    f = CACHE / (_name(kappa, N, dt) + ".npz")
    grid = op.Grid(N)
    sensors = op.sensors_grid(grid, c["n_sensors_side"])
    steps = [int(round(t / dt)) for t in c["obs_times"]]
    if f.exists():
        Ft = np.load(f)["Ft"]
        ns, nt = len(sensors), len(steps)
        return op.Testbed(Ft=Ft, grid=grid, kappa=kappa, sensors=sensors, obs_steps=steps,
                          dt=dt, sigma=c["sigma"], row_sensor=np.tile(np.arange(ns), nt),
                          row_time=np.repeat(np.arange(nt), ns))
    tb = op.build_testbed(N=N, kappa=kappa, n_sensors_side=c["n_sensors_side"],
                          obs_times=tuple(c["obs_times"]), dt=dt, sigma=c["sigma"],
                          ell=c["ell"], speed=c["speed"], rannacher=c["rannacher"],
                          robin=c["robin"])
    CACHE.mkdir(exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.part")   # atomic: never a half-written file
    with open(tmp, "wb") as fh:
        np.savez(fh, Ft=tb.Ft)
    os.replace(tmp, f)
    return tb


def reduced(kappa: float, N: int | None = None, dt: float | None = None):
    """Exact row-space reduction (dtoed.reduced.Reduced) of the testbed operator.

    Not cached: the thin SVD of the p x n operator takes seconds."""
    from dtoed import reduced as rd

    return rd.Reduced.from_Ft(load(kappa, N=N, dt=dt).Ft)
