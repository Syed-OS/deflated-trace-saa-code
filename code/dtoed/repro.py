"""Reproducibility helpers implementing the code protocol.

Every figure must come from a script run at a known commit with fixed seeds,
and its raw outputs must be stored. ``save_run`` writes the arrays (``.npz``)
next to a metadata file (``.json``) recording the seed, the git commit, whether
the tree was dirty, the package versions and the command line.
"""
from __future__ import annotations

import datetime as _dt
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]



def write_atomic(path: str | Path, data: bytes | str) -> None:
    """Write ``data`` to ``path`` through a temporary file and a rename.

    A process killed during the write (for example at a batch time limit) leaves either the
    old file or none, never a truncated one that a later run would take for a finished cache.
    """
    import os

    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    if isinstance(data, str):
        tmp.write_text(data)
    else:
        tmp.write_bytes(data)
    os.replace(tmp, path)


def make_rng(seed: int) -> np.random.Generator:
    """The only sanctioned way to get randomness: an explicit integer seed."""
    if not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")
    return np.random.default_rng(int(seed))


def spawn_rngs(seed: int, n: int) -> list[np.random.Generator]:
    """Independent child generators (e.g. Q-construction vs. probes)."""
    return [np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(n)]


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def run_metadata(seed: int | None = None, **extra) -> dict:
    """Metadata describing the current run."""
    import scipy

    porcelain = _git("status", "--porcelain")
    meta = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": porcelain not in ("", "unknown"),
        # which paths were modified/untracked: a dirty tree that touches only notes
        # (e.g. theory/*.tex) does not affect a run of committed code
        "git_dirty_files": ([] if porcelain == "unknown"
                            else [ln.split(maxsplit=1)[1] for ln in porcelain.splitlines()
                                  if len(ln.split(maxsplit=1)) == 2]),
        "git_tag": _git("describe", "--tags", "--always"),
        "seed": seed,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "argv": sys.argv,
    }
    meta.update(extra)
    return meta


def save_run(path: str | Path, arrays: dict[str, np.ndarray], seed: int | None = None,
             **extra) -> Path:
    """Store raw outputs as ``<path>.npz`` with metadata ``<path>.json``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    meta = run_metadata(seed=seed, **extra)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))
    return path
