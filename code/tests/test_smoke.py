"""Phase 0 smoke tests: the environment and the infrastructure work."""
import json

import numpy as np
import pytest

import dtoed
from dtoed import repro


def test_import_all_modules():
    import dtoed.benchmarks, dtoed.certify, dtoed.deflation  # noqa: F401
    import dtoed.estimators, dtoed.operators, dtoed.optimizers  # noqa: F401
    assert dtoed.__version__


def test_rng_reproducible_and_typed():
    a = repro.make_rng(7).standard_normal(5)
    b = repro.make_rng(7).standard_normal(5)
    np.testing.assert_array_equal(a, b)
    with pytest.raises(TypeError):
        repro.make_rng(1.5)


def test_spawned_rngs_independent_streams():
    g1, g2 = repro.spawn_rngs(3, 2)
    assert not np.allclose(g1.standard_normal(10), g2.standard_normal(10))


def test_save_run_roundtrip(tmp_path):
    out = repro.save_run(tmp_path / "run", {"x": np.arange(3)}, seed=11, note="t")
    data = np.load(out.with_suffix(".npz"))
    np.testing.assert_array_equal(data["x"], np.arange(3))
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["seed"] == 11 and meta["note"] == "t" and "git_commit" in meta


def test_style_loads_and_renders(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from dtoed.plotting import DIV_CMAP, SEQ_CMAP, use_style

    use_style()
    fig, ax = plt.subplots()
    for i in range(4):
        ax.semilogy(np.arange(1, 6), np.arange(1, 6) ** -(i + 1.0), label=f"s{i}")
    ax.legend()
    fig.savefig(tmp_path / "f.pdf")
    assert (tmp_path / "f.pdf").stat().st_size > 0
    assert SEQ_CMAP(0.0) != SEQ_CMAP(1.0) and DIV_CMAP.name == "dtoed_div"
