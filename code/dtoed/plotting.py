"""Figure style for the paper.

Usage::

    from dtoed.plotting import use_style, SEQ_CMAP, DIV_CMAP
    use_style()

* categorical series: the style's prop cycle (color + marker + line style);
* magnitudes (heatmaps): ``SEQ_CMAP``, one hue light -> dark;
* signed quantities, e.g. log cost ratio "correction vs compression":
  ``DIV_CMAP``, blue <-> red with a neutral gray midpoint (center it at 0 with
  ``matplotlib.colors.TwoSlopeNorm``).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

STYLE_PATH = Path(__file__).with_name("style") / "dtoed.mplstyle"

# Categorical slots in fixed order (never cycled past the end; fold to "other").
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]

_BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
# Diverging arms: equal steps, matched OKLab lightness (0.37, 0.64, 0.82) and
# chroma; red hue taken from the categorical red #ec4647.
_BLUE_ARM = ["#0e3d7e", "#338ced", "#9dc8f7"]  # dark -> light
_RED_ARM = ["#721c1d", "#de5955", "#f4b0aa"]   # dark -> light
_MID_GRAY = "#efefef"

SEQ_CMAP = LinearSegmentedColormap.from_list("dtoed_seq", _BLUE_RAMP)
DIV_CMAP = LinearSegmentedColormap.from_list(
    "dtoed_div", [*_BLUE_ARM, _MID_GRAY, *_RED_ARM[::-1]]
)


def _register() -> None:
    for cmap in (SEQ_CMAP, DIV_CMAP):
        if cmap.name not in mpl.colormaps:
            mpl.colormaps.register(cmap)


def use_style() -> None:
    """Activate the house style (registers the colormaps first)."""
    import logging

    # Embedding the Type 42 fonts makes fontTools warn about the fonts' 'created' timestamps;
    # the warning is harmless and the PDFs are written without dates.
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    _register()
    import matplotlib.pyplot as plt

    plt.style.use(str(STYLE_PATH))
