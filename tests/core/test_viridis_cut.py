"""V1C (owner 2026-12-03): viridis without its palest yellow on every colouring path. Hollow
markers in the pale-yellow end of viridis vanish on a white page, so every path that colours
series from viridis -- the default heat-capacity field colouring (open squares) and a user's
`colormap="viridis"` on a categorical or an ordered family -- samples only the span
_ORDERED_CMAP_SPAN (0 .. 0.9), as the default ordered families and the MR kinds already do.
Synthetic data only.
"""
import functools
import pathlib
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgb

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import _ORDERED_CMAP_SPAN, render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIX = pathlib.Path(__file__).parent / "fixtures"
_REG = build_default_registry()
_LUT = matplotlib.colormaps["viridis"](np.linspace(0.0, 1.0, 1001))[:, :3]


@functools.lru_cache(maxsize=None)
def _result(path, probe=None):
    if probe == "hall":
        cfg = RunConfig.load(probe_override="hall", hall={"hall_channel": 1, "thickness_mm": 0.5,
                                                          "fit_through_origin": True})
    else:
        cfg = RunConfig.load()
    return analyze_file(load_dat(str(path)), cfg, _REG)


def _viridis_pos(colour):
    """(position on viridis 0..1, distance) of the nearest viridis colour."""
    d = np.linalg.norm(_LUT - np.asarray(to_rgb(colour)), axis=1)
    i = int(np.argmin(d))
    return i / 1000.0, float(d[i])


def _marker_colours(fig):
    out = []
    for ax in fig.axes:
        if ax.get_label() == "<colorbar>":
            continue
        for ln in ax.lines:
            if ln.get_visible() and str(ln.get_marker()) not in ("None", "none", ""):
                if len(np.asarray(ln.get_xdata())):
                    out.append(ln.get_color())
    return out


CASES = [  # (path, probe, kind, style)
    (ROOT / "examples" / "heat_capacity_multifield.dat", None, "hc_full_cp_t", {}),
    (ROOT / "examples" / "heat_capacity_multifield.dat", None, "hc_full_cp_t",
     {"colormap_reverse": True}),
    (FIX / "hall_synth.dat", "hall", "hall_raw_vs_asym", {"colormap": "viridis"}),
    (FIX / "hall_many_t_synth.dat", "hall", "hall_asym_vs_B", {"colormap": "viridis"}),
    (FIX / "hall_many_t_synth.dat", "hall", "hall_asym_vs_B", {"colormap": "viridis_r"}),
]


@pytest.mark.parametrize("path,probe,kind,style", CASES,
                         ids=[f"{c[2]}-{c[0].stem}-{'-'.join(map(str, c[3].values())) or 'default'}"
                              for c in CASES])
def test_viridis_colouring_skips_the_pale_yellow_end(path, probe, kind, style):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = render_kind(_result(path, probe), kind, PlotSpec(), GlobalStyle(**style))
    fig.canvas.draw()
    on_viridis = [(c, *_viridis_pos(c)) for c in _marker_colours(fig)]
    on_viridis = [(c, t) for c, t, d in on_viridis if d < 0.02]
    assert len(on_viridis) >= 3, "the figure is not coloured from viridis"
    hi = _ORDERED_CMAP_SPAN[1] + 0.002
    pale = [(c, t) for c, t in on_viridis if t > hi]
    assert not pale, pale
    plt.close(fig)
