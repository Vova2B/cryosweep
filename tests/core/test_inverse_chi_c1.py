"""C1 (figure check of the pin, 2026-11-21): on inverse_chi the fit window is a light shaded band
over the window (the grey bar on the bottom spine read like a stray legend handle), and the
modified-CW model line is solid inside its own fit window and dotted (lighter) outside it,
the legend saying that the dotted part is an extrapolation. Examples only."""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import numpy as np
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import FIT_WINDOW_GID, render_kind
from cryosweep_core.plotting.spec import PlotSpec
from cryosweep_core.registry import build_default_registry

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _res(name, **vsm):
    cfg = RunConfig.load(vsm=vsm) if vsm else RunConfig.load()
    return analyze_file(load_dat(EX / name), cfg, build_default_registry())


@pytest.fixture(scope="module")
def mf():
    # the modified CW fitted on 50-300 K only: its curve runs outside its window
    return _res("magnetization_vsm_multifield.dat", cw_mod_fit_min_k=50.0)


def _bands(ax):
    return [a for a in ax.get_children() if a.get_gid() == FIT_WINDOW_GID]


@pytest.mark.parametrize("name", ["magnetization_vsm.dat", "magnetization_vsm_multifield.dat"])
def test_cw_window_is_a_light_band_over_the_window(name):
    res = _res(name)
    lo, hi = res.data["fit"]["fit_range"]
    fig = render_kind(res, "inverse_chi", PlotSpec())
    ax = fig.axes[0]
    (band,) = _bands(ax)
    assert hasattr(band, "get_paths") and not hasattr(band, "get_segments")
    (path,) = band.get_paths()
    v = path.vertices
    assert v[:, 0].min() == pytest.approx(lo) and v[:, 0].max() == pytest.approx(hi)
    assert v[:, 1].min() == pytest.approx(0.0) and v[:, 1].max() == pytest.approx(1.0)
    r, g, b, a = band.get_facecolor()[0]
    assert abs(r - g) < 1e-6 and abs(g - b) < 1e-6           # neutral grey
    assert a <= 0.15                                          # light
    assert band.get_zorder() < min(ln.get_zorder() for ln in ax.lines)   # under the data
    leg = ax.get_legend()
    if leg is not None:
        assert all(h.get_gid() != FIT_WINDOW_GID for h in leg.legend_handles)


def test_modified_cw_solid_inside_dotted_outside(mf):
    lo, hi = mf.data["fit_modified"]["fit_range"]
    fig = render_kind(mf, "inverse_chi", PlotSpec())
    ax = fig.axes[0]
    mod = [ln for ln in ax.lines if str(ln.get_label()).startswith("modified CW")]
    assert len(mod) == 1 and mod[0].get_linestyle() == "-"
    x = np.asarray(mod[0].get_xdata(), float)
    y = np.asarray(mod[0].get_ydata(), float)
    xin = x[np.isfinite(y)]
    assert xin.min() == pytest.approx(lo) and xin.max() == pytest.approx(hi)
    ext = [ln for ln in ax.lines if ln.get_gid() == "fit-extrap"
           and mcolors.to_rgba(ln.get_color())[:3] == mcolors.to_rgba(mod[0].get_color())[:3]]
    assert len(ext) >= 1 and all(e.get_linestyle() == ":" for e in ext)
    xo = np.asarray(ext[0].get_xdata(), float)[np.isfinite(np.asarray(ext[0].get_ydata(), float))]
    assert xo.min() < lo                                     # the curve continues below lo
    assert ext[0].get_alpha() is not None and ext[0].get_alpha() < 1.0
    assert "extrap" in mod[0].get_label()
    leg = ax.get_legend()
    if leg is not None:
        assert any("extrap" in t.get_text() for t in leg.get_texts())


def test_one_band_only_the_modified_window_is_its_solid_line(mf):
    fig = render_kind(mf, "inverse_chi", PlotSpec())
    assert len(_bands(fig.axes[0])) == 1
