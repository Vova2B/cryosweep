"""Project-figure regressions found at consol-W2B (2026-11-29), synthetic data only:

1. a T colour bar drawn for a Hall family whose curves keep their categorical colours (more
   temperatures than the ten-colour cycle: two temperatures share a colour) -- the bar keyed
   nothing. Every curve must take the bar's colour for its temperature.
2. the fit lines of such a family stayed categorical beside the T bar. Under a T colour bar
   that replaced the legend they are black, as before the bar (one colour for "the fit").
3. MR loops coloured by T but labelled "Ch<n> <T> K" got "key: see CSV" and no colour bar:
   the channel prefix kept the labels from reading as a temperature family. A T-coloured
   family keeps its T colour bar (S7, 2026-11-26); only non-T families point at the CSV.
4. the rho(T) low-T inset put a tick label on its own data when fewer than two labels fit
   inside the frame. Labels go outside the inset frame then (the plain look), never on data.
"""
import pathlib
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import (_ink_samples_px, _ink_touches, caption_full,
                                            render_kind)
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIX = pathlib.Path(__file__).parent / "fixtures"
_REG = build_default_registry()
_CACHE = {}

HALL_TEMPS = tuple(300.0 - 20.0 * i for i in range(12))     # make_hall_many_t.TEMPS
TAB10 = {to_rgba(c) for c in matplotlib.colormaps["tab10"].colors}


def _result(path, cfg):
    key = (str(path), repr(cfg))
    if key not in _CACHE:
        _CACHE[key] = analyze_file(load_dat(str(path)), cfg, _REG)
    return _CACHE[key]


def _render(res, kind, spec, style):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = render_kind(res, kind, spec, style)
    fig.canvas.draw()
    return fig


def _hall(kind):
    cfg = RunConfig.load(probe_override="hall",
                         hall={"hall_channel": 1, "thickness_mm": 0.5, "fit_through_origin": True})
    return _render(_result(FIX / "hall_many_t_synth.dat", cfg), kind, PlotSpec(),
                   GlobalStyle(width_mm=80.0, height_mm=55.0))


def _data_lines(ax):
    return [ln for ln in ax.lines if ln.get_visible() and ln.get_gid() not in ("fit", "refline")
            and ln.get_marker() not in (None, "None", "none", "", " ") and len(ln.get_xdata())]


def _bar_colour(fig, value):
    cb = fig._cryosweep_cbar
    return np.asarray(cb.cmap(cb.norm(value)))


def _nearest_value(fig, colour, values):
    d = [np.abs(_bar_colour(fig, v)[:3] - np.asarray(to_rgba(colour))[:3]).max() for v in values]
    i = int(np.argmin(d))
    return values[i], d[i]


@pytest.mark.parametrize("kind", ["hall_raw_vs_asym", "hall_asym_vs_B"])
def test_hall_curves_follow_the_t_colour_bar(kind):
    fig = _hall(kind)
    assert getattr(fig, "_cryosweep_cbar", None) is not None      # the T4 bar is drawn here
    lines = _data_lines(fig.axes[0])
    assert lines
    seen = set()
    for ln in lines:
        v, err = _nearest_value(fig, ln.get_color(), HALL_TEMPS)
        assert err < 0.02, (ln.get_label(), ln.get_color())       # every curve on the bar
        seen.add(v)
    assert len(seen) == len(HALL_TEMPS)                           # one colour per T
    plt.close(fig)


@pytest.mark.parametrize("kind", ["hall_raw_vs_asym", "hall_asym_vs_B"])
def test_hall_fit_lines_are_black_under_the_t_colour_bar(kind):
    fig = _hall(kind)
    assert getattr(fig, "_cryosweep_cbar", None) is not None
    fits = [ln for ln in fig.axes[0].lines if ln.get_gid() == "fit" and ln.get_visible()]
    assert fits
    for ln in fits:
        assert to_rgba(ln.get_color()) == to_rgba("black"), ln.get_color()
    plt.close(fig)


def _mr(parts):
    cfg = RunConfig.load(resistivity={"exclude_hall_channel": False})
    return _render(_result(ROOT / "examples" / "hall_mixed_sweeps.dat", cfg),
                   "resistivity_mr_pct", PlotSpec(mr_parts=parts),
                   GlobalStyle(size_preset="paper-1col"))


@pytest.mark.parametrize("parts", ["even", "raw"])
def test_t_coloured_mr_loops_keep_the_t_colour_bar(parts):
    fig = _mr(parts)
    assert "see CSV" not in (caption_full(fig) or "")
    assert getattr(fig, "_cryosweep_cbar", None) is not None
    import re
    for ln in _data_lines(fig.axes[0]):
        lab = getattr(ln, "_cryosweep_label_src", None) or ln.get_label()
        m = re.search(r"([\d.]+)\s*K", lab)
        assert m, lab
        want = _bar_colour(fig, float(m.group(1)))
        assert np.abs(np.asarray(to_rgba(ln.get_color()))[:3] - want[:3]).max() < 0.02, lab
    plt.close(fig)


@pytest.mark.parametrize("size", ["paper-1col", "report", "slide"])
@pytest.mark.parametrize("family", [None, "DejaVu Serif"])
def test_rho_t_inset_tick_labels_never_on_data(size, family):
    res = _result(FIX / "rho_lowt_diag_synth.dat", RunConfig.load())
    fig = _render(res, "resistivity_rho_t", PlotSpec(),
                  GlobalStyle(size_preset=size, font_family=family))
    iax = next(a for a in fig.axes if a.get_label() == "inset")
    host = next(a for a in fig.axes if a.get_label() not in ("inset", "<colorbar>"))
    rend = fig.canvas.get_renderer()
    ink_xy, ink_r = _ink_samples_px(host)                  # every axes' ink, the inset's too
    n = {"x": 0, "y": 0}
    for name, axis in (("x", iax.xaxis), ("y", iax.yaxis)):
        for tk in axis.get_major_ticks():
            for lab in (tk.label1, tk.label2):
                if not (lab.get_visible() and lab.get_text()):
                    continue
                n[name] += 1
                bb = lab.get_window_extent(rend)
                assert _ink_touches((bb.x0, bb.y0, bb.x1, bb.y1), ink_xy, ink_r, 0.0) == 0, \
                    (name, lab.get_text())
                assert lab.get_bbox_patch() is None, (name, lab.get_text())   # not backed
    assert n["x"] >= 2 and n["y"] >= 2, n
    plt.close(fig)
