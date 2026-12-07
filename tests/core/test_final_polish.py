"""Final-polish screenshot tour (2026-11-16).

D1: a fit line is drawn ABOVE its data on every kind that marks its fit window, and the
window marker reads as an axis annotation (neutral, on the bottom spine), never as a curve
in the fit's colour that a reader takes for the fit itself.
D7: the Hall T-dep method-boundary note stays inside the canvas at the GUI's card sizes,
which the Qt canvas reaches by RESIZING the figure after render.
D10: the TTO legend markers match the drawn (open) markers; the kappa legend avoids the inset.
D3: the stacked AC chi'/chi'' card keeps its offset text and y labels from colliding.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
from matplotlib.colors import to_rgb

from cryosweep_core.io.loader import load_dat
from cryosweep_core.config import RunConfig
from cryosweep_core.registry import build_default_registry
from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.plotting.render import render_kind
from cryosweep_core.plotting.spec import GlobalStyle

EX = Path(__file__).resolve().parents[2] / "examples"
_REG = build_default_registry()


def _res(fname, probe=None, **hall):
    cfg = RunConfig.load(probe_override=probe) if probe else RunConfig()
    for k, v in hall.items():
        setattr(cfg.hall, k, v)
    return analyze_file(load_dat(str(EX / fname)), cfg, _REG)


def _gui_style():
    """The GUI card's display style: screen dpi 100 (cryosweep_gui.output_panel._SCREEN_DPI)."""
    return GlobalStyle(dpi=100)


def _gui_resize(fig, px):
    """What FigureCanvasQTAgg does when the card is laid out: the figure is resized to the
    widget's pixel box AFTER render (card sizes measured on the 1500/1100 px tour)."""
    if px:
        fig.set_size_inches(px[0] / fig.dpi, px[1] / fig.dpi)


# ---------------------------------------------------------------- D1 -----------------------
_WINDOW_KINDS = [("magnetization_vsm.dat", None, "inverse_chi"),
                 ("resistivity_superconductor.dat", None, "resistivity_rho_t2"),
                 ("thermal_transport.dat", None, "tto_wf_t")]


@pytest.mark.parametrize("fname,probe,kind", _WINDOW_KINDS)
def test_fit_line_is_drawn_above_its_data(fname, probe, kind):
    fig = render_kind(_res(fname, probe), kind, None, GlobalStyle())
    ax = fig.axes[0]
    data = [l for l in ax.lines if l.get_gid() not in ("fit", "fit-extrap", "refline")]
    fits = [l for l in ax.lines if l.get_gid() == "fit"]
    assert fits and data
    assert min(f.get_zorder() for f in fits) > max(d.get_zorder() for d in data)


@pytest.mark.parametrize("fname,probe,kind", _WINDOW_KINDS)
def test_fit_window_marker_is_an_axis_annotation_not_a_curve(fname, probe, kind):
    fig = render_kind(_res(fname, probe), kind, None, GlobalStyle())
    ax = fig.axes[0]
    win = [a for a in ax.get_children() if a.get_gid() == "fit-window"]
    assert win
    fit_cols = {to_rgb(l.get_color()) for l in ax.lines if l.get_gid() == "fit"}
    if kind == "inverse_chi":
        # C1 (2026-11-22): on inverse_chi the window is a light grey band over the axes
        # height, under the data (the spine bar read like a stray legend handle):
        # test_inverse_chi_c1.py. Still neutral grey and never a legend entry.
        for w in win:
            for c in w.get_facecolor():
                r, g, b = c[:3]
                assert abs(r - g) < 1e-6 and abs(g - b) < 1e-6
                assert (r, g, b) not in fit_cols
        leg = ax.get_legend()
        if leg is not None:
            assert all(h.get_gid() != "fit-window" for h in leg.legend_handles)
        return
    for w in win:
        for c in w.get_edgecolor():
            r, g, b = c[:3]
            assert abs(r - g) < 1e-6 and abs(g - b) < 1e-6, "window marker must be neutral grey"
            assert (r, g, b) not in fit_cols, "window marker drawn in the fit's colour"
        ys = np.concatenate([np.asarray(s, float)[:, 1] for s in w.get_segments()])
        assert ys.max() <= 0.03, "window marker must hug the x axis, not float like a curve"
    leg = ax.get_legend()
    if leg is not None:
        assert all(h.get_gid() != "fit-window" for h in leg.legend_handles)


# ---------------------------------------------------------------- D7 -----------------------
@pytest.mark.parametrize("size", [None, (335, 280), (300, 280), (560, 420)])
def test_hall_tdep_method_note_stays_inside_a_resized_canvas(size):
    res = _res("hall_temperature_dependence.dat", "hall_tdep", hall_channel=1, thickness_mm=0.5)
    fig = render_kind(res, "hall_tdep_RH_T", None, _gui_style())
    ax = fig.axes[0]
    assert "method" in ax.get_title()
    _gui_resize(fig, size)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    bb = ax.title.get_window_extent(rend)
    fw = fig.get_window_extent(rend).width
    assert bb.x0 >= 0 and bb.x1 <= fw, (bb.x0, bb.x1, fw)


# ---------------------------------------------------------------- D10 ----------------------
@pytest.mark.parametrize("kind", ["tto_kappa_t", "tto_seebeck_t", "tto_zt_t"])
def test_tto_legend_markers_match_the_drawn_fill(kind):
    fig = render_kind(_res("thermal_transport.dat"), kind, None, GlobalStyle())
    ax = fig.axes[0]
    drawn = {str(l.get_markerfacecolor()) for l in ax.lines
             if l.get_marker() not in (None, "None", "") and l.get_gid() is None}
    assert drawn == {"none"}, drawn
    leg = ax.get_legend()
    assert leg is not None
    for h in leg.legend_handles:
        if h.get_marker() not in (None, "None", ""):
            assert str(h.get_markerfacecolor()) == "none", h.get_label()


@pytest.mark.parametrize("size", [None, (335, 280), (300, 280), (560, 420)])
def test_tto_kappa_legend_does_not_cover_the_inset(size):
    fig = render_kind(_res("thermal_transport.dat"), "tto_kappa_t", None, _gui_style())
    _gui_resize(fig, size)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    host = fig.axes[0]
    leg = host.get_legend().get_window_extent(rend)
    insets = list(fig.axes[1:]) + list(host.child_axes)
    assert insets, "fixture must carry the low-T inset"
    for iax in insets:
        assert not leg.overlaps(iax.get_window_extent(rend))


# ---------------------------------------------------------------- D3 -----------------------
@pytest.mark.parametrize("size", [None, (335, 280), (300, 280), (560, 420)])
def test_acms_stack_offset_text_and_ylabels_do_not_collide(size):
    fig = render_kind(_res("ac_susceptibility.dat"), "acms_chi_t", None, _gui_style())
    _gui_resize(fig, size)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    top, bot = fig.axes[:2]
    tb = top.get_window_extent(rend)
    off = bot.yaxis.get_offset_text()
    if off.get_text() and off.get_visible():
        ob = off.get_window_extent(rend)
        assert ob.y1 <= tb.y0, "bottom panel's offset text runs into the top panel"
    lt = top.yaxis.label.get_window_extent(rend)
    lb = bot.yaxis.label.get_window_extent(rend)
    assert not lt.overlaps(lb), "the two y labels overlap"


@pytest.mark.parametrize("size", [None, (335, 280), (300, 280)])
def test_acms_stack_ylabels_fit_their_own_panel(size):
    """Each stacked panel's y label must fit beside its OWN panel: a label taller than the
    panel runs alongside the other one and the two read as one crowded column."""
    fig = render_kind(_res("ac_susceptibility.dat"), "acms_chi_t", None, _gui_style())
    _gui_resize(fig, size)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for ax in fig.axes[:2]:
        lab = ax.yaxis.label.get_window_extent(rend)
        box = ax.get_window_extent(rend)
        assert lab.y0 >= box.y0 - 1 and lab.y1 <= box.y1 + 1, (ax.get_ylabel(), lab, box)
