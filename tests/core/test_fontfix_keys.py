"""The font must not decide what a figure shows (2026-11-29): switching a style from a serif
family to the default sans family at the same size flipped two key decisions. Every case here
renders with a serif family AND the default family at the same size, synthetic data only.

A. a temperature family with more temperatures than the categorical colour cycle (two
   temperatures would share a colour) is keyed by a T colour bar with black fits at any font;
   it never becomes a long categorical legend because that legend happens to fit.
B. a short key (at most three entries) that names a fit model never becomes "key: see CSV":
   it goes into a clear corner (its long labels wrapped) or below the axes, and the fit block
   moves (below the axes too, if need be) -- never onto data. The model name stays on the
   figure (heat_capacity_multifield at paper-1col: a window-sensitive fit block below the
   axes, the case that used to drop the key).
"""
import functools
import pathlib
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
from matplotlib.colors import to_rgba

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import (_ann_on_ink, _ink_samples_px, _ink_touches,
                                            caption_full, render_kind)
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIX = pathlib.Path(__file__).parent / "fixtures"
_REG = build_default_registry()
FAMILIES = ("DejaVu Serif", None)            # a serif family and the default (sans)
SIZES = {"paper-1col": dict(size_preset="paper-1col", width_mm=85.0, height_mm=65.0),
         "canvas": dict(width_mm=85.0, height_mm=65.0),
         "small": dict(width_mm=80.0, height_mm=55.0)}


@functools.lru_cache(maxsize=None)
def _result(path, probe=None):
    if probe == "hall":
        cfg = RunConfig.load(probe_override="hall", hall={"hall_channel": 1, "thickness_mm": 0.5,
                                                          "fit_through_origin": True})
    else:
        cfg = RunConfig.load()
    return analyze_file(load_dat(str(path)), cfg, _REG)


def _render(res, kind, size, family):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = render_kind(res, kind, PlotSpec(), GlobalStyle(font_family=family, **SIZES[size]))
    fig.canvas.draw()
    return fig


def _visible_legends(fig):
    return [a.get_legend() for a in fig.axes
            if a.get_legend() is not None and a.get_legend().get_visible()]


# ---- A: many temperatures -> T colour bar at any font --------------------------------------

@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("size", list(SIZES))
@pytest.mark.parametrize("kind", ["hall_asym_vs_B", "hall_raw_vs_asym"])
def test_many_temperature_family_keeps_the_t_colour_bar(kind, size, family):
    fig = _render(_result(FIX / "hall_many_t_synth.dat", "hall"), kind, size, family)
    assert getattr(fig, "_cryosweep_cbar", None) is not None, (kind, size, family)
    for leg in _visible_legends(fig):                # no categorical temperature legend
        assert not any(t.get_text().rstrip().endswith("K") for t in leg.get_texts()), \
            [t.get_text() for t in leg.get_texts()]
    fits = [ln for a in fig.axes for ln in a.lines if ln.get_gid() == "fit" and ln.get_visible()]
    assert fits
    for ln in fits:                                  # under the T4 bar the fits are black
        assert to_rgba(ln.get_color()) == to_rgba("black"), ln.get_color()
    plt.close(fig)


# ---- B: a short fit-model key is never replaced by "key: see CSV" -----------------------------

CP_SIZES = {"tiny": dict(width_mm=60.0, height_mm=50.0),
            "block-below": dict(width_mm=85.0, height_mm=70.0, font_pt=16.0),
            "paper-1col": dict(size_preset="paper-1col", width_mm=85.0, height_mm=65.0),
            "paper-1col-small": dict(size_preset="paper-1col", width_mm=60.0, height_mm=50.0)}


def _render_cp(path, size, family):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fig = render_kind(_result(path), "cp_over_t", PlotSpec(),
                          GlobalStyle(font_family=family, **CP_SIZES[size]))
    fig.canvas.draw()
    # a key that moves with the canvas must not leave a panel-mode size without a fixed point
    assert not [str(w.message) for w in rec if "did not settle" in str(w.message)]
    return fig


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("size", list(CP_SIZES))
@pytest.mark.parametrize("path", [FIX / "hc_synth.dat", ROOT / "examples" / "heat_capacity.dat",
                                  ROOT / "examples" / "heat_capacity_multifield.dat"],
                         ids=lambda p: p.stem)
def test_short_fit_key_stays_on_the_figure(path, size, family):
    fig = _render_cp(path, size, family)
    assert "see CSV" not in (caption_full(fig) or ""), (size, family)
    fit_labels = [ln.get_label() for a in fig.axes for ln in a.lines
                  if ln.get_gid() == "fit" and not ln.get_label().startswith("_")]
    assert fit_labels
    legs = _visible_legends(fig)
    assert len(legs) == 1
    leg = legs[0]
    texts = [" ".join(t.get_text().split()) for t in leg.get_texts()]    # wrapped: one line
    assert any(" ".join(lab.split()) in texts for lab in fit_labels), (texts, fit_labels)
    rend = fig.canvas.get_renderer()
    bb = leg.get_window_extent(rend)
    fb = fig.bbox
    assert bb.x0 >= fb.x0 - 1 and bb.x1 <= fb.x1 + 1 and bb.y0 >= fb.y0 - 1 and bb.y1 <= fb.y1 + 1
    for ax in fig.axes:                               # the key is never on data / fit ink
        if not ax.get_visible():
            continue
        xy, r = _ink_samples_px(ax)
        assert _ink_touches((bb.x0, bb.y0, bb.x1, bb.y1), xy, r, 0.0) == 0, ax.get_label()
    for ax in fig.axes:                               # nor is the fit block
        for t in ax.texts:
            if t.get_visible() and t.get_gid() == "annotation":
                assert not _ann_on_ink(t, max_hits=0), t.get_text()
                tb = t.get_window_extent(rend)        # and key and block do not overlap
                assert (tb.x1 <= bb.x0 or tb.x0 >= bb.x1 or tb.y1 <= bb.y0
                        or tb.y0 >= bb.y1), (t.get_text(), texts)
    plt.close(fig)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("name,kind", [("heat_capacity.dat", "hc_full_cp_t"),
                                       ("hall_temperature_dependence.dat", "resistivity_rho_t")])
def test_short_fit_key_keeps_off_reference_lines_and_insets(name, kind, family):
    """A small canvas with a low-T inset and (Cp) a Dulong-Petit reference line: the fit key
    stays on the figure, and crosses neither the reference line nor the inset with its tick
    labels (a key there pushed the inset onto the data)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = render_kind(_result(ROOT / "examples" / name), kind, PlotSpec(),
                          GlobalStyle(font_family=family, width_mm=60.0, height_mm=50.0))
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    assert "see CSV" not in (caption_full(fig) or "")
    legs = _visible_legends(fig)
    assert len(legs) == 1
    bb = legs[0].get_window_extent(rend)
    for a in fig.axes:
        if a.get_label() == "inset" and a.get_visible():
            assert not bb.overlaps(a.get_tightbbox(rend)), "key on the inset"
        for ln in a.lines:
            if ln.get_visible() and str(ln.get_gid() or "").startswith("refline"):
                assert not bb.overlaps(ln.get_window_extent(rend)), "key on a reference line"
    plt.close(fig)


# ---- R1: the T colour bar stays on the right at any font (owner 2026-11-29) ------------------
# The right/top choice reads only the canvas width in units of the font size, never a measured
# text width, so a serif and the default sans family place the bar alike. "top" is kept only
# where a right bar would crush the plot (a canvas narrower than ~22 em).

R1_SIZES = {"paper-1col": dict(size_preset="paper-1col", width_mm=85.0, height_mm=65.0),
            "canvas85": dict(width_mm=85.0, height_mm=65.0)}


def _render_style(res, kind, family, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = render_kind(res, kind, PlotSpec(), GlobalStyle(font_family=family, **kw))
    fig.canvas.draw()
    return fig


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("size", list(R1_SIZES))
@pytest.mark.parametrize("kind", ["hall_asym_vs_B", "hall_raw_vs_asym"])
def test_t_colour_bar_stays_right_at_any_font(kind, size, family):
    fig = _render_style(_result(FIX / "hall_many_t_synth.dat", "hall"), kind, family,
                        **R1_SIZES[size])
    cb = getattr(fig, "_cryosweep_cbar", None)
    assert cb is not None
    assert cb.orientation == "vertical", (kind, size, family)
    rend = fig.canvas.get_renderer()
    hosts = [a for a in fig.axes if a.get_label() not in ("<colorbar>", "inset")
             and a.get_visible() and a.get_subplotspec() is not None]
    right = max(a.get_window_extent(rend).x1 for a in hosts)
    assert cb.ax.get_window_extent(rend).x0 >= right - 1, (kind, size, family)
    assert cb.ax.get_window_extent(rend).x1 <= fig.bbox.x1 + 1
    plt.close(fig)


@pytest.mark.parametrize("family", FAMILIES)
def test_t_colour_bar_goes_on_top_only_on_a_crushing_canvas(family):
    """A 50 mm canvas at 9 pt (~16 em) would leave the plot about a third of the width with
    a right bar: the bar goes on top there, the same at either font."""
    fig = _render_style(_result(FIX / "hall_many_t_synth.dat", "hall"), "hall_asym_vs_B",
                        family, width_mm=50.0, height_mm=45.0)
    cb = getattr(fig, "_cryosweep_cbar", None)
    assert cb is not None and cb.orientation == "horizontal", family
    plt.close(fig)


# ---- K2: a short marker key is never replaced by "key: see CSV" (owner 2026-12-03) ----------
# The rule B corner/below placement of a short fit key also holds a short key of marker
# entries (the +B / -B / asym key of the antisymmetrization figure, left next to a T colour
# bar): a clear inside corner, else below the axes -- never on data, never "key: see CSV".

K2_SIZES = {"paper-1col": dict(size_preset="paper-1col", width_mm=85.0, height_mm=65.0),
            "small": dict(width_mm=80.0, height_mm=55.0)}
K2_MARKERS = ("R_xy(+B)", "R_xy(\u2212B)", "R_asym")


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("size", list(K2_SIZES))
@pytest.mark.parametrize("name", ["hall_synth.dat", "hall_many_t_synth.dat",
                                  "hall_cooling_loops_synth.dat"])
def test_short_marker_key_stays_on_the_figure(name, size, family):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = render_kind(_result(FIX / name, "hall"), "hall_raw_vs_asym", PlotSpec(),
                          GlobalStyle(font_family=family, **K2_SIZES[size]))
    fig.canvas.draw()
    assert "see CSV" not in (caption_full(fig) or ""), (name, size, family)
    legs = _visible_legends(fig)
    texts = [" ".join(t.get_text().split()) for leg in legs for t in leg.get_texts()]
    for m in K2_MARKERS:
        assert m in texts, (texts, name, size, family)
    rend = fig.canvas.get_renderer()
    fb = fig.bbox
    for leg in legs:
        bb = leg.get_window_extent(rend)
        assert (bb.x0 >= fb.x0 - 1 and bb.x1 <= fb.x1 + 1 and bb.y0 >= fb.y0 - 1
                and bb.y1 <= fb.y1 + 1)
        for ax in fig.axes:                           # the key is never on data / fit ink
            if not ax.get_visible():
                continue
            xy, r = _ink_samples_px(ax)
            assert _ink_touches((bb.x0, bb.y0, bb.x1, bb.y1), xy, r, 0.0) == 0, ax.get_label()
    plt.close(fig)


# ---- K2 guards (verify 2026-12-03): a marker key below the axes must not cost the plot, its
# decorations or the T colour bar. Where neither a clear corner nor the strip below fits, the
# key gives way exactly as a short fit key does at that size: hidden, the "legend: ..."
# warning, and "key: see CSV" in the caption.

def _hosts(fig):
    return [a for a in fig.axes if a.get_visible() and a.get_label() not in ("<colorbar>", "inset")
            and a.get_subplotspec() is not None]


def _render_warn(res, kind, spec, **style):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fig = render_kind(res, kind, spec, GlobalStyle(**style))
    fig.canvas.draw()
    return fig, [str(w.message) for w in rec]


GUARD_CASES = {
    "mr-40x30": (FIX / "rho_mr_fm_synth.dat", None, "resistivity_mr_pct",
                 PlotSpec(mr_parts="both", mr_display="measured"), dict(width_mm=40, height_mm=30)),
    "acms-50x37": (FIX / "acms_peak_synth.dat", None, "acms_chi_t", PlotSpec(),
                   dict(width_mm=50, height_mm=37.5)),
    "acms-40x30": (FIX / "acms_peak_synth.dat", None, "acms_chi_t", PlotSpec(),
                   dict(width_mm=40, height_mm=30)),
    "cool-40x30": (FIX / "hall_cooling_loops_synth.dat", "hall", "hall_raw_vs_asym", PlotSpec(),
                   dict(width_mm=40, height_mm=30)),
    "tto-50x40-serif": (ROOT / "examples" / "thermal_transport.dat", None, "tto_summary_t",
                        PlotSpec(), dict(width_mm=50, height_mm=40, font_family="DejaVu Serif")),
}


@pytest.mark.parametrize("case", list(GUARD_CASES))
def test_marker_key_below_keeps_the_plot_and_its_decorations(case):
    path, probe, kind, spec, style = GUARD_CASES[case]
    fig, msgs = _render_warn(_result(path, probe), kind, spec, **style)
    rend = fig.canvas.get_renderer()
    H = fig.bbox.height
    hosts = _hosts(fig)
    legs = _visible_legends(fig)
    # the key is never lost silently: drawn, or the pointer (and the warning) stands in
    assert legs or "see CSV" in (caption_full(fig) or ""), (case, msgs)
    below = [l for l in legs
             if l.get_window_extent(rend).y0 < min(a.get_window_extent(rend).y0 for a in hosts)]
    if below:
        # the layout held with the key's strip (a collapse leaves stale, overlapping boxes)
        assert not [m for m in msgs if "collapsed to zero" in m], case
        # the plot keeps the T4 floor of the canvas height (it collapsed to 0-2 %)
        assert sum(a.get_window_extent(rend).height for a in hosts) >= 0.2 * H, case
        for a in fig.axes:                    # a y label still fits its (shorter) axes
            if a.get_visible() and a.yaxis.label.get_text():
                assert (a.yaxis.label.get_window_extent(rend).height
                        <= a.get_window_extent(rend).height + 1), case
        for leg in below:                     # and the key is not on tick or axis labels
            bb = leg.get_window_extent(rend)
            for a in hosts:
                for t in a.get_xticklabels() + a.get_yticklabels() + [a.xaxis.label,
                                                                       a.yaxis.label]:
                    if t.get_visible() and t.get_text():
                        assert not bb.overlaps(t.get_window_extent(rend)), (case, t.get_text())
    plt.close(fig)


BAR_CASES = {
    "manyT-50x37": ("tests/core/fixtures/hall_many_t_synth.dat", dict(width_mm=50, height_mm=37.5)),
    "manyT-45x35": ("tests/core/fixtures/hall_many_t_synth.dat", dict(width_mm=45, height_mm=35)),
    "mixed-50x40-serif": ("examples/hall_mixed_sweeps.dat",
                          dict(width_mm=50, height_mm=40, font_family="DejaVu Serif")),
}


@pytest.mark.parametrize("case", list(BAR_CASES))
def test_marker_key_never_costs_the_t_colour_bar(case):
    """The bar decision (rule A / T4) comes first; the marker key only takes the space left."""
    rel, style = BAR_CASES[case]
    fig, msgs = _render_warn(_result(ROOT / rel, "hall"), "hall_raw_vs_asym", PlotSpec(), **style)
    assert getattr(fig, "_cryosweep_cbar", None) is not None, (case, msgs)
    assert not any(m.startswith("legend: ") and int(m.split()[1]) > 3 for m in msgs), msgs
    fits = [ln for a in fig.axes for ln in a.lines
            if ln.get_gid() == "fit" and ln.get_visible() and ln.get_label().startswith("_")]
    assert fits
    for ln in fits:
        assert to_rgba(ln.get_color()) == to_rgba("black"), (case, ln.get_color())
    plt.close(fig)


# ---- K2 only improves on the old placement (round 3, 2026-12-03): where the pre-K2 rule drew a
# short marker key in place (a free corner, or a backed corner on almost nothing), K2 changes
# nothing -- the key stays drawn there, even near a reference line; K2 acts only where the old
# outcome was "key: see CSV". Small-canvas MR(T) figures that the strict corner rule had turned
# into the pointer, and a synthetic figure with reference lines through the corners.

MRT_KEEP_CASES = {
    "hallfs-40x30": (ROOT / "examples" / "hall_field_sweeps.dat", dict(width_mm=40, height_mm=30)),
    "novirgin-40x30": (FIX / "rho_mr_novirgin_synth.dat", dict(width_mm=40, height_mm=30)),
    "steep-40x30": (FIX / "rho_mr_steep_synth.dat", dict(width_mm=40, height_mm=30)),
    "unipolar-40x30": (FIX / "rho_mr_unipolar_synth.dat", dict(width_mm=40, height_mm=30)),
    "unipolar-45x35-serif": (FIX / "rho_mr_unipolar_synth.dat",
                             dict(width_mm=45, height_mm=35, font_family="DejaVu Serif")),
}


@pytest.mark.parametrize("case", list(MRT_KEEP_CASES))
def test_short_marker_key_keeps_its_old_corner(case):
    path, style = MRT_KEEP_CASES[case]
    fig, msgs = _render_warn(_result(path), "resistivity_mr_pct_t", PlotSpec(), **style)
    assert _visible_legends(fig), (case, msgs)
    assert "see CSV" not in (caption_full(fig) or ""), case
    assert not [m for m in msgs if m.startswith("legend: ")], (case, msgs)
    plt.close(fig)


@pytest.mark.parametrize("size", [(60, 45), (70, 50), (85, 65)])  # 50x40: no corner, old and new
def test_short_marker_key_near_reference_lines_stays_drawn(size):
    import numpy as np
    from matplotlib.lines import Line2D
    from cryosweep_core.plotting.render import _draw_legend, _new_fig
    style = GlobalStyle(width_mm=size[0], height_mm=size[1])
    fig = _new_fig(style)
    ax = fig.add_subplot(111)
    x = np.linspace(0, 10, 60)
    ax.plot(x, 0.5 + 0.1 * np.sin(x), "o", ms=3, label="_data")
    ax.set_ylim(0, 1)
    for y in (0.08, 0.92):
        ax.axhline(y, color="k", lw=0.8, gid="refline")
    handles = [Line2D([], [], ls="none", marker=m, color="0.35", label=lab)
               for m, lab in (("o", "series one long"), ("s", "series two long"),
                              ("^", "series three long"))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _draw_legend(ax, {"size": 8.0}, style, PlotSpec(), handles=handles, force_loc="outside")
    fig.canvas.draw()
    leg = ax.get_legend()
    assert leg.get_visible() and getattr(leg, "_cryosweep_omitted", None) is None, size
    plt.close(fig)
