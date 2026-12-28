"""Figure layout at the sizes figures are actually shown at (review O7F: F3-F6 residuals).

A GUI grid card is a 240-340 px canvas that the figure is RESIZED into after it was laid out
at the 90x70 mm render size; fonts keep their point size, so anything measured once at
render size (annotation wrap, corner choice, outside legend) can be wrong in the card. Every
assertion here is display-coordinate geometry measured on the finished, drawn figure.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import (ANNOTATION_GID, NON_DATA_GIDS,
                                            _axes_points_in_host_frac, render_kind)
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

EXAMPLES = pathlib.Path(__file__).resolve().parents[2] / "examples"
FIX = pathlib.Path(__file__).resolve().parent / "fixtures"
_REG = build_default_registry()
_CACHE = {}


def _result(fname):
    if fname not in _CACHE:
        _CACHE[fname] = analyze_file(load_dat(str(EXAMPLES / fname)), RunConfig.load(), _REG)
    return _CACHE[fname]


def _card(fig, width_px, height_px=300):
    """What the GUI does: the figure (rendered at screen dpi) is resized into the card canvas."""
    fig.canvas.draw()
    fig.set_size_inches(width_px / fig.dpi, height_px / fig.dpi)
    fig.canvas.draw()
    return fig


def _inside(bb, box, tol=1.0):
    return (bb.x0 >= box.x0 - tol and bb.y0 >= box.y0 - tol
            and bb.x1 <= box.x1 + tol and bb.y1 <= box.y1 + tol)


def _annotation(ax):
    ann = [t for t in ax.texts if t.get_gid() == ANNOTATION_GID and t.get_visible()]
    assert ann, "no fit annotation drawn"
    return ann[0]


def _ann_clear(fig, ax, ann):
    """The annotation is fully on the canvas, does not cross the axes frame (either fully
    inside the axes box or fully outside it, below), and covers no data or fit ink."""
    fw, fh = fig.canvas.get_width_height()
    bb = ann.get_window_extent()
    assert _inside(bb, matplotlib.transforms.Bbox([[0, 0], [fw, fh]])), \
        f"annotation cut at the canvas edge: {bb} on {fw}x{fh}"
    ab = ax.get_window_extent()
    inside = _inside(bb, ab)
    below = bb.y1 <= ab.y0 + 1
    assert inside or below, f"annotation straddles the axes frame: {bb} vs axes {ab}"
    canvas = matplotlib.transforms.Bbox([[0, 0], [fw, fh]])
    for other in (ax.xaxis.label, ax.yaxis.label):
        ob = other.get_window_extent()
        assert not bb.overlaps(ob), f"annotation on the axis label {other.get_text()!r}"
        assert _inside(ob, canvas), f"axis label {other.get_text()!r} cut at the canvas edge"
    # making room for the block must not cost the plot itself
    assert ab.width >= 0.4 * fw and ab.height >= 0.3 * fh, f"axes squeezed: {ab} on {fw}x{fh}"
    if inside:
        # every drawn line's vertices AND points sampled along its segments (fit curves are
        # sparse): none may sit under the text block
        inv = ax.transAxes.inverted()
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        hits = 0
        for ln in ax.get_lines():
            if ln.get_gid() == "refline" or not ln.get_visible():
                continue
            xy = np.asarray(ln.get_xydata(), float)
            xy = xy[np.isfinite(xy).all(axis=1)]
            if len(xy) == 0:
                continue
            fr = inv.transform(ax.transData.transform(xy))
            if len(fr) > 1 and ln.get_linestyle() not in ("None", "", " "):
                t = np.linspace(0, 1, 20)[:, None]
                fr = np.vstack([a + t * (b - a) for a, b in zip(fr[:-1], fr[1:])])
            fr = fr[(fr[:, 0] >= 0) & (fr[:, 0] <= 1) & (fr[:, 1] >= 0) & (fr[:, 1] <= 1)]
            hits += int(((fr[:, 0] > x0) & (fr[:, 0] < x1) & (fr[:, 1] > y0) & (fr[:, 1] < y1)).sum())
        assert hits <= 2, f"annotation sits on {hits} sampled points of data/fit ink"


_ANN_CASES = [("magnetization_vsm_multifield.dat", "inverse_chi"),
              ("magnetization_vsm.dat", "inverse_chi"),
              ("heat_capacity.dat", "cp_over_t")]


@pytest.mark.parametrize("fname,kind", _ANN_CASES)
@pytest.mark.parametrize("font_pt", [9.0, 14.0])
def test_fit_annotation_clear_at_render_size(fname, kind, font_pt):
    fig = render_kind([_result(fname)], kind, PlotSpec(), GlobalStyle(font_pt=font_pt, dpi=100))
    fig.canvas.draw()
    _ann_clear(fig, fig.axes[0], _annotation(fig.axes[0]))
    plt.close(fig)


@pytest.mark.parametrize("fname,kind", _ANN_CASES)
@pytest.mark.parametrize("font_pt", [9.0, 14.0])
@pytest.mark.parametrize("width", [240, 337])
def test_fit_annotation_clear_in_a_gui_card(fname, kind, font_pt, width):
    fig = render_kind([_result(fname)], kind, PlotSpec(), GlobalStyle(font_pt=font_pt, dpi=100))
    _card(fig, width)
    _ann_clear(fig, fig.axes[0], _annotation(fig.axes[0]))
    plt.close(fig)


def test_card_fit_is_undone_when_the_figure_returns_to_its_render_size():
    """GUI export resizes the SAME figure back to its export size: it must come out as the
    render did, not with the card's compromises baked in."""
    style = GlobalStyle(font_pt=14.0, dpi=100)
    ref = render_kind([_result("magnetization_vsm.dat")], "inverse_chi", PlotSpec(), style)
    ref.canvas.draw()
    want = (_annotation(ref.axes[0]).get_text(), _annotation(ref.axes[0]).get_fontsize())
    fig = render_kind([_result("magnetization_vsm.dat")], "inverse_chi", PlotSpec(), style)
    w, h = fig.get_size_inches()
    _card(fig, 240)
    fig.set_size_inches(w, h); fig.canvas.draw()
    got = (_annotation(fig.axes[0]).get_text(), _annotation(fig.axes[0]).get_fontsize())
    assert got == want
    plt.close(ref); plt.close(fig)


@pytest.mark.parametrize("width", [240, 337])
def test_twin_axis_ylabels_inside_a_gui_card(width):
    fig = render_kind([_result("magnetization_vsm.dat")], "vsm_chi_t", PlotSpec(),
                      GlobalStyle(dpi=100))
    assert len(fig.axes) == 2
    _card(fig, width)
    fw, fh = fig.canvas.get_width_height()
    canvas = matplotlib.transforms.Bbox([[0, 0], [fw, fh]])
    for ax in fig.axes:
        assert _inside(ax.yaxis.label.get_window_extent(), canvas), ax.get_ylabel()
    plt.close(fig)


_MIN_AXES_FRAC = 0.45


@pytest.mark.parametrize("width", [240, 337])
def test_hc_card_legend_does_not_squeeze_the_axes(width):
    fig = render_kind([_result("heat_capacity.dat")], "cp_over_t", PlotSpec(), GlobalStyle(dpi=100))
    _card(fig, width)
    fw, _ = fig.canvas.get_width_height()
    ax = fig.axes[0]
    assert ax.get_window_extent().width >= _MIN_AXES_FRAC * fw
    leg = ax.get_legend()
    if leg is not None and leg.get_visible():
        lb = leg.get_window_extent()
        assert lb.x0 >= -1 and lb.x1 <= fw + 1, "legend cut at the canvas edge"
    plt.close(fig)


def _hall():
    return analyze_file(load_dat(str(FIX / "hall_synth.dat")),
                        RunConfig.load(probe_override="hall",
                                       hall={"hall_channel": 1, "thickness_mm": 0.5}), _REG)


def _ahe():
    import tests.core.fixtures.make_hall_ahe as mk
    from cryosweep_core.analyzers.hall import HallAnalyzer
    import tempfile
    p = pathlib.Path(tempfile.mkdtemp()) / "ahe_loop.dat"
    mk.write_hall_ahe(p, protocol="loop")
    return HallAnalyzer().analyze(load_dat(str(p)), RunConfig(
        hall={"hall_channel": 1, "thickness_mm": mk.THICK_M * 1e3, "ahe_branch": True}))


@pytest.mark.parametrize("kind,maker", [("hall_r2_t", _hall), ("hall_ahe_hc_t", _ahe)])
def test_single_series_has_no_handle_that_reads_as_a_data_point(kind, maker):
    """A lone frameless open-circle legend handle is indistinguishable from one more marker.
    The y label already names the only series: no legend (or, when one is shown, a frame)."""
    fig = render_kind([maker()], kind, PlotSpec(), GlobalStyle())
    data = [ln for ln in fig.axes[0].get_lines() if ln.get_gid() not in NON_DATA_GIDS]
    leg = fig.axes[0].get_legend()
    if len({ln.get_label() for ln in data}) == 1:
        assert leg is None or leg.get_frame_on()
    plt.close(fig)


def test_cw_annotation_units_use_symbols_like_the_axis_labels():
    fig = render_kind([_result("magnetization_vsm.dat")], "inverse_chi", PlotSpec(), GlobalStyle())
    txt = _annotation(fig.axes[0]).get_text()
    assert "*" not in txt and "^" not in txt
    assert "emu·K/(mol·Oe)" in txt
    plt.close(fig)


def test_hc_window_sensitive_annotation_quotes_sigma_beside_the_spread():
    """Spread and sigma side by side, never merged: 'θ_D = 227 ± 3 K (window spread 5 K)'."""
    res = _result("heat_capacity_multifield.dat")
    fig = render_kind([res], "cp_over_t", PlotSpec(), GlobalStyle())
    txt = _annotation(fig.axes[0]).get_text()
    flat = " ".join(txt.split())
    assert "WINDOW-SENSITIVE" in txt
    assert "±" in flat and "window spread" in flat
    sig = (res.data["fit"]["sigma"] or {}).get("gamma")
    assert sig is not None and f"± {sig:.1e}" in flat
    plt.close(fig)


# ---- card rule (coordinator, O7F round 2): a figure drawn SMALLER than its render size keeps
# its axes at >= half the card in each direction and ONE axis-label font size; a fit
# annotation with no free corner is collapsed (compact line / table note / hidden), never
# moved below the axes; an outside legend goes inside or is compacted, never squeezes.

_CARD_CASES = [("magnetization_vsm_multifield.dat", "inverse_chi"),
               ("magnetization_vsm.dat", "inverse_chi"),
               ("heat_capacity.dat", "cp_over_t"),
               ("heat_capacity_multifield.dat", "cp_over_t")]


@pytest.mark.parametrize("fname,kind", _CARD_CASES)
@pytest.mark.parametrize("font_pt", [9.0, 14.0])
@pytest.mark.parametrize("width", [240, 337])
def test_card_keeps_half_the_canvas_and_one_label_size(fname, kind, font_pt, width):
    fig = render_kind([_result(fname)], kind, PlotSpec(), GlobalStyle(font_pt=font_pt, dpi=100))
    _card(fig, width, 280)
    fw, fh = fig.canvas.get_width_height()
    ax = fig.axes[0]
    ab = ax.get_window_extent()
    assert ab.width >= 0.5 * fw and ab.height >= 0.5 * fh, f"axes {ab.width:.0f}x{ab.height:.0f} on {fw}x{fh}"
    sizes = {round(ax.xaxis.label.get_fontsize(), 2)} | {
        round(a.yaxis.label.get_fontsize(), 2) for a in fig.axes if a.yaxis.label.get_text()}
    assert len(sizes) == 1, f"axis labels at different sizes: {sizes}"
    for t in ax.texts:
        if t.get_gid() == ANNOTATION_GID and t.get_visible():
            assert _inside(t.get_window_extent(), ab), "card annotation must stay inside the axes"
            _ann_clear(fig, ax, t)
    leg = ax.get_legend()
    if leg is not None and leg.get_visible():
        lb = leg.get_window_extent()
        assert lb.x0 >= -1 and lb.x1 <= fw + 1 and lb.y0 >= -1 and lb.y1 <= fh + 1
    plt.close(fig)


# ---- O7F round 3 (VERIFY-O7F): export size is NOT a card; twin and Hall cards; "n series" --

def _hall_probe(fname, probe="hall"):
    return analyze_file(load_dat(str(EXAMPLES / fname)),
                        RunConfig.load(probe_override=probe,
                                       hall={"hall_channel": 1, "thickness_mm": 0.5,
                                             "longitudinal_channel": 2}), _REG)


def _export_size(fig, style):
    """What `save_figure` does before savefig: mm size + any legend growth, snapped to px."""
    w_in = style.width_mm / 25.4 + getattr(fig, "_cryosweep_legend_extra_in", 0.0)
    h_in = style.height_mm / 25.4
    w_in = (round(w_in * style.dpi) + 1e-6) / style.dpi
    h_in = (round(h_in * style.dpi) + 1e-6) / style.dpi
    fig.set_size_inches(w_in, h_in)
    fig.canvas.draw()


def _legend_ink_touches(fig):
    from cryosweep_core.plotting.render import _ink_samples_px, _ink_touches
    hits = 0
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is None or not leg.get_visible():
            continue
        bb = leg.get_window_extent()
        # the legend's own frame (twin axes share it); a sibling panel is a separate plot
        own = [a for a in fig.axes if np.allclose(a.get_position().bounds, ax.get_position().bounds)]
        for host in own:
            xy, r = _ink_samples_px(host)
            hb = host.get_window_extent()
            keep = ((xy[:, 0] >= hb.x0) & (xy[:, 0] <= hb.x1) & (xy[:, 1] >= hb.y0)
                    & (xy[:, 1] <= hb.y1)) if len(xy) else np.zeros(0, bool)
            hits += _ink_touches((bb.x0, bb.y0, bb.x1, bb.y1), xy[keep], r[keep], 0.0)
    return hits


# the two exports VERIFY-O7F caught with legends moved onto the data (hall_field_sweeps'
# two-panel legends sit inside at 293e985 already -- byte-identical, not this branch)
_EXPORT_LEGEND_CASES = [(lambda: _result("magnetization_vsm_multifield.dat"), "vsm_chi_t"),
                        (lambda: _hall_probe("hall_mixed_sweeps.dat"), "hall_two_panel")]


@pytest.mark.parametrize("maker,kind", _EXPORT_LEGEND_CASES)
@pytest.mark.parametrize("dpi", [200, 300])
def test_export_size_legend_stays_off_the_data(maker, kind, dpi):
    """Export resizes the figure to its mm size snapped to whole pixels -- a few thousandths
    of an inch off the render size. That is not a card: the render layout must stand."""
    style = GlobalStyle(dpi=dpi)
    fig = render_kind([maker()], kind, PlotSpec(), style)
    fig.canvas.draw()
    before = _legend_ink_touches(fig)
    _export_size(fig, style)
    assert _legend_ink_touches(fig) <= before == 0
    plt.close(fig)


_CARD_KINDS2 = [(lambda: _result("magnetization_vsm_multifield.dat"), "vsm_chi_t"),
                (lambda: _result("magnetization_vsm.dat"), "vsm_chi_t"),
                (lambda: _hall_probe("hall_mixed_sweeps.dat"), "hall_rxy_vs_B"),
                (lambda: _hall_probe("hall_mixed_sweeps.dat"), "hall_raw_vs_asym"),
                (lambda: _hall_probe("hall_mixed_sweeps.dat"), "hall_two_panel")]


@pytest.mark.parametrize("maker,kind", _CARD_KINDS2)
@pytest.mark.parametrize("font_pt", [9.0, 14.0])
@pytest.mark.parametrize("width", [240, 298, 337])
def test_card_rule_twin_and_hall(maker, kind, font_pt, width):
    from cryosweep_core.plotting.render import LEGEND_SUMMARY_GID, _ink_samples_px, _ink_touches
    fig = render_kind([maker()], kind, PlotSpec(), GlobalStyle(font_pt=font_pt, dpi=100))
    _card(fig, width, 280)
    fw, fh = fig.canvas.get_width_height()
    hosts = [a for a in fig.axes if a.get_visible() and a.get_label() != "<colorbar>"]
    panels = {tuple(np.round(a.get_position().bounds, 3)) for a in hosts}
    ab = fig.axes[0].get_window_extent()
    # a panel grid shares the card: the PANELS together keep half of it
    need_w = 0.5 if len(panels) == 1 else 0.5 / len(panels) * 0.9
    # 2 px slack (figure request 5): tick labels now print at font_pt (they were pinned at mpl's
    # 10 pt), so a 14 pt twin on a 240 px card keeps 119 px of 240 instead of >= 120
    # the caption strip below the axes (e.g. the mandatory "key: see CSV" pointer) counts
    # toward the half-card height (owner 2026-11-26): it is the figure's own content, and a
    # 14 pt pointer on a 240x280 card leaves the axes 125 px + a 24 px strip
    from cryosweep_core.plotting.render import figure_caption
    cap = figure_caption(fig)
    strip = (cap.get_window_extent().y1 + 2.0 * fig.dpi / 72.0
             if cap is not None and cap.get_visible() and cap.get_text() else 0.0)
    assert ab.width >= need_w * fw - 2.0 and ab.height + strip >= 0.5 * fh, \
        f"axes {ab.width:.0f}x{ab.height:.0f} (+{strip:.0f} px caption strip) on {fw}x{fh}"
    sizes = {round(a.yaxis.label.get_fontsize(), 2) for a in hosts if a.yaxis.label.get_text()}
    sizes |= {round(a.xaxis.label.get_fontsize(), 2) for a in hosts if a.xaxis.label.get_text()}
    assert len(sizes) == 1, f"axis labels at different sizes: {sizes}"
    for ax in fig.axes:
        for t in ax.texts:
            if t.get_gid() == LEGEND_SUMMARY_GID and t.get_visible():
                bb = t.get_window_extent()
                for host in fig.axes:
                    xy, r = _ink_samples_px(host)
                    assert _ink_touches((bb.x0, bb.y0, bb.x1, bb.y1), xy, r, 0.0) == 0, \
                        "'n series' sits on the data"
    plt.close(fig)


@pytest.mark.parametrize("fname", ["magnetization_vsm_multifield.dat", "magnetization_vsm.dat"])
@pytest.mark.parametrize("font_pt", [9.0, 14.0])
@pytest.mark.parametrize("width", [240, 298, 337])
def test_twin_card_second_axis_is_always_identified(fname, font_pt, width):
    """A card may drop the right-hand y label to keep the axes; the red axis must then still
    say what it is (a short coloured identifier), not be known by tick colour alone."""
    from matplotlib.colors import to_rgba
    fig = render_kind([_result(fname)], "vsm_chi_t", PlotSpec(),
                      GlobalStyle(font_pt=font_pt, dpi=100))
    _card(fig, width, 280)
    fw, fh = fig.canvas.get_width_height()
    host, twin = fig.axes[0], fig.axes[1]
    if twin.yaxis.label.get_visible():
        plt.close(fig)
        return
    ids = [t for a in fig.axes for t in a.texts if t.get_visible() and t.get_text().strip()
           and to_rgba(t.get_color()) == to_rgba(twin.yaxis.label.get_color())]
    assert ids, "right axis has neither its label nor an identifier"
    bb = ids[0].get_window_extent()
    ab = host.get_window_extent()
    assert bb.x0 >= 0 and bb.x1 <= fw and bb.y0 >= 0 and bb.y1 <= fh, "identifier cut"
    assert bb.y0 >= ab.y1 - 0.5, "identifier must sit above the plot, off the data and ticks"
    for a in fig.axes:
        for tl in a.get_yticklabels() + a.get_xticklabels():
            if tl.get_visible() and tl.get_text():
                assert not bb.overlaps(tl.get_window_extent()), "identifier on a tick label"
    assert "1/χ" in ids[0].get_text()
    plt.close(fig)
