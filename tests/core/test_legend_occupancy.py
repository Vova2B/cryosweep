"""Legend auto-placement from data occupancy + explicit manual positions.

KNOWN-ISSUES 4/5/11/12. The chooser scores the nine matplotlib inside positions against the
figure's actual ink — plotted points, text annotations, insets — and relocates outside only
when nothing inside is clear. Explicit positions pass through verbatim.

The counting assertions here are necessary but NOT sufficient — the visual gate (rendering
the reproducers at two font sizes and looking) is part of this change's verification.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from cryosweep_core.plotting.render import (_occupancy_legend_loc, _draw_legend, render_kind)
from cryosweep_core.plotting.spec import PlotSpec, GlobalStyle
from cryosweep_core.io.loader import load_dat
from cryosweep_core.config import RunConfig
from cryosweep_core.registry import build_default_registry
from cryosweep_core.analyzers.dispatch import analyze_file

import pathlib
EXAMPLES = pathlib.Path(__file__).resolve().parents[2] / "examples"

_REG = build_default_registry()
_RESULTS = {}


def _result(fname):
    if fname not in _RESULTS:
        _RESULTS[fname] = analyze_file(load_dat(str(EXAMPLES / fname)), RunConfig.load(), _REG)
    return _RESULTS[fname]


def _fig_with_bottom_data():
    """Data hugging the bottom edge: every upper position is clear."""
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    x = np.linspace(0, 1, 300)
    ax.plot(x, 0.02 + 0.02 * np.sin(20 * x), label="curve")
    ax.set_ylim(0, 1); ax.set_xlim(0, 1)
    fig.canvas.draw()
    return fig, ax


def _prop():
    return {"size": 8}


# ---------------- the chooser ----------------

def test_chooser_picks_clear_corner():
    fig, ax = _fig_with_bottom_data()
    loc, clear = _occupancy_legend_loc(ax, None, _prop(), GlobalStyle())
    assert clear is True
    assert loc == "upper right"                    # first clear candidate in preference order
    plt.close(fig)


def test_chooser_sees_text_artists():
    fig, ax = _fig_with_bottom_data()
    ax.text(0.98, 0.98, "a big annotation\nthree lines\nof text", transform=ax.transAxes,
            ha="right", va="top")
    fig.canvas.draw()
    loc, clear = _occupancy_legend_loc(ax, None, _prop(), GlobalStyle())
    assert clear is True
    assert loc != "upper right"                    # occupied by text now
    plt.close(fig)


def test_chooser_sees_inset_axes():
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    fig, ax = _fig_with_bottom_data()
    iax = inset_axes(ax, width="45%", height="45%", loc="upper right")
    iax.set_label("inset")
    fig.canvas.draw()
    loc, clear = _occupancy_legend_loc(ax, None, _prop(), GlobalStyle())
    assert clear is True
    assert loc != "upper right"
    plt.close(fig)


def test_chooser_ignores_twin_axes_as_obstacle():
    # a twin axis shares the host frame; it must not veto every candidate
    fig, ax = _fig_with_bottom_data()
    tax = ax.twinx()
    tax.plot([0, 1], [0.01, 0.02])
    fig.canvas.draw()
    loc, clear = _occupancy_legend_loc(ax, None, _prop(), GlobalStyle())
    assert clear is True
    plt.close(fig)


def test_chooser_declines_when_everything_covered():
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    xx, yy = np.meshgrid(np.linspace(0, 1, 40), np.linspace(0, 1, 40))
    ax.plot(xx.ravel(), yy.ravel(), ls="none", marker=".", label="grid")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.canvas.draw()
    _, clear = _occupancy_legend_loc(ax, None, _prop(), GlobalStyle())
    assert clear is False                          # caller relocates outside
    plt.close(fig)


def test_font_size_changes_the_decision_at_render_time():
    """The owner's screen-size point: the same data can hold a small legend but not a big
    one. Placement is a render-time decision — the font is a style input to the render."""
    fig, ax = _fig_with_bottom_data()
    _, clear_small = _occupancy_legend_loc(ax, None, {"size": 7}, GlobalStyle())
    _, clear_huge = _occupancy_legend_loc(ax, None, {"size": 80}, GlobalStyle())
    assert clear_small is True
    assert clear_huge is False                     # a canvas-sized legend fits nowhere inside
    plt.close(fig)


# ---------------- explicit manual positions ----------------

@pytest.mark.parametrize("loc", ["upper left", "lower center", "center right", "center"])
def test_explicit_position_passes_through_verbatim(loc):
    fig, ax = _fig_with_bottom_data()
    _draw_legend(ax, _prop(), GlobalStyle(), PlotSpec(legend_loc=loc))
    leg = ax.get_legend()
    assert leg is not None
    import matplotlib.legend as mlegend
    assert leg._get_loc() == mlegend.Legend.codes[loc]
    plt.close(fig)


def test_spec_accepts_nine_positions_and_rejects_junk():
    PlotSpec(legend_loc="upper left")
    GlobalStyle(legend_loc="lower center")
    with pytest.raises(Exception):
        PlotSpec(legend_loc="somewhere nice")


# ---------------- the KNOWN-ISSUES reproducers ----------------

def _legend_data_cover_frac(fig, ax):
    """Fraction of the figure's plotted points under the legend bbox (host-frac)."""
    from cryosweep_core.plotting.render import _axes_points_in_host_frac
    leg = ax.get_legend()
    if leg is None:
        return 0.0
    fig.canvas.draw()
    bb = leg.get_window_extent()
    inv = ax.transAxes.inverted()
    (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
    pts = _axes_points_in_host_frac(ax)
    if not len(pts):
        return 0.0
    inside = ((pts[:, 0] >= min(x0, x1)) & (pts[:, 0] <= max(x0, x1)) &
              (pts[:, 1] >= min(y0, y1)) & (pts[:, 1] <= max(y0, y1))).sum()
    return inside / len(pts)


@pytest.mark.parametrize("font_pt", [9.0, 14.0])
def test_item4_inverse_chi_legend_not_on_the_data(font_pt):
    res = _result("magnetization_vsm_multifield.dat")
    fig = render_kind([res], "inverse_chi", PlotSpec(), GlobalStyle(font_pt=font_pt))
    ax = fig.axes[0]
    assert _legend_data_cover_frac(fig, ax) <= 0.02
    plt.close(fig)


@pytest.mark.parametrize("font_pt", [9.0, 14.0])
def test_item4_cw_annotation_fits_inside_the_panel(font_pt):
    """The per-fit CW blocks wrap rather than run past the right spine: a box wider than the
    panel overprints the outside legend and is clipped at the canvas edge."""
    from cryosweep_core.plotting.render import ANNOTATION_GID
    res = _result("magnetization_vsm_multifield.dat")
    fig = render_kind([res], "inverse_chi", PlotSpec(), GlobalStyle(font_pt=font_pt))
    ax = fig.axes[0]
    fig.canvas.draw()
    ann = [t for t in ax.texts if t.get_gid() == ANNOTATION_GID]
    assert ann
    bb = ann[0].get_window_extent()
    ab = ax.get_window_extent()
    fw, fh = fig.canvas.get_width_height()
    if bb.y1 <= ab.y0 + 1:
        # O7F, deliberate: at 14 pt the 4-line modified-CW block has no free corner in a
        # 90x70 mm export, so it is placed BELOW the x-axis label -- whole on the canvas, and
        # never on the axis label or the tick labels
        assert bb.x0 >= 0 and bb.x1 <= fw and bb.y0 >= 0 and bb.y1 <= fh
        assert not bb.overlaps(ax.xaxis.label.get_window_extent())
        tb = ax.xaxis.get_tightbbox()
        assert bb.y1 <= tb.y0 + 1, "below block overlaps the x-axis decorations"
    else:
        assert bb.x0 >= ab.x0 - 1 and bb.x1 <= ab.x1 + 1
    plt.close(fig)


def test_dodge_moves_an_outside_legend_into_the_axes_corner():
    """The legend dodge picks an AXES lower corner; an outside-anchored legend must be
    re-anchored to the axes, or 'lower right' is taken relative to the outside anchor point."""
    from cryosweep_core.plotting.render import _install_legend_dodge
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.plot([0, 1], [0.9, 0.95], label="a"); ax.plot([0, 1], [0.92, 0.97], label="b")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ann = ax.text(0.02, 0.6, "W" * 80, transform=ax.transAxes, va="top")
    leg = ax.legend(loc="center left", bbox_to_anchor=(0.6, 0.5))   # overprints the text
    _install_legend_dodge(fig, ax, ann)
    fig.canvas.draw(); fig.canvas.draw()
    bb = leg.get_window_extent(); ab = ax.get_window_extent()
    assert getattr(leg, "_cryosweep_dodged", False)
    assert bb.y0 >= ab.y0 - 1 and bb.y1 <= ab.y0 + 0.5 * ab.height   # in a LOWER corner
    plt.close(fig)


def test_item5_tto_small_legend_stays_inside_when_room_exists():
    # thermal_transport.dat: two entries, upper-right quadrant empty -> inside, no canvas grow
    res = _result("thermal_transport.dat")
    fig = render_kind([res], "tto_kappa_t", PlotSpec(), GlobalStyle())
    assert not getattr(fig, "_cryosweep_legend_grown", False)
    assert fig.axes[0].get_legend() is not None
    plt.close(fig)


def test_item5_explicit_outside_still_relocates():
    res = _result("thermal_transport.dat")
    fig = render_kind([res], "tto_kappa_t", PlotSpec(legend_loc="outside"), GlobalStyle())
    fig.canvas.draw()
    leg, ax = fig.axes[0].get_legend(), fig.axes[0]
    # relocated off the plot (right of it, or below it when its labels do not fit the
    # right-hand budget), on the canvas, and the canvas did not grow
    lb, ab = leg.get_window_extent(), ax.get_window_extent()
    assert lb.x0 >= ab.x1 - 1 or lb.y1 <= ab.y0 + 1
    assert lb.x0 >= -1 and lb.y0 >= -1 and lb.x1 <= fig.bbox.x1 + 1
    assert tuple(fig.get_size_inches()) == pytest.approx((90 / 25.4, 70 / 25.4))
    plt.close(fig)


@pytest.mark.parametrize("font_pt", [9.0, 14.0])
def test_item11_hc_legend_clear_of_dp_text_and_inset(font_pt):
    res = _result("heat_capacity.dat")
    fig = render_kind([res], "hc_full_cp_t", PlotSpec(), GlobalStyle(font_pt=font_pt))
    ax = fig.axes[0]
    leg = ax.get_legend()
    assert leg is not None
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    lb = leg.get_window_extent(rend)
    for t in ax.texts:                             # the Dulong-Petit label
        assert not lb.overlaps(t.get_window_extent(rend)), t.get_text()
    for a in fig.axes:
        if a.get_label() == "inset":
            assert not lb.overlaps(a.get_window_extent(rend))
    plt.close(fig)


def test_item12_unresolved_magnetic_entropy_absent_from_figure_and_legend():
    res = _result("heat_capacity.dat")               # magnetic entropy NOT meaningfully resolved
    fig = render_kind([res], "hc_entropy_vs_t", PlotSpec(), GlobalStyle())
    ax = fig.axes[0]
    labels = [ln.get_label() for ln in ax.get_lines()]
    assert "S magnetic" not in labels               # no invisible flat-zero curve
    leg = ax.get_legend()
    if leg is not None:
        assert all(t.get_text() != "S magnetic" for t in leg.get_texts())
    plt.close(fig)


# ---------------- sparse series: segments, marker extent, error bars ----------------
# The chooser used to count only line vertices: a legend could sit on the segment joining two
# markers, or on a marker's rim, while "covering 0 points", and the >=3-point floor switched
# the overlap test off for sparse data altogether. Ink here = every drawn segment, every
# marker disc (radius from markersize) and every error bar (a LineCollection).

def _ink_gap_px(fig, leg):
    """Smallest display-pixel distance from the legend frame to any data ink: line segments
    (sampled), marker discs (centre distance minus radius) and LineCollection segments.
    Negative or zero = the legend touches/overlaps data."""
    from matplotlib.collections import LineCollection
    fig.canvas.draw()
    bb = leg.get_window_extent(fig.canvas.get_renderer())

    def gap(p, r=0.0):
        dx = np.maximum(np.maximum(bb.x0 - p[:, 0], p[:, 0] - bb.x1), 0)
        dy = np.maximum(np.maximum(bb.y0 - p[:, 1], p[:, 1] - bb.y1), 0)
        return float(np.hypot(dx, dy).min()) - r

    def sampled(p):
        if len(p) < 2:
            return p
        return np.vstack([np.linspace(p[i], p[i + 1], 80) for i in range(len(p) - 1)])

    out = np.inf
    for a in fig.axes:
        for ln in a.get_lines():
            xy = np.asarray(ln.get_xydata(), float)
            xy = xy[np.isfinite(xy).all(axis=1)]
            if not len(xy):
                continue
            p = a.transData.transform(xy)
            if ln.get_linestyle() not in ("None", "", " "):
                out = min(out, gap(sampled(p)))
            if ln.get_marker() not in (None, "None", "", " "):
                out = min(out, gap(p, ln.get_markersize() * fig.dpi / 72.0 / 2.0))
        for c in a.collections:
            if isinstance(c, LineCollection):
                for seg in c.get_segments():
                    seg = np.asarray(seg, float)
                    if len(seg):
                        out = min(out, gap(sampled(a.transData.transform(seg))))
    return out


def _sparse_fig(series):
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    for i, (x, y) in enumerate(series):
        ax.plot(x, y, "o-", ms=7, mfc="none", label=f"series {i}")
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(0, 1)
    fig.canvas.draw()
    return fig, ax


@pytest.mark.parametrize("series", [
    # 2 points per series: horizontal segments along the top and bottom, vertices at the
    # x edges -- every corner and edge-centre lies on a segment but holds no vertex.
    [((0.0, 1.0), (0.9, 0.9)), ((0.0, 1.0), (0.1, 0.1))],
    # 3 points: a shallow V in the upper half -- the upper corners are crossed by segments.
    [((0.0, 0.5, 1.0), (0.95, 0.6, 0.95))],
], ids=["2-point", "3-point"])
def test_sparse_legend_clear_of_segments_and_markers(series):
    fig, ax = _sparse_fig(series)
    _draw_legend(ax, _prop(), GlobalStyle(), PlotSpec())
    leg = ax.get_legend()
    assert leg is not None
    assert _ink_gap_px(fig, leg) > 2.0
    # room exists inside: the fix must not exile the legend
    assert leg._loc in range(1, 11)
    plt.close(fig)


@pytest.mark.parametrize("temps", [(150.0, 200.0), (100.0, 150.0, 200.0)], ids=["2T", "3T"])
def test_hall_ahe_t_legend_clear_of_markers_and_error_bars(tmp_path, temps):
    import tests.core.fixtures.make_hall_ahe as mk
    from cryosweep_core.analyzers.hall import HallAnalyzer
    p = tmp_path / "ahe.dat"
    mk.write_hall_ahe(p, temps=temps, protocol="loop")
    res = HallAnalyzer().analyze(load_dat(str(p)), RunConfig(hall={
        "hall_channel": 1, "thickness_mm": mk.THICK_M * 1e3, "ahe_branch": True}))
    fig = render_kind(res, "hall_ahe_t")
    leg = fig.axes[0].get_legend()
    assert leg is not None
    assert _ink_gap_px(fig, leg) > 2.0
    plt.close(fig)


def test_hall_ahe_t_top_markers_clear_of_frame_and_legend_inside_canvas(tmp_path):
    """3 temperatures: the near-error-free top series sat on the top spine, and the legend is
    relocated outside-right -- its text must stay on the saved canvas."""
    import tests.core.fixtures.make_hall_ahe as mk
    from cryosweep_core.analyzers.hall import HallAnalyzer
    p = tmp_path / "ahe.dat"
    mk.write_hall_ahe(p, temps=(100.0, 150.0, 200.0), protocol="loop")
    res = HallAnalyzer().analyze(load_dat(str(p)), RunConfig(hall={
        "hall_channel": 1, "thickness_mm": mk.THICK_M * 1e3, "ahe_branch": True}))
    fig = render_kind(res, "hall_ahe_t")
    fig.canvas.draw()
    ax = fig.axes[0]
    top = ax.get_window_extent().y1
    clear_px = 3.0 * fig.dpi / 72.0
    for ln in ax.lines:
        if ln.get_marker() == "o":
            y = ax.transData.transform(np.column_stack([ln.get_xdata(), ln.get_ydata()]))[:, 1]
            r = ln.get_markersize() * fig.dpi / 72.0 / 2.0
            assert (y + r).max() <= top - max(clear_px, r)   # a glyph radius of air
    W, _H = fig.canvas.get_width_height()
    rend = fig.canvas.get_renderer()
    for t in ax.get_legend().get_texts():
        assert t.get_window_extent(rend).x1 <= W
    plt.close(fig)

