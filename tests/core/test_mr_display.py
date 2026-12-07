"""R13: MR loop display modes (PlotSpec.mr_display), owner's default chosen 2026-11-21.

None = auto: "mirrored" where a loop's even part was separated (and mr_parts is the default),
otherwise exactly the pre-R13 figure ("measured" asks for that figure explicitly).
"mirrored": the even part at the fields where the time-reversal pair is genuine (down(+B) with
return(-B)), drawn at +B and mirrored to -B, with a caption below the figure saying so;
"half": the same points on B >= 0 only, no caption; "both_pairs": a closed loop's even part as
measured on both signs (both pairs exist), else mirrored with the caption and a flag;
"lines_even": raw branches as thin lines with even-part symbols on top; "stacked": two panels
sharing B, even MR on top and the odd part below. Display only. Synthetic data only.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.catalog import get_kind, mirror_half, select_series
from cryosweep_core.plotting.render import _plotted_data_lines, render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.plotting.sizing import panel_boxes_mm
from cryosweep_core.registry import build_default_registry

FIXT = pathlib.Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="module")
def fm():
    # both bridges (the ferromagnet with pickup is otherwise routed out as a Hall channel)
    cfg = RunConfig.load(resistivity={"exclude_hall_channel": False})
    return analyze_file(load_dat(FIXT / "rho_mr_fm_synth.dat"), cfg, build_default_registry())


def _even(res):
    return select_series(get_kind("resistivity_mr_pct").series(res), PlotSpec(mr_parts="even"))


def test_default_field_is_none():
    assert PlotSpec().mr_display is None


def test_mirror_half():
    mx, my = mirror_half(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 4.0]))
    assert mx.tolist() == [-2.0, -1.0, 0.0, 1.0, 2.0]
    assert my.tolist() == [4.0, 1.0, 0.0, 1.0, 4.0]
    mx, my = mirror_half(np.array([1.0, 2.0]), np.array([1.0, 4.0]))
    assert mx.tolist() == [-2.0, -1.0, 1.0, 2.0]


def _caption(fig):
    """The figure caption when it carries the mirroring clause (T1: the mirror caption and
    the note above the frame are one caption below the figure since stage C)."""
    from cryosweep_core.plotting.render import _CAP_MIRROR, figure_caption
    c = figure_caption(fig)
    cl = getattr(fig, "_cryosweep_caption_clauses", None) or []
    return c if c is not None and any(o == _CAP_MIRROR for o, _v, _m in cl) else None


def test_paired_mask_marks_the_genuine_side(fm):
    for s in _even(fm):
        x, ok = np.asarray(s.x), np.asarray(s.paired, bool)
        # virgin / down / return-to-0: down(+B) pairs return(-B); down(-B) pairs the virgin
        assert ok[x > 100].all() and not ok[x < -100].any()


@pytest.mark.parametrize("mode", [None, "mirrored"])
def test_mirrored_is_the_default_and_uses_only_genuine_pairs(fm, mode):
    fig = render_kind(fm, "resistivity_mr_pct", PlotSpec(mr_display=mode))
    lines = _plotted_data_lines(fig.axes[0])
    ev = _even(fm)
    assert len(lines) == len(ev)
    for s, ln in zip(ev, lines):
        x, y = np.asarray(ln.get_xdata()), np.asarray(ln.get_ydata())
        o = np.argsort(x)
        assert np.allclose(x[o], -x[o][::-1]) and np.allclose(y[o], y[o][::-1])
        sx, sy = np.asarray(s.x), np.asarray(s.y)
        for b in (1e4, 3e4):                       # +B points are the measured even part
            assert y[np.argmin(np.abs(x - b))] == pytest.approx(sy[np.argmin(np.abs(sx - b))])
    cap = _caption(fig)
    assert cap is not None and "mirrored" in cap.get_text()


def test_caption_is_below_the_axes_and_never_dropped(tmp_path):
    from tests.core.test_resistivity_mr_common_field import LOOPS, _analyze, write_loops
    res = _analyze(write_loops(tmp_path / "cap_synth.dat", LOOPS))
    for w in (90.0, 45.0, 30.0):
        fig = render_kind(res, "resistivity_mr_pct", PlotSpec(),
                          GlobalStyle(width_mm=w, height_mm=w * 0.75))
        fig.canvas.draw()
        cap = _caption(fig)
        assert cap.get_text(), w                   # some variant always drawn
        rend = fig.canvas.get_renderer()
        cb = cap.get_window_extent(rend)
        ax = fig.axes[0]
        assert cb.y1 <= ax.get_tightbbox(rend).y0 + 1.0     # below the axes and its labels
        pos0, txt0 = ax.get_position().bounds, cap.get_text()
        fig.canvas.draw()
        assert np.allclose(ax.get_position().bounds, pos0, atol=1e-6)    # idempotent
        assert cap.get_text() == txt0


def test_caption_with_paper_1col(fm):
    fig = render_kind(fm, "resistivity_mr_pct", PlotSpec(), GlobalStyle(size_preset="paper-1col"))
    fig.canvas.draw()
    assert _caption(fig).get_text()
    (w, h), = panel_boxes_mm(fig)
    assert h == pytest.approx(50.0, rel=0.03)


def test_unseparated_default_is_exactly_the_measured_figure(tmp_path):
    import io
    from tests.core.test_resistivity_mr_common_field import LOOPS, _analyze, write_loops
    res = _analyze(write_loops(tmp_path / "off_synth.dat", LOOPS), mr_symmetrization=False)

    def png(spec):
        buf = io.BytesIO()
        render_kind(res, "resistivity_mr_pct", spec).savefig(buf, format="png")
        return buf.getvalue()
    assert png(PlotSpec()) == png(PlotSpec(mr_display="measured"))


def test_explicit_parts_keep_the_measured_figure(fm):
    for parts in ("raw", "both", "odd"):
        fig = render_kind(fm, "resistivity_mr_pct", PlotSpec(mr_parts=parts))
        assert _caption(fig) is None


def test_half_draws_b_ge_0_without_caption(fm):
    fig = render_kind(fm, "resistivity_mr_pct", PlotSpec(mr_display="half"))
    for ln in _plotted_data_lines(fig.axes[0]):
        assert np.all(np.asarray(ln.get_xdata()) >= 0)
    assert _caption(fig) is None


def test_both_pairs_on_a_closed_loop_draws_the_measured_even_part():
    cfg = RunConfig.load(resistivity={"exclude_hall_channel": False})
    res = analyze_file(load_dat(FIXT / "rho_mr_novirgin_synth.dat"), cfg,
                       build_default_registry())
    ev = _even(res)
    assert ev and all(all(s.paired) for s in ev)    # +Bmax -> -Bmax -> +Bmax: both pairs
    fig = render_kind(res, "resistivity_mr_pct", PlotSpec(mr_display="both_pairs"))
    for s, ln in zip(ev, _plotted_data_lines(fig.axes[0])):
        assert np.allclose(np.sort(ln.get_xdata()), np.sort(s.x))
        assert np.allclose(np.asarray(ln.get_ydata())[np.argsort(ln.get_xdata())],
                           np.asarray(s.y)[np.argsort(s.x)])
    assert _caption(fig) is None
    # not mirrored (both pairs exist); its spike pairs carry the switch flag
    # (test_both_pairs_switch_flag.py), nothing else
    assert set(getattr(fig, "_cryosweep_mr_flags", [])) == {"both_pairs_interp_across_switch"}


def test_both_pairs_with_one_pair_falls_back_to_mirrored_with_a_flag(fm):
    import warnings
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fig = render_kind(fm, "resistivity_mr_pct", PlotSpec(mr_display="both_pairs"))
    assert _caption(fig) is not None
    assert "both_pairs_one_pair_mirrored" in fig._cryosweep_mr_flags
    assert any("MR display:" in str(w.message) for w in rec)


def test_lines_even_draws_raw_lines_under_even_symbols(fm):
    fig = render_kind(fm, "resistivity_mr_pct", PlotSpec(mr_display="lines_even"))
    lines = _plotted_data_lines(fig.axes[0])
    raw = [ln for ln in lines if ln.get_marker() in ("None", "", " ", None)]
    sym = [ln for ln in lines if ln not in raw]
    n = len(_even(fm))
    assert len(raw) == n and len(sym) == n
    assert all(ln.get_linestyle() in ("None", "none", "") for ln in sym)
    assert all(ln.get_linewidth() < 1.0 for ln in raw)
    assert all(ln.get_zorder() > max(r.get_zorder() for r in raw) for ln in sym)
    assert {str(ln.get_color()) for ln in raw} == {str(ln.get_color()) for ln in sym}
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert len(labels) == n                             # the raw lines carry no legend entry


def test_stacked_has_even_on_top_odd_below_sharing_b(fm):
    fig = render_kind(fm, "resistivity_mr_pct", PlotSpec(mr_display="stacked"))
    top, bot = [a for a in fig.axes if a.get_label() not in ("inset", "<colorbar>")][:2]
    assert top.get_position().y0 > bot.get_position().y0
    assert top.get_shared_x_axes().joined(top, bot)
    assert "MR" in top.get_ylabel() and "odd" in bot.get_ylabel()
    assert bot.get_xlabel() and not top.get_xlabel()
    odd = select_series(get_kind("resistivity_mr_pct").series(fm), PlotSpec(mr_parts="odd"))
    assert len(_plotted_data_lines(bot)) == len(odd)


def test_stacked_paper_1col_is_a_2x1_grid_of_equal_panels(fm):
    fig = render_kind(fm, "resistivity_mr_pct", PlotSpec(mr_display="stacked"),
                      GlobalStyle(size_preset="paper-1col"))
    boxes = panel_boxes_mm(fig)
    assert len(boxes) == 2
    (w1, h1), (w2, h2) = boxes
    assert w1 == pytest.approx(w2, rel=0.01)            # one column, panels aligned
    for h in (h1, h2):
        assert h == pytest.approx(50.0, rel=0.03)
    # the column cap holds: a panel is narrowed (with a note) rather than the canvas widened
    assert fig._cryosweep_canvas_mm[0] <= 85.0 + 0.1
    assert w1 == pytest.approx(66.0, rel=0.03) or fig._cryosweep_size_notes


@pytest.mark.parametrize("mode", ["mirrored", "lines_even", "stacked"])
def test_modes_with_field_grid(fm, mode):
    fig = render_kind(fm, "resistivity_mr_pct",
                      PlotSpec(mr_display=mode, field_grid=[[5.0, 0.5]]))
    for ax in fig.axes:
        for ln in _plotted_data_lines(ax):
            x = np.asarray(ln.get_xdata()) / 1e4
            # inside a 0.5 T bin, at the mean measured |B| (+-B symmetric per bin)
            assert np.all(np.abs(x - 0.5 * np.round(x / 0.5)) <= 0.25 + 1e-9)


def test_unseparated_loops_fall_back_to_raw(tmp_path):
    from tests.core.test_resistivity_mr_common_field import LOOPS, _analyze, write_loops
    res = _analyze(write_loops(tmp_path / "off_synth.dat", LOOPS), mr_symmetrization=False)
    for mode in ("mirrored", "lines_even", "stacked"):
        fig = render_kind(res, "resistivity_mr_pct", PlotSpec(mr_display=mode))
        assert _plotted_data_lines(fig.axes[0])


def test_cli_mr_display(tmp_path):
    import json
    import subprocess
    import sys
    root = pathlib.Path(__file__).resolve().parents[2]
    out = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot",
                          str(FIXT / "rho_mr_fm_synth.dat"), "--plot-kind", "resistivity_mr_pct",
                          "--mr-display", "stacked", "--out", str(tmp_path / "f")],
                         cwd=root, capture_output=True, text=True, encoding="utf-8")
    env = json.loads(out.stdout)
    assert env["data"]["plot"], out.stderr
