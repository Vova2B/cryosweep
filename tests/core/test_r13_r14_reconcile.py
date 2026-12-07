"""R13/R14 reconciled with R9 rounds 5-6 (merge of the figure-requests branch, 2026-11-21). Synthetic only.

1. Every R13 display mode follows the round-6 rule: a loop without an even part is left out
   and named by the note (mr_raw_fallback draws it hollow + dashed, "raw, no even part"); the
   mirrored caption (below the figure) and the note (above it) never collide.
2. MR(T) at fixed fields and the Kohler plot use the analyzer's time-reversal-pair scalar
   (resistivity._mr_even_at): never the virgin curve.
3. A mirror reading interpolated across a HOLE in the opposite branch (bracket wider than 1.5
   of that branch's local steps: the down(0) rule) is not a genuine pair ("return_gap"). The
   both_pairs spike near +-Hc on the closed-loop fixture is NOT that: its return is uniformly
   0.625 T (vs 0.25 T down), and the linear interpolation between return readings 0 and
   +0.625 T cuts through the switching at +Hc -- real pairing at a coarse grid, kept.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.catalog import (get_kind, series_mr_at_fields,
                                             series_resistivity_kohler)
from cryosweep_core.plotting.render import _plotted_data_lines, render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry
from tests.core.test_mr_figure_r6 import LOOPS as R6_LOOPS, _analyze as r6_analyze, \
    write_two_bridge

FIXT = pathlib.Path(__file__).resolve().parent / "fixtures"
MODES = ["mirrored", "half", "both_pairs", "lines_even", "stacked"]


@pytest.fixture(scope="module")
def two(tmp_path_factory):
    p = write_two_bridge(tmp_path_factory.mktemp("rc") / "mr_two_bridge_synth.dat", R6_LOOPS)
    return r6_analyze(p)


def _fix(name):
    cfg = RunConfig.load(resistivity={"exclude_hall_channel": False})
    return analyze_file(load_dat(FIXT / name), cfg, build_default_registry())


def _note(fig):
    return __import__('cryosweep_core.plotting.render', fromlist=['figure_caption']).figure_caption(fig)  # T1: the MR note is the caption below the figure


def _legend_labels(fig):
    out = []
    for a in fig.axes:
        lg = a.get_legend()
        if lg is not None:
            out += [t.get_text() for t in lg.get_texts()]
    return out


# ---------------------------------------------------------------- 1. round-6 rule
@pytest.mark.parametrize("mode", MODES + [None])
def test_every_mode_leaves_out_loops_without_even_part_and_names_them(two, mode):
    fig = render_kind(two, "resistivity_mr_pct", PlotSpec(mr_display=mode))
    labels = _legend_labels(fig)
    assert labels and not any("2.0 K" in t for t in labels), labels
    lines = [ln for a in fig.axes for ln in _plotted_data_lines(a)]
    assert not any("2.0 K" in ln.get_label() for ln in lines)
    v = _note(fig)._variants
    assert all("no even part" in x for x in v), v


@pytest.mark.parametrize("mode", MODES)
def test_raw_fallback_draws_them_distinctly_in_every_mode(two, mode):
    fig = render_kind(two, "resistivity_mr_pct", PlotSpec(mr_display=mode,
                                                          mr_raw_fallback=True))
    labels = _legend_labels(fig)
    fb = [t for t in labels if t.startswith("raw, no even part")]
    assert fb, labels
    lines = [ln for a in fig.axes for ln in _plotted_data_lines(a)
             if ln.get_label().startswith("raw, no even part")]
    assert lines and all(ln.get_linestyle() == "--" and ln.get_markerfacecolor() == "none"
                         for ln in lines)


def _no_overlap(fig):
    """T1 (stage C): the note and the mirror caption are ONE caption below the figure: it is
    drawn, on the canvas, under every axes and its labels, and keeps the mode clause."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    cap = _note(fig)
    assert cap is not None and cap is fig._supxlabel and cap.get_text()
    assert cap.get_text().split(" · ")[0] in cap._variants[-1]       # the mode clause
    e = cap._raw_extent(rend)
    fb = fig.bbox
    assert e.y0 >= fb.y0 - 1 and e.y1 <= fb.y1 + 1
    for a in fig.axes:
        if a.get_visible() and a.get_label() != "<colorbar>":
            assert e.y1 <= a.get_tightbbox(rend).y0 + 1.0


@pytest.mark.parametrize("width_px", [240, 337])
def test_caption_and_note_coexist_on_gui_cards(two, width_px):
    fig = render_kind(two, "resistivity_mr_pct", PlotSpec(), GlobalStyle(dpi=100))
    fig.canvas.draw()
    fig.set_size_inches(width_px / fig.dpi, 280 / fig.dpi)
    boxes = []
    for _ in range(3):
        fig.canvas.draw()
        boxes.append(tuple(round(v, 1) for v in fig.axes[0].get_window_extent().bounds))
    assert boxes[0] == boxes[1] == boxes[2], boxes
    _no_overlap(fig)
    assert "no even part" in _note(fig).get_text()


@pytest.mark.parametrize("preset", ["paper-1col", "report", "slide"])
def test_caption_and_note_coexist_with_presets(two, preset):
    fig = render_kind(two, "resistivity_mr_pct", PlotSpec(), GlobalStyle(size_preset=preset))
    _no_overlap(fig)


@pytest.mark.parametrize("w_mm", [40.0, 60.0, 90.0])
def test_caption_and_note_coexist_at_canvas_sizes(two, w_mm):
    fig = render_kind(two, "resistivity_mr_pct", PlotSpec(),
                      GlobalStyle(width_mm=w_mm, height_mm=0.75 * w_mm))
    _no_overlap(fig)


@pytest.mark.parametrize("style", [GlobalStyle(size_preset="paper-1col"),
                                   GlobalStyle(dpi=100, width_mm=60, height_mm=45)])
def test_caption_never_prints_over_the_legend_summary(two, style):
    # with mr_raw_fallback the paper-1col legend collapses to "6 series (no legend; see
    # CSV)" outside the axes, bottom right -- where the centred caption used to print
    from cryosweep_core.plotting.render import LEGEND_SUMMARY_GID
    fig = render_kind(two, "resistivity_mr_pct", PlotSpec(mr_raw_fallback=True), style)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    cap = fig._supxlabel._raw_extent(rend)                     # as drawn
    assert fig._supxlabel.get_text()
    for a in fig.axes:
        for t in a.texts:
            if t.get_gid() == LEGEND_SUMMARY_GID and t.get_visible() and t.get_text():
                assert not cap.overlaps(t.get_window_extent(rend))
    txt = fig._supxlabel.get_text()
    fig.canvas.draw()
    assert fig._supxlabel.get_text() == txt                   # idempotent


def test_caption_and_note_coexist_with_a_title(two):
    fig = render_kind(two, "resistivity_mr_pct", PlotSpec(title="MR"))
    _no_overlap(fig)


# ---------------------------------------------------------------- 2. pair-only scalars
def _curves(res):
    return [c for b in res.data["bridges"] for c in b["rho_h_curves"]]


@pytest.mark.parametrize("name", ["rho_mr_fm_synth.dat", "rho_mr_novirgin_synth.dat",
                                  "rho_mr_steep_synth.dat"])
def test_mr_at_fixed_field_equals_the_common_field_scalar(name):
    res = _fix(name)
    bc = res.data["mr_common_field_T"]
    (s, *rest) = [s for s in series_mr_at_fields(res, [bc]) if s.key.startswith("b1:")]
    c = next(c for c in res.data["bridges"][0]["rho_h_curves"]
             if c.get("mr_percent_at_common_field") is not None)
    assert c["mr_common_field_T"] == pytest.approx(bc)
    assert s.y[0] == pytest.approx(c["mr_percent_at_common_field"], rel=1e-12)


def test_virgin_curve_never_used_for_fixed_fields_or_kohler():
    res = _fix("rho_mr_fm_synth.dat")
    c = res.data["bridges"][0]["rho_h_curves"][0]
    s = c["symmetrization"]
    F, M = np.asarray(s["field"]), np.asarray(s["mr_percent"])
    src = np.asarray(s["pair_source"])
    assert "virgin" in set(src[F < 0])
    (pt,) = [x for x in series_mr_at_fields(res, [1.25]) if x.key.startswith("b1:")]
    i = int(np.argmin(np.abs(F - 1.25e4)))
    assert src[i] == "return"
    assert pt.y[0] == pytest.approx(M[i], rel=1e-12)          # +B pair only, no +-b average
    k = next(x for x in series_resistivity_kohler(res) if x.key.startswith("b1:"))
    r0 = s["rho_zero_field"]
    j = int(np.argmin(np.abs(np.asarray(k.x) * r0 * 1e6 - 1.25)))
    assert k.y[j] == pytest.approx(M[i], rel=1e-12)
    genuine = set(np.round(np.abs(F[src == "return"]) / 1e4, 6))
    assert set(np.round(np.asarray(k.x) * r0 * 1e6, 6)) <= genuine


# ---------------------------------------------------------------- 3. coarse-gap pairs
def test_closed_loop_spike_is_pairing_at_a_uniformly_coarse_return():
    res = _fix("rho_mr_novirgin_synth.dat")
    c = res.data["bridges"][0]["rho_h_curves"][0]
    s = c["symmetrization"]
    F, M = np.asarray(s["field"]) / 1e4, np.asarray(s["mr_percent"])
    H = np.asarray(c["field"]) / 1e4
    ret = H[np.argmin(H):]                                   # the return, -5 -> +5 T
    assert np.allclose(np.diff(ret), 0.625, atol=1e-3)       # uniformly coarse: no hole
    assert set(s["pair_source"]) == {"return"}
    assert "return_gap_pairs_declined" not in s["flags"]
    # the spike: main -0.5 T pairs return(+0.5 T), interpolated between 0 and +0.625 T across
    # the return's switching at +Hc = 0.3 T; truth is MR_even = -0.5 %
    i = int(np.argmin(np.abs(F + 0.5)))
    assert M[i] > 0.5


def _write_hole(path):
    """FM loop (pickup, even MR = -1 %/T |B|): virgin 0 -> 5, down 5 -> -5, return -5 -> 0,
    all 0.25 T steps, but the return skips -2.5 .. -1.5 T (a 1.5 T hole)."""
    from tests.core.test_resistivity_mr_common_field import _HEADER
    rng = np.random.default_rng(7)

    def g(a, b):
        n = int(round(abs(b - a) / 0.25))
        return np.round(np.linspace(a, b, n + 1), 6)
    ret = g(-5.0, 0.0)
    ret = ret[(ret <= -2.75) | (ret >= -1.25)]
    lines, t = [_HEADER.format(title=path.stem)], 0.0
    for B, br in ((g(0.0, 5.0), "virgin"), (g(5.0, -5.0), "down"), (ret, "up")):
        M = (np.tanh((B + 0.3) / 0.1) if br == "down" else np.tanh((B - 0.3) / 0.1)
             if br == "up" else np.tanh(B / 0.1))
        R = 1.0 - 0.01 * np.abs(B) - 0.04 * M + 1e-6 * rng.standard_normal(B.size)
        for b, r in zip(B, R):
            lines.append(f",{t:.1f},0,{40 + 0.005 * rng.standard_normal():.4f},"
                         f"{b * 1e4:.4f},90.0,{r:.8e},25,{r:.8e}\n")
            t += 60.0
    path.write_text("".join(lines), encoding="utf-8")
    return path


def test_a_hole_in_the_return_declines_those_pairs(tmp_path):
    from tests.core.test_resistivity_mr_common_field import _analyze
    res = _analyze(_write_hole(tmp_path / "hole_synth.dat"))
    s = res.data["bridges"][0]["rho_h_curves"][0]["symmetrization"]
    F, src = np.asarray(s["field"]) / 1e4, np.asarray(s["pair_source"])
    assert set(src[(F > 1.3) & (F < 2.7)]) == {"return_gap"}
    assert set(src[(F >= 0) & ~((F > 1.3) & (F < 2.7))]) == {"return"}
    assert "return_gap_pairs_declined" in s["flags"]
    # never used: MR(T) at 2 T has no genuine pair; Kohler skips the hole
    assert series_mr_at_fields(res, [2.0]) == []
    k = series_resistivity_kohler(res)[0]
    b = np.asarray(k.x) * s["rho_zero_field"] * 1e6
    assert not np.any((b > 1.3) & (b < 2.7))
    fig = render_kind(res, "resistivity_mr_pct", PlotSpec())
    x = np.abs(np.asarray(_plotted_data_lines(fig.axes[0])[0].get_xdata())) / 1e4
    assert not np.any((x > 1.3) & (x < 2.7))


def test_dense_return_keeps_every_pair():
    from tests.core.test_resistivity_mr_common_field import LOOPS, _analyze, write_loops
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        res = _analyze(write_loops(pathlib.Path(d) / "dense_synth.dat", LOOPS))
    for c in _curves(res):
        s = c["symmetrization"]
        F, src = np.asarray(s["field"]), np.asarray(s["pair_source"])
        assert set(src[F >= 0]) == {"return"}
        assert "return_gap_pairs_declined" not in s["flags"]
