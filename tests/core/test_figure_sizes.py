"""Figure request 5 (figure sizes): tick/inset fonts, the vsm_mh panel fixes, size presets and the
panel sizing mode. Synthetic example files only."""
from __future__ import annotations

import functools
import pathlib

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.header import apply_sample_inputs
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"
_MM = 25.4


@functools.lru_cache(maxsize=None)
def _res(name, probe_override=None):
    rt = apply_sample_inputs(load_dat(EX / name), {"molar_mass": 200.0, "mass_mg": 10.0})
    kw = {"probe_override": probe_override, "hall": {"thickness_mm": 0.5, "hall_channel": 1}} if probe_override else {}
    return analyze_file(rt, RunConfig.load(**kw), build_default_registry())


def _tick_labels(ax):
    ax.get_figure().canvas.draw()
    return [t for t in ax.get_xticklabels() + ax.get_yticklabels() if t.get_text()]


def _hosts(fig):
    return [a for a in fig.axes if a.get_label() not in ("inset", "<colorbar>")]


# ------------------------------------------------------------------ step 1: fonts

@pytest.mark.parametrize("kind,name", [("inverse_chi", "magnetization_vsm.dat"),
                                       ("vsm_chi_t", "magnetization_vsm.dat"),
                                       ("vsm_mh", "magnetization_vsm_multifield.dat"),
                                       ("resistivity_rho_t", "resistivity_superconductor.dat")])
def test_tick_labels_take_font_family_and_font_pt(kind, name):
    style = GlobalStyle(font_family="serif", font_pt=11.0)
    fig = render_kind(_res(name), kind, PlotSpec(), style)
    for ax in _hosts(fig):
        labs = _tick_labels(ax)
        assert labs, f"{kind}: no tick labels on {ax}"
        for t in labs:
            assert t.get_fontsize() == pytest.approx(11.0), (kind, t.get_text())
            assert "serif" in [f.lower() for f in t.get_fontfamily()], (kind, t.get_fontfamily())


def test_tick_size_still_wins_over_font_pt():
    fig = render_kind(_res("magnetization_vsm.dat"), "vsm_chi_t", PlotSpec(),
                      GlobalStyle(font_pt=11.0, tick_size=8.0))
    for ax in _hosts(fig):
        assert all(t.get_fontsize() == pytest.approx(8.0) for t in _tick_labels(ax))


_INSET_CASES = [("resistivity_rho_t", "hall_mixed_sweeps.dat"),
                ("tto_kappa_t", "thermal_transport.dat"),
                ("hc_full_cp_t", "heat_capacity.dat")]


@pytest.mark.parametrize("kind,name", _INSET_CASES)
@pytest.mark.parametrize("font,inset_pt,want", [(9.0, None, 7.0), (14.0, None, 12.0),
                                                (9.0, 8.0, 8.0)])
def test_inset_text_size(kind, name, font, inset_pt, want):
    style = GlobalStyle(font_pt=font, inset_font_pt=inset_pt, font_family="serif",
                        width_mm=90.0 * font / 9.0, height_mm=70.0 * font / 9.0)
    fig = render_kind(_res(name), kind, PlotSpec(), style)
    iax = next((a for a in fig.axes if a.get_label() == "inset"), None)
    assert iax is not None
    texts = _tick_labels(iax) + [t for t in (iax.xaxis.label, iax.yaxis.label) if t.get_text()]
    assert texts
    for t in texts:
        assert t.get_fontsize() == pytest.approx(want), (kind, t.get_text())
        assert "serif" in [f.lower() for f in t.get_fontfamily()]


def test_inset_too_small_for_its_text_is_dropped_with_a_note():
    """14 pt on the 90 x 70 mm default: a 12 pt inset does not fit its 42% box -> dropped,
    and the figure says so (never a silently missing inset, never 5 pt text)."""
    fig = render_kind(_res("heat_capacity.dat"), "hc_full_cp_t", PlotSpec(), GlobalStyle(font_pt=14.0))
    assert not [a for a in fig.axes if a.get_label() == "inset"]
    notes = [t for a in fig.axes for t in a.texts if t.get_gid() == "inset_note"]
    assert notes and "too small" in notes[0].get_text() and notes[0].get_fontsize() >= 7.0


def _overlap(bbs):
    bbs = sorted(bbs, key=lambda b: b.x0)
    return any(a.x1 > b.x0 for a, b in zip(bbs, bbs[1:]))


def test_vsm_mh_low_field_ticks_do_not_collide():
    fig = render_kind(_res("magnetization_vsm_multifield.dat"), "vsm_mh", PlotSpec(), GlobalStyle())
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for ax in _hosts(fig):
        lo, hi = sorted(ax.get_xlim())
        bbs = [t.get_window_extent(rend) for t in ax.get_xticklabels()
               if t.get_text() and t.get_visible() and lo <= t.get_position()[0] <= hi]
        assert not _overlap(bbs), [t.get_text() for t in ax.get_xticklabels()]


def test_vsm_mh_legend_markers_not_enlarged():
    fig = render_kind(_res("magnetization_vsm_multifield.dat"), "vsm_mh", PlotSpec(), GlobalStyle())
    legs = [a.get_legend() for a in fig.axes if a.get_legend() is not None]
    assert legs
    drawn = [ln.get_markersize() for a in _hosts(fig) for ln in a.get_lines()
             if ln.get_marker() not in (None, "None", "", " ") and ln.get_gid() != "refline"]
    for leg in legs:
        assert leg.markerscale <= 1.0
        for h in leg.legend_handles:
            if hasattr(h, "get_markersize") and h.get_marker() not in (None, "None", "", " "):
                assert h.get_markersize() <= max(drawn + [5.0])


# ------------------------------------------------------------------ tick-label collisions

FIXT = pathlib.Path(__file__).resolve().parent / "fixtures"


def _axis_collisions(fig, gap_px=0.0):
    """Pairs of adjacent visible major tick labels that overlap, on every data axes."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    hits = []
    for ax in fig.axes:
        if ax.get_label() in ("inset", "<colorbar>") or not ax.get_visible():
            continue
        for axis, i in ((ax.xaxis, 0), (ax.yaxis, 1)):
            labs = [t for t in axis.get_ticklabels() if t.get_text() and t.get_visible()]
            lo, hi = sorted(axis.get_view_interval())
            bbs = [t.get_window_extent(rend) for t in labs if lo <= t.get_position()[i] <= hi]
            key = (lambda b: b.x0) if i == 0 else (lambda b: b.y0)
            bbs.sort(key=key)
            for a, b in zip(bbs, bbs[1:]):
                if (a.x1 + gap_px > b.x0) if i == 0 else (a.y1 + gap_px > b.y0):
                    hits.append((ax.get_label() or "ax", "xy"[i]))
    return hits


def _mr_fm():
    rt = load_dat(FIXT / "rho_mr_fm_synth.dat")
    return analyze_file(rt, RunConfig.load(), build_default_registry())


def test_mr_paper_1col_x_ticks_do_not_collide():
    """Orchestrator repro: paper-1col resistivity_mr_pct with raw+even printed
    "-40000-20000" side by side."""
    fig = render_kind(_mr_fm(), "resistivity_mr_pct", PlotSpec(mr_parts="both"),
                      GlobalStyle(size_preset="paper-1col"))
    assert not _axis_collisions(fig)


@pytest.mark.parametrize("w,h", [(70.0, 52.0), (80.0, 60.0)])
def test_tick_labels_never_collide_on_a_narrow_canvas(w, h):
    """Generic: canvas mode too, on host, twin and panel axes."""
    for kind, res in (("resistivity_mr_pct", _mr_fm()),
                      ("vsm_chi_t", _res("magnetization_vsm.dat")),
                      ("vsm_mh", _res("magnetization_vsm_multifield.dat"))):
        fig = render_kind(res, kind, PlotSpec(), GlobalStyle(width_mm=w, height_mm=h))
        assert not _axis_collisions(fig), kind


# ------------------------------------------------------------------ MR parts note vs layout

def _boxes_after_draws(fig, n=3):
    out = []
    for _ in range(n):
        fig.canvas.draw()
        out.append(tuple(round(v, 1) for v in fig.axes[0].get_window_extent().bounds))
    return out


def _note(fig):
    return __import__('cryosweep_core.plotting.render', fromlist=['figure_caption']).figure_caption(fig)  # T1: the MR note is the caption below the figure


@pytest.mark.parametrize("parts", [None, "both"])
@pytest.mark.parametrize("width_px", [240, 337])
def test_mr_parts_note_redraw_is_idempotent_on_a_card(parts, width_px):
    """A GUI card (screen dpi, resized into the card): every redraw gives the same axes box,
    and the axes keep at least half the card width."""
    fig = render_kind(_mr_fm(), "resistivity_mr_pct", PlotSpec(mr_parts=parts),
                      GlobalStyle(dpi=100))
    fig.canvas.draw()
    fig.set_size_inches(width_px / fig.dpi, 280 / fig.dpi)
    boxes = _boxes_after_draws(fig)
    assert boxes[0] == boxes[1] == boxes[2], boxes
    assert boxes[-1][2] >= 0.5 * width_px * 0.9, boxes
    assert not _axis_collisions(fig)          # ticks thin at the card size too


@pytest.mark.parametrize("parts", [None, "both"])
@pytest.mark.parametrize("w_mm", [50.0, 60.0, 85.0])
def test_mr_parts_note_never_squeezes_the_axes(parts, w_mm, tmp_path):
    from cryosweep_core.plotting.export import save_figure
    style = GlobalStyle(width_mm=w_mm, height_mm=w_mm * 0.75)
    # "measured": the parts-note figure this test is about (the R13 default draws the
    # mirrored figure with a caption under it; test_mr_display covers that caption, whose
    # constrained-layout solve can move the box by < 0.01 px on the draw after a toggle)
    fig = render_kind(_mr_fm(), "resistivity_mr_pct",
                      PlotSpec(mr_parts=parts, mr_display="measured"), style)
    boxes = _boxes_after_draws(fig)
    assert boxes[0] == boxes[1] == boxes[2], boxes
    W = fig.bbox.width
    note = _note(fig)
    assert note is not None
    # the note takes no width: removing it leaves the axes box where it is
    note.set_visible(False)
    assert abs(_boxes_after_draws(fig, 1)[0][2] - boxes[-1][2]) <= 1.0
    note.set_visible(True)
    # a two-line caption (W2) toggled off and on moves the axes height by ~100 px, which
    # changes the y tick locator; constrained layout then settles in two draws
    assert _boxes_after_draws(fig, 2)[-1] == boxes[-1]
    if note is not None and note.get_visible() and note.get_text():
        bb = note.get_window_extent(fig.canvas.get_renderer())
        assert bb.x0 >= -1 and bb.x1 <= W + 1, "the note runs off the canvas"
        assert note.get_fontsize() >= 7.0
    save_figure(fig, tmp_path / "a.png", style)          # export draws once more
    assert _boxes_after_draws(fig, 1)[0] == boxes[-1]
