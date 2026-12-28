"""The figure caption may wrap to a second line (owner 2026-11-28, "Wrap to two lines"): when the
caption with every clause does not fit one line, it breaks at a clause separator onto a second
line instead of dropping an optional clause (the rho(0) baseline next to the mandatory mirror
clause at paper-1col). One line is kept whenever every clause fits on one; the layout reserves
the second line's height.

No local data: committed fixtures and examples/ only.
"""
import functools
import pathlib
import warnings

import matplotlib
import matplotlib.pyplot as plt
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import (_CAP_MIRROR, _CAP_MODE, _CAP_RHO0, compose_caption,
                                            figure_caption, render_kind)
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

matplotlib.use("Agg")
ROOT = pathlib.Path(__file__).resolve().parents[2]
FIX = pathlib.Path(__file__).parent / "fixtures"


@functools.lru_cache(maxsize=None)
def _res(path):
    return analyze_file(load_dat(str(path)), RunConfig.load(), build_default_registry())


def _render(path, kind, spec, style):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = render_kind(_res(path), kind, spec, style)
    fig.canvas.draw()
    return fig


def _clear_of_the_axes(fig):
    """The caption sits on the canvas and below every axes' labels and ticks."""
    rend = fig.canvas.get_renderer()
    cap = figure_caption(fig)
    e = cap._raw_extent(rend)
    fb = fig.bbox
    assert e.x0 >= fb.x0 - 1 and e.x1 <= fb.x1 + 1 and e.y0 >= fb.y0 - 1 and e.y1 <= fb.y1 + 1, \
        f"caption {e} off the canvas {fb}"
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        tb = ax.get_tightbbox(rend)
        assert e.y1 <= tb.y0 + 1.0, f"caption top {e.y1:.1f} over the axes' labels {tb.y0:.1f}"


@pytest.mark.parametrize("fixture", ["rho_mr_fm_synth.dat", "rho_mr_steep_synth.dat",
                                     "rho_mr_nozero_synth.dat", "rho_mr_dwell_synth.dat"])
@pytest.mark.parametrize("display", ["both_pairs", "half"])
def test_rho0_and_mirror_clause_both_stay_at_paper_1col(fixture, display):
    fig = _render(FIX / fixture, "resistivity_mr_pct", PlotSpec(mr_display=display),
                  GlobalStyle(size_preset="paper-1col"))
    drawn = figure_caption(fig).get_text()
    assert "ρ(0)" in drawn, drawn                                  # the baseline stays
    if display == "both_pairs":
        assert "points mirrored" in drawn or "are mirrored" in drawn, drawn
    assert drawn.count("\n") <= 1, drawn                           # at most two lines
    if "\n" in drawn:                                              # broken between clauses
        first, second = drawn.split("\n")
        assert first.endswith(" ·") and not second.startswith("·"), drawn
    _clear_of_the_axes(fig)
    plt.close(fig)


def test_a_caption_that_fits_one_line_stays_one_line():
    fig = _render(FIX / "rho_mr_fm_synth.dat", "resistivity_mr_pct", PlotSpec(),
                  GlobalStyle())
    drawn = figure_caption(fig).get_text()
    assert "\n" not in drawn and "ρ(0)" in drawn, drawn
    plt.close(fig)


def test_two_lines_reserve_their_height_in_the_layout():
    fig = _render(FIX / "rho_mr_fm_synth.dat", "resistivity_mr_pct",
                  PlotSpec(mr_display="both_pairs"), GlobalStyle(size_preset="paper-1col"))
    cap = figure_caption(fig)
    rend = fig.canvas.get_renderer()
    assert "\n" in cap.get_text()
    # the extent the layout reads is the drawn (two-line) one
    assert abs(cap.get_window_extent(rend).height - cap._raw_extent(rend).height) < 0.5
    plt.close(fig)


def test_compose_marks_the_variants_that_keep_every_clause():
    from cryosweep_core.plotting.render import _compose_caption
    cl = [(_CAP_MODE, ["even part from both pairs", "even, both pairs"], True),
          (_CAP_RHO0, ["ρ(0): remanent pair", "ρ(0): rem. pair"], False),
          (_CAP_MIRROR, ["Points at −B are mirrored from +B", "−B points mirrored"], True)]
    variants, keep_all = _compose_caption(cl)
    assert variants == compose_caption(cl)
    assert all("ρ(0)" in v and "mirrored" in v for v in keep_all)
    # the variants before the first drop are unchanged (figures that fit today do not move)
    n = sum(1 for v in variants if "ρ(0)" in v)
    assert keep_all[:n] == variants[:n]
    # the mirror clause is shortened with every clause kept (a candidate for two lines)
    assert keep_all[-1] == "even, both pairs · ρ(0): rem. pair · −B points mirrored"


def test_when_two_lines_cannot_hold_every_clause_the_mandatory_ones_stay():
    # a long rho(0) clause (two baselines) next to the mirror clause: no break between
    # clauses fits two lines at paper-1col, so the optional clause goes, as before
    fig = _render(FIX / "rho_mr_noreturn0_synth.dat", "resistivity_mr_pct",
                  PlotSpec(mr_display="both_pairs"), GlobalStyle(size_preset="paper-1col"))
    drawn = figure_caption(fig).get_text()
    assert drawn.startswith("even") and "mirrored" in drawn, drawn
    assert drawn.count("\n") <= 1, drawn
    _clear_of_the_axes(fig)
    plt.close(fig)


# owner 2026-11-29: on two lines the caption uses the SHORTEST wording of every clause
# (one line keeps the longest wording that fits; two lines cost axes height, so the
# second line is spent on the clauses, not on longer words)

def _joined(text):
    return text.replace(" ·\n", " · ")


# (the 50 mm even+raw figure left this list with K2, owner 2026-12-03: its two-entry marker
# key is drawn below the axes now, so the caption has no key pointer and fits one line)
@pytest.mark.parametrize("fixture,spec,style", [
    ("rho_mr_fm_synth.dat", PlotSpec(mr_display="both_pairs"),
     GlobalStyle(size_preset="paper-1col")),
    ("rho_mr_steep_synth.dat", PlotSpec(mr_display="both_pairs"),
     GlobalStyle(size_preset="paper-1col")),
])
def test_two_lines_use_the_shortest_wording_of_every_clause(fixture, spec, style):
    fig = _render(FIX / fixture, "resistivity_mr_pct", spec, style)
    cap = figure_caption(fig)
    drawn = cap.get_text()
    assert drawn.count("\n") == 1, drawn
    assert _joined(drawn) == cap._keep_all[-1], (drawn, cap._keep_all[-1])
    _clear_of_the_axes(fig)
    plt.close(fig)


def test_the_50mm_key_figure_wraps_with_the_short_mode_wording():
    # the 50 mm even+raw figure: the short mode wording ("even + raw"), not the long one
    # ("filled: even part · hollow: raw loop"), next to rho(0). (Before K2 its key was left
    # out and the pointer took the caption onto two lines; since K2 the key is drawn below
    # the axes and the caption fits one line, still with the short wording.)
    fig = _render(FIX / "rho_mr_fm_synth.dat", "resistivity_mr_pct",
                  PlotSpec(mr_parts="both", mr_display="measured"),
                  GlobalStyle(width_mm=50, height_mm=37.5))
    cap = figure_caption(fig)
    assert "filled:" not in cap.get_text() and "ρ(0)" in cap.get_text(), cap.get_text()
    plt.close(fig)


def test_a_dropped_rho0_clause_stays_in_the_export_metadata(tmp_path):
    from PIL import Image
    from cryosweep_core.plotting.export import save_figure
    style = GlobalStyle(size_preset="paper-1col")
    fig = _render(FIX / "rho_mr_noreturn0_synth.dat", "resistivity_mr_pct",
                  PlotSpec(mr_display="both_pairs"), style)
    drawn = figure_caption(fig).get_text()
    out = save_figure(fig, tmp_path / "mr", style, fmt="png")
    desc = Image.open(out).info.get("Description") or ""
    assert "ρ(0): remanent pair" in desc and "pre-loop" in desc, desc
    assert "Points at −B are mirrored" in desc, desc
    if "ρ(0)" not in drawn:          # dropped on the figure: the metadata still says it
        assert drawn.startswith("even") and "mirrored" in drawn, drawn
    plt.close(fig)


def test_a_clause_holding_a_separator_is_never_split():
    from cryosweep_core.plotting.render import _two_line_texts
    texts = _two_line_texts(["filled: even part · hollow: raw loop", "ρ(0): rem. pair", "key: see CSV"])
    assert texts == ["filled: even part · hollow: raw loop ·\nρ(0): rem. pair · key: see CSV",
                     "filled: even part · hollow: raw loop · ρ(0): rem. pair ·\nkey: see CSV"]
