"""Consolidation stage C, T4: the "N series (no legend; see CSV)" box is gone. A legend that
does not fit beside the plot becomes a temperature colour bar when the curves are a
temperature family (coloured by T, keyed once); any other family gets no box, and a warning
says the legend was left out.

No local data: committed fixtures only.
"""
import pathlib
import warnings

import matplotlib
import matplotlib.pyplot as plt

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import LEGEND_SUMMARY_GID, render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry
from tests.core.test_resistivity_mr_common_field import LOOPS, _analyze, write_loops

matplotlib.use("Agg")
FIX = pathlib.Path(__file__).parent / "fixtures"


def _boxes(fig):
    return [t for a in fig.axes for t in a.texts
            if t.get_gid() == LEGEND_SUMMARY_GID and t.get_visible() and t.get_text()]


def _render(res, kind, style):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fig = render_kind(res, kind, PlotSpec(), style)
        fig.canvas.draw()
    return fig, [str(r.message) for r in rec]


def test_a_temperature_family_that_does_not_fit_gets_a_colour_bar(tmp_path):
    res = _analyze(write_loops(tmp_path / "t4_synth.dat", LOOPS))
    fig, msgs = _render(res, "resistivity_mr", GlobalStyle(width_mm=55, height_mm=41))
    assert not _boxes(fig)
    cb = getattr(fig, "_cryosweep_cbar", None)
    assert cb is not None and "T (K)" in cb.ax.get_ylabel() + cb.ax.get_xlabel()
    assert not any(m.startswith("legend: ") for m in msgs)
    plt.close(fig)


def test_a_short_marker_key_of_any_other_family_gets_no_box_and_stays_drawn():
    """Three frequencies (not a temperature family) did not fit beside the plot: before K2
    (owner 2026-12-03) the key was left out with a warning; a key of at most three marker
    entries now takes the corner-or-below placement. Longer keys still give way to the
    warning and "key: see CSV" (test_consol_fixes_key_pointer.py)."""
    res = analyze_file(load_dat(str(FIX / "acms_peak_synth.dat")), RunConfig.load(),
                       build_default_registry())
    fig, msgs = _render(res, "acms_chi_t", GlobalStyle())
    assert not _boxes(fig)
    assert not any(m.startswith("legend: ") for m in msgs), msgs
    legs = [a.get_legend() for a in fig.axes
            if a.get_legend() is not None and a.get_legend().get_visible()]
    assert len(legs) == 1 and len(legs[0].get_texts()) == 3
    plt.close(fig)
