"""both_pairs: a pair whose mirror value is interpolated on the return branch ACROSS that
branch's switching (its steepest step) is flagged, never dropped (owner, 2026-11-22: "Yes,
flag it"). The analyzer names the flag per curve (both_pairs_interp_across_switch) with the
affected main-branch fields (interp_across_switch_oe); the both_pairs figure draws those
points distinctly (gid mr_switch_flag) and says so in its note. Synthetic data only."""
import pathlib
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import _plotted_data_lines, render_kind
from cryosweep_core.plotting.spec import PlotSpec
from cryosweep_core.registry import build_default_registry

FIXT = pathlib.Path(__file__).resolve().parent / "fixtures"
EX = pathlib.Path(__file__).resolve().parents[2] / "examples"
FLAG = "both_pairs_interp_across_switch"


def _fix(name):
    cfg = RunConfig.load(resistivity={"exclude_hall_channel": False})
    return analyze_file(load_dat(FIXT / name), cfg, build_default_registry())


def _syms(res):
    return [c["symmetrization"] for b in res.data["bridges"] for c in b["rho_h_curves"]
            if (c.get("symmetrization") or {}).get("applicable")]


@pytest.fixture(scope="module")
def novirgin():
    return _fix("rho_mr_novirgin_synth.dat")


def test_novirgin_spike_pairs_are_flagged_not_dropped(novirgin):
    s = _syms(novirgin)[0]
    assert FLAG in s["flags"]
    got = np.round(np.asarray(s["interp_across_switch_oe"]) / 1e4, 3)
    # main -0.25 / -0.5 T pair return(+0.25 / +0.5 T), interpolated between 0 and +0.625 T
    # across the return's switching at +Hc = 0.3 T
    assert set(got) == {-0.25, -0.5}
    F = np.round(np.asarray(s["field"]) / 1e4, 3)
    assert {-0.25, -0.5} <= set(F)                       # still there: flagged, not dropped
    src = dict(zip(F, s["pair_source"]))
    assert all(src[b] == "return" for b in got)


@pytest.mark.parametrize("name", ["rho_mr_fm_synth.dat", "rho_mr_steep_synth.dat",
                                  "rho_mr_dwell_synth.dat", "rho_mr_nozero_synth.dat"])
def test_nothing_flagged_where_no_genuine_pair_crosses_a_switch(name):
    for s in _syms(_fix(name)):
        assert FLAG not in s["flags"]
        assert s.get("interp_across_switch_oe", []) == []


def test_non_hysteretic_loop_is_not_flagged():
    cfg = RunConfig.load(resistivity={"exclude_hall_channel": False})
    res = analyze_file(load_dat(EX / "hall_field_sweeps.dat"), cfg, build_default_registry())
    for s in _syms(res):
        assert FLAG not in s["flags"]


def test_flag_reaches_the_mr_percent_csv(novirgin, tmp_path):
    from cryosweep_core.io.export import export_result
    out = export_result(novirgin, tmp_path / "nv", fmt="csv")
    txt = pathlib.Path(out["mr_percent"]).read_text(encoding="utf-8")
    assert FLAG in txt


def test_both_pairs_figure_marks_the_flagged_points_and_says_so(novirgin):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fig = render_kind(novirgin, "resistivity_mr_pct", PlotSpec(mr_display="both_pairs"))
    ax = fig.axes[0]
    marks = [ln for ln in ax.lines if ln.get_gid() == "mr_switch_flag"]
    assert marks and marks[0] not in _plotted_data_lines(ax)
    mx = np.round(np.concatenate([np.asarray(m.get_xdata(), float) for m in marks]) / 1e4, 3)
    assert set(mx) == {-0.25, -0.5}
    # the data series keeps every pair (flagged, not dropped)
    assert any(np.any(np.isclose(np.asarray(ln.get_xdata(), float), -5000.0))
               for ln in _plotted_data_lines(ax))
    assert FLAG in fig._cryosweep_mr_flags
    assert any(str(w.message).startswith("MR display:") and FLAG in str(w.message)
               for w in rec)
    fig.canvas.draw()
    note = __import__('cryosweep_core.plotting.render', fromlist=['figure_caption']).figure_caption(ax.get_figure())  # T1: one caption below
    assert "switch" in note._variants[0] and "×" in note.get_text()   # T1: full / as drawn


def test_both_pairs_flag_marks_follow_the_field_grid(novirgin):
    fig = render_kind(novirgin, "resistivity_mr_pct",
                      PlotSpec(mr_display="both_pairs", field_grid=[(2.0, 0.5), (9.0, 1.0)]))
    ax = fig.axes[0]
    marks = [ln for ln in ax.lines if ln.get_gid() == "mr_switch_flag"]
    data_x = np.concatenate([np.asarray(ln.get_xdata(), float)
                             for ln in _plotted_data_lines(ax)])
    for m in marks:
        for x in np.asarray(m.get_xdata(), float):
            assert np.any(np.isclose(data_x, x))       # on a drawn (binned) point


def test_mirrored_default_draws_no_flag_marks(novirgin):
    fig = render_kind(novirgin, "resistivity_mr_pct", PlotSpec())
    assert not [ln for ln in fig.axes[0].lines if ln.get_gid() == "mr_switch_flag"]
