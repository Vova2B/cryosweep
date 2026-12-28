"""R9 round 7: layout curve keys, figure cosmetics (synthetic data and shipped examples only).

A. reconcile_layout drops only unknown curve keys and warns; none left -> nothing drawn.
B. hall_asym_vs_B: thinned markers follow the role's marker fill (open on sparse sweeps).
C. Axis labels use subscripts (R$_\\mathrm{asym}$), never a literal underscore.
D. rho(T) inset: tick labels inside the inset frame, "K" on x, the rho unit in the label.
E. inverse_chi: the modified-CW fit window is marked; an out-of-range theta is not printed.
F. The MR parts note never collides with a title.
"""
import json
import pathlib
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.header import apply_sample_inputs
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.presets import reconcile_layout
from cryosweep_core.plotting.render import render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotEntry, PlotLayout, PlotSpec
from cryosweep_core.registry import build_default_registry

ROOT = pathlib.Path(__file__).resolve().parents[2]
EX = ROOT / "examples"
FIX = pathlib.Path(__file__).resolve().parent / "fixtures"


def _res(path, **kw):
    rt = apply_sample_inputs(load_dat(path), {"molar_mass": 200.0, "mass_mg": 10.0})
    return analyze_file(rt, RunConfig.load(**kw), build_default_registry())


@pytest.fixture(scope="module")
def mr():
    return _res(FIX / "rho_mr_fm_synth.dat", resistivity={"exclude_hall_channel": False})


@pytest.fixture(scope="module")
def hall():
    return _res(EX / "hall_field_sweeps.dat", probe_override="hall",
                hall={"thickness_mm": 0.5, "hall_channel": 1})


# ---- A. reconcile_layout -----------------------------------------------------------------

def _mr_keys(res):
    from cryosweep_core.plotting.catalog import BUILTIN_PLOTKINDS
    k = next(k for k in BUILTIN_PLOTKINDS if k.key == "resistivity_mr_pct")
    return [s.key for s in k.series(res)]


def test_unknown_curve_keys_are_dropped_and_named(mr):
    good = _mr_keys(mr)[0]
    lay = PlotLayout(plots=[PlotEntry(kind="resistivity_mr_pct",
                                      spec=PlotSpec(curves=[good, "b9:H:2.0:0:even"]))])
    warn = []
    out = reconcile_layout(lay, mr, build_default_registry(), add_newly_backed=False,
                           warnings=warn)
    assert out.plots[0].spec.curves == [good]
    assert any("b9:H:2.0:0:even" in w and "resistivity_mr_pct" in w for w in warn), warn


def test_no_known_key_left_draws_nothing(mr):
    lay = PlotLayout(plots=[PlotEntry(kind="resistivity_mr_pct",
                                      spec=PlotSpec(curves=["nope:1", "nope:2"]))])
    warn = []
    out = reconcile_layout(lay, mr, build_default_registry(), add_newly_backed=False,
                           warnings=warn)
    assert out.plots[0].spec.curves == []          # never "all"
    assert any("nope:1" in w and "nothing" in w for w in warn), warn


def test_cli_layout_file_with_an_unknown_key_warns(tmp_path):
    lay = {"plots": [{"kind": "resistivity_mr_pct",
                      "spec": {"curves": ["b1:H:40.0:0", "b1:H:2.0:0:even"],
                               "mr_parts": "even"}}]}
    lf = tmp_path / "lay.json"
    lf.write_text(json.dumps(lay), encoding="utf-8")
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"resistivity": {"exclude_hall_channel": False}}), encoding="utf-8")
    p = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot",
                        str(FIX / "rho_mr_fm_synth.dat"), "--config", str(cfg),
                        "--layout-file", str(lf), "--plot-kind", "resistivity_mr_pct",
                        "--out", str(tmp_path / "f")], cwd=ROOT, capture_output=True,
                       text=True, encoding="utf-8")
    env = json.loads(p.stdout)
    assert env["status"] != "error", env
    assert any("b1:H:2.0:0:even" in w for w in env["warnings"]), env["warnings"]


# ---- B. thinned hall_asym markers are open -------------------------------------------------

@pytest.mark.parametrize("thin", [None, 3])
def test_hall_asym_markers_follow_the_sparse_role(hall, thin):
    fig = render_kind(hall, "hall_asym_vs_B", PlotSpec(thin=thin), None)
    data = [ln for ln in fig.axes[0].get_lines()
            if ln.get_gid() is None and ln.get_marker() not in (None, "None", "", " ")]
    assert data
    assert all(str(ln.get_markerfacecolor()) == "none" for ln in data)


# ---- C. subscripts in axis labels ---------------------------------------------------------

@pytest.mark.parametrize("kind", ["hall_asym_vs_B", "hall_rxy_vs_B"])
def test_hall_axis_labels_use_subscripts(hall, kind):
    fig = render_kind(hall, kind, PlotSpec(), None)
    ylab = fig.axes[0].get_ylabel()
    assert "_" not in ylab.replace("$_", "")
    assert "$_\\mathrm{" in ylab


def test_moment_label_uses_a_subscript():
    res = _res(EX / "magnetization_vsm_multifield.dat")
    fig = render_kind(res, "vsm_mh", PlotSpec(), None)
    ylabs = [a.get_ylabel() for a in fig.axes if a.get_ylabel()]
    assert any("μ$_\\mathrm{B}$/f.u." in y for y in ylabs), ylabs


# ---- D. rho(T) inset -----------------------------------------------------------------------

def _inset(fig):
    pool = list(fig.axes) + [c for a in fig.axes for c in a.child_axes]
    return next((a for a in pool if a.get_label() == "inset"), None)


def test_rho_inset_ticks_inside_and_units_named():
    res = _res(EX / "hall_mixed_sweeps.dat")
    fig = render_kind(res, "resistivity_rho_t", PlotSpec(), None)
    fig.canvas.draw()
    iax = _inset(fig)
    assert iax is not None
    r = fig.canvas.get_renderer()
    box = iax.get_window_extent(r)
    for lab in iax.get_xticklabels() + iax.get_yticklabels():
        if not lab.get_visible() or not lab.get_text():
            continue
        bb = lab.get_window_extent(r)
        assert box.x0 - 1 <= bb.x0 and bb.x1 <= box.x1 + 1, lab.get_text()
        assert box.y0 - 1 <= bb.y0 and bb.y1 <= box.y1 + 1, lab.get_text()
    # the "K" is the inset x axis' label, pinned inside the frame
    xl = iax.xaxis.label
    assert xl.get_text() == "K" and xl.get_visible()
    bb = xl.get_window_extent(r)
    assert box.x0 - 1 <= bb.x0 and bb.x1 <= box.x1 + 1
    assert box.y0 - 1 <= bb.y0 and bb.y1 <= box.y1 + 1
    ch = next(t for t in iax.texts if t.get_gid() == "inset-channel").get_text()
    assert "Ω" in ch and "cm" in ch, ch


# ---- E. inverse_chi ------------------------------------------------------------------------

@pytest.fixture(scope="module")
def vsm():
    # the modified CW fitted on 50-300 K only, so the drawn curve runs outside its window
    return _res(EX / "magnetization_vsm_multifield.dat", vsm={"cw_mod_fit_min_k": 50.0})


def test_modified_cw_window_is_marked(vsm):
    # C1 (2026-11-22; supersedes the round-7 dashed spine bracket): the modified CW's window
    # is the solid part of its curve, dotted and lighter outside it (an extrapolation, said
    # in the legend); the plain CW's window is the one light band. test_inverse_chi_c1.py
    from cryosweep_core.plotting.render import FIT_WINDOW_GID
    lo, hi = vsm.data["fit_modified"]["fit_range"]
    fig = render_kind(vsm, "inverse_chi", PlotSpec(), None)
    ax = fig.axes[0]
    assert len([c for c in ax.collections if c.get_gid() == FIT_WINDOW_GID]) == 1
    (mod,) = [ln for ln in ax.get_lines() if "modified CW" in str(ln.get_label())]
    x = np.asarray(mod.get_xdata(), float)[np.isfinite(np.asarray(mod.get_ydata(), float))]
    assert x.min() == pytest.approx(lo) and x.max() == pytest.approx(hi)


def test_out_of_range_theta_is_not_printed():
    from cryosweep_core.plotting.render import _cw_annotation
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    fit = {"params": {"C": 1.2, "theta": -138.0}, "units": {"C": "emu K/mol"},
           "quality_flags": ["theta_out_of_range"]}
    t = _cw_annotation(ax, fit, {}, False, GlobalStyle())
    txt = t.get_text()
    assert "-138" not in txt and "−138" not in txt
    assert "CW fit declined (θ out of range)" in txt


# ---- F. note vs title ----------------------------------------------------------------------

@pytest.mark.parametrize("width_px", [None, 240, 337])
def test_mr_note_never_overlaps_the_title(mr, width_px):
    style = GlobalStyle(dpi=100) if width_px else None
    fig = render_kind(mr, "resistivity_mr_pct", PlotSpec(title="A long figure title"), style)
    fig.canvas.draw()
    if width_px:
        fig.set_size_inches(width_px / fig.dpi, 280 / fig.dpi)
        for _ in range(3):
            fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ax = fig.axes[0]
    note = __import__('cryosweep_core.plotting.render', fromlist=['figure_caption']).figure_caption(ax.get_figure())  # T1: one caption below
    if not note.get_text():
        return
    nb = note._raw_extent(r)
    tb = ax.title.get_window_extent(r)
    assert nb.y1 <= tb.y0 + 0.5 or nb.x1 <= tb.x0 or tb.x1 <= nb.x0, (nb, tb)


def test_cli_layout_file_with_no_known_key_draws_nothing_and_warns(tmp_path):
    lay = {"plots": [{"kind": "resistivity_mr_pct", "spec": {"curves": ["b1:H:2.0:0:even"]}}]}
    lf = tmp_path / "lay.json"
    lf.write_text(json.dumps(lay), encoding="utf-8")
    p = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot",
                        str(FIX / "rho_mr_fm_synth.dat"), "--layout-file", str(lf),
                        "--plot-kind", "resistivity_mr_pct", "--out", str(tmp_path / "f")],
                       cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    env = json.loads(p.stdout)
    assert env["data"].get("plot") is None, env["data"].get("plot")
    assert any("nothing is drawn" in w for w in env["warnings"]), env["warnings"]
