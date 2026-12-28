"""Consolidation stage C, T2/T3: ONE switch (PlotSpec.annotation / --no-annotation) hides the
fit/value block on every kind that draws one; the window-sensitive spread lines go with their
block; a decline is never hidden. Gaps: tc_marker on acms_chi_t, lowt_inset on hc_full_cp_t.

No local data: examples/ and committed fixtures only.
"""
import functools
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import ANNOTATION_GID, render_kind
from cryosweep_core.plotting.spec import PlotSpec
from cryosweep_core.registry import build_default_registry

matplotlib.use("Agg")
ROOT = pathlib.Path(__file__).resolve().parents[2]
EX = ROOT / "examples"
FIX = pathlib.Path(__file__).parent / "fixtures"


@functools.lru_cache(maxsize=None)
def _res(path):
    return analyze_file(load_dat(str(path)), RunConfig.load(), build_default_registry())


def _blocks(fig):
    return [t for a in fig.axes for t in a.texts if t.get_gid() == ANNOTATION_GID
            and t.get_visible() and t.get_text()]


@pytest.mark.parametrize("path,kind", [
    (EX / "heat_capacity.dat", "cp_over_t"),
    (EX / "heat_capacity.dat", "hc_c_over_t_linear"),
    (EX / "heat_capacity.dat", "hc_entropy_vs_t"),
    (EX / "magnetization_vsm.dat", "inverse_chi"),
    (EX / "resistivity_semiconductor.dat", "resistivity_arrhenius"),
    (EX / "resistivity_superconductor.dat", "resistivity_rho_t"),
])
def test_annotation_false_hides_the_block_on_every_kind(path, kind):
    res = _res(path)
    on = render_kind(res, kind, PlotSpec())
    assert _blocks(on), f"{kind}: the default must still draw its block"
    off = render_kind(res, kind, PlotSpec(annotation=False))
    # what may remain is a decline, never a value (a decline is not hidden)
    left = [ln for t in _blocks(off) for ln in t.get_text().splitlines()]
    assert all("declined" in ln for ln in left), left
    plt.close(on); plt.close(off)


def test_window_sensitive_lines_hide_with_their_block():
    res = _res(EX / "heat_capacity.dat")
    d = res.data
    fit = dict(d["fit"]); fit["quality_flags"] = [*fit.get("quality_flags", []),
                                                  "gamma_window_sensitive"]
    res2 = res.model_copy(update={"data": {**d, "fit": fit, "gamma_spread": 1e-3}})
    on = render_kind(res2, "cp_over_t", PlotSpec())
    assert any("WINDOW-SENSITIVE" in t.get_text() for t in _blocks(on))
    off = render_kind(res2, "cp_over_t", PlotSpec(annotation=False))
    texts = [t.get_text() for a in off.axes for t in a.texts]
    assert not any("WINDOW-SENSITIVE" in s or "spread" in s for s in texts), texts
    plt.close(on); plt.close(off)


def test_a_declined_fit_is_never_hidden():
    res = _res(EX / "resistivity_semiconductor.dat")
    d = res.data
    br = [dict(b) for b in d["bridges"]]
    for b in br:
        if b.get("arrhenius"):
            b["arrhenius"] = {**b["arrhenius"], "quality_flags": ["ea_unresolved"]}
    res2 = res.model_copy(update={"data": {**d, "bridges": br}})
    off = render_kind(res2, "resistivity_arrhenius", PlotSpec(annotation=False))
    assert any("declined" in t.get_text() for t in _blocks(off))
    plt.close(off)


def test_cw_decline_survives_annotation_false():
    res = _res(EX / "magnetization_vsm.dat")
    d = res.data
    fit = {**d["fit"], "quality_flags": [*d["fit"].get("quality_flags", []),
                                         "theta_out_of_range"]}
    res2 = res.model_copy(update={"data": {**d, "fit": fit}})
    off = render_kind(res2, "inverse_chi", PlotSpec(annotation=False))
    txt = [t.get_text() for t in _blocks(off)]
    assert txt and all("declined" in s for s in txt) and not any("C =" in s for s in txt)
    plt.close(off)


def _reflines(fig):
    return [ln for a in fig.axes for ln in a.lines if ln.get_gid() == "refline"]


def test_tc_marker_is_read_by_acms_chi_t():
    res = _res(FIX / "acms_sc_synth.dat")
    if not (res.data or {}).get("sc_transition", {}).get("tc_mid_k"):
        pytest.fail("fixture lost its transition")
    on, off = (render_kind(res, "acms_chi_t", PlotSpec(tc_marker=v)) for v in (True, False))
    assert len(_reflines(on)) > len(_reflines(off))
    plt.close(on); plt.close(off)


def _insets(fig):
    return [a for a in fig.axes if a.get_label() == "inset" or a in getattr(fig, "_insets", [])]


def test_lowt_inset_is_read_by_hc_full_cp_t():
    res = _res(EX / "heat_capacity.dat")
    on = render_kind(res, "hc_full_cp_t", PlotSpec())
    off = render_kind(res, "hc_full_cp_t", PlotSpec(lowt_inset=False))
    assert len(on.axes) > len(off.axes), (len(on.axes), len(off.axes))
    plt.close(on); plt.close(off)
