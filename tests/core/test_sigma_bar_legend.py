"""P3 (owner 2026-12-03, option a): the '±1σ' legend entry on the Hall T-dependence plots says
'(smaller than markers)' when EVERY bar in the figure is hidden by its marker. Hidden is
geometry on the finished figure: the bar's longer arm (centre to end, display points) is
shorter than the radius of the marker drawn at that point (markersize / 2). If any bar shows,
the entry is unchanged.
Say what was measured (orchestrator, 2026-12-03): the wording also needs EVERY plotted point to
carry a finite sigma > 0 without a degenerate flag (sigma_degenerate, sigma_zero_dof). A zero,
missing or degenerate sigma keeps the plain '±1σ' -- a zero-length bar is not a small measured
uncertainty. Synthetic example files only."""
from __future__ import annotations

import copy
import warnings
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import SIGMA_BAR_GID, render_kind
from cryosweep_core.plotting.spec import GlobalStyle
from cryosweep_core.registry import build_default_registry

ROOT = Path(__file__).resolve().parents[2]
_REG = build_default_registry()
_HALL = {"hall_channel": 1, "thickness_mm": 0.5, "fit_through_origin": True}
HIDDEN = "±1σ (smaller than markers)"
SHORT = "±1σ (< markers)"


@lru_cache(maxsize=None)
def _res(rel, probe):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return analyze_file(load_dat(str(ROOT / rel)),
                            RunConfig.load(probe_override=probe, hall=_HALL), _REG)


def _sigma_texts(fig):
    out = []
    for ax in fig.axes:
        legs = [ax.get_legend()] if ax.get_legend() is not None else []
        out += [t.get_text() for leg in legs for t in leg.get_texts() if "σ" in t.get_text()]
    out += [t.get_text() for leg in fig.legends for t in leg.get_texts()
            if "σ" in t.get_text()]
    return out


def _arms_and_radii(fig):
    """(longest arm, marker radius at that point) in points for every bar on the figure."""
    fig.canvas.draw()
    k = 72.0 / fig.dpi
    rows = []
    for ax in fig.axes:
        for c in ax.collections:
            if c.get_gid() != SIGMA_BAR_GID:
                continue
            for seg, (t, v) in zip(c.get_segments(), c._cryosweep_sigma_centres):
                pc = ax.transData.transform((t, v))
                ends = ax.transData.transform(np.asarray(seg))
                arm = float(np.max(np.abs(ends[:, 1] - pc[1]))) * k
                r = 0.0
                for ln in ax.lines:
                    if ln.get_gid() is not None or ln.get_marker() in (None, "None", "none", ""):
                        continue
                    xy = ax.transData.transform(np.asarray(ln.get_xydata(), float))
                    if np.any(np.hypot(*(xy - pc).T) < 0.5):
                        r = max(r, 0.5 * ln.get_markersize())
                rows.append((arm, r))
    return rows


ALL_HIDDEN = [("examples/hall_field_sweeps.dat", "hall", "hall_rh_t"),
              ("examples/hall_field_sweeps.dat", "hall", "hall_n_t"),
              ("tests/core/fixtures/hall_synth.dat", "hall", "hall_rh_t")]
#: bars hidden by their markers, but the sigmas are degenerate (zero / float-noise, flagged
#: sigma_degenerate) and some plotted points carry no sigma at all: plain entry
DEGENERATE = [("examples/hall_temperature_dependence.dat", "hall_tdep", "hall_tdep_RH_T"),
              ("tests/core/fixtures/hall_tdep_synth.dat", "hall_tdep", "hall_tdep_RH_T"),
              ("tests/core/fixtures/hall_tdep_synth.dat", "hall_tdep", "hall_tdep_n_T")]
SOME_SHOW = [("examples/hall_mixed_sweeps.dat", "hall", "hall_rh_t"),
             ("tests/core/fixtures/hall_cooling_loops_synth.dat", "hall", "hall_rh_t"),
             ("tests/core/fixtures/hall_many_t_synth.dat", "hall", "hall_n_t"),
             ("tests/core/fixtures/hall_tdep_std_synth.dat", "hall_tdep", "hall_tdep_RH_T")]
SMALL = [GlobalStyle(), GlobalStyle(size_preset="paper-1col"),
         GlobalStyle(width_mm=60, height_mm=50),
         GlobalStyle(width_mm=50, height_mm=40, font_family="DejaVu Serif")]


@pytest.mark.parametrize("rel,probe,kind", ALL_HIDDEN)
@pytest.mark.parametrize("si", range(len(SMALL)))
def test_every_bar_hidden_says_smaller_than_markers(rel, probe, kind, si):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fig = render_kind(_res(rel, probe), kind, None, SMALL[si])
    rows = _arms_and_radii(fig)
    assert rows and all(arm < r for arm, r in rows), rows      # the premise, measured
    # the full wording on the default canvas and paper-1col; on a small canvas the shorter
    # rung where the key needs it, and the plain entry as the floor; the longer entry never
    # costs the legend (these keys all fit with the plain '±1σ')
    allowed = ([HIDDEN],) if si < 2 else ([HIDDEN], [SHORT], ["±1σ"])
    assert _sigma_texts(fig) in allowed, _sigma_texts(fig)
    lost = [str(x.message) for x in w if str(x.message).startswith("legend:")]
    assert not lost, lost
    assert all(ax.get_legend() is None or ax.get_legend().get_visible() for ax in fig.axes)


@pytest.mark.parametrize("rel,probe,kind", DEGENERATE)
@pytest.mark.parametrize("si", range(len(SMALL)))
def test_degenerate_sigma_keeps_the_plain_entry(rel, probe, kind, si):
    fig = render_kind(_res(rel, probe), kind, None, SMALL[si])
    rows = _arms_and_radii(fig)
    assert rows and all(arm < r for arm, r in rows), rows      # hidden, yet not measured
    assert _sigma_texts(fig) == ["±1σ"], _sigma_texts(fig)


def _synth_points(edit):
    """hall_synth.dat's result (three real, hidden R_H sigmas) with `edit(points)` applied."""
    res = copy.deepcopy(_res("tests/core/fixtures/hall_synth.dat", "hall"))
    for r in (res if isinstance(res, list) else [res]):
        edit(r.data["points"])
    return res


def _sigma(pts, i, **kw):
    pts[i].update(kw)


SYNTH = {
    # positive path: every point carries an explicit small real sigma, all bars hidden
    "all_real_small": (lambda pts: [_sigma(pts, i, r_h_sigma=1e-13, r_h_sigma_instrument=None,
                                           sigma_degenerate=False, sigma_zero_dof=False)
                                    for i in range(len(pts))], HIDDEN),
    "one_zero_sigma": (lambda pts: _sigma(pts, 1, r_h_sigma=0.0, r_h_sigma_instrument=None),
                       "±1σ"),
    "one_missing_sigma": (lambda pts: _sigma(pts, 0, r_h_sigma=None, r_h_sigma_instrument=None),
                          "±1σ"),
    "one_nan_sigma": (lambda pts: _sigma(pts, 2, r_h_sigma=float("nan"),
                                         r_h_sigma_instrument=None), "±1σ"),
    "one_degenerate_flag": (lambda pts: _sigma(pts, 0, sigma_degenerate=True), "±1σ"),
    "one_zero_dof_flag": (lambda pts: _sigma(pts, 2, sigma_zero_dof=True), "±1σ"),
}


@pytest.mark.parametrize("case", sorted(SYNTH))
def test_synthetic_sigma_cases(case):
    edit, want = SYNTH[case]
    fig = render_kind(_synth_points(edit), "hall_rh_t", None, GlobalStyle())
    rows = _arms_and_radii(fig)
    assert rows and all(arm < r for arm, r in rows), rows      # every drawn bar is hidden
    assert _sigma_texts(fig) == [want], (case, _sigma_texts(fig))


@pytest.mark.parametrize("rel,probe,kind", SOME_SHOW)
def test_a_visible_bar_keeps_the_plain_entry(rel, probe, kind):
    fig = render_kind(_res(rel, probe), kind, None, GlobalStyle())
    rows = _arms_and_radii(fig)
    assert rows and any(arm >= r for arm, r in rows), rows
    assert _sigma_texts(fig) == ["±1σ"]


@pytest.mark.parametrize("si", range(len(SMALL)))
def test_the_longer_entry_stays_on_the_canvas(si):
    fig = render_kind(_res("examples/hall_field_sweeps.dat", "hall"), "hall_rh_t", None,
                      SMALL[si])
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fb = fig.bbox
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is None:
            continue
        bb = leg.get_window_extent(rend)
        assert bb.x0 >= fb.x0 - 1 and bb.x1 <= fb.x1 + 1 and bb.y0 >= fb.y0 - 1 \
            and bb.y1 <= fb.y1 + 1, (bb, fb)
