"""1/chi(T) at a large font (defect V4, 2026-11-19).

At 14 pt the multi-field 1/chi figure moved its Curie-Weiss block below the axes, reserved
the block's height PLUS the x-axis decorations under the axes (a large empty strip at the
bottom), shrank the axes to ~40 % of the figure height and replaced a 7-entry legend with the
"7 series (no legend; see CSV)" note. Rules checked on the exported PNG, at 9 and 14 pt, for
both inverse_chi examples, with and without a CW fit window:

- the export keeps the requested size (the canvas never grows);
- the axes keep a sensible share of the figure height;
- the space under the lowest drawn element is small (what is reserved is what is drawn);
- a legend that fits is drawn, not replaced by the note;
- the fit block does not sit on data or fit ink.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
from PIL import Image

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting import render as R
from cryosweep_core.plotting.export import save_figure
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

EXAMPLES = pathlib.Path(__file__).resolve().parents[2] / "examples"
_REG = build_default_registry()
_RES = {}

AXES_MIN_H_SHARE = 0.45      # the plot keeps at least this share of the canvas height
EMPTY_BAND_MAX = 0.06        # blank rows under the lowest drawn element, share of the height


def _result(fname, window):
    key = (fname, window)
    if key not in _RES:
        vsm = {"cw_fit_min_k": 50.0, "cw_fit_max_k": 250.0} if window else {}
        cfg = RunConfig.load(vsm=vsm) if vsm else RunConfig.load()
        _RES[key] = analyze_file(load_dat(str(EXAMPLES / fname)), cfg, _REG)
    return _RES[key]


CASES = [(f, pt, w) for f in ("magnetization_vsm.dat", "magnetization_vsm_multifield.dat")
         for pt in (9.0, 14.0) for w in (False, True)]


@pytest.mark.parametrize("fname,pt,window", CASES,
                         ids=[f"{f.split('.')[0]}-{int(p)}pt-{'win' if w else 'nowin'}"
                              for f, p, w in CASES])
def test_inverse_chi_layout(tmp_path, fname, pt, window):
    style = GlobalStyle(font_pt=pt)
    fig = R.render_kind(_result(fname, window), "inverse_chi", PlotSpec(), style)
    out = save_figure(fig, tmp_path / "f.png", style)
    img = np.asarray(Image.open(out).convert("L"))
    H, W = img.shape
    # 1) exactly the requested size
    assert (W, H) == (round(style.width_mm / 25.4 * style.dpi),
                      round(style.height_mm / 25.4 * style.dpi))
    fig.canvas.draw()
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    ax = fig.axes[0]
    bad = []                       # every rule is checked, so one run names every breach
    # 2) the axes keep their height
    share = ax.get_window_extent(rend).height / fig.bbox.height
    if share < AXES_MIN_H_SHARE:
        bad.append(f"axes take {share:.2f} of the height")
    # 3) no empty strip at the bottom: the lowest ink row is near the canvas edge
    rows = np.nonzero((img < 200).any(axis=1))[0]
    band = (H - 1 - rows.max()) / H
    if band > EMPTY_BAND_MAX:
        bad.append(f"empty band {band:.2f} of the height under the lowest drawn element")
    # 4) the legend is drawn (every case here has room for it), never the note
    notes = [t for t in ax.texts if t.get_gid() == R.LEGEND_SUMMARY_GID and t.get_visible()]
    if notes:
        bad.append("legend replaced by the 'n series' note")
    leg = ax.get_legend()
    if leg is None or not leg.get_visible() or not R._legend_on_canvas(leg, rend):
        bad.append("no legend on the canvas")
        leg = None
    # 5) the fit block is visible and off the data / fit ink
    anns = [t for t in ax.texts if t.get_gid() == R.ANNOTATION_GID and t.get_visible()]
    if not anns:
        bad.append("no Curie-Weiss block drawn")
    for t in anns:
        bb = t.get_window_extent(rend)
        # the project's own on-ink rule (`_ann_on_ink`: more than 2 sampled ink points under
        # the block's box); the 9 pt reference grazes one marker at its bbox corner only
        if R._ann_on_ink(t):
            bad.append("fit block sits on data")
        if getattr(t, "_cryosweep_below", False) and bb.overlaps(ax.get_window_extent(rend)):
            bad.append("block below overlaps the plot")
        if bb.y0 < -1 or bb.x0 < -1 or bb.x1 > fig.bbox.width + 1:
            bad.append("fit block off the canvas")
        if leg is not None and bb.overlaps(leg.get_window_extent(rend)):
            bad.append("fit block on the legend")
    assert not bad, "; ".join(bad)
