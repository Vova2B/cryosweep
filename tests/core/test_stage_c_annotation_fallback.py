"""Consolidation stage C: the annotation fallback. When a fit block cannot be placed off the
data inside the axes, it goes below the axes, never on the data. The case that 788a1e2 worked
around with a short legend label: at 14 pt a long Cp/T fit label made the legend collapse
into the margin and narrowed the axes after the gamma/beta/theta_D block was placed, so the fit
line ran under the block.

No local data: examples/ only.
"""
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting import render as R
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

matplotlib.use("Agg")
HC = pathlib.Path(__file__).resolve().parents[2] / "examples" / "heat_capacity.dat"


@pytest.mark.parametrize("wording", ["selected by analysis",
                                     "selected by parsimony rule",
                                     "selected by the analysis's parsimony rule (R² threshold)"])
@pytest.mark.parametrize("font", [9.0, 14.0])
def test_a_long_legend_label_never_pushes_the_block_onto_data(monkeypatch, wording, font):
    monkeypatch.setattr(R, "_LOWT_SELECTION_WORDING", wording)
    res = analyze_file(load_dat(str(HC)), RunConfig.load(), build_default_registry())
    fig = R.render_kind(res, "cp_over_t", PlotSpec(), GlobalStyle(font_pt=font))
    fig.canvas.draw()
    blocks = [t for a in fig.axes for t in a.texts
              if t.get_gid() == R.ANNOTATION_GID and t.get_visible() and t.get_text()]
    assert blocks, "the gamma/beta/theta_D block must be drawn"
    for t in blocks:
        assert not R._ann_on_ink(t), (wording, font, t.get_text())
    plt.close(fig)
