"""Consolidation verify round 1 (B1, N1): the figure caption says what was drawn at every
canvas size. Mirrored points are always named; a thinned binned figure says so.

No local data: committed fixtures and examples/ only.
"""
import functools
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import caption_full, figure_caption, render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

matplotlib.use("Agg")
ROOT = pathlib.Path(__file__).resolve().parents[2]
FIX = pathlib.Path(__file__).parent / "fixtures"


@functools.lru_cache(maxsize=None)
def _res(path):
    return analyze_file(load_dat(str(path)), RunConfig.load(), build_default_registry())


@pytest.mark.parametrize("preset", ["custom", "paper-1col"])
@pytest.mark.parametrize("display", ["both_pairs", "mirrored"])
def test_mirrored_points_are_named_at_every_size(display, preset):
    res = _res(FIX / "rho_mr_fm_synth.dat")
    with pytest.warns(Warning) if display == "both_pairs" else _nullctx():
        fig = render_kind(res, "resistivity_mr_pct", PlotSpec(mr_display=display),
                          GlobalStyle(size_preset=preset))
    fig.canvas.draw()
    drawn = figure_caption(fig).get_text()
    assert "mirrored" in drawn, drawn
    if display == "both_pairs":
        # the mode clause says "both pairs": the mirror clause must stay next to it
        assert "points mirrored" in drawn or "are mirrored" in drawn, drawn
    plt.close(fig)


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_thinned_binned_figure_says_every_nth():
    res = _res(ROOT / "examples" / "magnetization_vsm.dat")
    fig = render_kind(res, "vsm_moment_t", PlotSpec(thin=3), GlobalStyle())
    fig.canvas.draw()
    full = caption_full(fig) or ""
    assert "2 K bins" in full and "every 3rd" in full, full
    assert "every 3rd" in figure_caption(fig).get_text()
    plt.close(fig)
    fig = render_kind(res, "vsm_moment_t", PlotSpec(), GlobalStyle())
    assert "every" not in (caption_full(fig) or "")
    plt.close(fig)
