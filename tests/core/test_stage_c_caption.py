"""Consolidation stage C, T1 and L4: MR loops, MR(T) and Kohler carry ONE short caption below
the figure (mode, rho(0) baseline, loop filter) instead of a note above the frame plus a mirror
caption; the full wording goes into the export metadata; the mode clause survives at
paper-1col. A binned or gridded figure says so in one caption clause.

No local data: committed fixtures and examples/ only.
"""
import functools
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import pytest
from PIL import Image

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.export import save_figure
from cryosweep_core.plotting.render import (compose_caption, figure_caption, render_kind,
                                            _CAP_MODE, _CAP_RHO0, _CAP_FILTER)
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

matplotlib.use("Agg")
ROOT = pathlib.Path(__file__).resolve().parents[2]
FIX = pathlib.Path(__file__).parent / "fixtures"
MR_KINDS = ("resistivity_mr_pct", "resistivity_mr_pct_t", "resistivity_kohler")


@functools.lru_cache(maxsize=None)
def _res(path):
    return analyze_file(load_dat(str(path)), RunConfig.load(), build_default_registry())


@pytest.mark.parametrize("kind", MR_KINDS)
@pytest.mark.parametrize("preset", ["custom", "paper-1col"])
def test_one_caption_below_with_the_mode_clause(kind, preset):
    res = _res(FIX / "rho_mr_fm_synth.dat")
    fig = render_kind(res, kind, PlotSpec(mr_loops_T=(0.0, 1000.0)),
                      GlobalStyle(size_preset=preset))
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    assert not [t for a in fig.axes for t in a.texts if t.get_gid() == "mr_parts_note"]
    cap = figure_caption(fig)
    assert cap is not None and cap is fig._supxlabel
    drawn = cap.get_text()
    assert drawn.startswith("even"), drawn                     # the mode clause, never dropped
    assert "loops" in drawn                                     # the loop filter, never dropped
    e = cap._raw_extent(rend)
    assert e.x0 >= fig.bbox.x0 - 1 and e.x1 <= fig.bbox.x1 + 1  # it fits the canvas
    assert e.y1 <= fig.axes[0].get_tightbbox(rend).y0 + 1.0     # below the axes and labels
    plt.close(fig)


def test_full_wording_goes_to_the_export_metadata(tmp_path):
    res = _res(FIX / "rho_mr_fm_synth.dat")
    fig = render_kind(res, "resistivity_mr_pct", PlotSpec(), GlobalStyle(size_preset="paper-1col"))
    out = save_figure(fig, tmp_path / "mr", GlobalStyle(size_preset="paper-1col"), fmt="png")
    desc = Image.open(out).info.get("Description")
    assert desc and desc.startswith("even part, mirrored to ±B (Hall pickup removed)")
    assert "ρ(0): remanent pair" in desc and "Points at −B are mirrored" in desc
    assert len(desc) > len(figure_caption(fig).get_text())
    svg = save_figure(fig, tmp_path / "mr", GlobalStyle(size_preset="paper-1col"), fmt="svg")
    assert "Points at −B are mirrored" in svg.read_text(encoding="utf-8")
    plt.close(fig)


def test_compose_never_drops_a_mandatory_clause():
    v = compose_caption([(_CAP_MODE, ["even part, mirrored to ±B", "even, mirrored"], True),
                         (_CAP_RHO0, ["ρ(0): remanent pair", "ρ(0): rem. pair"], False),
                         (_CAP_FILTER, ["loops 2–10 K only (3 left out)", "loops filtered"],
                          True)])
    assert v[0] == "even part, mirrored to ±B · ρ(0): remanent pair · loops 2–10 K only (3 left out)"
    assert v[-1] == "even, mirrored · loops filtered"
    assert all(x.startswith("even") and "loops" in x for x in v)


def test_a_binned_figure_says_so():
    res = _res(ROOT / "examples" / "heat_capacity.dat")
    fig = render_kind(res, "hc_full_cp_t", PlotSpec())
    if getattr(fig, "_cryosweep_binned", None) is None:
        pytest.skip("not binned on this file")             # pragma: no cover
    cap = figure_caption(fig)
    assert cap is not None and "bins" in cap._variants[0]
    plt.close(fig)


def test_a_gridded_loop_figure_says_so():
    res = _res(FIX / "rho_mr_fm_synth.dat")
    fig = render_kind(res, "resistivity_mr", PlotSpec(field_grid=[(2.0, 0.5), (9.0, 1.0)]))
    cap = figure_caption(fig)
    assert cap is not None and "field grid" in cap._variants[0]
    plt.close(fig)
