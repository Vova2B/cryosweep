"""D2 (2026-11-22): PlotSpec.split_t_K / --mr-split-t T -- ONE figure with two side-by-side
panels, loops with held T <= T (a) and > T (b), each with its own legend and y scale. Combines
with the R15 loop filter (filter first, then split). An empty side is declined with a note.
Synthetic examples only."""
import pathlib
import subprocess
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
from PIL import Image

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.export import save_figure
from cryosweep_core.plotting.render import NothingToPlot, render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

ROOT = pathlib.Path(__file__).resolve().parents[2]
EX = ROOT / "examples"


@pytest.fixture(scope="module")
def mixed():
    return analyze_file(load_dat(EX / "hall_mixed_sweeps.dat"), RunConfig.load(),
                        build_default_registry())


def _render(r, kind, spec, style=None):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fig = render_kind(r, kind, spec, style or GlobalStyle())
    return fig, [str(x.message) for x in w]


def _temps(ax):
    leg = ax.get_legend()
    out = []
    for t in (leg.get_texts() if leg else []):
        head = t.get_text().split()[0]
        try:
            out.append(float(head))
        except ValueError:
            pass
    return out


def _titles(fig):
    return [c.axes[0].get_title() for c in fig._cryosweep_split_children]


@pytest.mark.parametrize("kind", ["resistivity_mr_pct", "resistivity_kohler"])
def test_two_panels_split_at_t(mixed, kind):
    fig, _ = _render(mixed, kind, PlotSpec(split_t_K=15.0))
    kids = fig._cryosweep_split_children
    assert len(kids) == 2
    t = _titles(fig)
    assert t[0].startswith("(a)") and "≤ 15 K" in t[0]
    assert t[1].startswith("(b)") and "> 15 K" in t[1]
    meta = fig._cryosweep_split
    assert meta["t_split_K"] == 15.0
    assert all(v <= 15.0 for v in meta["panels"][0]["held_T_K"])
    assert all(v > 15.0 for v in meta["panels"][1]["held_T_K"])
    assert meta["panels"][0]["held_T_K"] and meta["panels"][1]["held_T_K"]
    # own y scale per panel
    y0 = kids[0].axes[0].get_ylim(); y1 = kids[1].axes[0].get_ylim()
    assert y0 != y1
    plt.close(fig)


def test_own_legends(mixed):
    fig, _ = _render(mixed, "resistivity_mr_pct", PlotSpec(split_t_K=15.0))
    a, b = (k.axes[0] for k in fig._cryosweep_split_children)
    ta, tb = _temps(a), _temps(b)
    assert ta and tb and max(ta) <= 15 < min(tb)
    plt.close(fig)


def test_filter_first_then_split(mixed):
    fig, msgs = _render(mixed, "resistivity_mr_pct",
                        PlotSpec(split_t_K=15.0, mr_loops_T=(0.0, 60.0)))
    meta = fig._cryosweep_split
    assert max(meta["panels"][1]["held_T_K"]) <= 60.0
    assert any("loop filter" in m for m in msgs)
    plt.close(fig)


def test_empty_side_is_declined_with_a_note(mixed):
    fig, msgs = _render(mixed, "resistivity_mr_pct", PlotSpec(split_t_K=1000.0))
    assert not hasattr(fig, "_cryosweep_split_children")      # one ordinary figure
    from cryosweep_core.plotting.render import figure_caption     # T1: the caption below
    notes = [figure_caption(fig)._variants[0]]
    assert any("1000 K" in n for n in notes)
    assert any("split" in m for m in msgs)
    assert len([a for a in fig.axes if a.get_label() != "<colorbar>"]) == 1
    plt.close(fig)


def test_default_unchanged_without_split(mixed):
    fig, _ = _render(mixed, "resistivity_mr_pct", None)
    assert not hasattr(fig, "_cryosweep_split")
    plt.close(fig)


@pytest.mark.parametrize("preset", ["custom", "paper-1col", "paper-2col", "report", "slide"])
def test_sizes_do_not_overlap(mixed, tmp_path, preset):
    st = GlobalStyle(size_preset=preset)
    fig, _ = _render(mixed, "resistivity_kohler", PlotSpec(split_t_K=15.0), st)
    a, b = fig._cryosweep_split_children
    xa, xb = fig._cryosweep_split["panels"][0]["x0_mm"], fig._cryosweep_split["panels"][1]["x0_mm"]
    wa = fig._cryosweep_split["panels"][0]["w_mm"]
    assert xb >= xa + wa - 1e-6                     # side by side, no overlap
    p = save_figure(fig, tmp_path / "s.png", st)
    w, h = Image.open(p).size
    W, H = fig._cryosweep_canvas_mm
    assert abs(w / st.dpi * 25.4 - W) < 0.2 and abs(h / st.dpi * 25.4 - H) < 0.2
    for fmt in ("pdf", "svg"):
        assert save_figure(fig, tmp_path / f"s.{fmt}", st).stat().st_size > 1000
    plt.close(fig)


def test_project_preset_combines(mixed):
    fig, _ = _render(mixed, "resistivity_mr_pct", PlotSpec(split_t_K=15.0),
                     GlobalStyle(style_preset="project"))
    for k in fig._cryosweep_split_children:
        assert not any(a.get_label() == "<colorbar>" for a in k.axes)    # <= 7 per panel
    plt.close(fig)


def test_nothing_on_either_side_raises(mixed):
    with pytest.raises(NothingToPlot):
        _render(mixed, "resistivity_mr_pct", PlotSpec(split_t_K=15.0, mr_loops_T=(500, 600)))


def test_cli_mr_split_t(tmp_path):
    out = tmp_path / "s"
    r = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot",
                        str(EX / "hall_mixed_sweeps.dat"), "--plot-kind", "resistivity_mr_pct",
                        "--mr-split-t", "15", "--out", str(out)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode in (0, 11), r.stderr
    w, h = Image.open(tmp_path / "s.png").size
    assert w > 1.8 * h                               # two panels side by side
