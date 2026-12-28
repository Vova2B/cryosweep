"""D1 (2026-11-22): the named style preset "project" (GlobalStyle.style_preset). The default
stays today's look; "project" fills the fields still at their default. Synthetic examples only."""
import json
import pathlib
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting import render as R
from cryosweep_core.plotting.render import _plotted_data_lines, render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.plotting.stylepreset import (OKABE_ITO, PROJECT_FIELD_GRID,
                                                 resolve_style_preset)
from cryosweep_core.registry import build_default_registry

ROOT = pathlib.Path(__file__).resolve().parents[2]
EX = ROOT / "examples"


@pytest.fixture(scope="module")
def mixed():
    cfg = RunConfig.load()
    return analyze_file(load_dat(EX / "hall_mixed_sweeps.dat"), cfg, build_default_registry())


def test_default_resolves_to_itself():
    st = GlobalStyle()
    assert resolve_style_preset(st) is st


def test_project_fills_defaults_and_keeps_user_values():
    st = resolve_style_preset(GlobalStyle(style_preset="project", minor_ticks=True,
                                          field_unit="Oe", font_family="serif"))
    assert st.palette == OKABE_ITO
    assert st.line_width == 0.8
    assert st.field_grid is None            # the grid goes on the MR/Kohler spec instead
    from cryosweep_core.plotting.stylepreset import project_spec
    assert project_spec("resistivity_kohler", None, st).field_grid == PROJECT_FIELD_GRID
    assert project_spec("vsm_mh", None, st) is None
    assert project_spec("resistivity_mr_pct", PlotSpec(field_grid=[(9.0, 1.0)]),
                        st).field_grid == [(9.0, 1.0)]
    assert st.tdep.marker_size == 5.0 and st.tdep.edge_width == 0.8
    assert st.loop.marker_size == 4.0 and st.loop.edge_width == 0.7 and st.loop.markers
    assert st.sparse.line_width == 0.8
    # the user's choices win: minor_ticks True is the default, so it takes the preset's
    # False; field_unit "Oe" is the default too; a changed font is kept
    assert st.minor_ticks is False and st.field_unit == "T"
    assert st.font_family == "serif"
    st2 = resolve_style_preset(GlobalStyle(style_preset="project", line_width=1.5))
    assert st2.line_width == 1.5


def test_style_preset_round_trips_through_json():
    st = GlobalStyle(style_preset="project")
    assert GlobalStyle.model_validate(json.loads(st.model_dump_json())).style_preset == "project"
    with pytest.raises(Exception):
        GlobalStyle(style_preset="fancy")


def test_ordered_threshold_is_eight_under_project():
    st = GlobalStyle(style_preset="project")
    seven = [f"{t} K" for t in (2, 5, 10, 15, 20, 50, 100)]
    eight = seven + ["200 K"]
    assert R._ordered_colour_map(seven, st) is None
    assert R._ordered_colour_map(eight, st) is not None
    assert R._ordered_colour_map(eight, GlobalStyle()) is None      # default: 13


@pytest.mark.parametrize("labels,want", [
    (["10.0 K", "2.0 K", "5.0 K"], ["2 K", "5 K", "10 K"]),
    (["2.5 K", "2.0 K", "300.2 K"], ["2.0 K", "2.5 K", "300.2 K"]),     # 0.5 K apart
    (["5.0 K ↑", "2.0 K ↓", "fit"], ["2 K ↓", "5 K ↑", "fit"]),
    (["ch1", "ch2"], ["ch1", "ch2"]),                                   # not a T family
])
def test_temperature_legend_labels(labels, want):
    order, new = R._project_temperature_labels(labels)
    assert [new[i] for i in order] == want


def test_mr_project_look(mixed):
    st = GlobalStyle(style_preset="project")
    spec = PlotSpec(mr_loops_T=(0.0, 60.0))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = render_kind(mixed, "resistivity_mr_pct", spec, st)
    ax = fig.axes[0]
    assert "(T)" in ax.get_xlabel()
    assert not ax.xaxis.get_minorticklocs().size and not ax.yaxis.get_minorticklocs().size
    lines = _plotted_data_lines(ax)
    assert lines
    cols = {to_hex(ln.get_color()) for ln in lines}
    assert cols <= {c.lower() for c in OKABE_ITO}
    for ln in lines:
        assert ln.get_markerfacecolor() == "none"
        assert ln.get_markeredgewidth() == pytest.approx(0.7)
        assert ln.get_linewidth() == pytest.approx(0.8)
        assert np.count_nonzero(np.isfinite(ln.get_xdata())) < 400     # the field grid
    leg = ax.get_legend()
    assert leg is not None
    txt = [t.get_text() for t in leg.get_texts()]
    temps = [float(t.split()[0]) for t in txt if t.split()[0].replace(".", "").isdigit()]
    assert temps == sorted(temps) and all("." not in t.split()[0] for t in txt)
    plt.close(fig)


def test_mr_project_many_loops_gets_a_colourbar(mixed):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig = render_kind(mixed, "resistivity_mr_pct", None, GlobalStyle(style_preset="project"))
    assert any(a.get_label() == "<colorbar>" for a in fig.axes)
    plt.close(fig)


def test_cli_style_preset(tmp_path):
    out = tmp_path / "p"
    r = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot",
                        str(EX / "hall_mixed_sweeps.dat"), "--plot-kind", "resistivity_kohler",
                        "--style-preset", "project", "--out", str(out)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode in (0, 11), r.stderr
    assert (tmp_path / "p.png").exists()
    bad = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot",
                          str(EX / "hall_mixed_sweeps.dat"), "--style-preset", "fancy",
                          "--out", str(out)], capture_output=True, text=True, cwd=ROOT)
    assert bad.returncode != 0
