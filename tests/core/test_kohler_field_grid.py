"""R17: the Kohler plot honours the R11 field grid (PlotSpec/GlobalStyle.field_grid) as the MR
kinds do: each loop's genuine-pair even MR is averaged into the |B| bins of the one grid
(in tesla), placed at the bin's mean measured |B|, and only then divided by rho(0). Grid off
= the figure is unchanged. Synthetic data only."""
import pathlib

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.catalog import KOHLER_RHO_SCALE, series_resistivity_kohler
from cryosweep_core.plotting.render import _plotted_data_lines, render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

ROOT = pathlib.Path(__file__).resolve().parents[2]
GRID = [(2.0, 0.5), (9.0, 1.0)]


@pytest.fixture(scope="module")
def dense():
    cfg = RunConfig.load(resistivity={"exclude_hall_channel": False})
    return analyze_file(load_dat(ROOT / "examples" / "hall_field_sweeps.dat"), cfg,
                        build_default_registry())


def test_series_on_the_grid(dense):
    raw = series_resistivity_kohler(dense)
    got = series_resistivity_kohler(dense, field_grid=GRID)
    assert [s.key for s in raw] == [s.key for s in got]
    for a, b in zip(raw, got):
        assert 0 < len(b.x) < len(a.x)
        # the scale of x is unchanged: bin means of B/rho0 lie inside the raw range
        assert min(a.x) <= min(b.x) and max(b.x) <= max(a.x) + 1e-12
        # every bin holds the mean of its readings: the mean MR stays inside the raw range
        assert min(a.y) - 1e-9 <= min(b.y) and max(b.y) <= max(a.y) + 1e-9
        # at most one point per non-empty |B| bin
        assert len(b.x) <= 2 / 0.5 + (9 - 2) / 1.0 + 2


def test_rendered_kohler_uses_the_grid(dense):
    n0 = sum(len(ln.get_xdata()) for ln in
             _plotted_data_lines(render_kind(dense, "resistivity_kohler", PlotSpec()).axes[0]))
    fig = render_kind(dense, "resistivity_kohler", PlotSpec(field_grid=GRID))
    n1 = sum(len(ln.get_xdata()) for ln in _plotted_data_lines(fig.axes[0]))
    assert 0 < n1 < n0
    # the GlobalStyle grid works the same way
    fig2 = render_kind(dense, "resistivity_kohler", PlotSpec(), GlobalStyle(field_grid=GRID))
    assert sum(len(ln.get_xdata()) for ln in _plotted_data_lines(fig2.axes[0])) == n1


def test_grid_off_is_unchanged(dense, tmp_path):
    a = render_kind(dense, "resistivity_kohler", PlotSpec())
    b = render_kind(dense, "resistivity_kohler", PlotSpec(field_grid=None))
    pa, pb = tmp_path / "a.png", tmp_path / "b.png"
    a.savefig(pa); b.savefig(pb)
    assert pa.read_bytes() == pb.read_bytes()
