"""R16: on the MR loop kinds and Kohler the marker edge follows the series line colour (the
temperature colour) instead of black, and the light viridis end is clipped the same way as on
the other temperature-coloured (ordered-family) figures, so no curve is pale yellow on white.
PlotSpec.loop_lines_only (CLI --lines-only) draws the loops as lines without markers.
Synthetic data only."""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import numpy as np
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import (_ORDERED_CMAP_SPAN, _plotted_data_lines,
                                            render_kind)
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIXT = ROOT / "tests" / "core" / "fixtures"
LOOP_KINDS = ["resistivity_mr", "resistivity_mr_pct", "resistivity_kohler"]


def _an(path):
    cfg = RunConfig.load(resistivity={"exclude_hall_channel": False})
    return analyze_file(load_dat(path), cfg, build_default_registry())


@pytest.fixture(scope="module")
def mixed():
    return _an(ROOT / "examples" / "hall_mixed_sweeps.dat")


def _lum(c):
    r, g, b, _a = mcolors.to_rgba(c)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


@pytest.mark.parametrize("kind", LOOP_KINDS)
def test_marker_edge_is_the_line_colour(mixed, kind):
    fig = render_kind(mixed, kind, PlotSpec())
    lines = [ln for ln in _plotted_data_lines(fig.axes[0])
             if ln.get_marker() not in (None, "None", "none", "")]
    assert lines
    for ln in lines:
        assert mcolors.to_rgba(ln.get_markeredgecolor()) == mcolors.to_rgba(ln.get_color())
    leg = fig.axes[0].get_legend()
    if leg is not None:
        for h in leg.legend_handles:
            if hasattr(h, "get_markeredgecolor") and h.get_marker() not in ("None", None, ""):
                assert mcolors.to_rgba(h.get_markeredgecolor()) == mcolors.to_rgba(h.get_color())


@pytest.mark.parametrize("kind", LOOP_KINDS)
def test_no_pale_yellow_end(mixed, kind):
    """The palest colour is no lighter than the ordered-family clip (viridis at the top of
    _ORDERED_CMAP_SPAN), the same span the other T-coloured figures use."""
    limit = _lum(matplotlib.colormaps["viridis"](_ORDERED_CMAP_SPAN[1])) + 1e-3
    fig = render_kind(mixed, kind, PlotSpec())
    for ln in _plotted_data_lines(fig.axes[0]):
        assert _lum(ln.get_color()) <= limit


def test_user_edge_colour_still_wins(mixed):
    fig = render_kind(mixed, "resistivity_mr_pct", PlotSpec(), GlobalStyle(edge_color="black"))
    for ln in _plotted_data_lines(fig.axes[0]):
        if ln.get_marker() not in (None, "None", "none", ""):
            assert mcolors.to_rgba(ln.get_markeredgecolor()) == mcolors.to_rgba("black")


def test_lines_only_default_off():
    assert PlotSpec().loop_lines_only is False


@pytest.mark.parametrize("kind", LOOP_KINDS)
def test_lines_only_draws_lines_without_markers(mixed, kind):
    fig = render_kind(mixed, kind, PlotSpec(loop_lines_only=True))
    for ln in _plotted_data_lines(fig.axes[0]):
        assert ln.get_marker() in (None, "None", "none", "")
        assert ln.get_linestyle() not in ("None", "none", "", " ")
    leg = fig.axes[0].get_legend()
    if leg is not None:
        for h in leg.legend_handles:
            if hasattr(h, "get_marker"):
                assert h.get_marker() in (None, "None", "none", "")


def test_cli_lines_only(tmp_path):
    import json
    import subprocess
    import sys
    out = tmp_path / "f.png"
    p = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot",
                        str(FIXT / "rho_mr_fm_synth.dat"), "--plot-kind", "resistivity_mr_pct",
                        "--lines-only", "--out", str(out)], capture_output=True, text=True,
                       encoding="utf-8", cwd=ROOT)
    assert json.loads(p.stdout)["data"]["plot"], p.stderr
