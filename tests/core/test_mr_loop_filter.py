"""R15: select MR loops by held-temperature range (PlotSpec.mr_loops_T, CLI --mr-loops-t LO:HI)
and/or exclude loops by index (PlotSpec.mr_exclude_loops, CLI --mr-exclude-loops I,J; the
0-based position of the loop in each bridge's rho_h_curves, as in the JSON). On the MR loop
kinds, MR(T) and Kohler. Loops left out are named in the note above the figure and in a
"MR display:" warning, never dropped silently. Display only. Synthetic data only."""
import json
import pathlib
import subprocess
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import _plotted_data_lines, render_kind
from cryosweep_core.plotting.spec import PlotSpec
from cryosweep_core.registry import build_default_registry

ROOT = pathlib.Path(__file__).resolve().parents[2]
MIXED = ROOT / "examples" / "hall_mixed_sweeps.dat"
KINDS = ["resistivity_mr", "resistivity_mr_pct", "resistivity_mr_pct_t", "resistivity_kohler"]


@pytest.fixture(scope="module")
def mixed():
    cfg = RunConfig.load(resistivity={"exclude_hall_channel": False})
    return analyze_file(load_dat(MIXED), cfg, build_default_registry())


def _temps(res):
    return [c["held_temp_k"] for c in res.data["bridges"][0]["rho_h_curves"]]


def _labels(fig):
    return [ln.get_label() for ln in _plotted_data_lines(fig.axes[0])]


def _note(fig):
    fig.canvas.draw()
    return __import__('cryosweep_core.plotting.render', fromlist=['figure_caption']).figure_caption(fig)._variants[0]  # T1: the caption below (full)


def test_spec_defaults_off():
    s = PlotSpec()
    assert s.mr_loops_T is None and s.mr_exclude_loops is None
    with pytest.raises(ValueError):
        PlotSpec(mr_loops_T=(20.0, 2.0))
    with pytest.raises(ValueError):
        PlotSpec(mr_exclude_loops=[-1])


@pytest.mark.parametrize("kind", KINDS)
def test_no_filter_is_the_unfiltered_figure(mixed, kind, tmp_path):
    a = render_kind(mixed, kind, PlotSpec())
    b = render_kind(mixed, kind, PlotSpec(mr_loops_T=None, mr_exclude_loops=None))
    pa, pb = tmp_path / "a.png", tmp_path / "b.png"
    a.savefig(pa); b.savefig(pb)
    assert pa.read_bytes() == pb.read_bytes()


@pytest.mark.parametrize("kind", ["resistivity_mr", "resistivity_mr_pct", "resistivity_kohler"])
def test_t_range_keeps_only_loops_inside(mixed, kind):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fig = render_kind(mixed, kind, PlotSpec(mr_loops_T=(15.0, 60.0)))
    labs = " ".join(_labels(fig))
    for t in _temps(mixed):
        assert (f" {t:.1f} K" in " " + labs) == (15.0 <= t <= 60.0)
    assert "15–60 K" in _note(fig)
    assert any(str(w.message).startswith("MR display: loop filter") for w in rec)


def test_exclude_by_index_is_named(mixed):
    temps = _temps(mixed)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fig = render_kind(mixed, "resistivity_mr_pct", PlotSpec(mr_exclude_loops=[1, 3]))
    labs = " ".join(_labels(fig))
    assert f" {temps[1]:.1f} K" not in labs and f" {temps[3]:.1f} K" not in labs
    assert f"{temps[0]:.1f} K" in labs
    note = _note(fig)
    assert "#1" in note and "#3" in note
    msg = [str(w.message) for w in rec if "loop filter" in str(w.message)]
    assert msg and "#1" in msg[0] and f"{temps[1]:g} K" in msg[0]


def test_mr_t_drops_the_excluded_temperatures(mixed):
    temps = _temps(mixed)
    fig = render_kind(mixed, "resistivity_mr_pct_t", PlotSpec(mr_exclude_loops=[0]))
    xs = np.concatenate([np.asarray(ln.get_xdata(), float)
                         for ln in _plotted_data_lines(fig.axes[0])])
    assert temps[0] not in set(np.round(xs, 6))
    fig2 = render_kind(mixed, "resistivity_mr_pct_t",
                       PlotSpec(mr_fields_T=[1.0], mr_loops_T=(50.0, 400.0)))
    xs2 = np.concatenate([np.asarray(ln.get_xdata(), float)
                          for ln in _plotted_data_lines(fig2.axes[0])])
    assert xs2.size and xs2.min() >= 50.0


def test_filter_does_not_touch_the_result(mixed):
    n = len(mixed.data["bridges"][0]["rho_h_curves"])
    render_kind(mixed, "resistivity_mr_pct", PlotSpec(mr_loops_T=(15.0, 60.0)))
    assert len(mixed.data["bridges"][0]["rho_h_curves"]) == n


def test_cli_flags(tmp_path):
    out = tmp_path / "f.png"
    p = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot", str(MIXED),
                        "--plot-kind", "resistivity_mr_pct", "--out", str(out),
                        "--mr-loops-t", "15:60", "--mr-exclude-loops", "5"],
                       capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    js = json.loads(p.stdout)
    assert out.exists()
    assert any(w.startswith("MR display: loop filter") for w in js["warnings"])
    bad = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot", str(MIXED),
                          "--plot-kind", "resistivity_mr_pct", "--out", str(out),
                          "--mr-loops-t", "60"], capture_output=True, text=True,
                         encoding="utf-8", cwd=ROOT)
    assert bad.returncode != 0
