"""O6i step 6: the owner's picks from the preview (owner, 2026-11-15).
tdep 5 pt / 2 K / open, loop line 1.0, sparse line 0.5 stay; sparse_max_points 60 -> 120;
hall_raw_vs_asym never restyled (its marker shapes mean +B / -B / asym); R_H(T) draws
markers only (no line through the series), keeping the hollow fallback-estimator markers."""
import pathlib
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from cryosweep_core.plotting.catalog import style_role_for
from cryosweep_core.plotting.roles import apply_style_roles
from cryosweep_core.plotting.spec import GlobalStyle

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _result(path, probe=None):
    from cryosweep_core.analyzers.dispatch import analyze_file
    from cryosweep_core.config import HallCfg, RunConfig
    from cryosweep_core.io.loader import load_dat
    from cryosweep_core.registry import build_default_registry
    cfg = RunConfig.load()
    if probe:
        cfg = cfg.model_copy(update={"probe_override": probe,
                                     "hall": HallCfg(hall_channel=1, thickness_mm=0.5)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return analyze_file(load_dat(str(path)), cfg, build_default_registry())


def _data_lines(fig):
    return [ln for ax in fig.axes for ln in ax.get_lines()
            if ln.get_marker() not in ("None", "none", "", None)]


def test_role_defaults_are_the_owner_picks():
    s = GlobalStyle()
    assert (s.tdep.marker_size, s.tdep.bin_k, s.tdep.marker_fill) == (5.0, 2.0, "open")
    assert s.loop.line_width == 1.0 and s.sparse.line_width == 0.5
    assert s.sparse_max_points == 120


@pytest.mark.parametrize("n,sparse", [(61, True), (119, True), (120, False), (400, False)])
def test_sparse_threshold_is_120_points(n, sparse):
    f, ax = plt.subplots()
    H = np.linspace(-9, 9, n)
    ax.plot(H, np.tanh(H), marker="o", ms=3.0, ls="-"); ax.set_xlabel("Magnetic Field (T)")
    apply_style_roles(f, GlobalStyle())
    ln = ax.get_lines()[0]; plt.close(f)
    if sparse:
        assert ln.get_marker() == "o" and ln.get_markersize() == pytest.approx(4.0)
        assert ln.get_linewidth() == pytest.approx(0.5)
    else:
        assert ln.get_marker() in ("None", "none") and ln.get_linewidth() == pytest.approx(1.0)


def test_hall_raw_vs_asym_keeps_its_marker_shapes():
    from cryosweep_core.plotting.render import render_kind
    assert style_role_for("hall_raw_vs_asym") is None
    r = _result(ROOT / "examples" / "hall_field_sweeps.dat", "hall")
    fig = render_kind([r], "hall_raw_vs_asym")
    shapes = {ln.get_marker() for ln in _data_lines(fig)}
    plt.close(fig)
    assert {"o", "s", "^"} <= shapes


def test_rh_t_draws_markers_only_and_keeps_the_hollow_fallback():
    from cryosweep_core.plotting.render import render_kind
    r = _result(ROOT / "tests" / "core" / "fixtures" / "hall_tdep_synth.dat", "hall_tdep")
    fig = render_kind([r], "hall_tdep_RH_T")
    data = _data_lines(fig); plt.close(fig)
    assert data
    assert all(ln.get_linestyle() in ("None", "none", "") for ln in data)
    fills = {str(ln.get_markerfacecolor()) == "none" for ln in data}
    assert fills == {True, False}            # trusted filled, fallback hollow: meaning kept


def test_rh_t_explicit_connect_still_draws_lines():
    from cryosweep_core.plotting.render import render_kind
    r = _result(ROOT / "tests" / "core" / "fixtures" / "hall_tdep_synth.dat", "hall_tdep")
    fig = render_kind([r], "hall_tdep_RH_T", style=GlobalStyle(connect_lines=True))
    data = _data_lines(fig); plt.close(fig)
    assert any(ln.get_linestyle() not in ("None", "none", "") for ln in data)
