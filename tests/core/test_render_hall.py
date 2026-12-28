import pathlib, pytest
from tests.core.conftest import real_data, require_manifest
from cryosweep_core.io.loader import load_dat
from cryosweep_core.config import RunConfig
from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.registry import build_default_registry
from cryosweep_core.plotting.spec import PlotSpec
from cryosweep_core.plotting.catalog import BUILTIN_PLOTKINDS
from cryosweep_core.plotting.render import render_for, render_kind

FIX = pathlib.Path(__file__).parent / "fixtures"
KINDS = {k.key: k for k in BUILTIN_PLOTKINDS}

def _hall():
    return analyze_file(load_dat(str(FIX / "hall_synth.dat")),
                        RunConfig.load(probe_override="hall", hall={"hall_channel": 1, "thickness_mm": 0.5}),
                        build_default_registry())

def test_render_for_hall_is_rh_t():
    fig = render_for(_hall(), PlotSpec())
    ax = fig.axes[0]
    assert r"R$_\mathrm{H}$" in ax.get_ylabel() and ax.get_xlabel() == "Temperature (K)"  # R9 r7
    assert len(ax.lines) >= 1

def test_mobility_kind_gated_when_absent():
    res = _hall()                                      # no longitudinal data -> no mobility
    if KINDS["hall_mobility_t"].series(res) == []:
        with pytest.raises(ValueError):
            render_kind(res, "hall_mobility_t", PlotSpec())
    else:
        assert len(render_kind(res, "hall_mobility_t", PlotSpec()).axes[0].lines) >= 1


def test_degenerate_rh_axis_is_padded():
    """R_H constant to ~3e-15 relative leaves the axis with no scale; AutoLocator +
    ScalarFormatter then emit a 17-significant-digit tick label ('-3.0000000000000004').
    Measured on both affected entries at rel-span 3.31e-15."""
    require_manifest()
    import pathlib, sys
    TOOLS = pathlib.Path(__file__).resolve().parents[2] / "tools"
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    import matplotlib.pyplot as plt
    import pq_compare

    for eid in ("hall_tdep_summary", "hall_tdep_rh_n_twin"):
        entry = dict([e for e in pq_compare._load_manifest() if e.get("id") == eid][0])
        # The manifest points these entries at the noiseless fixture, which publishes no
        # carrier density since the residual-sigma floor (a float-noise sigma is not an
        # uncertainty estimate) -- so both kinds have no n series there. The std fixture
        # has the same geometry (same 3.31e-15 R_H span) plus the instrument sigma that
        # resolves it; the manifest itself is outside this repository.
        entry["dat"] = "tests/core/fixtures/hall_tdep_std_synth.dat"
        fig, status = pq_compare._render_v2(entry)
        assert fig is not None, status
        fig.canvas.draw()
        fails = [f for f in pq_compare._check_fig(entry, fig, status) if "DEGENERATE" in f]
        plt.close(fig)
        assert not fails, (eid, fails)


def test_padding_is_noop_on_healthy_axis():
    """The pad must not touch an axis that already has a real span."""
    if real_data("res") is None:
        pytest.skip("local-only measurement file for key 'res' is not available")
    import pathlib, sys
    TOOLS = pathlib.Path(__file__).resolve().parents[2] / "tools"
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    import matplotlib.pyplot as plt
    import pq_compare

    entry = [e for e in pq_compare._load_manifest() if e.get("id") == "hall_rh_t"][0]
    fig, status = pq_compare._render_v2(entry)
    assert fig is not None, status
    fig.canvas.draw()
    fails = [f for f in pq_compare._check_fig(entry, fig, status) if "DEGENERATE" in f]
    plt.close(fig)
    assert not fails, fails


# U2c: the scale+offset header ('1e-8+9.999999e-1') on Hall T-dependence axes. Every linear
# Hall T-dependence y-axis carries absolute tick values (no offset); a log axis keeps its
# log formatter.
_HALL_T_KINDS = ("hall_rh_t", "hall_mobility_t", "hall_n_t", "hall_r2_t",
                 "hall_tdep_RH_T", "hall_tdep_n_T", "hall_tdep_mobility_T", "hall_tdep_J_T")


def _tdep():
    from cryosweep_core.analyzers.hall_tempdep import HallTempDepAnalyzer
    return HallTempDepAnalyzer().analyze(
        load_dat(str(FIX / "hall_tdep_std_synth.dat")),
        RunConfig(hall={"hall_channel": 1, "thickness_mm": 0.05, "longitudinal_channel": 2}))


def test_r2_axis_has_no_offset_header():
    fig = render_kind(_hall(), "hall_r2_t", PlotSpec())   # R^2 ~ 1 - 1e-8: offset engaged
    fig.canvas.draw()
    assert fig.axes[0].yaxis.get_offset_text().get_text() in ("",) or \
        "+" not in fig.axes[0].yaxis.get_offset_text().get_text()


@pytest.mark.parametrize("src", ["hall", "tdep"])
def test_hall_t_kinds_linear_axes_carry_no_offset(src):
    from matplotlib.ticker import ScalarFormatter
    res = _hall() if src == "hall" else _tdep()
    rendered = 0
    for kind in _HALL_T_KINDS:
        if not KINDS[kind].series(res):
            continue
        ax = render_kind(res, kind, PlotSpec()).axes[0]
        ax.figure.canvas.draw()
        fmt = ax.yaxis.get_major_formatter()
        if ax.get_yscale() == "linear":
            assert isinstance(fmt, ScalarFormatter) and not fmt.get_useOffset(), kind
            assert "+" not in ax.yaxis.get_offset_text().get_text(), kind
        else:                                   # log n(T): untouched log formatter
            assert not type(fmt) is ScalarFormatter, kind
        rendered += 1
    assert rendered >= 3


def _labels_inside_figure(fig):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    ax = fig.axes[0]
    texts = []
    for labels, locs, (lo, hi) in ((ax.get_yticklabels(), ax.get_yticks(), ax.get_ylim()),
                                   (ax.get_xticklabels(), ax.get_xticks(), ax.get_xlim())):
        lo, hi = min(lo, hi), max(lo, hi)
        texts += [t for t, v in zip(labels, locs)       # ticks inside the view are drawn
                  if t.get_visible() and t.get_text() and lo <= v <= hi]
    texts.append(ax.yaxis.label)
    for t in texts:
        bb = t.get_window_extent(rend)
        assert bb.x0 >= -0.5 and bb.x1 <= W + 0.5 and bb.y0 >= -0.5 and bb.y1 <= H + 0.5, \
            t.get_text()


def test_r2_kind_plots_one_minus_r2_with_short_labels():
    """R^2 ~ 1 - 5e-8 printed as nine-digit ticks (0.999999955) clipped at the left edge.
    The panel shows 1 - R^2 instead: the misfit itself, under a short scale header."""
    res = _hall()
    s = KINDS["hall_r2_t"].series(res)[0]
    fig = render_kind(res, "hall_r2_t", PlotSpec())
    ax = fig.axes[0]
    assert ax.get_ylabel().startswith("1 − R²")
    import numpy as np
    assert np.allclose(ax.lines[0].get_ydata(), 1.0 - np.asarray(s.y))
    _labels_inside_figure(fig)
    import re
    plain = [re.sub(r"\$|\\mathdefault\{|\}", "", t.get_text()) for t in ax.get_yticklabels()]
    assert max(len(p) for p in plain) <= 6, plain


@pytest.mark.parametrize("src", ["hall", "tdep"])
def test_hall_t_kinds_tick_labels_inside_figure(src):
    res = _hall() if src == "hall" else _tdep()
    for kind in _HALL_T_KINDS:
        if KINDS[kind].series(res):
            _labels_inside_figure(render_kind(res, kind, PlotSpec()))
