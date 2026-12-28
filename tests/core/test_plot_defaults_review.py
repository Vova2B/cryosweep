"""Figure defaults after the 2026-11-14 CLI review (F1, F2) and the owner's answers.

F1: the default robust view clipped measured physics off the axis on the flagship examples
(chi(2 K), the zero-resistance state, the semiconductor below 118 K). Owner: off by default
for every kind, opt-in through the style.

F2: the owner's style -- open 5 pt circles averaged in 2 K bins for temperature
dependences, a thin line for dense field loops, open 4 pt circles with a thin line for sparse
field sweeps -- is the shipped default, expressed as named style roles in GlobalStyle.
"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.render import render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"
_CACHE = {}


def _res(name, **cfg):
    key = (name, tuple(sorted(cfg.items())))
    if key not in _CACHE:
        _CACHE[key] = analyze_file(load_dat(str(EX / name)), RunConfig.load(**cfg),
                                   build_default_registry())
    return _CACHE[key]


def _data_lines(ax):
    return [ln for ln in ax.get_lines() if ln.get_marker() not in (None, "None", "", " ")]


def test_robust_view_is_off_by_default():
    assert GlobalStyle().robust_view is False


@pytest.mark.parametrize("name, kind", [
    ("magnetization_vsm.dat", "vsm_chi_t"),
    ("resistivity_superconductor.dat", "resistivity_rho_t"),
    ("resistivity_semiconductor.dat", "resistivity_rho_t"),
])
def test_default_figure_keeps_every_measured_point_on_the_axis(name, kind):
    import matplotlib.pyplot as plt
    res = _res(name)
    fig = render_kind(res, kind, PlotSpec(), GlobalStyle())
    try:
        ax = fig.axes[0]
        lo, hi = sorted(ax.get_ylim())
        for ln in ax.get_lines():
            y = np.asarray(ln.get_ydata(), float)
            y = y[np.isfinite(y)]
            if y.size:
                assert y.min() >= lo - 1e-12 * abs(lo) and y.max() <= hi + 1e-12 * abs(hi), \
                    (ln.get_label(), y.min(), y.max(), lo, hi)
    finally:
        plt.close(fig)


def test_temperature_dependence_uses_open_5pt_circles_in_2K_bins():
    import matplotlib.pyplot as plt
    res = _res("magnetization_vsm.dat")
    raw_t = np.asarray(res.data["temperature"], float)
    fig = render_kind(res, "vsm_chi_t", PlotSpec(), GlobalStyle())
    try:
        lines = _data_lines(fig.axes[0])
        assert lines
        for ln in lines:
            assert ln.get_markerfacecolor() == "none"
            assert ln.get_markersize() == pytest.approx(5.0)
            assert ln.get_linestyle() in ("None", "none", "")
            x = np.sort(np.asarray(ln.get_xdata(), float))
            assert x.size < raw_t.size                   # averaged, not every raw row
            assert np.all(np.diff(x) > 1.0)              # one point per 2 K bin
    finally:
        plt.close(fig)


def test_dense_field_loop_is_a_thin_line_without_markers():
    import matplotlib.pyplot as plt
    from cryosweep_core.plotting.roles import apply_style_roles
    fig, ax = plt.subplots()
    h = np.concatenate([np.linspace(-9e4, 9e4, 400), np.linspace(9e4, -9e4, 400)])
    ax.plot(h, np.tanh(h / 2e4), marker="o", ls="none", ms=3, label="5 K")
    ax.plot([0, 1e4], [0, 1], ls="--", label="fit")                # no marker: untouched
    ax.set_xlabel("Field (Oe)")
    ax.legend()
    apply_style_roles(fig, GlobalStyle())
    loop, fit = ax.get_lines()
    assert loop.get_marker() in (None, "None", "", " ")
    assert loop.get_linestyle() == "-" and loop.get_linewidth() == pytest.approx(1.0)
    assert len(loop.get_xdata()) == 800                             # loops are never binned
    assert fit.get_linestyle() == "--"
    plt.close(fig)


def test_multifield_vsm_loops_are_drawn_as_sparse_sweeps():
    """22 points per loop on the synthetic example: sparse (open 4 pt + line)."""
    import matplotlib.pyplot as plt
    res = _res("magnetization_vsm_multifield.dat")
    fig = render_kind(res, "vsm_mh", PlotSpec(), GlobalStyle())
    try:
        lines = _data_lines(fig.axes[0])
        assert lines
        for ln in lines:
            assert ln.get_markerfacecolor() == "none"
            assert ln.get_markersize() == pytest.approx(4.0)
            assert ln.get_linestyle() == "-"
    finally:
        plt.close(fig)


def test_sparse_field_sweep_is_open_4pt_circles_with_a_line():
    import matplotlib.pyplot as plt
    res = _res("heat_capacity_multifield.dat")
    fig = render_kind(res, "hc_gamma_vs_field", PlotSpec(), GlobalStyle())
    try:
        # this kind encodes "not identifiable" with open markers: roles leave it alone
        assert any(ln.get_markerfacecolor() != "none" for ln in _data_lines(fig.axes[0]))
    finally:
        plt.close(fig)
    from cryosweep_core.plotting.roles import apply_style_roles
    fig, ax = plt.subplots()
    ax.plot(np.linspace(-9e4, 9e4, 12), np.arange(12.0), marker="o", ls="none", ms=3.0,
            label="a")
    ax.set_xlabel("Field (Oe)")
    apply_style_roles(fig, GlobalStyle())
    ln = _data_lines(ax)[0]
    assert ln.get_markerfacecolor() == "none" and ln.get_markersize() == pytest.approx(4.0)
    assert ln.get_linestyle() == "-"
    plt.close(fig)


def test_roles_can_be_switched_off():
    import matplotlib.pyplot as plt
    res = _res("magnetization_vsm.dat")
    fig = render_kind(res, "vsm_chi_t", PlotSpec(), GlobalStyle(style_roles=False))
    try:
        ln = _data_lines(fig.axes[0])[0]
        assert ln.get_markerfacecolor() != "none"
        assert len(ln.get_xdata()) == len(res.data["temperature"])
    finally:
        plt.close(fig)


def test_role_style_is_configurable_from_a_style_file():
    s = GlobalStyle.model_validate({"tdep": {"marker_size": 6, "bin_k": 1.0,
                                             "marker_fill": "filled"}})
    assert s.tdep.marker_size == 6 and s.tdep.bin_k == 1.0 and s.tdep.marker_fill == "filled"


def test_legend_handles_follow_the_role_style():
    import matplotlib.pyplot as plt
    res = _res("resistivity_superconductor.dat")
    fig = render_kind(res, "resistivity_rho_t", PlotSpec(), GlobalStyle())
    try:
        leg = fig.axes[0].get_legend() or (fig.legends[0] if fig.legends else None)
        assert leg is not None
        hs = [h for h in leg.legend_handles
              if hasattr(h, "get_marker") and h.get_marker() not in (None, "None", "")]
        assert hs and all(h.get_markerfacecolor() == "none" for h in hs)
    finally:
        plt.close(fig)
