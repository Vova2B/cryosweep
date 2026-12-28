"""R12: adaptive temperature bins for the tdep role (display only).

RoleStyle.bin_segments = [[t_lo, t_hi, width_K], ...] replaces the single bin_k with piecewise
widths; bin_fine_center_K (+ bin_fine_halfwidth_K, bin_fine_width_K) adds a fine segment centred
on one temperature. None = today's bin_k. The existing rules hold: no binning on a short series,
never across a NaN break, never on an error-bar series. Synthetic data only.
"""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
from matplotlib.figure import Figure
from pydantic import ValidationError

from cryosweep_core.plotting import roles
from cryosweep_core.plotting.spec import GlobalStyle, RoleStyle


def _fig(x, y=None, err=False):
    fig = Figure()
    ax = fig.add_subplot(111)
    ax.set_xlabel("Temperature (K)")
    y = np.sin(np.asarray(x) / 7.0) if y is None else y
    if err:
        c = ax.errorbar(x, y, yerr=0.01 * np.ones_like(x), marker="o", ls="none")
        return fig, c.lines[0]
    ln, = ax.plot(x, y, marker="o", ls="none")
    return fig, ln


def _style(**tdep):
    base = GlobalStyle().tdep.model_dump()
    base.update(tdep)
    return GlobalStyle(tdep=RoleStyle(**base))


T = np.arange(2.0, 300.0001, 0.1)


def test_default_is_todays_single_bin_k():
    assert GlobalStyle().tdep.bin_segments is None
    assert GlobalStyle().tdep.bin_fine_center_K is None
    fig, ln = _fig(T)
    roles.apply_style_roles(fig, GlobalStyle())
    x = ln.get_xdata()
    assert np.median(np.diff(x)) == pytest.approx(2.0, abs=0.05)


def test_segments_set_the_width_piecewise():
    fig, ln = _fig(T)
    roles.apply_style_roles(fig, _style(bin_segments=[[2, 20, 0.5], [20, 300, 5]]))
    x = np.asarray(ln.get_xdata())
    lo, hi = x[x < 19.5], x[x > 21]
    assert np.median(np.diff(lo)) == pytest.approx(0.5, abs=0.02)
    assert np.median(np.diff(hi)) == pytest.approx(5.0, abs=0.1)


def test_readings_outside_every_segment_are_drawn_as_measured():
    fig, ln = _fig(T)
    roles.apply_style_roles(fig, _style(bin_segments=[[2, 100, 2]]))
    x = np.asarray(ln.get_xdata())
    above = x[x > 100.05]
    assert np.allclose(above, T[T > 100.05])


def test_fine_segment_centred_on_a_temperature():
    fig, ln = _fig(T)
    roles.apply_style_roles(fig, _style(bin_k=5.0, bin_fine_center_K=150.0,
                                        bin_fine_halfwidth_K=5.0, bin_fine_width_K=0.5))
    x = np.asarray(ln.get_xdata())
    near = x[(x > 146) & (x < 154)]
    far = x[x > 200]
    assert np.median(np.diff(near)) == pytest.approx(0.5, abs=0.02)
    assert np.median(np.diff(far)) == pytest.approx(5.0, abs=0.1)
    # a bin centred on 150 K: its mean x sits at 150
    assert np.min(np.abs(x - 150.0)) < 0.06


def test_short_series_is_not_binned():
    x0 = np.arange(0.4, 8.0, 0.05)                     # a chi'' peak over 0.4-8 K
    fig, ln = _fig(x0)
    roles.apply_style_roles(fig, _style(bin_segments=[[0, 10, 0.5]]))
    assert len(ln.get_xdata()) == x0.size


def test_never_across_a_nan_break_and_never_on_error_bars():
    x = T.copy(); x[500] = np.nan
    fig, ln = _fig(x)
    roles.apply_style_roles(fig, _style(bin_segments=[[2, 300, 2]]))
    assert len(ln.get_xdata()) == x.size
    fig, ln = _fig(T, err=True)
    roles.apply_style_roles(fig, _style(bin_segments=[[2, 300, 2]]))
    assert len(ln.get_xdata()) == T.size


def test_validation():
    with pytest.raises(ValidationError):
        RoleStyle(bin_segments=[[20, 2, 1]])
    with pytest.raises(ValidationError):
        RoleStyle(bin_segments=[[2, 20, 0]])
    with pytest.raises(ValidationError):
        RoleStyle(bin_fine_center_K=100.0)            # needs halfwidth and width


def test_parse_cli_segments():
    from cryosweep_core.plotting.roles import parse_bin_segments
    assert parse_bin_segments("2:20:0.5,20:300:2") == [[2.0, 20.0, 0.5], [20.0, 300.0, 2.0]]
    with pytest.raises(ValueError):
        parse_bin_segments("2:20")


def test_cli_bin_segments_flags(tmp_path):
    import json
    import pathlib
    import subprocess
    import sys
    root = pathlib.Path(__file__).resolve().parents[2]
    out = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot",
                          str(root / "examples" / "resistivity_superconductor.dat"),
                          "--bin-segments", "2:20:0.5,20:400:5", "--bin-fine", "10:2:0.25",
                          "--out", str(tmp_path / "f")],
                         cwd=root, capture_output=True, text=True, encoding="utf-8")
    env = json.loads(out.stdout)
    assert env["data"]["plot"], out.stderr
    bad = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot",
                          str(root / "examples" / "resistivity_superconductor.dat"),
                          "--bin-segments", "20:2:1", "--out", str(tmp_path / "g")],
                         cwd=root, capture_output=True, text=True, encoding="utf-8")
    assert bad.returncode != 0
