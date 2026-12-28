"""R11: symmetric field grid for loop plots (display only).

`field_grid = [[bmax_T, step_T], ...]` (PlotSpec / GlobalStyle; None = off) averages each
branch's readings into bins centred on one fixed grid shared by +B and -B. Even/odd parts pair
down(+c) with return(-c). The grid is never denser than the native field step. Synthetic data.
"""
import pathlib
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting import fieldgrid as fg
from cryosweep_core.plotting.render import render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

FIXT = pathlib.Path(__file__).resolve().parent / "fixtures"


@pytest.fixture(scope="module")
def fm():
    return analyze_file(load_dat(FIXT / "rho_mr_fm_synth.dat"), RunConfig.load(),
                        build_default_registry())


def _data_lines(fig):
    from cryosweep_core.plotting.render import _plotted_data_lines
    return [ln for ax in fig.axes for ln in _plotted_data_lines(ax)]


def test_parse_and_build_grid_is_symmetric_dense_low_sparse_high():
    g = fg.parse_field_grid("2:0.1, 9:0.5")
    assert g == [[2.0, 0.1], [9.0, 0.5]]
    c, notes = fg.build_grid(g, 9.0)
    assert notes == []
    assert np.allclose(c, -c[::-1])                      # one grid for +B and -B
    pos = c[c >= -1e-12]
    assert pos[0] == 0.0
    assert np.allclose(np.diff(pos[pos <= 2.0 + 1e-9]), 0.1)
    assert np.allclose(np.diff(pos[pos >= 2.0 - 1e-9]), 0.5)
    assert pos[-1] == pytest.approx(9.0)


def test_parse_rejects_bad_pairs():
    for bad in ("2", "2:-0.1", "0:0.1", ""):
        with pytest.raises(ValueError):
            fg.parse_field_grid(bad)


def test_grid_continues_past_last_segment_at_its_step():
    c, _ = fg.build_grid([[1.0, 0.25]], 2.0)
    assert c.max() == pytest.approx(2.0)


def test_finer_than_native_step_is_raised_with_a_warning():
    b = np.arange(0, 5.0001, 0.25)
    c, notes = fg.build_grid([[2.0, 0.1], [5.0, 0.5]], 5.0, [b])
    assert notes and "raised" in notes[0]
    pos = c[c >= 0]
    assert np.allclose(np.diff(pos[pos <= 2.0 + 1e-9]), 0.25)


def test_split_branches_virgin_down_return():
    x = np.concatenate([np.arange(0, 5.01, 0.5), np.arange(4.5, -5.01, -0.5),
                        np.arange(-4.5, 0.01, 0.5)])
    br = fg.split_branches(x)
    assert len(br) == 3
    assert sum(b.size for b in br) == x.size               # every reading once


def test_bin_on_grid_averages_per_branch_and_skips_empty_bins():
    x = np.array([0.0, 0.04, 0.5, 0.52, 0.48, 0.0])         # up then down (one reversal)
    y = np.array([1.0, 3.0, 5.0, 7.0, 9.0, 11.0])
    c, _ = fg.build_grid([[1.0, 0.5]], 1.0)
    bx, by, sp = fg.bin_on_grid(x, y, c)
    # branch 1 (up): B = 0 -> {1} (a reading at exactly 0 is its own point), 0.04 -> {3},
    # bin 0.5 -> {5, 7}; branch 2 (down): bin 0.5 -> {9}, B = 0 -> {11}. A point sits at the
    # mean measured |B| of its bin over the whole line: bin 0.5 = mean(0.5, 0.52, 0.48)
    assert np.allclose(bx, [0.0, 0.04, 0.5, 0.5, 0.0])
    assert by.tolist() == [1.0, 3.0, 6.0, 9.0, 11.0]
    assert sp.tolist() == [0.0, 0.0, 2.0, 0.0, 0.0]
    assert 1.0 not in bx                                    # empty bin skipped


def test_points_sit_at_the_mean_measured_abs_b_the_same_on_both_signs():
    # one reading per 0.1 T bin, 0.035-0.04 T below the grid value, down then return
    down = np.array([0.5, 0.365, 0.262, 0.16, 0.065, -0.04])
    ret = np.array([-0.5, -0.36, -0.265, -0.165, -0.06, 0.0])
    x = np.concatenate([down, ret]); y = np.abs(x)
    c, _ = fg.build_grid([[0.5, 0.1]], 0.5)
    bx, by, _sp = fg.bin_on_grid(x, y, c)
    # bin 0.2 holds |B| = 0.16 (down) and 0.165 (return): both drawn at +-0.1625
    assert 0.1625 in np.round(bx, 6) and -0.1625 in np.round(bx, 6)
    assert not np.any(np.isclose(np.abs(bx), 0.2))           # never at the grid value
    for m in (0.0625, 0.2635):                                # down(+c) / return(-c) pairs
        assert m in np.round(bx, 6) and -m in np.round(bx, 6)
    assert 0.0 in bx                                          # the reading at B = 0


def test_x_per_tesla_from_label():
    assert fg.x_per_tesla("Field (Oe)") == 1e4
    assert fg.x_per_tesla("μ0H (T)") == 1.0
    assert fg.x_per_tesla("H (kOe)") == 10.0
    assert fg.x_per_tesla("Temperature (K)") is None


def test_default_is_off():
    assert PlotSpec().field_grid is None and GlobalStyle().field_grid is None


def test_even_part_lands_on_the_symmetric_grid(fm):
    spec = PlotSpec(field_grid=[[1.0, 0.25], [5.0, 0.5]])
    fig = render_kind(fm, "resistivity_mr_pct", spec)
    c, _ = fg.build_grid(spec.field_grid, 5.0)
    for ln in _data_lines(fig):
        x = np.asarray(ln.get_xdata(), float) / 1e4          # Oe axis
        # each point inside its bin (the mean measured |B|, not the grid value)
        assert np.all(np.min(np.abs(x[:, None] - c[None, :]), axis=1) <= 0.25 + 1e-9)
        pos = sorted(np.round(x[x > 0], 6)); neg = sorted(np.round(-x[x < 0], 6))
        assert pos == neg                                    # same |B| on both signs


@pytest.mark.parametrize("fname", ["rho_mr_fm_synth.dat", "rho_mr_steep_synth.dat"])
def test_gridded_mirrored_curve_has_its_vertex_at_zero(fname):
    # steep: the down branch has no reading at 0 T (offset -0.04 T); the vertex is the
    # zero-field pair of the rho(0) baseline, MR_even(0) = 0 by definition
    cfg = RunConfig.load(resistivity={"exclude_hall_channel": False})
    res = analyze_file(load_dat(FIXT / fname), cfg, build_default_registry())
    for g in (None, [[1.0, 0.25], [5.0, 0.5]]):
        fig = render_kind(res, "resistivity_mr_pct", PlotSpec(field_grid=g))
        for ln in _data_lines(fig):
            x, y = np.asarray(ln.get_xdata()), np.asarray(ln.get_ydata())
            i = np.flatnonzero(x == 0)
            assert i.size == 1 and y[i[0]] == pytest.approx(0.0)    # MR_even(0) = 0


def test_even_bin_is_mean_of_the_even_part_in_that_bin(fm):
    from cryosweep_core.plotting.catalog import get_kind, select_series
    spec = PlotSpec(field_grid=[[5.0, 0.5]], mr_display="measured")   # the even part as measured
    s = select_series(get_kind("resistivity_mr_pct").series(fm), spec)[0]
    fig = render_kind(fm, "resistivity_mr_pct", spec)
    ln = _data_lines(fig)[0]
    c, _ = fg.build_grid(spec.field_grid, 5.0)
    ex, ey, _sp = fg.bin_on_grid(np.asarray(s.x) / 1e4, np.asarray(s.y), c)
    assert np.allclose(np.asarray(ln.get_xdata()) / 1e4, ex)
    assert np.allclose(np.asarray(ln.get_ydata()), ey)
    # one bin by hand: centre 1.0 T holds 0.75 < B <= 1.25 (an edge reading goes to the
    # smaller |c|), and centre -1.0 T the mirror of it
    x, y = np.asarray(s.x) / 1e4, np.asarray(s.y)
    m = (x > 0.75 + 1e-6) & (x <= 1.25 + 1e-6)
    mn = (x < -0.75 - 1e-6) & (x >= -1.25 - 1e-6)
    j = int(np.argmin(np.abs(ex + 1.0)))
    assert ey[j] == pytest.approx(y[mn].mean())
    i = int(np.argmin(np.abs(ex - 1.0)))
    assert ey[i] == pytest.approx(y[m].mean())


def test_raw_loop_keeps_branches_apart(fm):
    spec = PlotSpec(mr_parts="raw", field_grid=[[5.0, 0.625]])
    fig = render_kind(fm, "resistivity_mr_pct", spec)
    ln = _data_lines(fig)[0]
    x = np.asarray(ln.get_xdata(), float)
    # virgin (0 -> +5), down (+5 -> -5), return (-5 -> 0): three monotonic branches kept
    assert len(fg.split_branches(x)) == 3


def test_native_step_warning_surfaces_on_render(fm):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        render_kind(fm, "resistivity_mr_pct", PlotSpec(field_grid=[[2.0, 0.1], [5.0, 0.5]]))
    assert any("field grid" in str(w.message) and "raised" in str(w.message) for w in rec)


def test_style_level_grid_and_spec_override(fm):
    a = render_kind(fm, "resistivity_mr_pct", PlotSpec(),
                    GlobalStyle(field_grid=[[5.0, 0.5]]))
    b = render_kind(fm, "resistivity_mr_pct", PlotSpec(field_grid=[[5.0, 0.5]]))
    xa = [ln.get_xdata().tolist() for ln in _data_lines(a)]
    xb = [ln.get_xdata().tolist() for ln in _data_lines(b)]
    assert xa == xb
    c = render_kind(fm, "resistivity_mr_pct", PlotSpec(field_grid=[[5.0, 1.0]]),
                    GlobalStyle(field_grid=[[5.0, 0.5]]))
    assert len(_data_lines(c)[0].get_xdata()) < len(_data_lines(b)[0].get_xdata())


def test_temperature_axes_untouched():
    root = pathlib.Path(__file__).resolve().parents[2]
    res = analyze_file(load_dat(root / "examples" / "resistivity_superconductor.dat"),
                       RunConfig.load(), build_default_registry())
    plain = render_kind(res, "resistivity_rho_t", PlotSpec())
    gridded = render_kind(res, "resistivity_rho_t", PlotSpec(field_grid=[[5.0, 0.5]]))
    assert ([ln.get_xdata().tolist() for ln in _data_lines(plain)]
            == [ln.get_xdata().tolist() for ln in _data_lines(gridded)])


def test_display_only_series_unchanged(fm):
    from cryosweep_core.plotting.catalog import get_kind
    before = [s.x for s in get_kind("resistivity_mr_pct").series(fm)]
    render_kind(fm, "resistivity_mr_pct", PlotSpec(field_grid=[[5.0, 0.5]]))
    assert [s.x for s in get_kind("resistivity_mr_pct").series(fm)] == before


def test_cli_field_grid_flag_and_warning(tmp_path):
    import json
    import subprocess
    import sys
    root = pathlib.Path(__file__).resolve().parents[2]
    out = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot",
                          str(FIXT / "rho_mr_fm_synth.dat"), "--plot-kind", "resistivity_mr_pct",
                          "--field-grid", "2:0.1,5:0.5", "--out", str(tmp_path / "f")],
                         cwd=root, capture_output=True, text=True, encoding="utf-8")
    env = json.loads(out.stdout)
    assert env["data"]["plot"]
    assert any(w.startswith("field grid: ") for w in env["warnings"]), env["warnings"]
    bad = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot",
                          str(FIXT / "rho_mr_fm_synth.dat"), "--field-grid", "2",
                          "--out", str(tmp_path / "g")],
                         cwd=root, capture_output=True, text=True, encoding="utf-8")
    assert bad.returncode != 0
