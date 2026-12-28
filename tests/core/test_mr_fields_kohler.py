"""R14: MR(T) at fixed fields and the Kohler plot, both from the branch-paired even part.

PlotSpec.mr_fields_T = [1, 3, 5] draws one MR(T) series per field on resistivity_mr_pct_t, the
even MR at that |B| by the common-field interpolation (each sign linear in |B|, averaged); a
loop that does not reach the field is declined, never extrapolated. resistivity_kohler draws
MR_even against B/rho(0) (rho(0) = the remanent-pair baseline), one series per temperature.
Synthetic data only.
"""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from cryosweep_core.plotting.catalog import (BUILTIN_PLOTKINDS, get_kind,
                                             series_mr_at_fields, series_resistivity_kohler)
from cryosweep_core.plotting.render import _plotted_data_lines, render_kind
from cryosweep_core.plotting.spec import PlotSpec
from tests.core.test_resistivity_mr_common_field import LOOPS, _analyze, quad, write_loops


@pytest.fixture(scope="module")
def loops(tmp_path_factory):
    return _analyze(write_loops(tmp_path_factory.mktemp("r14") / "mr_r14_synth.dat", LOOPS))


def test_default_is_off():
    assert PlotSpec().mr_fields_T is None


def test_mr_at_fixed_fields_matches_the_true_even_mr(loops):
    got = series_mr_at_fields(loops, [1.0, 3.0, 5.0])
    assert len(got) == 3
    for s, b in zip(got, (1.0, 3.0, 5.0)):
        assert s.x == sorted(s.x) and len(s.x) == len(LOOPS)
        for T, mr in zip(s.x, s.y):
            # the pickup is odd and removed; the residue is the 0.25 T interpolation chord
            assert mr == pytest.approx(100 * quad(T) * b * b, abs=0.02 + 1e-3 * b * b)


def test_a_loop_short_of_the_field_is_declined(loops):
    (s,) = series_mr_at_fields(loops, [8.0])
    assert sorted(round(t) for t in s.x) == [10, 20]          # the 5 T loops stop short


def test_mr_fields_render_one_series_per_field(loops):
    fig = render_kind(loops, "resistivity_mr_pct_t", PlotSpec(mr_fields_T=[1.0, 3.0, 5.0]))
    ax = fig.axes[0]
    assert len(_plotted_data_lines(ax)) == 3
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any("1 T" in lab for lab in labels) and any("5 T" in lab for lab in labels)
    assert "even" in ax.get_ylabel()


def test_kohler_series(loops):
    got = series_resistivity_kohler(loops)
    assert len(got) == len(LOOPS)
    for s in got:
        T = float(s.label.split()[0])
        x, y = np.asarray(s.x), np.asarray(s.y)
        assert np.all(x >= 0) and np.all(np.diff(x) > 0)
        rho0_uohmcm = 100.0 * 1e6                            # R0 = 1 ohm -> 100 Ohm*cm
        b = x * rho0_uohmcm
        # only genuine pairs (down(+B), return(-B)): no virgin-paired low-field artefact
        assert np.allclose(y, 100 * quad(T) * b ** 2, atol=0.02)


def test_kohler_registered_with_a_label_and_renders(loops):
    k = get_kind("resistivity_kohler")
    assert k.probe == "resistivity" and "Kohler" in k.label
    assert k in BUILTIN_PLOTKINDS
    fig = render_kind(loops, "resistivity_kohler", PlotSpec())
    ax = fig.axes[0]
    assert "ρ(0)" in ax.get_xlabel() and "MR" in ax.get_ylabel()
    assert len(_plotted_data_lines(ax)) == len(LOOPS)


def test_kohler_unavailable_without_an_even_part(tmp_path):
    res = _analyze(write_loops(tmp_path / "off_synth.dat", LOOPS), mr_symmetrization=False)
    assert series_resistivity_kohler(res) == []


def test_cli_mr_fields(tmp_path):
    import json
    import pathlib
    import subprocess
    import sys
    root = pathlib.Path(__file__).resolve().parents[2]
    p = write_loops(tmp_path / "cli_synth.dat", LOOPS, pickup=False)
    out = subprocess.run([sys.executable, "-m", "cryosweep_cli", "plot", str(p),
                          "--plot-kind", "resistivity_mr_pct_t", "--mr-fields", "1,3,5",
                          "--out", str(tmp_path / "f")],
                         cwd=root, capture_output=True, text=True, encoding="utf-8")
    env = json.loads(out.stdout)
    assert env["data"]["plot"], out.stderr
