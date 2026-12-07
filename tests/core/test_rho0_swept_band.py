"""Even-MR rho(0): the swept pair is the main value, the 0 T end reading gives a band.

Owner decision ("Both, swept is main"): the return scan -B_max -> 0 often ends with its last
SWEPT reading a little short of 0 T and then a separate reading at 0 T, taken after the magnet
has stopped (a field step that is not the sweep's own step). rho(0) = [down(0) + return(0)]/2
is computed twice:

* main (`rho_zero_field`, every MR value and figure): return(0) = the return's last swept
  reading, held (not extrapolated);
* second (`rho0_end0`, `*_end0` fields): return(0) = the 0 T end reading.

`rho0_band_min` / `rho0_band_max` span the two; `rho0_end_reading_rel_diff` = end0/main - 1
and flag `rho0_end_reading_differs` above a small threshold. A return that reaches 0 T on its
own sweep step has no separate end reading: the two coincide (band zero, no flag). The swept
reading obeys the down(0) bracket rule (at most 1.5 local steps from 0) or the MR declines.
Synthetic data only.
"""
import csv

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from cryosweep_core.analyzers.field_symmetrization import symmetrize_field_loop
from cryosweep_core.analyzers.resistivity import ResistivityAnalyzer
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.catalog import series_mr_at_fields, series_resistivity_kohler
from tests.core.test_mr_figure_r6 import _HEADER

R0 = 1.0
A = 0.004            # even MR = A * B^2 (B in T)
JUMP = 0.04          # the 0 T end reading sits 4 % above the swept curve
STEP = 0.25          # T
DT = 60.0            # s


def _grid(a, b, step):
    n = int(round(abs(b - a) / step))
    return np.round(np.linspace(a, b, n + 1), 6)


def _loop(ret_last=-0.10, end=0.0, jump=JUMP):
    """virgin 0 -> 5 T, down 5 -> -5 T (reads 0 T), return -5 T -> ret_last on the sweep grid
    (offset so its last reading is ret_last), then (if end is not None) one reading at `end`
    after the magnet stopped. Returns H (Oe), R, t (s)."""
    virgin = _grid(0.0, 5.0, STEP)
    down = _grid(5.0, -5.0, STEP)
    ret = np.round(np.arange(ret_last, -5.0 + 1e-9, -STEP)[::-1], 6)[1:]   # after -5 T
    B = np.concatenate([virgin, down[1:], ret])
    R = R0 * (1 + A * B ** 2)
    if end is not None:
        B = np.append(B, end)
        R = np.append(R, R0 * (1 + A * end ** 2) * (1 + jump))
    t = DT * np.arange(B.size)
    return B * 1e4, R, t


def _swept_truth(ret_last=-0.10):
    return 0.5 * (R0 + R0 * (1 + A * ret_last ** 2))


# ---- helper ------------------------------------------------------------------------------

def test_main_is_the_swept_pair_and_second_the_end_reading():
    s = symmetrize_field_loop(*_loop())
    main, end0 = _swept_truth(), 0.5 * (R0 + R0 * (1 + JUMP))
    assert s.rho_zero_field == pytest.approx(main, rel=1e-9)
    assert s.rho0_end0 == pytest.approx(end0, rel=1e-9)
    assert (s.rho0_band_min, s.rho0_band_max) == (pytest.approx(main), pytest.approx(end0))
    assert s.rho0_end_reading_rel_diff == pytest.approx(end0 / main - 1, rel=1e-9)
    assert "rho0_end_reading_differs" in s.flags
    down, ret = s.rho0_readings
    assert ret["how"] == "held" and ret["field_oe"] == pytest.approx(-1000.0)
    assert s.rho0_end_reading["field_oe"] == pytest.approx(0.0)
    assert s.rho_zero_field_source == "measured"
    assert s.rho_zero_field_max_abs_oe == pytest.approx(1000.0)


def test_every_mr_value_uses_the_main_rho0_and_end0_is_reported_beside_it():
    s = symmetrize_field_loop(*_loop())
    F, E = np.asarray(s.field), np.asarray(s.rho_even)
    np.testing.assert_allclose(s.mr_percent, (E / s.rho_zero_field - 1) * 100, rtol=1e-12)
    np.testing.assert_allclose(s.mr_percent_end0, (E / s.rho0_end0 - 1) * 100, rtol=1e-12)
    b = s.max_abs_field_oe / 1e4
    assert s.mr_percent_at_max_field == pytest.approx(
        100 * (R0 * (1 + A * b ** 2) / _swept_truth() - 1), abs=1e-6)
    assert s.mr_percent_at_max_field_end0 < s.mr_percent_at_max_field - 1.5   # 2 % in rho(0)


def test_return_ending_on_zero_by_sweep_has_no_band():
    s = symmetrize_field_loop(*_loop(ret_last=0.0, end=None))
    assert s.rho_zero_field == pytest.approx(R0, rel=1e-9)
    assert s.rho0_end0 == s.rho_zero_field
    assert s.rho0_band_min == s.rho0_band_max == s.rho_zero_field
    assert s.rho0_end_reading is None and s.rho0_end_reading_rel_diff == 0.0
    assert "rho0_end_reading_differs" not in s.flags
    assert s.mr_percent_end0 == s.mr_percent
    assert s.rho0_readings[1]["how"] == "measured"


def test_small_end_jump_is_a_band_without_the_flag():
    s = symmetrize_field_loop(*_loop(jump=1e-4))
    assert s.rho0_end_reading is not None
    assert 0 < s.rho0_end_reading_rel_diff < 1e-3
    assert "rho0_end_reading_differs" not in s.flags


def test_swept_reading_beyond_the_bracket_declines():
    # the sweep stops at -0.5 T (2 steps short of 0) and then jumps to 0 T
    s = symmetrize_field_loop(*_loop(ret_last=-0.5))
    assert s.applicable and s.rho_zero_field is None and s.mr_percent == []
    assert {"rho0_return_swept_beyond_bracket", "rho0_remanent_pair_missing",
            "rho0_unavailable"} <= set(s.flags)


def test_main_post_mean_baseline_has_no_band():
    s = symmetrize_field_loop(*_loop(), rho0_baseline="main_post_mean")
    assert s.rho0_end0 == s.rho_zero_field and s.rho0_end_reading is None


# ---- analyzer, scalar, MR(T), Kohler, CSV ------------------------------------------------

def _write(path):
    H, R, t = _loop()
    T = 10.0
    lines = [_HEADER.format(title=path.stem)]
    for ti, h, r in zip(t, H, R):
        lines.append(f",{ti:.1f},0,{T:.4f},{h:.4f},90.0,{r:.8e},{r:.8e},25,{r:.8e},{r:.8e}\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def res(tmp_path_factory):
    p = _write(tmp_path_factory.mktemp("band") / "rho_band_synth.dat")
    cfg = RunConfig.load(resistivity={"exclude_hall_channel": False, "mr_field_T": 3.0})
    return ResistivityAnalyzer().analyze(load_dat(str(p)), cfg)


def _curve(res):
    return res.data["bridges"][0]["rho_h_curves"][0]


def test_common_field_scalar_is_main_and_end0_beside_it(res):
    c = _curve(res)
    s = c["symmetrization"]
    r0, r0e = s["rho_zero_field"], s["rho0_end0"]
    assert r0 == pytest.approx(100 * _swept_truth(), rel=1e-6)       # Ohm-m column -> Ohm*cm
    m = c["mr_percent_at_common_field"]
    assert m == pytest.approx(100 * (R0 * (1 + A * 9) / _swept_truth() - 1), abs=0.01)   # chord on B^2
    assert c["mr_percent_at_common_field_end0"] == pytest.approx(
        ((1 + m / 100) * r0 / r0e - 1) * 100, rel=1e-9)


def test_mr_t_and_kohler_use_the_main_value(res):
    c = _curve(res)
    (s,) = [x for x in series_mr_at_fields(res, [3.0]) if x.key.startswith("b1:")]
    assert s.y[0] == pytest.approx(c["mr_percent_at_common_field"], rel=1e-12)
    ko = next(x for x in series_resistivity_kohler(res) if x.key.startswith("b1:"))
    r0 = c["symmetrization"]["rho_zero_field"] * 1e6         # uOhm*cm: the MAIN rho(0)
    B = np.asarray(ko.x) * r0
    j = int(np.argmin(np.abs(B - 3.0)))
    assert B[j] == pytest.approx(3.0, rel=1e-9)
    assert ko.y[j] == pytest.approx(c["mr_percent_at_common_field"], rel=1e-9)


def _csv_rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(ln for ln in f if not ln.startswith("#")))


def test_csv_carries_both_values(res, tmp_path):
    from cryosweep_core.io.export import export_result
    out = export_result(res, tmp_path / "out")
    rows = _csv_rows(out["mr_percent"])
    r = next(r for r in rows if r["channel"] == "1")
    c = _curve(res)
    s = c["symmetrization"]
    assert float(r["rho0_even (Ohm*cm)"]) == pytest.approx(s["rho_zero_field"])
    assert float(r["rho0_end0 (Ohm*cm)"]) == pytest.approx(s["rho0_end0"])
    assert float(r["rho0_band_min (Ohm*cm)"]) == pytest.approx(s["rho0_band_min"])
    assert float(r["rho0_band_max (Ohm*cm)"]) == pytest.approx(s["rho0_band_max"])
    assert float(r["rho0_end_reading_rel_diff"]) == pytest.approx(s["rho0_end_reading_rel_diff"])
    assert float(r["mr_percent_at_common_field_end0"]) == pytest.approx(
        c["mr_percent_at_common_field_end0"])
    assert float(r["mr_even_percent_at_max_field_end0"]) == pytest.approx(
        s["mr_percent_at_max_field_end0"])
    ev = _csv_rows(out["mr_even"])
    e = next(e for e in ev if e["channel"] == "1")
    assert float(e["rho0_end0 (Ohm*cm)"]) == pytest.approx(s["rho0_end0"])
    assert float(e["mr_even_percent_end0"]) == pytest.approx(s["mr_percent_end0"][0])


def test_figure_note_names_the_band_in_one_clause(res):
    from cryosweep_core.plotting.render import _mr_rho0_baseline_label
    assert _mr_rho0_baseline_label([res]) == "swept pair; end-reading band in CSV"


def test_end_reading_is_not_a_mirror_reading():
    # like a dwell reading, the stopped 0 T reading is not the mirror of a swept down reading
    s = symmetrize_field_loop(*_loop())
    F, src = np.asarray(s.field), np.asarray(s.pair_source)
    assert src[F == 0.0][0] != "return"
