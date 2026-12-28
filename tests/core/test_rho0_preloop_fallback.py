"""Even-MR rho(0) fallback: the zero-field reading(s) taken before the loop.

Owner decision: the default stays the remanent pair [down(0) + return(0)]/2. ONLY where that
pair is missing (e.g. the return scan stops short of 0 T) rho(0) of that loop = the mean of
the zero-field reading(s) taken before the loop - the readings that lead the loop at
|B| <= zero_tol before the field leaves zero - flagged `rho0_preloop_fallback`. Physics guard:
those readings must be at the loop's held temperature within the loop's own temperature
tolerance (the loop-instance tolerance, hall.temp_interval); otherwise the MR declines
(`rho0_preloop_off_temperature`). No pre-loop zero-field reading -> declined as before.
The band has one value for such a loop (rho0_end0 = rho_zero_field, no end reading).
Synthetic data only.
"""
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
PRE = 0.02           # the pre-loop (virgin, zero-field-cooled) reading sits 2 % above R0
STEP = 0.25          # T
DT = 60.0            # s
TK = 2.0             # held temperature (K)


def _grid(a, b, step):
    n = int(round(abs(b - a) / step))
    return np.round(np.linspace(a, b, n + 1), 6)


def _loop(ret_stop=-1.5, first=0.0, ret_to_zero=False, t_pre=TK):
    """virgin `first` -> 5 T, down 5 -> -5 T, return -5 T -> ret_stop (or -> 0 T on its own
    step when ret_to_zero). The first virgin reading (the pre-loop reading when it is at 0 T)
    carries R0 * (1 + PRE) and temperature t_pre. Returns H (Oe), R, t (s), T (K)."""
    virgin = _grid(first, 5.0, STEP)
    down = _grid(5.0, -5.0, STEP)
    ret = _grid(-5.0, 0.0 if ret_to_zero else ret_stop, STEP)[1:]
    B = np.concatenate([virgin, down[1:], ret])
    R = R0 * (1 + A * B ** 2)
    R[0] = R0 * (1 + A * first ** 2) * (1 + PRE)
    T = np.full(B.size, TK)
    T[0] = t_pre
    return B * 1e4, R, DT * np.arange(B.size), T


def _sym(**kw):
    H, R, t, T = _loop(**kw)
    return symmetrize_field_loop(H, R, t, temp=T, temp_tol_k=1.0)


# ---- helper ------------------------------------------------------------------------------

def test_missing_pair_uses_the_preloop_reading_and_flags_it():
    s = _sym()
    rho0 = R0 * (1 + PRE)
    assert s.rho_zero_field == pytest.approx(rho0, rel=1e-9)
    assert "rho0_preloop_fallback" in s.flags
    assert "rho0_remanent_pair_missing" in s.flags        # still true: the pair is missing
    assert "rho0_unavailable" not in s.flags
    assert s.rho0_remanent_pair is None                    # the default value is not invented
    (rd,) = s.rho0_readings
    assert rd["branch"] == "pre_loop" and rd["how"] == "measured" and rd["field_oe"] == 0.0
    assert s.rho_zero_field_source == "measured"
    # the even part is unchanged; only the normalisation differs
    j = int(np.argmin(np.abs(np.asarray(s.field) - 30000.0)))
    assert s.mr_percent[j] == pytest.approx((R0 * (1 + A * 9) / rho0 - 1) * 100, rel=1e-6)
    assert s.mr_percent_at_max_field is not None
    assert "pre-loop" in s.reason


def test_fallback_band_is_the_one_value():
    s = _sym()
    assert s.rho0_end0 == s.rho_zero_field
    assert s.rho0_band_min == s.rho0_band_max == s.rho_zero_field
    assert s.rho0_end_reading is None and s.rho0_end_reading_rel_diff == 0.0
    assert s.mr_percent_end0 == s.mr_percent


def test_no_preloop_zero_reading_declines_as_before():
    # the loop starts at 0.06 T: outside the auto zero-field tolerance (capped at 500 Oe)
    s = _sym(first=0.06)
    assert s.rho_zero_field is None and s.mr_percent_at_max_field is None
    assert {"rho0_remanent_pair_missing", "rho0_unavailable"} <= set(s.flags)
    assert "rho0_preloop_fallback" not in s.flags


def test_preloop_reading_at_another_temperature_declines():
    s = _sym(t_pre=TK + 1.5)
    assert s.rho_zero_field is None
    assert {"rho0_unavailable", "rho0_preloop_off_temperature"} <= set(s.flags)
    assert "rho0_preloop_fallback" not in s.flags
    assert "temperature" in s.reason


def test_without_temperatures_there_is_no_fallback():
    H, R, t, _T = _loop()
    s = symmetrize_field_loop(H, R, t)
    assert s.rho_zero_field is None and "rho0_preloop_fallback" not in s.flags


def test_main_post_mean_baseline_is_not_touched():
    H, R, t, T = _loop()
    a = symmetrize_field_loop(H, R, t, rho0_baseline="main_post_mean")
    b = symmetrize_field_loop(H, R, t, temp=T, temp_tol_k=1.0, rho0_baseline="main_post_mean")
    assert a.model_dump() == b.model_dump()


def test_normal_loop_is_unchanged():
    H, R, t, T = _loop(ret_to_zero=True)
    a = symmetrize_field_loop(H, R, t)
    b = symmetrize_field_loop(H, R, t, temp=T, temp_tol_k=1.0)
    assert a.model_dump() == b.model_dump()
    assert "rho0_preloop_fallback" not in b.flags
    assert b.rho0_readings[1]["branch"] == "return"       # the remanent pair, not the pre-loop


# ---- analyzer, scalar, MR(T), Kohler, figure note -----------------------------------------

def _write(path, **kw):
    H, R, t, T = _loop(**kw)
    lines = [_HEADER.format(title=path.stem)]
    for ti, h, r, tk in zip(t, H, R, T):
        lines.append(f",{ti:.1f},0,{tk:.4f},{h:.4f},90.0,{r:.8e},{r:.8e},25,{r:.8e},{r:.8e}\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


def _analyze(tmp_path_factory, name, **kw):
    p = _write(tmp_path_factory.mktemp("preloop") / name, **kw)
    cfg = RunConfig.load(resistivity={"exclude_hall_channel": False, "mr_field_T": 3.0})
    return ResistivityAnalyzer().analyze(load_dat(str(p)), cfg)


@pytest.fixture(scope="module")
def res(tmp_path_factory):
    return _analyze(tmp_path_factory, "rho_preloop_synth.dat")


@pytest.fixture(scope="module")
def res_normal(tmp_path_factory):
    return _analyze(tmp_path_factory, "rho_normal_synth.dat", ret_to_zero=True)


def _curve(res):
    return res.data["bridges"][0]["rho_h_curves"][0]


def test_analyzer_fallback_loop_is_an_even_basis_point(res):
    c = _curve(res)
    s = c["symmetrization"]
    assert "rho0_preloop_fallback" in s["flags"]
    assert s["rho_zero_field"] == pytest.approx(100 * R0 * (1 + PRE), rel=1e-6)   # Ohm-m -> Ohm*cm
    assert c["mr_common_field_basis"] == "even"
    assert c["mr_percent_at_common_field"] == pytest.approx(
        100 * (R0 * (1 + A * 9) / (R0 * (1 + PRE)) - 1), abs=0.01)
    assert c["mr_percent_at_common_field_end0"] == pytest.approx(c["mr_percent_at_common_field"])


def test_mr_t_and_kohler_carry_the_fallback_loop_as_even(res):
    c = _curve(res)
    series = [x for x in series_mr_at_fields(res, [3.0]) if x.key.startswith("b1:")]
    assert not any("raw" in x.key for x in series)
    (s,) = series
    assert s.y[0] == pytest.approx(c["mr_percent_at_common_field"], rel=1e-12)
    ko = next(x for x in series_resistivity_kohler(res) if x.key.startswith("b1:"))
    r0 = c["symmetrization"]["rho_zero_field"] * 1e6         # uOhm*cm: the pre-loop rho(0)
    B = np.asarray(ko.x) * r0
    j = int(np.argmin(np.abs(B - 3.0)))
    assert B[j] == pytest.approx(3.0, rel=1e-9)
    assert ko.y[j] == pytest.approx(c["mr_percent_at_common_field"], rel=1e-9)


def test_figure_note_names_the_fallback_loop(res, res_normal):
    from cryosweep_core.plotting.render import _mr_rho0_baseline_label
    assert _mr_rho0_baseline_label([res]) == (
        "remanent pair, down(0) interpolated; ρ(0) pre-loop for 2 K")
    assert _mr_rho0_baseline_label([res_normal]) == "remanent pair, down(0) interpolated"


def test_analyzer_normal_loop_has_no_fallback(res_normal):
    s = _curve(res_normal)["symmetrization"]
    assert "rho0_preloop_fallback" not in s["flags"]
    assert [r["branch"] for r in s["rho0_readings"]] == ["down", "return"]


# ---- drift extrapolation (owner: "Corrected, band + flag", rule C) -------------------------
# A rho(0) reading is "drift extrapolated" when it lies outside the drift-fit window (the
# time span of the saturated readings the drift is fitted on) by more than its own branch's
# sweep time from b_sat (1 T) to 0. rho_zero_field keeps the corrected value; the band spans
# it and the value with those readings uncorrected (rho0_uncorrected); flag
# rho0_drift_extrapolated; rho0_drift_rel_shift = rho0_uncorrected / rho_zero_field - 1.

KD = 2e-6            # linear drift, R units per second
GAP = 900.0          # s: the hold between the pre-loop reading and the field sweep


def _drift_loop(gap=GAP, **kw):
    H, R, t, T = _loop(**kw)
    t = t.copy()
    t[1:] += gap
    return H, R + KD * (t - t.mean()), t, T


def _dsym(**kw):
    H, R, t, T = _drift_loop(**kw)
    return symmetrize_field_loop(H, R, t, temp=T, temp_tol_k=1.0), (H, R, t)


def test_preloop_reading_far_outside_the_drift_window_is_flagged_and_banded():
    s, (_H, R, _t) = _dsym()
    rho0 = R0 * (1 + PRE)
    assert s.drift_per_hour == pytest.approx(KD * 3600, rel=1e-6)
    assert s.rho_zero_field == pytest.approx(rho0, rel=1e-9)        # corrected: the truth
    assert "rho0_drift_extrapolated" in s.flags
    assert s.rho0_uncorrected == pytest.approx(R[0], rel=1e-12)     # the reading as measured
    assert s.rho0_drift_rel_shift == pytest.approx(R[0] / rho0 - 1, rel=1e-9)
    assert s.rho0_band_min == pytest.approx(min(rho0, R[0]))
    assert s.rho0_band_max == pytest.approx(max(rho0, R[0]))
    e_rep = (1 + s.mr_percent_at_max_field / 100) * s.rho_zero_field
    assert s.mr_percent_at_max_field_uncorrected == pytest.approx(
        (e_rep / s.rho0_uncorrected - 1) * 100, rel=1e-9)
    assert s.rho0_end0 == s.rho_zero_field                           # no end reading


def test_preloop_reading_within_its_sweep_time_of_the_window_is_not_flagged():
    # no hold: the pre-loop reading is 4 steps (1 T / 0.25 T) x 60 s before the first 1 T
    # reading = exactly the virgin's own sweep time from 1 T to 0
    s, _ = _dsym(gap=0.0)
    assert "rho0_drift_extrapolated" not in s.flags
    assert s.rho0_uncorrected is None and s.rho0_drift_rel_shift is None
    assert s.mr_percent_at_max_field_uncorrected is None
    assert s.rho0_band_min == s.rho0_band_max == s.rho_zero_field


def test_normal_loop_return_reading_after_the_window_is_not_flagged():
    s, _ = _dsym(ret_to_zero=True)
    assert s.drift_per_hour is not None
    assert [r["branch"] for r in s.rho0_readings] == ["down", "return"]
    assert "rho0_drift_extrapolated" not in s.flags
    assert s.rho0_uncorrected is None and s.mr_percent_at_max_field_uncorrected is None


def _write_drift(path, **kw):
    H, R, t, T = _drift_loop(**kw)
    lines = [_HEADER.format(title=path.stem)]
    for ti, h, r, tk in zip(t, H, R, T):
        lines.append(f",{ti:.1f},0,{tk:.4f},{h:.4f},90.0,{r:.8e},{r:.8e},25,{r:.8e},{r:.8e}\n")
    path.write_text("".join(lines), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def res_drift(tmp_path_factory):
    p = _write_drift(tmp_path_factory.mktemp("drift") / "rho_preloop_drift_synth.dat")
    cfg = RunConfig.load(resistivity={"exclude_hall_channel": False, "mr_field_T": 3.0})
    return ResistivityAnalyzer().analyze(load_dat(str(p)), cfg)


def _csv_rows(path):
    import csv
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(ln for ln in f if not ln.startswith("#")))


def test_common_field_scalar_has_its_uncorrected_counterpart(res_drift, tmp_path):
    from cryosweep_core.io.export import export_result
    c = _curve(res_drift)
    s = c["symmetrization"]
    assert "rho0_drift_extrapolated" in s["flags"]
    m = c["mr_percent_at_common_field"]
    assert c["mr_percent_at_common_field_uncorrected"] == pytest.approx(
        ((1 + m / 100) * s["rho_zero_field"] / s["rho0_uncorrected"] - 1) * 100, rel=1e-9)
    out = export_result(res_drift, tmp_path / "out")
    r = next(r for r in _csv_rows(out["mr_percent"]) if r["channel"] == "1")
    assert float(r["rho0_uncorrected (Ohm*cm)"]) == pytest.approx(s["rho0_uncorrected"])
    assert float(r["rho0_drift_rel_shift"]) == pytest.approx(s["rho0_drift_rel_shift"])
    assert float(r["mr_percent_at_common_field_uncorrected"]) == pytest.approx(
        c["mr_percent_at_common_field_uncorrected"])
    assert float(r["mr_even_percent_at_max_field_uncorrected"]) == pytest.approx(
        s["mr_percent_at_max_field_uncorrected"])


def test_normal_loop_csv_leaves_the_uncorrected_columns_blank(res_normal, tmp_path):
    from cryosweep_core.io.export import export_result
    out = export_result(res_normal, tmp_path / "out")
    r = next(r for r in _csv_rows(out["mr_percent"]) if r["channel"] == "1")
    assert r["rho0_uncorrected (Ohm*cm)"] == "" and r["mr_percent_at_common_field_uncorrected"] == ""
    assert _curve(res_normal)["mr_percent_at_common_field_uncorrected"] is None
