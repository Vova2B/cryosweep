"""Branch-paired odd/even separation of longitudinal channels (magnetoresistance without the
Hall pickup of misaligned voltage contacts).

Fixtures: `fixtures/make_rho_mr_hysteretic.py` (ground truth imported from there, not typed).
The legacy one-branch MR (`mr_percent_at_max_field`) is kept unchanged and is flagged
`mr_odd_contaminated` when the odd part is resolved; the even part, normalised to the
measured zero-field value, is reported under `symmetrization`.
"""
import csv
import importlib.util
import pathlib

import numpy as np
import pytest

from cryosweep_core.io.loader import load_dat
from cryosweep_core.config import RunConfig
from cryosweep_core.analyzers.resistivity import ResistivityAnalyzer, ResistivityData
from cryosweep_core.analyzers.field_symmetrization import symmetrize_field_loop

FIX = pathlib.Path(__file__).resolve().parent / "fixtures"
_spec = importlib.util.spec_from_file_location("make_rho_mr_hysteretic",
                                               FIX / "make_rho_mr_hysteretic.py")
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)


SCALE = 100.0     # fixture resistivity column is Ohm-m (unset geometry) -> rho in Ohm*cm = 100 R


def _analyze(name, **rcfg):
    cfg = RunConfig.load(resistivity={"exclude_hall_channel": False, **rcfg})
    return ResistivityAnalyzer().analyze(load_dat(FIX / f"{name}.dat"), cfg)


def _loop(res, ch):
    b = next(b for b in res.data["bridges"] if b["channel"] == ch)
    (c,) = b["rho_h_curves"]
    return c


def _cap(res, name):
    return next(c for c in res.data["capabilities"] if c["name"] == name)


# ---- the bug: ferromagnet with hysteretic Hall pickup and drift ---------------------------

def test_legacy_mr_has_wrong_sign_and_is_flagged():
    c = _loop(_analyze("rho_mr_fm_synth"), 1)
    # the one-branch MR is unchanged (additive contract) and carries the pickup ...
    assert c["mr_percent_at_max_field"] > 0 > 100 * G.mr_even_fm(5.0)
    # ... and now says so
    assert c["mr_odd_contaminated"] is True


def test_even_part_recovers_true_mr_at_max_field():
    s = _loop(_analyze("rho_mr_fm_synth"), 1)["symmetrization"]
    assert s["applicable"] is True
    b = s["max_abs_field_oe"] / 1e4
    assert b >= 4.7                                   # a measured rung, no extrapolation
    assert s["mr_percent_at_max_field"] == pytest.approx(100 * G.mr_even_fm(b), abs=0.03)


def test_even_curve_matches_truth_above_coercive_field():
    s = _loop(_analyze("rho_mr_fm_synth"), 1)["symmetrization"]
    B = np.asarray(s["field"]) / 1e4
    mr = np.asarray(s["mr_percent"])
    hi = np.abs(B) >= 1.0
    assert hi.sum() >= 30
    assert np.max(np.abs(mr[hi] - 100 * G.mr_even_fm(B[hi]))) < 0.05


def test_rho0_is_the_measured_zero_field_value():
    s = _loop(_analyze("rho_mr_fm_synth"), 1)["symmetrization"]
    assert s["rho_zero_field_source"] == "measured"
    assert "rho0_interpolated" not in s["flags"]
    # odd pickup cancels between M+ (down, 0 T) and M- (end of return, 0 T)
    # drift is removed relative to the loop's mean time, so every corrected reading carries
    # the drift accumulated by then: R0 * (1 + k * t_mean)
    t_mean = np.mean(np.arange(len(G.VIRGIN) + len(G.DOWN) + len(G.RETURN)) * G.DT_S)
    expected = G.R0 * (1 + G.DRIFT_PER_S * t_mean)
    assert s["rho_zero_field"] == pytest.approx(SCALE * expected, rel=2e-4)


def test_drift_is_estimated_from_repeated_saturated_points():
    s = _loop(_analyze("rho_mr_fm_synth"), 1)["symmetrization"]
    assert "drift_not_estimable" not in s["flags"]
    truth = G.DRIFT_PER_S * 3600 * G.R0 * SCALE
    assert s["drift_per_hour"] == pytest.approx(truth, rel=0.15)
    assert s["drift_sigma_per_hour"] < 0.2 * truth


def test_without_drift_removal_the_mr_is_biased():
    # sanity of the oracle: the drift is large enough to matter if it were not removed
    s = _loop(_analyze("rho_mr_fm_synth", mr_drift_bmin_oe=1e9), 1)["symmetrization"]
    assert "drift_not_estimable" in s["flags"]
    b = s["max_abs_field_oe"] / 1e4
    assert abs(s["mr_percent_at_max_field"] - 100 * G.mr_even_fm(b)) > 0.05


def test_odd_part_reported_as_diagnostic():
    s = _loop(_analyze("rho_mr_fm_synth"), 1)["symmetrization"]
    expected = abs(G.ALPHA) * (G.RS + G.R0H * 5.0)
    assert s["odd_fraction"] == pytest.approx(expected, rel=0.1)
    assert s["odd_max_abs"] == pytest.approx(expected * G.R0 * SCALE, rel=0.1)
    assert s["noise_fraction"] == pytest.approx(G.NOISE, rel=0.5)
    odd = np.asarray(s["rho_odd"]) / SCALE
    B = np.asarray(s["field"]) / 1e4
    hi = B >= 1.0
    # down branch at +B: M+ saturated -> odd = ALPHA*(R0H*B + RS)
    assert np.allclose(odd[hi], G.ALPHA * G.R0 * (G.R0H * B[hi] + G.RS), atol=2e-4)


def test_virgin_pairing_is_flagged():
    s = _loop(_analyze("rho_mr_fm_synth"), 1)["symmetrization"]
    assert "virgin_branch_paired" in s["flags"]


# ---- non-hysteretic paramagnet in the same file (multiple channels) -----------------------

def test_paramagnet_legacy_and_even_agree():
    c = _loop(_analyze("rho_mr_fm_synth"), 2)
    s = c["symmetrization"]
    assert s["applicable"] is True
    assert c["mr_odd_contaminated"] is False
    b = s["max_abs_field_oe"] / 1e4
    assert s["mr_percent_at_max_field"] == pytest.approx(100 * G.mr_even_pm(b), abs=0.02)
    # legacy uses rho(H_max) = rho(5 T); compare at its own field
    bl = c["max_abs_field_oe"] / 1e4
    assert c["mr_percent_at_max_field"] == pytest.approx(100 * G.mr_even_pm(bl), abs=0.02)


def test_channels_are_separated_independently():
    res = _analyze("rho_mr_fm_synth")
    s1, s2 = _loop(res, 1)["symmetrization"], _loop(res, 2)["symmetrization"]
    assert s1["odd_fraction"] > 10 * s2["odd_fraction"]
    assert s2["drift_per_hour"] == pytest.approx(0.0, abs=5 * s2["drift_sigma_per_hour"] + 1e-6)


# ---- other sweep protocols ----------------------------------------------------------------

def test_full_loop_without_virgin_curve():
    c = _loop(_analyze("rho_mr_novirgin_synth"), 1)
    s = c["symmetrization"]
    assert s["applicable"] is True
    assert "virgin_branch_paired" not in s["flags"]
    assert "drift_not_estimable" not in s["flags"]
    assert s["rho_zero_field_source"] == "measured"
    b = s["max_abs_field_oe"] / 1e4
    assert b >= 4.7
    assert s["mr_percent_at_max_field"] == pytest.approx(100 * G.mr_even_fm(b), abs=0.03)
    assert c["mr_odd_contaminated"] is True


def test_unipolar_sweep_is_gated_not_guessed():
    res = _analyze("rho_mr_unipolar_synth")
    c = _loop(res, 1)
    s = c["symmetrization"]
    assert s["applicable"] is False
    assert "both field polarities" in s["reason"]
    assert s["mr_percent_at_max_field"] is None and s["rho_zero_field"] is None
    assert "odd_not_removed" in s["flags"]
    assert c["mr_odd_contaminated"] is None          # unknown, not "clean"
    cap = _cap(res, "mr_field_symmetrization")
    assert cap["applicable"] is False
    assert "unipolar" in cap["reason"] or "both field polarities" in cap["reason"]


def test_missing_zero_field_reading_falls_back_and_flags():
    s = _loop(_analyze("rho_mr_nozero_synth"), 1)["symmetrization"]
    assert s["applicable"] is True
    assert s["rho_zero_field_source"] == "interpolated"
    assert "rho0_interpolated" in s["flags"]
    # per-branch interpolation keeps each remanent state: still close to the truth
    b = s["max_abs_field_oe"] / 1e4
    assert s["mr_percent_at_max_field"] == pytest.approx(100 * G.mr_even_fm(b), abs=0.2)


def test_capability_reports_separated_loops():
    cap = _cap(_analyze("rho_mr_fm_synth"), "mr_field_symmetrization")
    assert cap["applicable"] is True
    assert "2 of 2" in cap["reason"]
    assert "contaminated" in cap["reason"]


def test_payload_round_trips_typed_model():
    rd = ResistivityData(**_analyze("rho_mr_fm_synth").data)
    c = rd.bridges[0].rho_h_curves[0]
    assert c.symmetrization is not None and c.symmetrization.applicable


def test_mr_csv_carries_even_columns(tmp_path):
    from cryosweep_core.io.export import export_result
    res = _analyze("rho_mr_fm_synth")
    out = export_result(res, tmp_path / "x")
    rows = list(csv.DictReader(open(out["mr_percent"], encoding="utf-8")))
    r1 = next(r for r in rows if r["channel"] == "1")
    assert r1["mr_odd_contaminated"] == "True"
    assert float(r1["mr_even_percent_at_max_field"]) < 0 < float(r1["mr_percent_at_max_field"])
    assert r1["rho0_source"] == "measured"
    sym = list(csv.DictReader(open(out["mr_even"], encoding="utf-8")))
    assert {"channel", "held_temp_k", "field_oe", "rho_even", "rho_odd", "mr_even_percent"} <= set(sym[0])
    assert len([r for r in sym if r["channel"] == "1"]) >= 40


def test_report_shows_contamination_and_even_mr():
    from cryosweep_core.reports import build_report
    md = build_report(_analyze("rho_mr_fm_synth"))["markdown"]
    assert "odd-contaminated" in md and "MR% even (branch-paired)" in md
    row = next(l for l in md.splitlines() if l.startswith("| 1 | 40.0"))
    assert "| True |" in row and "| measured |" in row


# ---- the pure helper ----------------------------------------------------------------------

def _pm_loop(alpha=0.0, n_loops=1, with_time=True, return_end=0.0):
    up = np.linspace(0, 5, 9); dn = np.linspace(4.75, -5, 40)
    rt = np.linspace(-4.375, return_end, 8)
    B = np.concatenate([up, dn, rt] * n_loops)
    R = 1.0 + 0.01 * B ** 2 + alpha * B
    t = np.arange(B.size) * 60.0 if with_time else None
    return B * 1e4, R, t


def test_helper_paramagnet_without_pickup_equals_plain_mr():
    H, R, t = _pm_loop()
    s = symmetrize_field_loop(H, R, t)
    assert s.applicable and s.rho_zero_field_source == "measured"
    assert s.mr_percent_at_max_field == pytest.approx(100 * 0.01 * (s.max_abs_field_oe / 1e4) ** 2,
                                                      rel=1e-3)
    # the only "odd" part is the chord error of interpolating the coarse return branch;
    # it is bounded, and not mistaken for pickup
    assert s.odd_fraction < 1e-3
    assert s.odd_significant is False


def test_helper_return_not_reaching_zero_withholds_mr():
    H, R, t = _pm_loop(alpha=0.003, return_end=-1.0)
    s = symmetrize_field_loop(H, R, t)
    assert s.applicable is True                    # the separation itself stands
    assert s.odd_significant is True
    assert "rho0_unavailable" in s.flags
    assert s.rho_zero_field is None and s.mr_percent_at_max_field is None
    assert s.mr_percent == []


def test_helper_linear_pickup_in_paramagnet_is_removed():
    H, R, t = _pm_loop(alpha=0.003)
    s = symmetrize_field_loop(H, R, t)
    assert s.odd_significant is True
    assert s.mr_percent_at_max_field == pytest.approx(100 * 0.01 * (s.max_abs_field_oe / 1e4) ** 2,
                                                      rel=1e-3)


def test_helper_declines_repeated_loops_in_one_group():
    H, R, t = _pm_loop(n_loops=2)
    s = symmetrize_field_loop(H, R, t)
    assert s.applicable is False
    assert "multiple_loops_in_group" in s.flags


def test_helper_without_time_column_does_not_invent_drift():
    H, R, _ = _pm_loop()
    s = symmetrize_field_loop(H, R, None)
    assert s.applicable is True
    assert "drift_not_estimable" in s.flags
    assert s.drift_per_hour is None
