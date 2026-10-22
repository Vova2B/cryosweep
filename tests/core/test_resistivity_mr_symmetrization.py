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
    assert float(r1["rho0_zero_field_tol_oe"]) == pytest.approx(500.0)
    assert r1["rho0_zero_field_tol_source"] == "auto"
    sym = list(csv.DictReader(open(out["mr_even"], encoding="utf-8")))
    assert {"channel", "held_temp_k", "field_oe", "rho_even", "rho_odd", "mr_even_percent"} <= set(sym[0])
    assert len([r for r in sym if r["channel"] == "1"]) >= 40


def test_report_shows_contamination_and_even_mr():
    from cryosweep_core.reports import build_report
    md = build_report(_analyze("rho_mr_fm_synth"))["markdown"]
    assert "odd-contaminated" in md and "MR% even (branch-paired)" in md
    row = next(l for l in md.splitlines() if l.startswith("| 1 | 40.0"))
    assert "| True |" in row and "| measured |" in row


# ---- user off switch -------------------------------------------------------------------------

def test_switch_off_via_config():
    res = _analyze("rho_mr_fm_synth", mr_symmetrization=False)
    c = _loop(res, 1)
    s = c["symmetrization"]
    assert s["applicable"] is False
    assert "disabled by the user" in s["reason"]
    assert "disabled_by_user" in s["flags"]
    assert s["mr_percent_at_max_field"] is None
    assert c["mr_odd_contaminated"] is None
    # the legacy number is untouched
    assert c["mr_percent_at_max_field"] == pytest.approx(
        _loop(_analyze("rho_mr_fm_synth"), 1)["mr_percent_at_max_field"])
    cap = _cap(res, "mr_field_symmetrization")
    assert cap["applicable"] is False and "disabled by the user" in cap["reason"]


def test_switch_off_via_cli_flag():
    import json, subprocess, sys
    repo = pathlib.Path(__file__).resolve().parents[2]
    p = subprocess.run([sys.executable, "-m", "cryosweep_cli", "analyze",
                        str(FIX / "rho_mr_fm_synth.dat"), "--no-mr-symmetrization"],
                       cwd=repo, capture_output=True, text=True, encoding="utf-8")
    env = json.loads(p.stdout)
    assert env["status"] != "error", p.stderr      # low_confidence (no RRR ramp) exits 11
    data = env["data"]
    cap = next(c for c in data["capabilities"] if c["name"] == "mr_field_symmetrization")
    assert cap["applicable"] is False and "disabled by the user" in cap["reason"]
    for b in data["bridges"]:
        for c in b["rho_h_curves"]:
            assert c["mr_odd_contaminated"] is None


# ---- zero-field tolerance relative to the field step -----------------------------------------

def test_fixture_reports_the_tolerance_used():
    s = _loop(_analyze("rho_mr_fm_synth"), 1)["symmetrization"]
    # 0.25 T steps near 0 T -> half step 1250 Oe, capped at 500 Oe
    assert s["zero_field_tol_oe"] == pytest.approx(500.0)
    assert s["zero_field_tol_source"] == "auto"


def test_config_tolerance_overrides_auto():
    s = _loop(_analyze("rho_mr_fm_synth", mr_zero_field_tol_oe=20.0), 1)["symmetrization"]
    assert s["zero_field_tol_oe"] == pytest.approx(20.0)
    assert s["zero_field_tol_source"] == "config"


def _soft_magnet_loop(return_end_oe):
    """Soft ferromagnet (H_c = 20 Oe) swept in 10 Oe steps through zero on the down branch;
    the return stops at `return_end_oe`. Odd pickup 8 % through M."""
    hc, w = 20.0, 3.0
    coarse_dn = np.linspace(50000, 1000, 50)
    fine_dn = np.arange(200.0, -201.0, -10.0)
    dn = np.concatenate([coarse_dn, fine_dn, np.linspace(-1000, -50000, 50)])
    rt = np.concatenate([np.linspace(-45000, -500, 30), [return_end_oe]])
    vg = np.linspace(0, 50000, 11)
    H = np.concatenate([vg, dn, rt])
    M = np.concatenate([np.tanh(vg / w), np.tanh((dn + hc) / w), np.tanh((rt - hc) / w)])
    R = 1.0 - 0.0100 * np.abs(H) / 1e4 - 0.08 * M
    return H, R, np.arange(H.size) * 30.0


def test_soft_magnet_fine_step_tolerance_is_half_the_step():
    # down branch passes 0 Oe in 10 Oe steps -> auto tolerance 5 Oe; the return's last reading
    # at +40 Oe is past H_c (already switched to M+), so it must NOT pass as a zero-field
    # reading of the opposite remanent state
    H, R, t = _soft_magnet_loop(40.0)
    s = symmetrize_field_loop(H, R, t)
    assert s.zero_field_tol_oe == pytest.approx(5.0)
    assert s.rho_zero_field_source == "interpolated"
    assert "rho0_interpolated" in s.flags
    # a fixed 500 Oe tolerance would have accepted it silently as "measured"
    s500 = symmetrize_field_loop(H, R, t, zero_tol_oe=500.0)
    assert s500.rho_zero_field_source == "measured" and s500.zero_field_tol_source == "config"


def test_soft_magnet_with_zero_reading_is_measured():
    H, R, t = _soft_magnet_loop(0.0)
    s = symmetrize_field_loop(H, R, t)
    assert s.rho_zero_field_source == "measured"
    assert s.rho_zero_field == pytest.approx(1.0, abs=1e-9)   # odd part cancels exactly


def _coarse_loop(offset_oe):
    up = np.linspace(0, 5e4, 11)
    dn = np.concatenate([[5e4], np.arange(4.5e4, -5e4 - 1, -5000.0) + offset_oe, [-5e4]])
    rt = np.linspace(-4.5e4, 0, 10)
    H = np.concatenate([up, dn, rt])
    R = 1.0 + 0.01 * (H / 1e4) ** 2
    return H, R, np.arange(H.size) * 60.0


def test_coarse_step_tolerance_is_capped():
    # 0.5 T steps -> half step 2500 Oe, capped at 500 Oe
    s = symmetrize_field_loop(*_coarse_loop(300.0))
    assert s.zero_field_tol_oe == pytest.approx(500.0)
    assert s.rho_zero_field_source == "measured"
    assert s.rho_zero_field_max_abs_oe == pytest.approx(300.0)
    s2 = symmetrize_field_loop(*_coarse_loop(800.0))
    assert s2.zero_field_tol_oe == pytest.approx(500.0)
    assert s2.rho_zero_field_source == "interpolated"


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


# ---- loop instances (stack integration: fix/segment-loop-instances underneath) ------------
#
# A file holding the same temperature measured twice (a second series after a pause) put both
# loops into one setpoint group, and the separation declined them (multiple_loops_in_group).
# With the time-gap guard and the Hall loop-instance key underneath, the symmetrisation runs
# on ONE loop instance: the one holding the widest ramp, i.e. the loop the legacy MR is taken
# from. Back-to-back loops with nothing between them are still one instance and still decline.

def _two_series(tmp_path, gap_s, name="rho_mr_two_series.dat"):
    """The FM protocol of rho_mr_fm_synth twice at 40 K; the second series starts gap_s after
    the first ends, its contacts 2 % more resistive (a re-mount). Written to tmp_path only."""
    rng = np.random.default_rng(31)
    legs = [(G.VIRGIN, "virgin"), (G.DOWN, "down"), (G.RETURN, "up")]
    rows, t0 = [], 0.0
    for scale in (1.0, 1.02):
        B = np.concatenate([np.asarray(f, float) for f, _ in legs])
        br = np.concatenate([[b] * len(f) for f, b in legs])
        t = t0 + np.arange(B.size) * G.DT_S
        r = np.empty(B.size)
        for b in ("virgin", "down", "up"):
            m = br == b
            r[m] = scale * G._fm(B[m], b, t[m] - t0, rng)
        rows += list(zip(t, B, r))
        t0 = t[-1] + G.DT_S + gap_s
    lines = [G._HEADER.format(title=name)]
    for ti, Bi, a in rows:
        Ti = G.T_HELD + 0.01 * rng.standard_normal()
        lines.append(f",{ti:.1f},0,{Ti:.4f},{Bi * 1e4:.4f},90.0,{a:.8e},{G.R0:.8e},25,"
                     f"{a:.8e},{G.R0:.8e}\n")
    p = tmp_path / name
    p.write_text("".join(lines), encoding="utf-8")
    return p


def _analyze_path(path, **rcfg):
    cfg = RunConfig.load(resistivity={"exclude_hall_channel": False, **rcfg})
    return ResistivityAnalyzer().analyze(load_dat(path), cfg)


def test_second_series_after_a_gap_is_separated_per_instance(tmp_path):
    c = _loop(_analyze_path(_two_series(tmp_path, gap_s=12 * 3600.0)), 1)
    s = c["symmetrization"]
    assert s["applicable"] is True, s["reason"]
    assert "multiple_loops_in_group" not in s["flags"]
    assert "repeat_loop_at_temperature" in s["flags"]
    assert c["n_loops_at_temperature"] == 2
    assert c["mr_loop_index"] == 0           # the widest ramp (first down sweep) is series 1
    b = s["max_abs_field_oe"] / 1e4
    assert s["mr_percent_at_max_field"] == pytest.approx(100 * G.mr_even_fm(b), abs=0.03)
    assert c["mr_odd_contaminated"] is True
    # the drawn loop still holds both series (display grouping, KNOWN-ISSUES 44)
    assert c["n_points"] > len(s["field"])


def test_back_to_back_repeated_loops_still_decline(tmp_path):
    c = _loop(_analyze_path(_two_series(tmp_path, gap_s=0.0)), 1)
    s = c["symmetrization"]
    assert s["applicable"] is False
    assert "multiple_loops_in_group" in s["flags"]
    assert c["n_loops_at_temperature"] == 1 and c["mr_loop_index"] == 0
    assert c["mr_odd_contaminated"] is None


def test_mr_csv_names_the_instance(tmp_path):
    from cryosweep_core.io.export import export_result
    res = _analyze_path(_two_series(tmp_path, gap_s=12 * 3600.0))
    out = export_result(res, tmp_path / "out")
    rows = list(csv.DictReader(open(out["mr_percent"], encoding="utf-8")))
    r1 = next(r for r in rows if r["channel"] == "1")
    assert (r1["mr_loop_index"], r1["n_loops_at_temperature"]) == ("0", "2")