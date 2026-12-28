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


def _csv_rows(path):
    """0.8.0 export contract: value tables may open with a '#' warning block."""
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(ln for ln in f if not ln.startswith("#")))


def test_mr_csv_carries_even_columns(tmp_path):
    from cryosweep_core.io.export import export_result
    res = _analyze("rho_mr_fm_synth")
    out = export_result(res, tmp_path / "x")
    rows = _csv_rows(out["mr_percent"])
    r1 = next(r for r in rows if r["channel"] == "1")
    assert r1["mr_odd_contaminated"] == "True"
    assert float(r1["mr_even_percent_at_max_field"]) < 0 < float(r1["mr_percent_at_max_field"])
    assert r1["rho0_source"] == "measured"
    assert float(r1["rho0_zero_field_tol (Oe)"]) == pytest.approx(500.0)
    assert r1["rho0_zero_field_tol_source"] == "auto"
    sym = _csv_rows(out["mr_even"])
    assert {"channel", "held_temperature (K)", "field (Oe)", "rho_even (Ohm*cm)",
            "rho_odd (Ohm*cm)", "mr_even_percent"} <= set(sym[0])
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


def _soft_magnet_loop(return_end_oe, on_sweep=False):
    """Soft ferromagnet (H_c = 20 Oe) swept in 10 Oe steps through zero on the down branch;
    the return stops at `return_end_oe`. Odd pickup 8 % through M. on_sweep: the return reaches
    0 Oe on its own 1500 Oe step (no separate end reading)."""
    hc, w = 20.0, 3.0
    coarse_dn = np.linspace(50000, 1000, 50)
    fine_dn = np.arange(200.0, -201.0, -10.0)
    dn = np.concatenate([coarse_dn, fine_dn, np.linspace(-1000, -50000, 50)])
    rt = (np.linspace(-45000, 0, 31) if on_sweep
          else np.concatenate([np.linspace(-45000, -500, 30), [return_end_oe]]))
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
    # the return reaches 0 Oe on its own sweep step: that reading is return(0)
    H, R, t = _soft_magnet_loop(0.0, on_sweep=True)
    s = symmetrize_field_loop(H, R, t)
    assert s.rho_zero_field_source == "measured"
    assert s.rho_zero_field == pytest.approx(1.0, abs=1e-9)   # odd part cancels exactly
    assert s.rho0_end_reading is None and s.rho0_end0 == s.rho_zero_field


def test_soft_magnet_end_reading_after_a_far_swept_reading_declines():
    # owner decision "both, swept is main": the 0 Oe reading after a 500 Oe (not 1500 Oe) step
    # is a separate end reading; the last swept reading, -500 Oe, is 50 fine down-steps from 0
    # (beyond the 1.5-step bracket rule), so the MR declines instead of using the end reading
    H, R, t = _soft_magnet_loop(0.0)
    s = symmetrize_field_loop(H, R, t)
    assert s.rho_zero_field is None
    assert {"rho0_return_swept_beyond_bracket", "rho0_unavailable"} <= set(s.flags)
    assert s.rho0_end_reading["field_oe"] == 0.0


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
    # the drawn loop still holds both series (display grouping, KNOWN-ISSUES 53)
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
    rows = _csv_rows(out["mr_percent"])
    r1 = next(r for r in rows if r["channel"] == "1")
    assert (r1["mr_loop_index"], r1["n_loops_at_temperature"]) == ("0", "2")

# ---- rho(0) baseline: the remanent pair (R9, 0.8.0) ---------------------------------------
# rho(0) = [down(0) + return(0)] / 2: the descending branch's zero-field reading and the
# return branch's ARRIVAL at B = 0 (its first reading at |B| <= zero_tol) - the time-reversal
# pair of remanent states. The previous baseline (the reading nearest 0 Oe on the main and on
# the return branch) stays as resistivity.mr_rho0_baseline = "main_post_mean".
# On a return that dwells at 0 T the reading nearest 0 Oe can be a relaxed dwell reading, not
# the mirror of the down branch's mid-sweep reading. The analyzer's sweep segmentation drops
# such a hold at the end of a group, so the dwell cases run on the helper itself.

_N_DWELL_FILE = len(G.VIRGIN) + len(G.DOWN) + len(G.RETURN) + G.DWELL_N
_I_ARRIVAL = len(G.VIRGIN) + len(G.DOWN) + len(G.RETURN) - 1     # return's first 0 T reading
_I_DOWN0 = len(G.VIRGIN) + int(np.flatnonzero(G.DOWN == 0.0)[0])


def _dat_columns(name, ch):
    """(H Oe, R in fixture units x SCALE, t s) straight from a fixture file."""
    lines = (FIX / f"{name}.dat").read_text(encoding="utf-8").splitlines()
    rows = list(csv.DictReader(lines[lines.index("[Data]") + 1:]))
    col = f"Bridge {ch} Resistivity (Ohm-m)"
    return (np.array([float(r["Magnetic Field (Oe)"]) for r in rows]),
            np.array([SCALE * float(r[col]) for r in rows]),
            np.array([float(r["Time Stamp (sec)"]) for r in rows]))


def _dwell(ch=1, **kw):
    return symmetrize_field_loop(*_dat_columns("rho_mr_dwell_synth", ch), **kw)


def _dwell_truth_rho0():
    t_mean = np.mean(np.arange(_N_DWELL_FILE) * G.DT_S)
    return SCALE * G.R0 * (1 + G.DRIFT_PER_S * t_mean)


def test_remanent_pair_is_the_default_baseline():
    s = _dwell()
    assert s.rho0_baseline == "remanent_pair"
    assert s.rho_zero_field == pytest.approx(_dwell_truth_rho0(), rel=2e-4)
    assert s.rho_zero_field == s.rho0_remanent_pair
    b = s.max_abs_field_oe / 1e4
    assert s.mr_percent_at_max_field == pytest.approx(100 * G.mr_even_fm(b), abs=0.03)


def test_remanent_pair_names_the_readings_it_used():
    s = _dwell()
    down, ret = s.rho0_readings
    assert down["branch"] == "down" and ret["branch"] == "return"
    assert down["how"] == ret["how"] == "measured"
    assert down["time_s"] == pytest.approx(_I_DOWN0 * G.DT_S)
    assert down["field_oe"] == pytest.approx(0.0, abs=1e-6)
    # the return's arrival (+3 Oe), not the dwell reading at 0 Oe that came later
    assert ret["time_s"] == pytest.approx(_I_ARRIVAL * G.DT_S)
    assert ret["field_oe"] == pytest.approx(1e4 * G.DWELL_FIELDS_T[0], abs=1e-6)
    assert s.rho_zero_field == pytest.approx(0.5 * (down["value"] + ret["value"]), rel=1e-12)
    assert "remanent pair" in s.reason


def test_main_post_mean_option_keeps_the_old_baseline():
    s = _dwell(rho0_baseline="main_post_mean")
    assert s.rho0_baseline == "main_post_mean"
    assert s.rho_zero_field == s.rho0_main_post_mean
    ret = s.rho0_readings[1]
    assert ret["branch"] == "return" and ret["field_oe"] == pytest.approx(0.0, abs=1e-6)
    assert ret["time_s"] == pytest.approx((_N_DWELL_FILE - 1) * G.DT_S)   # last dwell reading
    # the relaxed dwell reading carries part of the pickup: rho(0) and MR are biased
    assert s.rho_zero_field < _dwell_truth_rho0() * (1 - 2e-3)
    b = s.max_abs_field_oe / 1e4
    assert abs(s.mr_percent_at_max_field - 100 * G.mr_even_fm(b)) > 0.2


def test_both_rho0_values_are_reported_side_by_side():
    for base in ("remanent_pair", "main_post_mean"):
        s = _dwell(rho0_baseline=base)
        a, m = s.rho0_remanent_pair, s.rho0_main_post_mean
        assert a is not None and m is not None
        assert a - m > 2e-3 * a                     # not merged: both visible, and different
        assert s.rho_zero_field == (a if base == "remanent_pair" else m)


def test_non_hysteretic_loop_baselines_agree():
    s = _dwell(ch=2)
    a, m = s.rho0_remanent_pair, s.rho0_main_post_mean
    assert abs(a - m) / a < 5 * G.NOISE                # within single-reading noise
    b = s.max_abs_field_oe / 1e4
    assert s.mr_percent_at_max_field == pytest.approx(100 * G.mr_even_pm(b), abs=0.01)


def test_standard_protocol_uses_the_same_two_readings():
    # 0 -> +B -> -B -> 0 without a dwell: the reading nearest 0 Oe on each branch IS the
    # remanent reading, so the two baselines coincide exactly
    s = _loop(_analyze("rho_mr_fm_synth"), 1)["symmetrization"]
    assert s["rho0_baseline"] == "remanent_pair"
    assert s["rho0_remanent_pair"] == s["rho0_main_post_mean"] == s["rho_zero_field"]


def test_analyzer_segmentation_drops_a_dwell_at_zero_field():
    # the hold at 0 T after the return is not part of the loop's sweep segments, so through
    # the analyzer the two baselines see the same readings on the dwell file too
    c = _loop(_analyze("rho_mr_dwell_synth"), 1)
    s = c["symmetrization"]
    assert c["n_points"] == _N_DWELL_FILE - G.DWELL_N
    assert s["rho0_remanent_pair"] == s["rho0_main_post_mean"]


def test_missing_return_to_zero_uses_the_preloop_reading():
    # owner decision: no remanent pair -> rho(0) = the zero-field reading taken before the loop
    # (here the 0 T reading the virgin sweep starts from), flagged; the declines without such a
    # reading or at another temperature: test_rho0_preloop_fallback.py
    c = _loop(_analyze("rho_mr_noreturn0_synth"), 1)
    s = c["symmetrization"]
    assert s["applicable"] is True                     # the separation itself stands
    assert {"rho0_preloop_fallback", "rho0_remanent_pair_missing"} <= set(s["flags"])
    assert "rho0_unavailable" not in s["flags"]
    assert s["rho0_remanent_pair"] is None             # the default value is not invented
    assert s["rho0_main_post_mean"] is None            # same branch missing: no help there
    assert [r["branch"] for r in s["rho0_readings"]] == ["pre_loop"]
    assert s["rho_zero_field"] == pytest.approx(s["rho0_readings"][0]["value"])
    assert s["mr_percent_at_max_field"] is not None
    assert "return" in s["reason"] and "pre-loop" in s["reason"]
    assert c["mr_percent_at_max_field"] is not None    # legacy one-branch MR unchanged


def test_helper_rejects_an_unknown_baseline():
    H, R, t = _pm_loop()
    with pytest.raises(ValueError):
        symmetrize_field_loop(H, R, t, rho0_baseline="virgin")


def test_mr_csv_carries_the_baseline_columns(tmp_path):
    from cryosweep_core.io.export import export_result
    out = export_result(_analyze("rho_mr_fm_synth"), tmp_path / "out")
    rows = _csv_rows(out["mr_percent"])
    r1 = next(r for r in rows if r["channel"] == "1")
    assert r1["rho0_baseline"] == "remanent_pair"
    assert float(r1["rho0_remanent_pair (Ohm*cm)"]) == pytest.approx(float(r1["rho0_even (Ohm*cm)"]))
    assert float(r1["rho0_main_post_mean (Ohm*cm)"]) == pytest.approx(float(r1["rho0_even (Ohm*cm)"]))
    ev = _csv_rows(out["mr_even"])
    assert {r["rho0_baseline"] for r in ev} == {"remanent_pair"}
    out2 = export_result(_analyze("rho_mr_noreturn0_synth"), tmp_path / "nr")
    r1 = next(r for r in _csv_rows(out2["mr_percent"]) if r["channel"] == "1")
    assert r1["rho0_remanent_pair (Ohm*cm)"] == r1["rho0_main_post_mean (Ohm*cm)"] == ""
    assert "rho0_remanent_pair_missing" in r1["symmetrization_flags"]


def test_cli_mr_rho0_flag():
    import json, subprocess, sys
    repo = pathlib.Path(__file__).resolve().parents[2]
    p = subprocess.run([sys.executable, "-m", "cryosweep_cli", "analyze",
                        str(FIX / "rho_mr_fm_synth.dat"), "--mr-rho0", "main_post_mean"],
                       cwd=repo, capture_output=True, text=True, encoding="utf-8")
    env = json.loads(p.stdout)
    assert env["status"] != "error", p.stderr
    for b in env["data"]["bridges"]:
        for c in b["rho_h_curves"]:
            assert c["symmetrization"]["rho0_baseline"] == "main_post_mean"


# ---- down(0) by interpolation between the readings that bracket 0 (R9 round 2) ------------
# Default resistivity.mr_rho0_down = "interpolate": down(0) is the linear interpolation to
# B = 0 between the two down-branch readings that bracket 0, provided the nearer one lies
# within the zero-field tolerance; otherwise declined (never extrapolated). "nearest" keeps
# the reading nearest 0 Oe. Oracle: `steep_down` and the FM model of the fixture generator.

def _steep_truth():
    """(true even rho0, down(0) by nearest, down(0) by bracket, return(0)), all * SCALE and
    referred to the loop's mean time like the drift-corrected readings."""
    n = len(G.VIRGIN) + len(G.STEEP_DOWN) + len(G.RETURN)
    drift = G.R0 * G.DRIFT_PER_S * np.mean(np.arange(n) * G.DT_S)

    def down(b):
        return (G.R0 * (1 + G.mr_even_fm(b) + G.steep_down(b))
                + G.ALPHA * G.R0 * (G.R0H * b + G.RS * G._magnetisation(b, "down")))
    bp, bn = 0.21, G.STEEP_OFFSET_T
    near = down(bn)
    brk = near + (0 - bn) / (bp - bn) * (down(bp) - near)
    ret = G.R0 + G.ALPHA * G.R0 * G.RS * G._magnetisation(0.0, "up")
    return (SCALE * (G.R0 + drift), SCALE * (near + drift), SCALE * (brk + drift),
            SCALE * (ret + drift))


def test_down_zero_is_interpolated_between_the_bracketing_readings_by_default():
    s = _loop(_analyze("rho_mr_steep_synth"), 1)["symmetrization"]
    truth, _near, brk, ret = _steep_truth()
    assert s["rho0_down_method"] == "interpolate"
    down, r = s["rho0_readings"]
    assert down["how"] == "bracket" and down["field_oe"] == 0.0
    assert down["between_fields_oe"] == pytest.approx([1e4 * 0.21, 1e4 * G.STEEP_OFFSET_T])
    assert len(down["between_values"]) == 2 and len(down["between_times_s"]) == 2
    assert down["value"] == pytest.approx(brk, rel=3e-4)
    assert r["how"] == "measured" and r["field_oe"] == 0.0           # return: measured end
    assert s["rho_zero_field"] == pytest.approx(0.5 * (brk + ret), rel=3e-4)
    assert s["rho_zero_field_source"] == "measured"                  # no fallback used
    assert "rho0_interpolated" not in s["flags"]


def test_nearest_down_option_and_the_known_difference():
    si = _loop(_analyze("rho_mr_steep_synth"), 1)["symmetrization"]
    sn = _loop(_analyze("rho_mr_steep_synth", mr_rho0_down="nearest"), 1)["symmetrization"]
    truth, near, brk, ret = _steep_truth()
    assert sn["rho0_down_method"] == "nearest"
    down = sn["rho0_readings"][0]
    assert down["how"] == "measured"
    assert down["field_oe"] == pytest.approx(1e4 * G.STEEP_OFFSET_T)  # already past zero
    assert sn["rho_zero_field"] == pytest.approx(0.5 * (near + ret), rel=3e-4)
    # the two methods differ by half the down-branch difference, as the model predicts
    diff = si["rho_zero_field"] - sn["rho_zero_field"]
    assert diff == pytest.approx(0.5 * (brk - near), rel=0.03)
    assert abs(diff) > 3e-3 * truth
    # interpolation is closer to the true even rho(0), and so is its MR
    assert abs(si["rho_zero_field"] - truth) < 0.5 * abs(sn["rho_zero_field"] - truth)
    b = si["max_abs_field_oe"] / 1e4
    mr_true = 100 * G.mr_even_fm(b)
    assert abs(si["mr_percent_at_max_field"] - mr_true) < abs(sn["mr_percent_at_max_field"] - mr_true)
    assert abs(si["mr_percent_at_max_field"] - sn["mr_percent_at_max_field"]) > 0.3


def test_down_method_agrees_where_a_reading_sits_at_zero():
    # the FM fixture has a down reading at exactly 0 T: both methods give that reading
    si = _loop(_analyze("rho_mr_fm_synth"), 1)["symmetrization"]
    sn = _loop(_analyze("rho_mr_fm_synth", mr_rho0_down="nearest"), 1)["symmetrization"]
    assert si["rho_zero_field"] == sn["rho_zero_field"]
    assert si["rho0_readings"][0]["how"] == "measured"


def test_coarse_loop_interpolates_down_zero_by_default():
    # down readings at +800 / -4200 Oe: consecutive, spaced one 0.5 T step (<= 1.5 steps), so
    # down(0) is interpolated even though neither reading is within the 500 Oe tolerance;
    # it is then a flagged interpolation, not a "measured" rho(0)
    s = symmetrize_field_loop(*_coarse_loop(800.0))
    down = s.rho0_readings[0]
    assert down["how"] == "bracket"
    assert down["between_fields_oe"] == pytest.approx([800.0, -4200.0])
    assert s.rho_zero_field is not None and s.mr_percent_at_max_field is not None
    assert s.rho_zero_field == pytest.approx(1.0, abs=2e-3)        # R(0) of the flat model
    assert "rho0_interpolated" in s.flags


def test_nozero_fixture_down_bracket_is_one_step_and_is_used():
    # nozero file: down readings +0.1 / -0.15 T, spacing 0.25 T = one main-branch step
    # (<= 1.5 steps): interpolated, not declined
    s = _loop(_analyze("rho_mr_nozero_synth"), 1)["symmetrization"]
    down = s["rho0_readings"][0]
    assert down["how"] == "bracket"
    assert down["between_fields_oe"] == pytest.approx([1000.0, -1500.0])
    assert s["rho_zero_field"] is not None
    assert not {"rho0_down_gap_at_zero", "rho0_down_no_bracket"} & set(s["flags"])


def test_down_gap_around_zero_declines():
    # 0.25 T steps but the readings between +0.5 and -0.5 T are missing: the bracketing pair
    # is 1 T apart = 4 steps > 1.5 steps -> declined, never bridged
    H, R, t = _pm_loop(alpha=0.003)
    i = np.arange(H.size)
    keep = ~((i >= 9) & (i < 49) & (np.abs(H) < 5000))       # down branch only
    s = symmetrize_field_loop(H[keep], R[keep], t[keep])
    assert s.applicable is True
    assert s.rho_zero_field is None and s.mr_percent_at_max_field is None
    assert {"rho0_down_gap_at_zero", "rho0_remanent_pair_missing",
            "rho0_unavailable"} <= set(s.flags)
    assert "1.5" in s.reason


def test_helper_rejects_an_unknown_down_method():
    H, R, t = _pm_loop()
    with pytest.raises(ValueError):
        symmetrize_field_loop(H, R, t, rho0_down="extrapolate")


def test_cli_mr_rho0_down_flag():
    import json, subprocess, sys
    repo = pathlib.Path(__file__).resolve().parents[2]
    p = subprocess.run([sys.executable, "-m", "cryosweep_cli", "analyze",
                        str(FIX / "rho_mr_fm_synth.dat"), "--mr-rho0-down", "nearest"],
                       cwd=repo, capture_output=True, text=True, encoding="utf-8")
    env = json.loads(p.stdout)
    assert env["status"] != "error", p.stderr
    for b in env["data"]["bridges"]:
        for c in b["rho_h_curves"]:
            assert c["symmetrization"]["rho0_down_method"] == "nearest"
