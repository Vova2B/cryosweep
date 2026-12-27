"""Branch-resolved anomalous-Hall antisymmetrisation (HallCfg.ahe_branch, opt-in).

`_antisymmetrize` sorts every point by field, which averages the up and down branches -- right
for a non-hysteretic sample, wrong for a ferromagnet. The opt-in path pairs branches,
rho_down(B) = [R_down(B) - R_up(-B)]/2 (rho_up(B) = -rho_down(-B), so only down is reported),
removes a linear time drift estimated from saturated points measured twice in the same
state, and estimates the anomalous step twice: a fit rho = R0*B + rho_AHE*sign(B) on
|B| >= max(b_min, H_c + margin), and the jump of rho_down across -H_c. Ground truth comes
from fixtures/make_hall_ahe.py (synthetic: known R0, rho_AHE, Bc, drift)."""
import csv
import json
import pathlib
import subprocess
import sys

import pytest

import tests.core.fixtures.make_hall_ahe as mk
from cryosweep_core.analyzers.hall import HallAnalyzer
from cryosweep_core.config import RunConfig
from cryosweep_core.io.export import export_result
from cryosweep_core.io.loader import load_dat

import csv as _csvmod

# 0.8.0 export contract: value-bearing CSVs of a run with warnings open with a '#' block
# (python's csv module has no comment support), and that block is UTF-8.
def _nc(f):
    if hasattr(f, "name") and isinstance(getattr(f, "name"), str):
        f = open(f.name, newline="", encoding="utf-8")
    return (ln for ln in f if not ln.startswith("#"))


def _DR(f, *a, **k):
    return _csvmod.DictReader(_nc(f), *a, **k)


def _R(f, *a, **k):
    return _csvmod.reader(_nc(f), *a, **k)


ROOT = pathlib.Path(__file__).resolve().parents[2]


def _analyze(path, thickness=True, **hall):
    h = {"hall_channel": 1, **hall}
    if thickness:
        h["thickness_mm"] = mk.THICK_M * 1e3
    return HallAnalyzer().analyze(load_dat(str(path)), RunConfig(hall=h))


def _cap(res):
    return next(c for c in res.data["capabilities"] if c["name"] == "anomalous_hall")


@pytest.fixture
def virgin(tmp_path):
    p = tmp_path / "ahe_virgin.dat"
    return p, mk.write_hall_ahe(p, protocol="virgin")


@pytest.fixture
def loop(tmp_path):
    p = tmp_path / "ahe_loop.dat"
    return p, mk.write_hall_ahe(p, protocol="loop")


def test_off_by_default_keeps_the_deferral(virgin):
    p, _ = virgin
    res = _analyze(p)
    assert all(pt["ahe"] is None for pt in res.data["points"])
    cap = _cap(res)
    assert cap["applicable"] is False
    assert "m(h)" in cap["reason"].lower()
    assert "--ahe-branch" in cap["reason"]


def test_virgin_protocol_recovers_r0_rho_ahe_and_drift(virgin):
    p, truth = virgin
    res = _analyze(p, ahe_branch=True)
    pts = res.data["points"]
    assert len(pts) == 2
    for pt in pts:
        a = pt["ahe"]
        assert a is not None
        assert a["b_min_T"] == 1.0
        assert a["drift_corrected"] is True
        assert a["drift_ohm_per_s"] == pytest.approx(truth["drift"], rel=0.05)
        assert a["drift_sigma_ohm_per_s"] > 0
        assert a["dropped_first_reading"] is True
        # H_c from the raw down sweep's switch, on the 0.2 T grid
        assert a["hc_source"] == "down_sweep_switch"
        assert a["hc_T"] == pytest.approx(truth["bc"], abs=0.15)
        assert a["fit_window_min_T"] == pytest.approx(max(1.0, a["hc_T"] + 0.5))
        assert a["R0"] == pytest.approx(truth["R0"], rel=0.05)
        assert a["R0_sigma"] > 0
        assert a["rho_ahe_ohm_m"] == pytest.approx(truth["rho_ahe"], rel=0.01)
        assert a["rho_ahe_sigma_ohm_m"] > 0
        assert a["R_ahe_ohm"] == pytest.approx(truth["step_ohm"], rel=0.01)
        # second estimator, reported beside the first, never merged
        assert a["rho_ahe_step_ohm_m"] == pytest.approx(truth["rho_ahe"], rel=0.02)
        assert a["rho_ahe_step_sigma_ohm_m"] > 0
        assert a["step_bc_T"] == pytest.approx(-a["hc_T"])
        # the scan finds the same step without being told H_c; it is not a bound
        assert a["rho_ahe_step_scan_ohm_m"] == pytest.approx(truth["rho_ahe"], rel=0.03)
        assert not any("bound" in k for k in a)
        # no branch "agreement": the up curve is the mirror image and is not reported
        assert "branches" not in a and not any("branch" in k for k in a)
        d = a["down"]
        assert len(d["field_T"]) == len(d["R_xy_asym_ohm"]) == len(d["virgin_derived"]) > 30
        # remanence is measured on true branches (the return sweep reaches B = 0) ...
        assert d["remanence_ohm"] == pytest.approx(truth["remanence_ohm"], rel=0.03)
        # ... but the zero crossing needs the up branch at +B, which this protocol only
        # measured as the VIRGIN curve: declined, not reported at about half its true value.
        assert "up_branch_includes_virgin" in a["flags"]
        assert d["coercive_field_T"] is None
        assert {"coercive_field_virgin_derived", "coercive_field_unbracketed"} & set(d["flags"])
    cap = _cap(res)
    assert cap["applicable"] is True
    assert "saturat" in cap["reason"].lower()


def test_full_loop_measures_the_coercive_field(loop):
    p, truth = loop
    res = _analyze(p, ahe_branch=True, ahe_drop_first=False)
    for pt in res.data["points"]:
        a = pt["ahe"]
        assert a["dropped_first_reading"] is False
        assert "up_branch_includes_virgin" not in a["flags"]
        assert a["down"]["coercive_field_T"] == pytest.approx(-truth["bc"], abs=0.02)
        assert a["rho_ahe_ohm_m"] == pytest.approx(truth["rho_ahe"], rel=0.01)
        assert a["rho_ahe_step_ohm_m"] == pytest.approx(truth["rho_ahe"], rel=0.02)


def test_window_sits_above_the_coercive_field(tmp_path):
    """Bc = 1.2 T > b_min: with the window at b_min, unswitched down-branch readings at
    -1.0 .. -1.2 T bias rho_AHE; max(b_min, H_c + margin) excludes them."""
    p = tmp_path / "hard.dat"
    truth = mk.write_hall_ahe(p, protocol="virgin", bc=1.2)
    hcs = {150.0: 1.2, 200.0: 1.2}
    good = _analyze(p, ahe_branch=True, ahe_coercive_field_T=hcs)
    naive = _analyze(p, ahe_branch=True, ahe_hc_margin_T=0.0,
                     ahe_coercive_field_T={150.0: 0.0, 200.0: 0.0})
    for pg, pn in zip(good.data["points"], naive.data["points"]):
        g, n = pg["ahe"], pn["ahe"]
        assert g["hc_source"] == "config" and g["hc_T"] == 1.2
        assert g["fit_window_min_T"] == pytest.approx(1.7)
        assert n["fit_window_min_T"] == pytest.approx(1.0)
        assert g["rho_ahe_ohm_m"] == pytest.approx(truth["rho_ahe"], rel=0.01)
        # the step's upper window (-1.0 .. -0.2 T) pairs the down branch with the up branch
        # at +0.2 .. +1.0 T -- below H_c, where only the VIRGIN sweep was measured and it is
        # not the branch: withheld (it would read about zero), not reported
        assert g["rho_ahe_step_ohm_m"] is None
        assert "step_window_virgin_derived" in g["flags"]
        err_g = abs(g["rho_ahe_ohm_m"] - truth["rho_ahe"])
        err_n = abs((n["rho_ahe_ohm_m"] or 0.0) - truth["rho_ahe"])
        assert err_n > 5 * err_g
    # detected from the raw down sweep too, without the table
    auto = _analyze(p, ahe_branch=True)
    for pt in auto.data["points"]:
        assert pt["ahe"]["hc_T"] == pytest.approx(1.2, abs=0.15)
        assert pt["ahe"]["rho_ahe_ohm_m"] == pytest.approx(truth["rho_ahe"], rel=0.01)


def test_step_estimator_on_a_hard_full_loop(tmp_path):
    """On a full saturated loop both step windows are true-branch readings, so the step
    is measured even for H_c > b_min, and agrees with the fit."""
    p = tmp_path / "hard_loop.dat"
    truth = mk.write_hall_ahe(p, protocol="loop", bc=1.2)
    res = _analyze(p, ahe_branch=True)
    for pt in res.data["points"]:
        a = pt["ahe"]
        assert a["hc_T"] == pytest.approx(1.2, abs=0.15)
        assert a["rho_ahe_step_ohm_m"] == pytest.approx(truth["rho_ahe"], rel=0.02)
        assert a["rho_ahe_ohm_m"] == pytest.approx(truth["rho_ahe"], rel=0.01)
        assert a["down"]["coercive_field_T"] == pytest.approx(-1.2, abs=0.02)


def test_two_runs_at_one_temperature_are_analysed_separately_not_pooled(tmp_path):
    """The same temperature measured in two separate runs (another temperature between them)
    is two LOOP INSTANCES since the stack3 merge, and the branch analysis runs on each alone.
    Before, both runs landed in one temperature group and pooling their sweeps paired readings
    from different runs and fitted one drift across the gap (finite, absurd numbers), so the
    group was declined with `multiple_loops_pooled`. Now neither instance is pooled and each
    recovers the truth; a temperature measured once is unaffected."""
    p = tmp_path / "repeat.dat"
    truth = mk.write_hall_ahe(p, temps=(150.0, 200.0, 150.0), protocol="virgin")
    res = _analyze(p, ahe_branch=True)
    reps = sorted((pt for pt in res.data["points"] if pt["temperature"] == 150.0),
                  key=lambda pt: pt["loop_index"])
    assert [pt["loop_index"] for pt in reps] == [0, 1]
    for pt in reps:
        assert pt["n_loops_at_temperature"] == 2
        assert "multiple_loops_pooled" not in pt["ahe"]["flags"]
        assert pt["ahe"]["rho_ahe_ohm_m"] == pytest.approx(truth["rho_ahe"], rel=0.01)
    once = next(pt["ahe"] for pt in res.data["points"] if pt["temperature"] == 200.0)
    assert "multiple_loops_pooled" not in once["flags"]
    assert once["rho_ahe_ohm_m"] == pytest.approx(truth["rho_ahe"], rel=0.01)


def test_drift_removal_matters(virgin):
    p, truth = virgin
    on = _analyze(p, ahe_branch=True)
    off = _analyze(p, ahe_branch=True, ahe_drift=False)
    for a_on, a_off in zip((pt["ahe"] for pt in on.data["points"]),
                           (pt["ahe"] for pt in off.data["points"])):
        assert a_off["drift_corrected"] is False
        assert a_off["drift_ohm_per_s"] is None
        err_on = abs(a_on["R0"] - truth["R0"])
        err_off = abs((a_off["R0"] or 0.0) - truth["R0"])
        assert err_off > 5 * err_on


def test_first_reading_drop_is_configurable(virgin):
    """The settling spike sits on the virgin sweep's first reading: kept, it moves the
    up branch at B ~ 0 and with it the remanence."""
    p, truth = virgin
    kept = _analyze(p, ahe_branch=True, ahe_drop_first=False)
    a = kept.data["points"][0]["ahe"]
    assert a["dropped_first_reading"] is False
    rem = a["down"]["remanence_ohm"]
    assert rem is None or abs(rem - truth["remanence_ohm"]) > 0.03 * truth["remanence_ohm"]


def test_b_min_is_configurable(virgin):
    p, _ = virgin
    lo = _analyze(p, ahe_branch=True)
    hi = _analyze(p, ahe_branch=True, ahe_b_min_T=3.0)
    a_lo, a_hi = lo.data["points"][0]["ahe"], hi.data["points"][0]["ahe"]
    assert a_hi["b_min_T"] == 3.0 and a_hi["fit_window_min_T"] == 3.0
    assert a_hi["down"]["n_fit"] < a_lo["down"]["n_fit"]


def test_without_thickness_rho_ahe_is_gated(virgin):
    p, truth = virgin
    res = _analyze(p, thickness=False, ahe_branch=True)
    assert res.status == "gated"
    a = res.data["points"][0]["ahe"]
    assert a["R_ahe_ohm"] == pytest.approx(truth["step_ohm"], rel=0.01)
    assert a["R_ahe_step_ohm"] == pytest.approx(truth["step_ohm"], rel=0.02)
    assert a["rho_ahe_ohm_m"] is None and a["R0"] is None and a["rho_ahe_step_ohm_m"] is None
    cap = _cap(res)
    assert cap["applicable"] is False
    assert "thickness" in cap["reason"].lower()


def test_no_anomalous_term_is_declined_not_reported(tmp_path):
    p = tmp_path / "no_ahe.dat"
    truth = mk.write_hall_ahe(p, protocol="loop", rho_ahe=0.0)
    res = _analyze(p, ahe_branch=True)
    for pt in res.data["points"]:
        a = pt["ahe"]
        assert a["R0"] == pytest.approx(truth["R0"], rel=0.05)
        assert a["rho_ahe_ohm_m"] is None
        assert "rho_ahe_unresolved" in a["flags"]
        # no switch to find: no H_c, no step at it, and the scan finds nothing significant
        assert a["hc_T"] is None and "hc_not_detected" in a["flags"]
        assert a["rho_ahe_step_ohm_m"] is None and "step_no_hc" in a["flags"]
        assert a["rho_ahe_step_scan_ohm_m"] is None
        assert "step_scan_not_significant" in a["flags"]
        # nothing switched, so there is no coercive field or remanence to report
        assert a["down"]["coercive_field_T"] is None and a["down"]["remanence_ohm"] is None
    assert _cap(res)["applicable"] is False


def test_stage_b_warning_when_ahe_resolved(virgin):
    p, _ = virgin
    res = _analyze(p, ahe_branch=True)
    assert any("ahe.R0" in w for w in res.warnings)


def test_non_hysteretic_r0_matches_stage_b(hall_synth_path):
    """Without hysteresis the branch path and the averaged Stage B path measure the same
    slope; the shipped fixture has no time stamps, so drift removal says why it did not run."""
    res = HallAnalyzer().analyze(load_dat(str(hall_synth_path)),
                                 RunConfig(hall={"hall_channel": 1, "thickness_mm": 0.1,
                                                 "ahe_branch": True}))
    paired = [pt for pt in res.data["points"] if pt["ahe"]["R0"] is not None]
    assert paired
    for pt in paired:
        assert pt["ahe"]["R0"] == pytest.approx(pt["R_H"], rel=1e-3)
        assert pt["ahe"]["rho_ahe_ohm_m"] is None
        assert "drift_no_time_column" in pt["ahe"]["flags"]
        assert pt["ahe"]["drift_corrected"] is False


def test_export_writes_ahe_sibling(virgin, tmp_path):
    p, truth = virgin
    res = _analyze(p, ahe_branch=True)
    out = export_result(res, tmp_path / "out" / "run")
    rows = list(_DR(open(out["hall_ahe"], newline="")))
    assert len(rows) == 2
    r = rows[0]
    assert float(r["rho_ahe_fit (Ohm*m)"]) == pytest.approx(truth["rho_ahe"], rel=0.01)
    assert float(r["rho_ahe_step (Ohm*m)"]) == pytest.approx(truth["rho_ahe"], rel=0.02)
    assert float(r["rho_ahe_step_scan (Ohm*m)"]) == pytest.approx(truth["rho_ahe"], rel=0.03)
    assert float(r["rho_ahe_step_scan_sigma (Ohm*m)"]) > 0
    assert not any("bound" in c for c in r)
    assert float(r["remanence_sigma (Ohm)"]) > 0
    assert r["coercive_field (T)"] == ""            # withheld -> blank cell, never a guess
    assert "coercive_field_" in r["flags"]


def test_export_without_ahe_writes_no_sibling(virgin, tmp_path):
    p, _ = virgin
    out = export_result(_analyze(p), tmp_path / "out" / "run")
    assert "hall_ahe" not in out


def test_cli_flags(virgin):
    p, _ = virgin
    r = subprocess.run([sys.executable, "-m", "cryosweep_cli", "analyze", str(p), "--probe",
                        "hall", "--hall-channel", "1", "--thickness", "0.1", "--ahe-branch",
                        "--ahe-bmin", "1.5", "--no-ahe-drift", "--ahe-hc", "150:0.2,200:0.3",
                        "--ahe-hc-margin", "0.4", "--ahe-keep-first"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode in (0, 11), r.stderr
    pts = json.loads(r.stdout)["data"]["points"]
    a = pts[0]["ahe"]
    assert a["b_min_T"] == 1.5
    assert a["drift_corrected"] is False
    assert a["dropped_first_reading"] is False
    assert a["hc_source"] == "config" and a["hc_T"] == 0.2
    assert pts[1]["ahe"]["hc_T"] == 0.3
    assert a["fit_window_min_T"] == 1.5


# ---- review fixes 2026-11: ordinary-Hall bias, scan, coercive/remanence decline, repeats ----

@pytest.mark.parametrize("r0", [5.0e-7, -6.0e-7])
def test_step_removes_the_ordinary_hall_slope(tmp_path, r0):
    """The step windows' centres sit 1.2 T apart, so a plain difference of window means
    carries R0 * 0.6 T on top of the anomalous step. With an ordinary slope comparable to
    the step (|r0|/d ~ the step per tesla) that was a 24-72 % error quoted at ~10 sigma."""
    p = tmp_path / "steep.dat"
    truth = mk.write_hall_ahe(p, protocol="loop", r0=r0)
    res = _analyze(p, ahe_branch=True, ahe_coercive_field_T={150.0: 0.2, 200.0: 0.2})
    for pt in res.data["points"]:
        a = pt["ahe"]
        assert a["R0"] == pytest.approx(r0, rel=0.01)
        assert a["rho_ahe_ohm_m"] == pytest.approx(truth["rho_ahe"], rel=0.01)
        assert a["rho_ahe_step_ohm_m"] == pytest.approx(truth["rho_ahe"], rel=0.02)
        assert a["rho_ahe_step_scan_ohm_m"] == pytest.approx(truth["rho_ahe"], rel=0.03)
        # the coercive field is where M reverses, i.e. where the ANOMALOUS part crosses
        # zero -- not where R0*B + R_ahe*m does, which a steep slope moves by ~0.05 T
        assert a["down"]["coercive_field_T"] == pytest.approx(-truth["bc"], abs=0.02)


def test_zero_ahe_with_a_steep_slope_publishes_no_anomalous_step(tmp_path):
    """A non-magnetic sample with a large ordinary slope and a (wrong) H_c supplied: the old
    step read 0.6 T x slope as an anomalous term. Now the step is noise -- withheld by the
    decline rule or, where the 1-sigma rule lets noise through, consistent with zero -- and
    the scan, which picks the largest of many trial steps, reports nothing."""
    p = tmp_path / "steep_zero.dat"
    truth = mk.write_hall_ahe(p, protocol="loop", rho_ahe=0.0, r0=5.0e-7)
    res = _analyze(p, ahe_branch=True, ahe_coercive_field_T={150.0: 0.3, 200.0: 0.3})
    for pt in res.data["points"]:
        a = pt["ahe"]
        assert a["R0"] == pytest.approx(truth["R0"], rel=0.01)
        st = a["rho_ahe_step_ohm_m"]
        if st is not None:
            assert abs(st) <= 3 * a["rho_ahe_step_sigma_ohm_m"]
            assert abs(st) < 0.01 * mk.RHO_AHE
        assert a["rho_ahe_step_scan_ohm_m"] is None
        assert "step_scan_not_significant" in a["flags"]


def test_coercive_field_and_remanence_carry_sigma(loop):
    p, truth = loop
    res = _analyze(p, ahe_branch=True, ahe_drop_first=False)
    for pt in res.data["points"]:
        d = pt["ahe"]["down"]
        assert d["coercive_field_T"] == pytest.approx(-truth["bc"], abs=0.02)
        assert 0 < d["coercive_field_sigma_T"] < 0.1
        assert d["remanence_ohm"] == pytest.approx(truth["remanence_ohm"], rel=0.03)
        assert 0 < d["remanence_sigma_ohm"] < 0.03 * truth["remanence_ohm"]


def test_down_branch_crossing_at_positive_field_is_withheld():
    """The down branch reverses at B < 0. A sign change at B > 0 (e.g. a paired curve that
    only covers B >= 0, or an ordinary slope crossing the offset) is not a coercive field."""
    import numpy as np

    from cryosweep_core.analyzers.hall import _ahe_crossing
    B = np.arange(-2.0, 2.01, 0.2)
    r = 1e-3 * (B - 0.3)
    hc, sig, why = _ahe_crossing(B, r, np.zeros(B.size, bool), 1e-6)
    assert hc is None and sig is None and why == "coercive_field_positive"
    hc, sig, why = _ahe_crossing(B, 1e-3 * (B + 0.3), np.zeros(B.size, bool), 1e-6)
    assert why is None and hc == pytest.approx(-0.3, abs=1e-9) and 0 < sig < 0.2


def test_partial_repeat_at_one_temperature_is_declined(tmp_path):
    """An aborted down sweep (+Bmax -> 0) followed by the full sequence at the same
    temperature covers 0 .. +Bmax twice in each direction. The old rule counted only
    down sweeps spanning half the widest one and let a slightly short repeat through."""
    p = tmp_path / "aborted.dat"
    mk.write_hall_ahe(p, protocol="aborted")
    res = _analyze(p, ahe_branch=True)
    for pt in res.data["points"]:
        a = pt["ahe"]
        assert "multiple_loops_pooled" in a["flags"]
        assert a["rho_ahe_ohm_m"] is None and a["rho_ahe_step_ohm_m"] is None
    assert "multiple_loops_pooled" in _cap(res)["reason"]


def test_switch_broader_than_the_step_windows_is_withheld(tmp_path):
    """With a switch 1.5 T wide the step windows sit on the switch itself: a local slope
    fitted to them is the switch, not the ordinary Hall background, and the "step" left over
    is a fraction of the truth (1.6e-4 for 5e-3 Ohm, at ~6 sigma). The local slope then
    disagrees with the high-field R0; the step and the scan are withheld with a flag."""
    p = tmp_path / "broad.dat"
    mk.write_hall_ahe(p, protocol="loop", w=1.5, bc=0.45)
    res = _analyze(p, ahe_branch=True, ahe_coercive_field_T={150.0: 0.45, 200.0: 0.45})
    for pt in res.data["points"]:
        a = pt["ahe"]
        assert a["rho_ahe_step_ohm_m"] is None
        assert "step_background_not_ordinary_hall" in a["flags"]
        assert a["rho_ahe_step_scan_ohm_m"] is None


def test_noise_level_step_does_not_open_a_coercive_field(tmp_path):
    """Zero AHE, steep slope, H_c supplied, twelve noise realisations. The 1-sigma decline
    rule lets a noise-level step through now and then; a coercive field or remanence read
    off that would be the crossing of pure noise. Both need a step significant at 5 sigma."""
    p = tmp_path / "zero_many.dat"
    temps = tuple(20.0 + 10.0 * i for i in range(12))
    mk.write_hall_ahe(p, temps=temps, protocol="loop", rho_ahe=0.0, r0=5.0e-7)
    res = _analyze(p, ahe_branch=True, ahe_coercive_field_T={t: 0.3 for t in temps})
    for pt in res.data["points"]:
        d = pt["ahe"]["down"]
        assert d["coercive_field_T"] is None and d["remanence_ohm"] is None
        assert "coercive_field_no_significant_step" in d["flags"]


# ---- fit-window ladder (a spread is not an error bar) ----

def test_fit_ladder_is_quiet_when_m_is_saturated(virgin):
    """Saturated M (switch width 0.08 T): raising the window's lower edge moves rho_AHE by
    noise only. The primary rung IS the published fit, so nothing published changes."""
    p, truth = virgin
    res = _analyze(p, ahe_branch=True)
    for pt in res.data["points"]:
        a = pt["ahe"]
        lad = a["fit_ladder"]
        assert [r["b_min_T"] for r in lad] == pytest.approx(
            [a["fit_window_min_T"] + d for d in (0.0, 0.5, 1.0, 1.5, 2.0)])
        assert lad[0]["R_ahe_ohm"] == a["R_ahe_ohm"]
        assert lad[0]["R0_slope_ohm_per_T"] == a["R0_slope_ohm_per_T"]
        assert all(r["n_points"] >= 4 and not r["unresolved"] for r in lad)
        assert a["R_ahe_spread_ohm"] is not None
        assert a["R_ahe_spread_ohm"] < 3 * max(r["R_ahe_sigma_ohm"] for r in lad)
        assert a["rho_ahe_spread_ohm_m"] == pytest.approx(a["R_ahe_spread_ohm"] * mk.THICK_M)
        assert a["R0_spread"] is not None
        assert "rho_ahe_window_sensitive" not in a["flags"]
        assert "fit_ladder_incomplete" not in a["flags"]


def test_fit_ladder_flags_an_unsaturated_magnetisation(tmp_path):
    """Switch 3 T wide: M is not saturated in the fit window, the intercept absorbs the
    tail and rho_AHE climbs as the window moves out. The published fit stays (it is
    resolved), but the spread is reported beside its sigma and the flag says the window
    moves it by far more than sigma does."""
    p = tmp_path / "unsat.dat"
    truth = mk.write_hall_ahe(p, protocol="loop", w=3.0)
    res = _analyze(p, ahe_branch=True, ahe_coercive_field_T={150.0: 0.2, 200.0: 0.2})
    for pt in res.data["points"]:
        a = pt["ahe"]
        assert a["rho_ahe_ohm_m"] is not None
        assert a["rho_ahe_ohm_m"] < 0.8 * truth["rho_ahe"]
        assert "rho_ahe_window_sensitive" in a["flags"]
        assert a["rho_ahe_spread_ohm_m"] > 3 * a["rho_ahe_sigma_ohm_m"]
        vals = [r["R_ahe_ohm"] for r in a["fit_ladder"] if not r["unresolved"]]
        assert vals == sorted(vals)            # climbs toward the truth as |B| grows


def test_fit_ladder_without_two_resolved_rungs_reports_no_spread(virgin):
    """A window starting at 4.5 T on a 5 T loop leaves a single usable rung: no spread
    (None, never 0.0) and a flag saying why."""
    p, _ = virgin
    res = _analyze(p, ahe_branch=True, ahe_b_min_T=4.5)
    a = res.data["points"][0]["ahe"]
    assert a["R_ahe_spread_ohm"] is None and a["rho_ahe_spread_ohm_m"] is None
    assert "fit_ladder_incomplete" in a["flags"]


def test_export_carries_the_fit_spread(virgin, tmp_path):
    p, _ = virgin
    out = export_result(_analyze(p, ahe_branch=True), tmp_path / "o" / "run")
    r = next(_DR(open(out["hall_ahe"], newline="", encoding="utf-8")))
    assert float(r["rho_ahe_fit_spread (Ohm*m)"]) >= 0
    assert r["R0_spread (m^3/C)"] != ""
    lp = pathlib.Path(out["hall_ahe_ladder"])
    rows = list(_DR(open(lp, newline="", encoding="utf-8")))
    assert len(rows) == 2 * 5
    assert {"temperature (K)", "b_min (T)", "R_ahe (Ohm)", "R_ahe_sigma (Ohm)",
            "R0_slope (Ohm/T)", "n_points", "unresolved"} <= set(rows[0])


# ---- H_c detection and cross-check; settings that do nothing ----

def test_switch_detected_under_a_steep_negative_slope(tmp_path):
    """The old contrast compared the steepest |dR/dB| with the median |dR/dB|, which the
    ordinary slope sets: a slope opposing the switch hid it (contrast 3 < 5)."""
    p = tmp_path / "neg.dat"
    truth = mk.write_hall_ahe(p, protocol="loop", r0=-6.0e-7)
    res = _analyze(p, ahe_branch=True)
    for pt in res.data["points"]:
        a = pt["ahe"]
        assert a["hc_source"] == "down_sweep_switch"
        assert a["hc_T"] == pytest.approx(truth["bc"], abs=0.15)
        assert a["rho_ahe_step_ohm_m"] == pytest.approx(truth["rho_ahe"], rel=0.02)


def test_a_single_glitch_is_not_a_switch(tmp_path):
    """Zero AHE, steep slope, one outlier reading on the down sweep at -2 T: the steepest
    gradient sits next to the glitch, but nothing changes level across it."""
    p = tmp_path / "glitch.dat"
    mk.write_hall_ahe(p, protocol="loop", rho_ahe=0.0, r0=5.0e-7, glitch=(-2.0, 5.0e-3))
    res = _analyze(p, ahe_branch=True)
    for pt in res.data["points"]:
        a = pt["ahe"]
        assert a["hc_T"] is None and "hc_not_detected" in a["flags"]
        assert a["rho_ahe_step_ohm_m"] is None


def test_supplied_hc_that_disagrees_with_the_measured_switch_is_flagged(tmp_path):
    """H_c = 1.5 T supplied where the loop switches at 0.2 T: the step at -1.5 T measures
    no reversal. Flagged, the measured switch reported beside it, and the step withheld."""
    p = tmp_path / "wronghc.dat"
    truth = mk.write_hall_ahe(p, protocol="loop")
    res = _analyze(p, ahe_branch=True, ahe_coercive_field_T={150.0: 1.5, 200.0: 1.5})
    for pt in res.data["points"]:
        a = pt["ahe"]
        assert a["hc_source"] == "config" and a["hc_T"] == 1.5
        assert a["hc_detected_T"] == pytest.approx(truth["bc"], abs=0.15)
        assert "hc_config_disagrees_with_switch" in a["flags"]
        assert a["rho_ahe_step_ohm_m"] is None
    # agreeing within tolerance: no flag
    ok = _analyze(p, ahe_branch=True, ahe_coercive_field_T={150.0: 0.25, 200.0: 0.25})
    for pt in ok.data["points"]:
        assert "hc_config_disagrees_with_switch" not in pt["ahe"]["flags"]
        assert pt["ahe"]["rho_ahe_step_ohm_m"] is not None


def test_ahe_settings_without_the_opt_in_warn(virgin):
    p, _ = virgin
    res = _analyze(p, ahe_b_min_T=2.0, ahe_coercive_field_T={150.0: 0.3})
    assert all(pt["ahe"] is None for pt in res.data["points"])
    w = [x for x in res.warnings if "ahe_branch" in x]
    assert w and "ahe_b_min_T" in w[0] and "ahe_coercive_field_T" in w[0]
    assert not any("ahe_branch" in x for x in _analyze(p).warnings)


def test_unmatched_hc_temperature_warns(virgin):
    p, _ = virgin
    res = _analyze(p, ahe_branch=True, ahe_coercive_field_T={150.0: 0.2, 77.0: 0.3})
    w = [x for x in res.warnings if "77" in x]
    assert w and "no loop" in w[0]
    assert not any("150" in x and "no loop" in x for x in res.warnings)


def test_hall_tdep_says_it_ignores_ahe_settings(hall_tdep_synth_path):
    from cryosweep_core.analyzers.hall_tempdep import HallTempDepAnalyzer
    res = HallTempDepAnalyzer().analyze(load_dat(str(hall_tdep_synth_path)),
                                        RunConfig(hall={"hall_channel": 1, "ahe_branch": True}))
    assert any("ahe" in x and "hall_tdep" in x for x in res.warnings)


# ---- noiseless input (owner decision Q6, 2026-11-14): publish, flag, warn ----

def test_noiseless_loop_publishes_flagged_values(tmp_path):
    """Exact readings leave a residual sigma at the float-noise floor. As on every other
    probe, the value is published with that sigma, flagged *_sigma_degenerate, and one
    warning says the sigma is not an uncertainty -- not withheld."""
    p = tmp_path / "exact.dat"
    truth = mk.write_hall_ahe(p, protocol="loop", noise=0.0, drift=0.0, spike=False)
    res = _analyze(p, ahe_branch=True, ahe_drop_first=False, ahe_drift=False,
                   ahe_coercive_field_T={150.0: 0.2, 200.0: 0.2})
    for pt in res.data["points"]:
        a = pt["ahe"]
        assert a["rho_ahe_ohm_m"] == pytest.approx(truth["rho_ahe"], rel=1e-3)
        assert a["rho_ahe_sigma_ohm_m"] is not None
        assert "rho_ahe_sigma_degenerate" in a["flags"]
        assert a["R0"] == pytest.approx(truth["R0"], rel=1e-3)
        assert "rho_ahe_unresolved" not in a["flags"]
    assert any("float-noise" in w and "ahe" in w for w in res.warnings)
    assert _cap(res)["applicable"] is True


def test_noiseless_zero_ahe_finds_no_step(tmp_path):
    """No anomalous term, exact readings: float noise must not become a scanned step, a
    detected switch or a coercive field."""
    p = tmp_path / "exact_zero.dat"
    mk.write_hall_ahe(p, protocol="loop", noise=0.0, drift=0.0, spike=False, rho_ahe=0.0,
                      r0=5.0e-7)
    res = _analyze(p, ahe_branch=True, ahe_drop_first=False, ahe_drift=False)
    for pt in res.data["points"]:
        a = pt["ahe"]
        assert a["hc_T"] is None
        assert a["rho_ahe_step_scan_ohm_m"] is None
        assert a["down"]["coercive_field_T"] is None
        assert a["rho_ahe_ohm_m"] is None or abs(a["rho_ahe_ohm_m"]) < 1e-9 * mk.RHO_AHE


# ---- 2026-11-15 owner decisions O1/O5/O8: one flag source, no-switch decline, drift floor ----

def test_top_level_fit_flags_follow_the_branch():
    """The top level reports the fit's R0/R_ahe flags as the down branch states them -- one
    source of truth. A non-finite sigma on the branch is r0_sigma_degenerate there; the top
    level used to add r0_unresolved beside it, so the two lists disagreed on why."""
    from cryosweep_core.analyzers.hall import HallAHEBranch, _ahe_fit_flags
    br = HallAHEBranch(R0_slope_ohm_per_T=None, R_ahe_ohm=1.0, R_ahe_sigma_ohm=0.1,
                       flags=["r0_sigma_degenerate"])
    assert _ahe_fit_flags(br) == ["r0_sigma_degenerate"]
    br = HallAHEBranch(R0_slope_ohm_per_T=None, R_ahe_ohm=None, flags=["fit_too_few_points"])
    assert _ahe_fit_flags(br) == ["r0_unresolved", "rho_ahe_unresolved"]
    br = HallAHEBranch(R0_slope_ohm_per_T=2.0, R_ahe_ohm=None, flags=["rho_ahe_unresolved"])
    assert _ahe_fit_flags(br) == ["rho_ahe_unresolved"]


def test_csv_flags_cell_lists_each_flag_once(tmp_path):
    """HallAHE.flags and HallAHEBranch.flags both carry the fit flags; the CSV cell joins
    the two lists and used to show rho_ahe_unresolved twice in one row."""
    p = tmp_path / "no_ahe.dat"
    mk.write_hall_ahe(p, protocol="loop", rho_ahe=0.0)
    res = _analyze(p, ahe_branch=True)
    a = res.data["points"][0]["ahe"]
    assert "rho_ahe_unresolved" in a["flags"] and "rho_ahe_unresolved" in a["down"]["flags"]
    out = export_result(res, tmp_path / "o" / "run")
    for r in _DR(open(out["hall_ahe"], newline="", encoding="utf-8")):
        fl = r["flags"].split(";")
        assert len(fl) == len(set(fl)), fl


def test_no_switch_declines_the_high_field_intercept(tmp_path):
    """No hysteresis, a magnetisation still curving at 5 T (paramagnet-like): the fit's
    intercept is resolved but it is curvature, not an anomalous step -- no switch was seen.
    Declined: rho_AHE null everywhere, the reason flagged, the raw intercept under
    `withheld`. R0 is still published."""
    p = tmp_path / "para.dat"
    mk.write_hall_ahe(p, protocol="loop", bc=0.0, w=3.0)
    res = _analyze(p, ahe_branch=True)
    for pt in res.data["points"]:
        a = pt["ahe"]
        assert "hc_not_detected" in a["flags"]
        assert a["rho_ahe_ohm_m"] is None and a["rho_ahe_sigma_ohm_m"] is None
        assert a["R_ahe_ohm"] is None and a["R_ahe_sigma_ohm"] is None
        assert a["down"]["R_ahe_ohm"] is None and a["down"]["R_ahe_sigma_ohm"] is None
        assert a["rho_ahe_spread_ohm_m"] is None and a["R_ahe_spread_ohm"] is None
        assert all(r["R_ahe_ohm"] is None for r in a["fit_ladder"])
        assert "rho_ahe_no_switch" in a["flags"] and "rho_ahe_no_switch" in a["down"]["flags"]
        w = a["withheld"]
        assert w["R_ahe_ohm"] is not None and abs(w["R_ahe_ohm"]) > 3 * w["R_ahe_sigma_ohm"]
        assert w["rho_ahe_ohm_m"] == pytest.approx(w["R_ahe_ohm"] * mk.THICK_M)
        assert a["R0"] is not None
        assert a["down"]["coercive_field_T"] is None and a["down"]["remanence_ohm"] is None
    assert _cap(res)["applicable"] is False
    out = export_result(res, tmp_path / "o" / "run")
    r = next(_DR(open(out["hall_ahe"], newline="", encoding="utf-8")))
    assert r["rho_ahe_fit (Ohm*m)"] == "" and r["R_ahe_fit (Ohm)"] == ""


def test_supplied_hc_is_not_a_missing_switch(tmp_path):
    """A user-supplied H_c (e.g. from M(H)) asserts a switch, so hc_not_detected does not
    fire and the intercept is not declined for want of one."""
    p = tmp_path / "para.dat"
    mk.write_hall_ahe(p, protocol="loop", bc=0.0, w=3.0)
    res = _analyze(p, ahe_branch=True, ahe_coercive_field_T={150.0: 0.2, 200.0: 0.2})
    for pt in res.data["points"]:
        a = pt["ahe"]
        assert "hc_not_detected" not in a["flags"] and "rho_ahe_no_switch" not in a["flags"]
        assert a["rho_ahe_ohm_m"] is not None and a["withheld"] is None


def test_a_switching_sample_withholds_nothing(virgin):
    p, _ = virgin
    for pt in _analyze(p, ahe_branch=True).data["points"]:
        assert pt["ahe"]["withheld"] is None and "rho_ahe_no_switch" not in pt["ahe"]["flags"]


def test_float_noise_drift_is_flagged_degenerate(tmp_path):
    """Exact readings, no drift: the drift fit returns k ~ 1e-19 +- 1e-20 Ohm/s, which the
    sigma >= |k| test calls resolved. Its sigma is float noise against the resistance it
    corrects, so it is published with drift_sigma_degenerate (Q6), never as a measurement."""
    p = tmp_path / "exact.dat"
    mk.write_hall_ahe(p, protocol="loop", noise=0.0, drift=0.0, spike=False)
    res = _analyze(p, ahe_branch=True, ahe_drop_first=False,
                   ahe_coercive_field_T={150.0: 0.2, 200.0: 0.2})
    for pt in res.data["points"]:
        a = pt["ahe"]
        assert a["drift_corrected"] is True and a["drift_ohm_per_s"] is not None
        assert "drift_sigma_degenerate" in a["flags"]
        assert "drift_unresolved" not in a["flags"]
    assert any("float-noise" in w and "ahe" in w for w in res.warnings)


def test_noisy_drift_is_not_degenerate(virgin):
    p, _ = virgin
    for pt in _analyze(p, ahe_branch=True).data["points"]:
        assert "drift_sigma_degenerate" not in pt["ahe"]["flags"]


@pytest.mark.parametrize("w", [0.08, 0.6])
def test_a_virgin_sweep_is_never_searched_for_the_switch(tmp_path, w):
    """Mirror protocol (virgin to -Bmax first): the only sweep running down through B < 0
    is the virgin curve, which crosses zero magnetisation at B = 0 and has no coercive
    field. Searched for the switch, a broad virgin rise (w = 0.6 T) passed for one: H_c came
    out at a fraction of the true value and an anomalous step was published that the same
    sample, measured the standard way, declines. The mirror loop must decline (no switch,
    nothing published) at either width; at w = 0.6 T that is the standard protocol's outcome."""
    if w > 0.5:
        q = tmp_path / "standard.dat"
        mk.write_hall_ahe(q, temps=(150.0,), protocol="virgin_fine", w=w)
        std = _analyze(q, ahe_branch=True).data["points"][0]["ahe"]
        assert std["rho_ahe_ohm_m"] is None and "rho_ahe_no_switch" in std["flags"]   # premise
    p = tmp_path / "mirror.dat"
    mk.write_hall_ahe(p, temps=(150.0,), protocol="mirror", w=w)
    for pt in _analyze(p, ahe_branch=True).data["points"]:
        a = pt["ahe"]
        assert a["hc_T"] is None and "hc_not_detected" in a["flags"]
        assert a["rho_ahe_ohm_m"] is None and a["R_ahe_ohm"] is None
        assert "rho_ahe_no_switch" in a["flags"]


def test_a_mirror_loop_with_a_supplied_hc_still_measures(tmp_path):
    """The virgin is only kept out of the switch search: a supplied H_c sets the window,
    and the mirror loop then gives the anomalous step."""
    p = tmp_path / "mirror.dat"
    truth = mk.write_hall_ahe(p, temps=(150.0,), protocol="mirror")
    for pt in _analyze(p, ahe_branch=True, ahe_coercive_field_T={150.0: truth["bc"]}).data["points"]:
        a = pt["ahe"]
        assert a["rho_ahe_ohm_m"] == pytest.approx(truth["rho_ahe"], rel=0.02)
        assert "rho_ahe_no_switch" not in a["flags"]
