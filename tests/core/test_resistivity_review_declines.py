"""Decline gaps in resistivity found by the 2026-11-14 CLI review (D1, D2).

D1: a declined power-law exponent (n_unresolved / n_at_bound) was blanked in the CSV but kept
in JSON `power_law.params` and printed by `report`. Owner decision: null the params, keep the
originals under `power_law.withheld` (the Hall pattern), and have the report say "declined".

D2: RRR was rho(T_high)/rho(T_low) over whatever ramp was there. On a superconductor the
denominator is the zero-resistance noise floor (86.7 instead of ~1.08); on a partial ramp
(18-70 K, 119-181 K) the ratio is not a residual-resistivity ratio at all. Owner decision:
with a detected transition, divide by rho_N just above T_c and say so; when the ramp does not
reach both bounds, RRR is null with a reason and the plain ratio travels as `rho_ratio` with
both temperatures.
"""
import pathlib

import pytest

from cryosweep_core.analyzers.resistivity import ResistivityAnalyzer
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.reports import build_report

EXAMPLES = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _res(name):
    return ResistivityAnalyzer().analyze(load_dat(str(EXAMPLES / name)), RunConfig())


def _declined_bridge(res):
    for b in res.data["bridges"]:
        pl = b.get("power_law") or {}
        if {"n_unresolved", "n_at_bound"} & set(pl.get("quality_flags") or []):
            return b
    pytest.fail("example no longer carries a declined power-law fit")


def test_declined_power_law_params_are_null_in_json_and_kept_under_withheld():
    b = _declined_bridge(_res("resistivity_superconductor.dat"))
    pl = b["power_law"]
    assert all(v is None for v in pl["params"].values()), pl["params"]
    assert all(v is None for v in pl["sigma"].values()), pl["sigma"]
    w = pl["withheld"]
    assert w["params"]["n"] == pytest.approx(0.618, abs=0.01)
    assert w["sigma"]["n"] > abs(w["params"]["n"])


def test_report_does_not_print_a_declined_exponent():
    res = _res("resistivity_superconductor.dat")
    b = _declined_bridge(res)
    n = b["power_law"]["withheld"]["params"]["n"]
    md = build_report(res)["markdown"]
    assert f"{n:.3f}" not in md
    assert "declined" in md and "n_unresolved" in md


def test_superconductor_rrr_uses_the_normal_state_above_tc():
    res = _res("resistivity_superconductor.dat")
    b = next(b for b in res.data["bridges"] if b["channel"] == 1)
    curve = max(b["rho_t_curves"], key=lambda c: c["n_points"])
    assert b["rrr"] == pytest.approx(1.08, abs=0.03)
    assert b["rrr_basis"] == "normal_state_above_tc"
    assert b["rrr_t_low"] > curve["tc_onset_k"]


def test_full_ramp_metal_keeps_lowest_t_basis(act_synth_path):
    res = ResistivityAnalyzer().analyze(load_dat(str(act_synth_path)), RunConfig())
    b = next(b for b in res.data["bridges"] if b["channel"] == 1)
    assert 1.8 < b["rrr"] < 2.1
    assert b["rrr_basis"] == "lowest_t"
    assert b["rho_ratio"] is None


@pytest.mark.parametrize("name, t_lo, t_hi", [
    ("hall_temperature_dependence.dat", 20.0, 68.0),
    ("hall_mixed_sweeps.dat", 121.6, 177.8),
])
def test_partial_ramp_declines_rrr_and_names_the_ratio(name, t_lo, t_hi):
    res = _res(name)
    for b in res.data["bridges"]:
        if b.get("rho_ratio") is None:
            continue
        assert b["rrr"] is None and b["rrr_std"] is None
        assert b["rrr_declined"] == "partial_ramp"
        assert b["rho_ratio_t_low"] == pytest.approx(t_lo, abs=1.0)
        assert b["rho_ratio_t_high"] == pytest.approx(t_hi, abs=1.0)
        break
    else:
        pytest.fail("no bridge carried a rho_ratio")
    caps = {c["name"]: c for c in res.data["capabilities"]}
    assert caps["RRR"]["applicable"] is False
    assert "partial" in caps["RRR"]["reason"]
