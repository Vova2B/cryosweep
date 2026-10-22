"""rho from the raw resistance column and user geometry, rho = R * A / L.

When a resistivity column's unit is not recognised, or there is no resistivity column, the
resistance column `Bridge N Resistance (Ohms)` plus the sample geometry the USER supplies
still determines rho. Precedence (docs/physics-reference.md, "rho source"):

  1. complete user geometry (A = --area-mm2, or --width-mm x --thickness-mm; L = --length-mm)
     -> rho = R*A/L, flagged rho_from_resistance_and_geometry, geometry echoed. Where a
     recognised resistivity column also exists, rho_column / (R*A/L) is reported as a
     consistency diagnostic and flagged beyond 3 %.
  2. else a recognised resistivity column.
  3. else gated, naming the geometry flags -- a geometry is never guessed.

Fixtures: fixtures/make_rho_units.py. A/L = 1 mm reproduces the Ohm-m column exactly.
"""
import json
import pathlib
import subprocess
import sys

import pytest
from pydantic import ValidationError

from cryosweep_core.analyzers.hall import HallAnalyzer
from cryosweep_core.analyzers.hall_tempdep import HallTempDepAnalyzer
from cryosweep_core.analyzers.resistivity import ResistivityAnalyzer
from cryosweep_core.analyzers.tto import TTOAnalyzer
from cryosweep_core.config import RunConfig, SampleGeometry
from cryosweep_core.io.loader import load_dat

ROOT = pathlib.Path(__file__).resolve().parents[2]
FX = pathlib.Path(__file__).parent / "fixtures"
OHM_M = FX / "rho_units_ohm_m_synth.dat"
UNKNOWN = FX / "rho_units_unrecognized_synth.dat"
R_ONLY = FX / "rho_resistance_only_synth.dat"

GEOM_WT = {"width_mm": 1.0, "thickness_mm": 0.5, "length_mm": 0.5}     # A/L = 1 mm
GEOM_A = {"cross_section_mm2": 0.5, "length_mm": 0.5}                   # A/L = 1 mm


def _res(path, geometry=None):
    cfg = RunConfig(geometry=geometry) if geometry else RunConfig()
    return ResistivityAnalyzer().analyze(load_dat(path), cfg)


def _bridge(res, ch=2):
    return next(b for b in res.data["bridges"] if b["channel"] == ch)


def _rho_t(b):
    return b["rho_t_curves"][0]["rho"]


# ---------------------------------------------------------------- geometry model

def test_area_from_width_times_thickness_or_given_directly():
    assert SampleGeometry(**GEOM_WT).area_mm2() == pytest.approx(0.5)
    assert SampleGeometry(**GEOM_A).area_mm2() == pytest.approx(0.5)
    assert SampleGeometry(**GEOM_WT).complete() and SampleGeometry(**GEOM_A).complete()
    assert not SampleGeometry(cross_section_mm2=0.5).complete()        # no L
    assert not SampleGeometry(width_mm=1.0, length_mm=0.5).complete()  # no thickness


def test_contradictory_area_is_rejected_not_resolved():
    with pytest.raises(ValidationError):
        SampleGeometry(width_mm=1.0, thickness_mm=0.5, cross_section_mm2=0.7, length_mm=0.5)
    # consistent duplicates are fine
    SampleGeometry(width_mm=1.0, thickness_mm=0.5, cross_section_mm2=0.5, length_mm=0.5)


# ---------------------------------------------------------------- resistivity probe

@pytest.mark.parametrize("path", [UNKNOWN, R_ONLY], ids=["unrecognised_unit", "no_rho_column"])
@pytest.mark.parametrize("geom", [GEOM_WT, GEOM_A], ids=["w_x_t", "area"])
def test_rho_from_resistance_and_geometry(path, geom):
    res = _res(path, geom)
    assert res.status in ("ok", "low_confidence")
    b = _bridge(res)
    assert b["rho_source"] == "geometry"
    assert "rho_from_resistance_and_geometry" in b["rho_flags"]
    assert b["geometry"]["area_mm2"] == pytest.approx(0.5)
    assert b["geometry"]["length_mm"] == pytest.approx(0.5)
    ref = _bridge(_res(OHM_M))                              # the recognised Ohm-m column
    assert _rho_t(b) == pytest.approx(_rho_t(ref), rel=1e-9)


@pytest.mark.parametrize("path, what", [(UNKNOWN, "Ohm-in"), (R_ONLY, "no resistivity column")],
                         ids=["unrecognised_unit", "no_rho_column"])
def test_no_geometry_gates_naming_the_flags(path, what):
    res = _res(path)
    assert res.status == "gated"
    (g,) = [g for g in res.gate if g.need == "sample_geometry"]
    assert "--length-mm" in g.remedy["flag"] and "--area-mm2" in g.remedy["flag"]
    assert "--length-mm" in g.remedy["example"]
    assert what in g.reason


def test_recognised_column_with_matching_geometry_reports_consistency_one():
    b = _bridge(_res(OHM_M, GEOM_WT))
    assert b["rho_source"] == "geometry"
    assert b["rho_column_consistency"] == pytest.approx(1.0, rel=1e-6)
    assert "rho_column_geometry_mismatch" not in b["rho_flags"]


def test_recognised_column_with_wrong_geometry_is_flagged():
    res = _res(OHM_M, {**GEOM_WT, "length_mm": 0.6})       # A/L = 0.833 mm -> ratio 1.2
    b = _bridge(res)
    assert b["rho_column_consistency"] == pytest.approx(1.2, rel=1e-6)
    assert "rho_column_geometry_mismatch" in b["rho_flags"]
    assert any("ch2" in w and "1.2" in w for w in res.warnings)


def test_without_geometry_the_recognised_column_is_unchanged():
    b = _bridge(_res(OHM_M))
    assert b["rho_source"] == "instrument_column"
    assert b["rho_flags"] == [] and b["geometry"] is None
    assert b["rho_column_consistency"] is None


def test_cli_area_flag_reaches_the_analysis(tmp_path):
    r = subprocess.run([sys.executable, "-m", "cryosweep_cli", "--out", str(tmp_path / "o"),
                        "--area-mm2", "0.5", "--length-mm", "0.5", "analyze", str(UNKNOWN)],
                       capture_output=True, text=True, cwd=ROOT, encoding="utf-8")
    env = json.loads(r.stdout.strip().splitlines()[-1])
    res = env.get("result", env)
    b = next(b for b in res["data"]["bridges"] if b["channel"] == 2)
    assert b["rho_source"] == "geometry"


# ---------------------------------------------------------------- Hall rho_xx

def _hall(path, geom=None, thickness=0.1):
    cfg = RunConfig(hall={"hall_channel": 1, "thickness_mm": thickness,
                          "longitudinal_channel": 2}, geometry=geom or {})
    return HallAnalyzer().analyze(load_dat(path), cfg)


@pytest.mark.parametrize("path", [UNKNOWN, R_ONLY], ids=["unrecognised_unit", "no_rho_column"])
def test_hall_mobility_from_resistance_and_geometry(path):
    res, ref = _hall(path, GEOM_A), _hall(OHM_M)
    assert res.data["rho_xx_source"] == "geometry"
    assert "rho_xx_from_resistance_and_geometry" in res.data["flags"]
    assert res.data["rho_xx_geometry"]["area_mm2"] == pytest.approx(0.5)
    got = {p["temperature"]: p for p in res.data["points"]}
    want = {p["temperature"]: p for p in ref.data["points"]}
    assert set(got) == set(want) == {10.0, 50.0}
    for T in want:
        assert got[T]["rho_xx"] == pytest.approx(want[T]["rho_xx"], rel=1e-9)
        assert got[T]["mobility"] == pytest.approx(want[T]["mobility"], rel=1e-9)


def test_hall_rho_xx_source_is_the_column_without_geometry():
    res = _hall(OHM_M)
    assert res.data["rho_xx_source"] == "instrument_column"
    assert res.data["rho_xx_geometry"] is None


def test_hall_thickness_path_is_unchanged_by_sample_geometry():
    """R_H = slope * thickness (HallCfg.thickness_mm). The resistivity geometry must not
    leak into it, nor may it stand in for a missing --thickness."""
    a, b = _hall(OHM_M), _hall(OHM_M, GEOM_WT)
    for p, q in zip(a.data["points"], b.data["points"]):
        assert p["R_H"] == q["R_H"] and p["slope_ohm_per_T"] == q["slope_ohm_per_T"]
    gated = _hall(OHM_M, GEOM_WT, thickness=None)
    assert gated.status == "gated" and gated.gate[0].need == "thickness_mm"


def test_hall_tdep_uses_the_same_geometry_rule():
    cfg = RunConfig(hall={"hall_channel": 1, "thickness_mm": 0.05, "longitudinal_channel": 2},
                    geometry={"cross_section_mm2": 2.0, "length_mm": 2.0})   # A/L = 1 mm
    res = HallTempDepAnalyzer().analyze(load_dat(FX / "hall_tdep_synth.dat"), cfg)
    ref = HallTempDepAnalyzer().analyze(
        load_dat(FX / "hall_tdep_synth.dat"),
        RunConfig(hall={"hall_channel": 1, "thickness_mm": 0.05, "longitudinal_channel": 2}))
    assert res.data["rho_xx_source"] == "geometry"
    assert ref.data["rho_xx_source"] == "instrument_column"
    for p, q in zip(res.data["points"], ref.data["points"]):
        if q["rho_xx"] is not None:
            assert p["rho_xx"] == pytest.approx(q["rho_xx"], rel=1e-9)


# ---------------------------------------------------------------- TTO

def test_tto_resistivity_in_ohm_cm_is_read_in_ohm_cm():
    m = TTOAnalyzer().analyze(load_dat(FX / "tto_synth.dat"), RunConfig()).data
    cm = TTOAnalyzer().analyze(load_dat(FX / "tto_ohm_cm_synth.dat"), RunConfig()).data
    assert len(m["curves"]) == len(cm["curves"]) > 0
    for a, b in zip(m["curves"], cm["curves"]):
        assert b["rho"] == pytest.approx(a["rho"], rel=1e-9)
        assert b["rho_std"] == pytest.approx(a["rho_std"], rel=1e-9)
