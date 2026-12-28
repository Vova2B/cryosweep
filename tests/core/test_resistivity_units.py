"""Resistivity columns are read in the unit their header names (KNOWN-ISSUES 52).

MultiVu writes `Bridge N Resistivity` and `Bridge N Std. Dev.` in the sample's configured
unit -- Ohm-cm as often as Ohm-m (`INFO, Ohm-cm, SampleN Units`). The column map used to
stamp every `Bridge N Resistivity` column Ohm-m and to recognise only the `(Ohm-m)`
std-dev spelling. On an Ohm-cm file that made rho 100x too large, the Hall mobility 100x
too small, and the instrument sigma silently absent.

The oracle is a twin pair (fixtures/make_rho_units.py): one measurement written once in
Ohm-m and once in Ohm-cm. Every physical output must be identical between the two.
"""
import math
import pathlib

import pandas as pd
import pytest

from cryosweep_core.analyzers.hall import HallAnalyzer
from cryosweep_core.analyzers.hall_tempdep import HallTempDepAnalyzer
from cryosweep_core.analyzers.resistivity import ResistivityAnalyzer
from cryosweep_core.config import RunConfig
from cryosweep_core.io.columns import (UNIT_MICROOHM_CM, UNIT_MILLIOHM_CM, UNIT_OHM_CM,
                                       UNIT_OHM_M, canonicalize_columns, rho_factor)
from cryosweep_core.io.loader import load_dat

FX = pathlib.Path(__file__).parent / "fixtures"
OHM_M = FX / "rho_units_ohm_m_synth.dat"
OHM_CM = FX / "rho_units_ohm_cm_synth.dat"
TDEP_OHM_M = FX / "hall_tdep_std_synth.dat"
TDEP_OHM_CM = FX / "hall_tdep_std_ohm_cm_synth.dat"


def _cmap(*names):
    df = pd.DataFrame({n: [1.0] for n in names})
    return canonicalize_columns(df, None)[1]


# ---------------------------------------------------------------- column map, all spellings

@pytest.mark.parametrize("label, unit", [
    ("Ohm-m", UNIT_OHM_M), ("ohm-m", UNIT_OHM_M), ("Ohm m", UNIT_OHM_M),
    ("Ohm·m", UNIT_OHM_M), ("Ohm*m", UNIT_OHM_M), ("Ω·m", UNIT_OHM_M),
    ("Ω-m", UNIT_OHM_M), ("Ohm-cm", UNIT_OHM_CM), ("ohm-cm", UNIT_OHM_CM),
    ("OHM-CM", UNIT_OHM_CM), ("Ohm cm", UNIT_OHM_CM), ("Ohm·cm", UNIT_OHM_CM),
    ("Ohm.cm", UNIT_OHM_CM), ("Ω·cm", UNIT_OHM_CM), ("Ω cm", UNIT_OHM_CM),
    ("Ohms-cm", UNIT_OHM_CM), ("mOhm-cm", UNIT_MILLIOHM_CM),
    ("mΩ·cm", UNIT_MILLIOHM_CM), ("uOhm-cm", UNIT_MICROOHM_CM),
    ("µOhm-cm", UNIT_MICROOHM_CM), ("μΩ·cm", UNIT_MICROOHM_CM),
    ("microOhm-cm", UNIT_MICROOHM_CM),
])
def test_bridge_resistivity_and_std_unit_follow_the_header(label, unit):
    cmap = _cmap(f"Bridge 1 Resistivity ({label})", f"Bridge 1 Std. Dev. ({label})")
    assert cmap.unit["resistivity_ch1"] == unit
    assert cmap.logical["rho_std_bridge1"] == f"Bridge 1 Std. Dev. ({label})"
    assert cmap.unit["rho_std_bridge1"] == unit


def test_micro_prefix_is_never_dropped_into_a_bare_ohm_cm():
    """_norm() strips non-ASCII, which turns 'µOhm-cm' into 'ohm-cm': a silent 1e6 error
    if the unit were read from the normalised key. It must be read from the raw name."""
    cmap = _cmap("Bridge 1 Resistivity (µOhm-cm)")
    assert cmap.unit["resistivity_ch1"] == UNIT_MICROOHM_CM


@pytest.mark.parametrize("name", ["Resistivity He4+He3 (mikroOhm-cm)_H=0T_COOL",
                                  "Resistivity (µΩ·cm)"])
def test_bare_file_resistivity_reads_the_micro_prefix(name):
    assert _cmap(name).unit["resistivity_ch1"] == UNIT_MICROOHM_CM


@pytest.mark.parametrize("unit, to_cm, to_m", [
    (UNIT_OHM_M, 100.0, 1.0), (UNIT_OHM_CM, 1.0, 1e-2),
    (UNIT_MILLIOHM_CM, 1e-3, 1e-5), (UNIT_MICROOHM_CM, 1e-6, 1e-8)])
def test_rho_factor(unit, to_cm, to_m):
    assert math.isclose(rho_factor(unit, "Ohm-cm"), to_cm)
    assert math.isclose(rho_factor(unit, "Ohm-m"), to_m)


def test_unrecognised_unit_is_mapped_but_has_no_factor():
    """Gate rather than guess: an unknown unit is never assumed to be Ohm-m."""
    cmap = _cmap("Bridge 1 Resistivity (furlong-ohm)", "Bridge 1 Std. Dev. (furlong-ohm)")
    assert "resistivity_ch1" in cmap.logical
    assert rho_factor(cmap.unit["resistivity_ch1"], "Ohm-cm") is None
    assert rho_factor(cmap.unit["resistivity_ch1"], "Ohm-m") is None


def test_resistivity_with_no_unit_is_not_assumed_ohm_m():
    cmap = _cmap("Bridge 1 Resistivity")
    assert rho_factor(cmap.unit.get("resistivity_ch1"), "Ohm-cm") is None


# ---------------------------------------------------------------- resistivity probe

def _resistivity(path):
    res = ResistivityAnalyzer().analyze(load_dat(path), RunConfig())
    (bridge,) = res.data["bridges"]
    return bridge


def test_resistivity_twin_gives_identical_rho():
    m, cm = _resistivity(OHM_M), _resistivity(OHM_CM)
    assert m["rho_source"] == cm["rho_source"] == "instrument_column"
    for key in ("rho_t_curves", "rho_h_curves"):
        assert len(m[key]) == len(cm[key]) > 0
        for a, b in zip(m[key], cm[key]):
            assert a["rho"] == pytest.approx(b["rho"], rel=1e-9)
    # absolute: rho2(300 K) = 1e-3*(1+3)/1000 Ohm-m = 4e-4 Ohm*cm
    t = m["rho_t_curves"][0]
    i = t["temperature"].index(max(t["temperature"]))
    T = t["temperature"][i]
    assert cm["rho_t_curves"][0]["rho"][i] == pytest.approx(1e-3 * (1 + T / 100) / 1000 * 100,
                                                            rel=1e-9)


def test_resistivity_twin_finds_the_instrument_sigma():
    """The twins' zero-field ramp (60-300 K) does not reach 20 K, so the 0.8.0 RRR rule
    declines the RRR (`partial_ramp`) and with it rrr_std. The std column must still be
    found and read in its own unit: the instrument-sigma source is compared directly."""
    from cryosweep_core.analyzers.resistivity import _bridge_rho_std
    m, cm = _resistivity(OHM_M), _resistivity(OHM_CM)
    assert m["rrr"] is None and m["rrr_declined"] == "partial_ramp"
    assert cm["rrr_std"] == m["rrr_std"]
    got = []
    for path in (OHM_M, OHM_CM):
        df, cmap = canonicalize_columns(load_dat(path).df, load_dat(path).header)
        std, rho = _bridge_rho_std(df, cmap, 1)
        assert std is not None and rho is not None
        got.append((std, rho))
    (sm, rm), (sc, rc) = got
    ok = ~(pd.isna(sm) | pd.isna(sc))
    assert ok.any()
    assert sc[ok] == pytest.approx(sm[ok], rel=1e-9)
    assert rc[ok] == pytest.approx(rm[ok], rel=1e-9)


# ---------------------------------------------------------------- Hall (field sweeps)

def _hall(path):
    cfg = RunConfig(hall={"hall_channel": 1, "thickness_mm": 0.1, "longitudinal_channel": 2})
    pts = HallAnalyzer().analyze(load_dat(path), cfg).data["points"]
    return {p["temperature"]: p for p in pts}


def test_hall_twin_gives_identical_rho_xx_and_mobility():
    m, cm = _hall(OHM_M), _hall(OHM_CM)
    assert set(m) == set(cm) == {10.0, 50.0}
    for T in m:
        # rho_xx is reported in Ohm*m: 1e-3*(1+T/100)/1000
        assert m[T]["rho_xx"] == pytest.approx(1e-6 * (1 + T / 100), rel=1e-6)
        assert cm[T]["rho_xx"] == pytest.approx(m[T]["rho_xx"], rel=1e-9)
        assert cm[T]["mobility"] == pytest.approx(m[T]["mobility"], rel=1e-9)


def test_hall_twin_finds_the_instrument_sigma():
    m, cm = _hall(OHM_M), _hall(OHM_CM)
    for T in m:
        assert m[T]["r_h_sigma_instrument"] is not None
        assert cm[T]["r_h_sigma_instrument"] == pytest.approx(m[T]["r_h_sigma_instrument"],
                                                              rel=1e-9)


def test_hall_declines_mobility_when_the_rho_unit_is_unrecognised(tmp_path):
    text = OHM_M.read_text().replace("Bridge 2 Resistivity (Ohm-m)",
                                     "Bridge 2 Resistivity (furlong-ohm)")
    p = tmp_path / "unknown_unit.dat"
    p.write_text(text)
    cfg = RunConfig(hall={"hall_channel": 1, "thickness_mm": 0.1, "longitudinal_channel": 2})
    res = HallAnalyzer().analyze(load_dat(p), cfg)
    assert res.data["points"]
    for pt in res.data["points"]:
        assert pt["rho_xx"] is None and pt["mobility"] is None
        assert "rho_xx_unit_unrecognized" in pt["derived_flags"]
    caps = {c["name"]: c for c in res.data["capabilities"]}
    assert caps["mobility"]["applicable"] is False
    assert "unit" in caps["mobility"]["reason"]


# ---------------------------------------------------------------- Hall (temperature-dependent)

def _tdep(path):
    cfg = RunConfig(hall={"hall_channel": 1, "thickness_mm": 0.05, "longitudinal_channel": 2})
    pts = HallTempDepAnalyzer().analyze(load_dat(path), cfg).data["points"]
    return {p["temperature"]: p for p in pts}


def test_hall_tdep_twin_gives_identical_rho_xx_mobility_and_sigma():
    m, cm = _tdep(TDEP_OHM_M), _tdep(TDEP_OHM_CM)
    assert set(m) == set(cm) and len(m) > 10
    for T in m:
        for key in ("rho_xx", "mobility", "r_h_sigma_instrument"):
            if m[T][key] is None:
                assert cm[T][key] is None, (T, key)
            else:
                assert cm[T][key] == pytest.approx(m[T][key], rel=1e-9), (T, key)
    assert any(p["mobility"] is not None for p in m.values())
    assert any(p["r_h_sigma_instrument"] is not None for p in m.values())


def test_hall_tdep_twin_gives_identical_odd_part_verdicts():
    # Stack integration (stack/4): the hall-tdep linearity test (KNOWN-ISSUES 57) widens its
    # tolerance by 3x the per-field instrument sigma, read from the std column. On the Ohm-cm
    # twin that sigma must come through the same rho_factor conversion, or the twins would
    # reach different verdicts on identical data.
    m, cm = _tdep(TDEP_OHM_M), _tdep(TDEP_OHM_CM)
    for T in m:
        assert cm[T]["odd_linearity"] == m[T]["odd_linearity"], T
        assert cm[T]["pair_flags"] == m[T]["pair_flags"], T
        for key in ("odd_slope_rel_spread",):
            if m[T][key] is None:
                assert cm[T][key] is None, (T, key)
            else:
                assert cm[T][key] == pytest.approx(m[T][key], rel=1e-9), (T, key)
        assert cm[T]["rho_xy_odd_ohm_m"] == pytest.approx(m[T]["rho_xy_odd_ohm_m"], rel=1e-9)
    assert any(p["odd_linearity"] == "linear" for p in m.values())


def test_hall_tdep_odd_part_csv_carries_ohm_cm_through_rho_factor(tmp_path):
    # Every other resistivity in the resistivity exports is in Ohm*cm; the odd-part sibling
    # gives rho_xy,odd in both units, converted by the one table (io.columns.rho_factor).
    import csv
    from cryosweep_core.io.export import export_result
    from cryosweep_core.io.columns import rho_factor, UNIT_OHM_M, UNIT_OHM_CM
    cfg = RunConfig(hall={"hall_channel": 1, "thickness_mm": 0.05, "longitudinal_channel": 2})
    res = HallTempDepAnalyzer().analyze(load_dat(TDEP_OHM_CM), cfg)
    out = export_result(res, tmp_path / "x")
    # export contract 1: a value table opens with the '#' warning block when the run warned
    rows = list(csv.DictReader(ln for ln in open(out["odd_part"], encoding="utf-8")
                               if not ln.startswith("#")))
    assert rows
    f = rho_factor(UNIT_OHM_M, UNIT_OHM_CM)
    for r in rows:
        if r["rho_xy_odd (Ohm*m)"]:
            assert float(r["rho_xy_odd (Ohm*cm)"]) == pytest.approx(
                f * float(r["rho_xy_odd (Ohm*m)"]), rel=1e-12)