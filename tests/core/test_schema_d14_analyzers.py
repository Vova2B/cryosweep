"""D14 analyzer half (0.8.0, additive): capabilities on VSMData/HCData, VSM masses required in
`needs` (they gate), `sample_inputs` in the VSM schema, `observables` filled per probe, and a
named reason whenever theta_D is undefined (beta <= 0 or a non-lattice model) instead of a
blank with no reason (VERIFY-O7G a)."""
import csv
import pathlib

import numpy as np
import pytest

from cryosweep_core.discovery import discover
from cryosweep_core.registry import build_default_registry
from cryosweep_core.schema import get_schema

ROOT = pathlib.Path(__file__).resolve().parents[2]
EX = ROOT / "examples"
FIX = ROOT / "tests" / "core" / "fixtures"


def _analyze(path):
    from cryosweep_core.io.loader import load_dat
    from cryosweep_core.config import RunConfig
    from cryosweep_core.analyzers.dispatch import analyze_file
    return analyze_file(load_dat(str(path)), RunConfig.load(), build_default_registry())


# ---- schema --------------------------------------------------------------------------------

def test_vsm_schema_declares_capabilities_and_sample_inputs():
    props = get_schema("analyze:vsm")["properties"]
    assert "capabilities" in props and "sample_inputs" in props


def test_hc_schema_declares_capabilities():
    assert "capabilities" in get_schema("analyze:heatcapacity")["properties"]


# ---- needs / observables -------------------------------------------------------------------

def _probes():
    return {p["key"]: p for p in discover(build_default_registry())["probes"]}


def test_vsm_masses_are_required_because_they_gate():
    needs = {n["key"]: n for n in _probes()["vsm"]["needs"]}
    assert needs["molar_mass"]["required"] is True
    assert needs["sample_mass"]["required"] is True
    assert needs["molar_mass"]["units"] == "g/mol" and needs["sample_mass"]["units"] == "mg"


def test_every_probe_lists_its_observables():
    probes = _probes()
    for key, p in probes.items():
        assert p.get("observables"), key
    assert "moment" in probes["vsm"]["observables"]
    assert "hc_sample" in probes["heatcapacity"]["observables"]
    assert {"kappa", "seebeck"} <= set(probes["tto"]["observables"])
    assert {"m_prime", "m_dprime"} <= set(probes["acms"]["observables"])


def test_observable_registry_carries_units_and_probes():
    obs = {o["key"]: o for o in discover(build_default_registry())["observables"]}
    assert obs, "no observables registered"
    for k, o in obs.items():
        assert "units" in o and o.get("probes"), k
    # units only where the column reader states them (io/columns.py)
    assert obs["moment"]["units"] == "emu"
    assert obs["hc_sample"]["units"] == "mJ/mol-K"
    assert obs["temperature"]["units"] == "K"


# ---- capabilities in the result ------------------------------------------------------------

def _caps(r):
    caps = r.data.get("capabilities")
    assert isinstance(caps, list) and caps, r.data.keys()
    for c in caps:
        assert set(c) >= {"name", "applicable", "reason"}
    return {c["name"]: c for c in caps}


def test_vsm_result_carries_capabilities():
    r = _analyze(EX / "magnetization_vsm.dat")
    caps = _caps(r)
    assert caps["curie_weiss_fit"]["applicable"] is True
    assert "mh_loops" in caps and "modified_curie_weiss_fit" in caps
    assert r.data.get("sample_inputs")


def test_vsm_gated_result_names_the_missing_input_as_a_capability():
    r = _analyze(EX / "magnetization_mpms.dat")
    if r.status != "gated":
        pytest.skip("example not gated")
    caps = _caps(r)
    mn = caps["molar_normalization"]
    assert mn["applicable"] is False and mn["remedy"]


def test_hc_result_carries_capabilities(tmp_path):
    r = _analyze(EX / "heat_capacity.dat")
    caps = _caps(r)
    assert caps["lowt_fit"]["applicable"] is True
    assert "debye_theta_D" in caps and "full_fit" in caps and "entropy" in caps
    from cryosweep_core.io.export import export_result
    out = export_result(r, tmp_path / "hc")
    rows = list(csv.DictReader(open(out["capabilities"], encoding="utf-8")))
    assert {row["name"] for row in rows} == set(caps)


# ---- theta_D undefined: a named reason, never a silent blank --------------------------------

def _negative_beta_data():
    T = np.linspace(2.0, 9.0, 25)
    cp = 0.02 * T - 1e-4 * T ** 3          # Cp/T falls with T^2 -> beta < 0 (an upturn)
    return T, cp


def test_negative_beta_declines_theta_D_with_a_reason():
    from cryosweep_core.fitting.heat_capacity import fit_lowt_models
    T, cp = _negative_beta_data()
    fs = fit_lowt_models(T, cp, 1.0, extended=True)
    f = next(x for x in fs["fits"] if x["key"] == "debye_t3")
    assert f["ok"] and f["params"]["beta"] < 0
    assert "theta_D" in f["declined"]
    assert "β" in f["declined_reasons"]["theta_D"] or "beta" in f["declined_reasons"]["theta_D"]
    assert "theta_D_undefined" in f["fitresult"].quality_flags if "fitresult" in f else True


def test_negative_beta_chosen_fit_flags_theta_D_undefined():
    from cryosweep_core.fitting.heat_capacity import fit_lowt_models
    T, cp = _negative_beta_data()
    fs = fit_lowt_models(T, cp, 1.0)
    if fs["chosen_key"] != "debye_t3":
        pytest.skip("debye_t3 not chosen")
    assert "theta_D_undefined" in fs["chosen"].quality_flags


def test_negative_beta_ladder_rungs_name_theta_D():
    from cryosweep_core.fitting.heat_capacity import fit_lowt_ladder
    T, cp = _negative_beta_data()
    lad = fit_lowt_ladder(T, cp, "debye_t3", 1.0)
    assert lad["rungs"]
    for r in lad["rungs"]:
        assert r["theta_D_k"] is None and "theta_D" in r["declined"]


def test_every_blank_theta_D_in_the_multifield_groups_has_a_reason():
    r = _analyze(FIX / "hc_schottky_synth.dat")
    n_blank = 0
    for g in r.data.get("field_groups") or []:
        for f in g.get("fits") or []:
            if f.get("ok") and f.get("theta_D") is None:
                n_blank += 1
                assert "theta_D" in (f.get("declined") or []), (g["field_oe"], f["key"])
                why = (f.get("declined_reasons") or {}).get("theta_D")
                assert why or "beta" in f["declined"], (g["field_oe"], f["key"])
    assert n_blank, "fixture no longer exercises an undefined theta_D"
