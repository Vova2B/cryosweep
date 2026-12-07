"""O7b2 result table: a failed fit's R² (non-finite) reads "fit failed", never "1 − R² = inf";
HC raw keys get human labels, with a unit only where the core states one."""
from cryosweep_gui.output_panel import flatten_rows


def _hc_like():
    return {"probe": "heatcapacity", "field_setpoint": 12.5, "model": "debye_t3",
            "full_fit_available": False, "full_fit_reason": "too few points",
            "schottky_enabled": False, "transitions_enabled": False,
            "n_atoms": None, "n_atoms_available": False,
            "entropy_available": True, "entropy_reason": "", "entropy_extrapolated": True,
            "entropy_lattice_source": "fit", "gamma_spread": 0.001, "theta_D_spread_k": 2.0,
            "fit": {"params": {"gamma": 0.005}, "sigma": {}, "r2": 0.99,
                    "units": {"gamma": "J/(mol*K^2)"}}}


def test_failed_fit_r2_is_not_printed_as_inf():
    for bad in (float("-inf"), float("nan"), float("inf")):
        d = _hc_like(); d["fit"]["r2"] = bad
        rows = dict(flatten_rows(d))
        assert "inf" not in rows["fit R²"] and "nan" not in rows["fit R²"]
        assert "fit failed" in rows["fit R²"]


def test_hc_keys_have_human_labels():
    keys = [k for k, _ in flatten_rows(_hc_like())]
    raw = {"field_setpoint", "model", "full_fit_available", "full_fit_reason",
           "schottky_enabled", "transitions_enabled", "n_atoms_available",
           "entropy_available", "entropy_reason", "entropy_extrapolated",
           "entropy_lattice_source", "gamma_spread", "theta_D_spread_k", "n_atoms"}
    assert not raw & set(keys), raw & set(keys)
    d = dict(flatten_rows(_hc_like()))
    assert d["field setpoint (Oe)"] == "12.5"
    assert d["θ_D window spread (K)"] == "2"
    assert d["γ window spread (J/(mol·K²))"] == "0.001"
