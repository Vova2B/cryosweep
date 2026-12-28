"""GUI batch 2, U2a (partial): the result table rounds floats for reading, puts a fit
parameter's statistical sigma beside its value, and lists capabilities AFTER the results."""
from cryosweep_gui.output_panel import flatten_rows


def _rows():
    data = {"probe": "x", "spread_k": 0.02019915205151257, "n": 7,
            "capabilities": [{"name": "cap_a", "applicable": False, "reason": "needs input"},
                             {"name": "cap_b", "applicable": True, "reason": ""}],
            "fit": {"params": {"C": 0.4999877936375179, "theta": -9.9974592489, "k": None},
                    "sigmas": {"C": 0.00012345, "theta": 0.0}, "r2": 0.99999999494}}
    return flatten_rows(data)


def test_floats_are_rounded_ints_untouched():
    d = dict(_rows())
    assert d["spread_k"] == "0.0201992"
    assert d["n"] == "7"
    # R² as its misfit (batch 3): 6 significant digits would print a near-perfect fit as "1"
    assert d["fit R²"] == "1 − R² = 5.06e-09"


def test_sigma_beside_fit_value():
    d = dict(_rows())
    assert d["fit C"] == "0.499988 ± 0.000123 (σ, statistical)"
    assert d["fit θ"].startswith("-9.99746")
    assert d["fit k"] == "—"


def test_capabilities_listed_after_results():
    keys = [k for k, _ in _rows()]
    first_cap = min(i for i, k in enumerate(keys) if k.startswith("analysis: "))
    assert all(k.startswith("analysis: ") for k in keys[first_cap:])
    d = dict(_rows())
    assert d["analysis: cap_a"] == "not computed — needs input"
    assert d["analysis: cap_b"] == "computed"
