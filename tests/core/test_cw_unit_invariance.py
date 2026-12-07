"""O9: the Curie-Weiss fits must not depend on the unit system the susceptibility is in.

The same synthetic sample is fitted in CGS (emu/(mol*Oe)) and in SI (m^3/mol, via the
analyzer's own conversion chi_SI = 4*pi*1e-6 * chi_CGS). C and chi0 must convert by that
factor, theta and mu_eff must be identical, all within sigma. Before the fix the modified
fit stopped early on chi ~ 1e-8 m^3/mol and published C ~58 % high in SI.
"""
import numpy as np
import pytest

from cryosweep_core.analyzers.mag import _withhold_declined_modified_cw
from cryosweep_core.fitting.models import CurieWeissModel

_F = 4e-6 * np.pi          # chi_SI / chi_CGS, the analyzer's conversion (mag.py)


def _sample(chi0):
    rng = np.random.default_rng(7)
    T = np.linspace(20.0, 300.0, 140)
    chi = chi0 + 0.9 / (T + 25.0)                      # CGS: C = 0.9, theta = -25 K
    return T, chi * (1.0 + 1e-3 * rng.standard_normal(T.size))


def _assert_same(cgs, si, names):
    for name in names:
        f = _F if name in ("C", "chi0") else 1.0
        v_c, v_s = cgs.params[name] * f, si.params[name]
        s = max(cgs.sigma[name] * f, si.sigma[name])
        assert np.isfinite(s) and s > 0, name
        assert abs(v_s - v_c) <= s, f"{name}: CGS->SI {v_c!r} vs SI {v_s!r} (sigma {s!r})"
        # same problem, so the sigmas must convert too (not just the values)
        assert si.sigma[name] == pytest.approx(cgs.sigma[name] * f, rel=1e-3), name


@pytest.mark.parametrize("chi0", [0.0, 2e-3])
def test_plain_cw_same_in_cgs_and_si(chi0):
    T, chi = _sample(chi0)
    cgs = CurieWeissModel().fit(T, 1.0 / chi, unit_system="CGS")
    si = CurieWeissModel().fit(T, 1.0 / (chi * _F), unit_system="SI")
    _assert_same(cgs, si, ("C", "theta", "mu_eff"))


@pytest.mark.parametrize("chi0", [0.0, 2e-3, 5e-3])
def test_modified_cw_same_in_cgs_and_si(chi0):
    T, chi = _sample(chi0)
    cgs = CurieWeissModel().fit(T, 1.0 / chi, unit_system="CGS", modified=True)
    si = CurieWeissModel().fit(T, 1.0 / (chi * _F), unit_system="SI", modified=True)
    names = ("C", "theta", "mu_eff") + (("chi0",) if chi0 else ())
    _assert_same(cgs, si, names)
    # and both recover the truth (the CGS fit could be the wrong one too)
    assert cgs.params["C"] == pytest.approx(0.9, rel=0.02)
    assert cgs.params["theta"] == pytest.approx(-25.0, abs=1.5)
    assert sorted(cgs.quality_flags) == sorted(si.quality_flags)
    cov_c, cov_s = np.array(cgs.covariance), np.array(si.covariance)
    D = np.diag([_F, 1.0, _F])
    np.testing.assert_allclose(cov_s, D @ cov_c @ D, rtol=1e-3, atol=0)


def _fm(flags):
    return {"fit_modified": {"params": {"C": 1.0, "theta": -5.0, "chi0": 1e-6, "mu_eff": 2.8},
                             "sigma": {"C": 0.01, "theta": 0.5, "chi0": 2e-6, "mu_eff": 0.01},
                             "covariance": [[1e-4, 0.0, 0.0], [0.0, 0.25, 0.0], [0.0, 0.0, 4e-12]],
                             "quality_flags": flags}}


@pytest.mark.parametrize("flags", [["chi0_unresolved"], ["theta_at_bound"]])
def test_declined_fit_withholds_covariance(flags):
    data = _withhold_declined_modified_cw(_fm(flags))
    fm = data["fit_modified"]
    assert fm["covariance"] is None             # it carries sigma^2 of the withheld values
    assert fm["withheld"]["covariance"][2][2] == 4e-12


def test_published_fit_keeps_covariance():
    fm = _withhold_declined_modified_cw(_fm([]))["fit_modified"]
    assert fm["covariance"][0][0] == 1e-4 and "withheld" not in fm


@pytest.mark.parametrize("flags", [["chi0_unresolved"], ["theta_at_bound"]])
def test_withheld_covariance_survives_schema_and_json(flags):
    # The published schema must accept the nulled covariance and keep the withheld copy
    # (a field missing from ModifiedCWWithheld would be dropped silently).
    import json
    from pydantic import TypeAdapter
    from cryosweep_core.analyzers.mag import VSMData
    fm = _withhold_declined_modified_cw(_fm(flags))["fit_modified"]
    fm.update(model="curie_weiss_modified", r2=0.99, n_points=10, fit_range=[2.0, 300.0])
    ta = TypeAdapter(VSMData.model_fields["fit_modified"].annotation)
    out = json.loads(ta.dump_json(ta.validate_python(fm)))
    assert out["covariance"] is None
    assert out["withheld"]["covariance"][2][2] == 4e-12
