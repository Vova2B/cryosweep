"""Noiseless input: a statistical sigma at the float-noise floor (2026-11-14 review Q6).

Owner decision: publish the value and its (tiny) sigma, and say so with a machine-readable
`sigma_degenerate` flag plus a warning -- that sigma is float noise from a zero-residual fit,
not an uncertainty estimate. VSM published theta = -30 +- 3.7e-10 K on the noiseless MPMS
example with no flag at all.
"""
import dataclasses
import pathlib

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.registry import build_default_registry

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _vsm(name, **hdr):
    rt = load_dat(str(EX / name))
    if hdr:
        rt = dataclasses.replace(rt, header=dataclasses.replace(rt.header, **hdr))
    return analyze_file(rt, RunConfig(), build_default_registry())


def test_noiseless_vsm_fit_publishes_with_a_sigma_degenerate_flag():
    res = _vsm("magnetization_mpms.dat", molar_mass=200.0, mass_mg=5.0)
    fit = res.data["fit"]
    assert fit["params"]["theta"] is not None
    assert abs(fit["sigma"]["theta"]) < 1e-6 * abs(fit["params"]["theta"])
    assert "sigma_degenerate" in fit["quality_flags"]
    assert any("float-noise" in w for w in res.warnings)


def test_noisy_vsm_fit_is_not_flagged():
    res = _vsm("magnetization_vsm.dat")
    assert "sigma_degenerate" not in res.data["fit"]["quality_flags"]
    assert not any("float-noise" in w for w in res.warnings)
