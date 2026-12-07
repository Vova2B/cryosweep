"""2026-11-14 review D5: the modified Curie-Weiss fit declines like every other fit -- a parameter
whose sigma swamps it, that is non-finite, or that sits on a search bound is published as null
(kept under `withheld`) with a machine-readable flag, and the figure never annotates or draws it."""
import types

import numpy as np

from cryosweep_core.fitting.models import CurieWeissModel


def test_modified_cw_flags_unresolved_chi0():
    # 2026-11-14 review D5: chi = C/(T - theta) exactly, so chi0 is consistent with zero and
    # its sigma swamps it -> flagged, never silently published as a measured offset.
    T = np.linspace(2, 300, 300)
    fr = CurieWeissModel().fit(T, (T + 10.0) / 0.5, unit_system="CGS", modified=True)
    assert "chi0_unresolved" in fr.quality_flags
    assert not {"C_unresolved", "theta_unresolved", "mu_eff_unresolved"} & set(fr.quality_flags)
    assert not any(f.endswith("_at_bound") for f in fr.quality_flags)


def test_modified_cw_resolved_chi0_has_no_flags():
    T = np.linspace(2, 300, 300)
    fr = CurieWeissModel().fit(T, 1.0 / (1e-3 + 0.5 / (T + 10.0)), unit_system="CGS",
                               modified=True)
    assert fr.quality_flags == []


def test_modified_cw_declined_names():
    from cryosweep_core.fitting.models import modified_cw_declined
    assert modified_cw_declined(["chi0_unresolved"]) == ["chi0"]
    assert modified_cw_declined(["C_unresolved"]) == ["C", "mu_eff"]   # mu_eff derives from C
    # a parameter pinned at its search bound voids the whole fit: the others were fitted
    # conditional on a constraint, not measured
    assert modified_cw_declined(["theta_at_bound"]) == ["C", "theta", "chi0", "mu_eff"]
    assert modified_cw_declined([]) == []


def test_modified_cw_theta_railed_is_flagged():
    # chi diverging FASTER than Curie-Weiss pushes theta onto its upper bound (just below T_min)
    T = np.linspace(10, 300, 200)
    chi = 0.5 / (T - 9.99) + 0.5 / (T - 9.99) ** 2     # converges to theta ~ 9.9998 K
    fr = CurieWeissModel().fit(T, 1.0 / chi, unit_system="CGS", modified=True)
    assert "theta_at_bound" in fr.quality_flags


# ---- analyzer: decline at the JSON boundary ----------------------------------

def _analyze_synth():
    import pathlib
    from cryosweep_core.analyzers.mag import VSMAnalyzer
    from cryosweep_core.config import RunConfig
    from cryosweep_core.io.loader import load_dat
    fix = pathlib.Path(__file__).parent / "fixtures" / "vsm_synth.dat"
    return VSMAnalyzer().analyze(load_dat(str(fix)), RunConfig.load(unit_system="CGS"))


def test_analyzer_withholds_unresolved_chi0():
    # the synthetic VSM file is a pure Curie-Weiss sample (no chi0): chi0 must be declined
    fm = _analyze_synth().data["fit_modified"]
    assert "chi0_unresolved" in fm["quality_flags"]
    assert fm["params"]["chi0"] is None and fm["sigma"]["chi0"] is None
    assert isinstance(fm["withheld"]["params"]["chi0"], float)
    assert isinstance(fm["withheld"]["sigma"]["chi0"], float)
    # the resolved parameters are still published
    assert fm["params"]["C"] is not None and fm["params"]["theta"] is not None
    assert "C" not in fm["withheld"]["params"]


# ---- render: chi0 is annotated (and the model drawn) only when published ------

def _cw_result(chi0_param, chi0_sigma=None, declined=False):
    T = np.linspace(12.0, 300.0, 60)
    chi = 1e-3 + 0.5 / (T + 10.0)
    fm = {"params": {"C": 0.5, "theta": -10.0, "chi0": chi0_param, "mu_eff": 2.0},
          "units": {"C": "emu*K/(mol*Oe)", "theta": "K", "chi0": "emu/(mol*Oe)",
                    "mu_eff": "mu_B"}}
    if chi0_sigma is not None:
        fm["sigma"] = {"chi0": chi0_sigma}
    if declined:
        fm["params"] = {k: None for k in fm["params"]}
    d = {"probe": "vsm", "temperature": T.tolist(), "chi_molar_cgs": chi.tolist(),
         "chi_molar_si": (chi * 4e-6 * np.pi).tolist(), "inv_chi": (1.0 / chi).tolist(),
         "inv_chi_unit": "mol*Oe/emu",
         "fit": {"params": {"C": 0.5, "theta": -10.0, "mu_eff": 2.0},
                 "units": {"C": "emu*K/(mol*Oe)", "theta": "K", "mu_eff": "mu_B"}},
         "fit_modified": fm}
    return types.SimpleNamespace(data=d)


def _render(res):
    from cryosweep_core.plotting.render import render_kind
    ax = render_kind(res, "inverse_chi").axes[0]
    fits = [ln for ln in ax.lines if ln.get_gid() == "fit"]
    txt = "\n".join(t.get_text() for t in ax.texts if "θ" in t.get_text())
    return fits, txt


def test_render_published_chi0_is_annotated():
    fits, txt = _render(_cw_result(1e-3, chi0_sigma=1e-5))
    assert len(fits) == 2 and "χ₀" in txt


def test_render_null_chi0_not_annotated_nor_drawn():
    fits, txt = _render(_cw_result(None))
    assert len(fits) == 1 and "χ₀" not in txt and "θ" in txt


def test_render_sigma_swamped_chi0_not_annotated():
    # a hand-built / pre-decline payload: sigma >= |chi0| is the decline rule on this surface too
    fits, txt = _render(_cw_result(1e-6, chi0_sigma=5e-6))
    assert len(fits) == 1 and "χ₀" not in txt


def test_render_fully_declined_modified_fit_draws_nothing():
    fits, txt = _render(_cw_result(1e-3, declined=True))
    assert len(fits) == 1 and "χ₀" not in txt


# ---- one annotation block per fit (coordinator follow-up to D5) ---------------

def test_annotation_blocks_never_mix_the_two_fits():
    res = _cw_result(1e-3, chi0_sigma=1e-5)
    res.data["fit_modified"]["params"].update({"theta": -12.5, "C": 0.75})
    _, txt = _render(res)
    lines = txt.splitlines()
    cw = [ln for ln in lines if ln.startswith("CW:")]
    mod_i = [i for i, ln in enumerate(lines) if ln.startswith("modified CW:")]
    assert len(cw) == 1 and len(mod_i) == 1
    cw_block = "\n".join(lines[:mod_i[0]])          # may be wrapped onto an indented line
    assert "-10" in cw_block and "0.5" in cw_block and "χ₀" not in cw_block   # plain CW's own
    mod_block = "\n".join(lines[mod_i[0]:])
    assert "-12.5" in mod_block and "0.75" in mod_block and "χ₀" in mod_block
    assert all(ln.startswith("    ") for ln in lines[mod_i[0] + 1:])   # indented under its label
    assert "χ₀" not in "\n".join(lines[:mod_i[0]])


def test_annotation_has_no_modified_block_when_declined():
    _, txt = _render(_cw_result(None))
    assert txt.startswith("CW:") and "modified CW" not in txt
