"""P4 (verify D1): every "fit inset not drawn" case is said on the GUI card, not only in the
Python warning (declined, absent, fit line switched off, too small, note dropped).
Synthetic fixtures and examples only.
"""
import copy
import pathlib

import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.spec import GlobalStyle, PlotEntry, PlotSpec
from cryosweep_core.registry import build_default_registry

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIX = ROOT / "tests" / "core" / "fixtures"
EX = ROOT / "examples"
KIND = "resistivity_rho_t2"


def _res(path):
    return analyze_file(load_dat(str(path)), RunConfig.load(probe_override="resistivity"),
                        build_default_registry())


def _declined():
    r = copy.deepcopy(_res(FIX / "act_synth.dat"))
    for b in r.data["bridges"]:
        b["rho_t2_linear"]["quality_flags"] = ["rho0_unresolved"]
    return r


CASES = {
    "declined": (_declined, {}, GlobalStyle(), "fit_inset: no ρ = ρ₀ + βT² fit"),
    "absent": (lambda: _res(EX / "resistivity_semiconductor.dat"), {}, GlobalStyle(),
               "fit_inset: no ρ = ρ₀ + βT² fit"),
    "line_off": (lambda: _res(FIX / "act_synth.dat"), {"fit_lines": ("power_law",)},
                 GlobalStyle(), "fit_inset: the ρ = ρ₀ + βT² fit line is switched off"),
    "too_small": (lambda: _res(FIX / "bare_rho_synth.dat"), {},
                  GlobalStyle(width_mm=60, height_mm=50), "fit_inset: inset omitted (too small"),
    "note_dropped": (lambda: _res(FIX / "bare_rho_synth.dat"), {},
                     GlobalStyle(width_mm=45, height_mm=35), "fit_inset: inset omitted (too small"),
}


@pytest.mark.parametrize("case", list(CASES))
def test_fit_inset_not_drawn_is_said_on_the_card(qapp, case):
    from cryosweep_gui.output_panel import PlotCard
    mk, extra, style, want = CASES[case]
    entry = PlotEntry(kind=KIND, spec=PlotSpec(fit_inset=True, **extra))
    card = PlotCard([mk()], entry, style)
    assert card._noeffect is not None, case
    assert want.split(" (too small")[0] in card._noeffect.text() + card._noeffect.toolTip(), (
        card._noeffect.text(), card._noeffect.toolTip())
