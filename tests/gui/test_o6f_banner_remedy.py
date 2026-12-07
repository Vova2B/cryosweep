"""O6f (owner decision Q18a, GUI review U3f/D12, VERIFY-O6GUI defect 1): the GUI words a
gate's structured remedy itself -- GUI label + example value -- and never shows a CLI flag.
The capability strip suggests an input only when the core says an input can fix it."""
import os; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path

from cryosweep_core.result import Gate, Provenance, Result
from cryosweep_core.remedy import remedy_for

EX = Path(__file__).resolve().parents[2] / "examples"


def _prov():
    return Provenance(file="x", sha256="", app_version="", config={})


def _gated(*gates, warnings=()):
    return Result(status="gated", confidence=0.5, data={"probe": "hall"}, gate=list(gates),
                  warnings=list(warnings), provenance=_prov())


def test_gated_hall_channel_banner_shows_label_and_example_never_a_flag(qapp):
    from cryosweep_gui.status_banner import StatusBanner
    b = StatusBanner()
    b.show_result(_gated(Gate(need="hall_channel", reason="no channel stated",
                              remedy=remedy_for("hall_channel"))),
                  input_labels={"hall channel", "thickness"})
    t = b.text()
    assert "--" not in t and "flag=" not in t and "example=" not in t, t
    assert "“Hall channel”" in t and "e.g. 1" in t


def test_real_gated_hall_result_banner_has_no_cli_flag(qapp):
    """The VERIFY-O6GUI defect-1 case, on the shipped example."""
    from cryosweep_core.analyzers.hall import HallAnalyzer
    from cryosweep_core.config import RunConfig
    from cryosweep_core.io.loader import load_dat
    from cryosweep_gui.status_banner import StatusBanner
    for hall in ({}, {"hall_channel": 2}):
        r = HallAnalyzer().analyze(load_dat(EX / "hall_field_sweeps.dat"), RunConfig.load(hall=hall))
        assert r.status == "gated"
        b = StatusBanner()
        b.show_result(r, input_labels={"hall channel", "thickness", "width"})
        assert "--" not in b.text(), b.text()


def test_thickness_example_carries_its_unit(qapp):
    from cryosweep_gui.status_banner import StatusBanner
    b = StatusBanner()
    b.show_result(_gated(Gate(need="thickness_mm", reason="no thickness",
                              remedy=remedy_for("hall_thickness"))),
                  input_labels={"thickness"})
    assert "e.g. 0.07 mm" in b.text()


def test_cli_hint_in_a_warning_or_reason_is_not_shown(qapp):
    from cryosweep_core.remedy import cli_hint
    from cryosweep_gui.status_banner import StatusBanner
    b = StatusBanner()
    b.show_result(_gated(Gate(need="x", reason="bad thing" + cli_hint("--x 1")),
                         warnings=["supply the geometry" + cli_hint("--width-mm W")]))
    t = b.text()
    assert "--" not in t and "[CLI" not in t
    assert "supply the geometry" in t and "bad thing" in t


def test_capability_hint_suggests_input_only_when_core_says_one_fixes_it(qapp):
    from cryosweep_gui.output_panel import _capability_hint
    unfixable = {"probe": "hall", "capabilities": [
        {"name": "antisymmetrization", "applicable": False, "reason": "no +/-B pairs"}]}
    assert "panel at left" not in _capability_hint(unfixable, labels={"thickness"})
    fixable = {"probe": "hall", "capabilities": [
        {"name": "hall_coefficient", "applicable": False, "reason": "thickness required",
         "remedy": remedy_for("hall_thickness")}]}
    h = _capability_hint(fixable, labels={"thickness"})
    assert "“Thickness”" in h and "panel at left" in h and "--" not in h


def test_capability_hint_drops_cli_hints(qapp):
    from cryosweep_core.remedy import cli_hint
    from cryosweep_gui.output_panel import _capability_hint
    data = {"probe": "acms", "capabilities": [
        {"name": "molar_normalization", "applicable": False,
         "reason": "molar chi needs the molar mass" + cli_hint("--molar-mass M"),
         "remedy": remedy_for("molar_mass")}]}
    h = _capability_hint(data, labels={"molar mass"})
    assert "--" not in h and "[CLI" not in h and "“Molar mass”" in h


def test_empty_message_for_an_invalid_input_does_not_claim_the_header_lacks_it(qapp):
    """A non-positive typed value gates too (Q15), but the header did not 'lack' it."""
    from cryosweep_gui.output_panel import _empty_message
    r = Result(status="gated", confidence=0.0, data={"invalid_inputs": ["sample_width_mm"]},
               gate=[Gate(need="sample_width_mm", reason="width must be > 0, got -1",
                          remedy=remedy_for("width_mm"))], provenance=_prov())
    msg = _empty_message(r, {"width", "thickness", "length"})
    assert "does not carry" not in msg
    assert "Width" in msg and "greater than zero" in msg and "panel at left" in msg
