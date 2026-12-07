"""O6f: structured gate remedies (owner decision Q18a), labelled fixed-prior confidence
(Q17a) and no silent low_confidence (review D11a/D11b/D13).

Q18a: core messages name the CLI form; every gate carries a STRUCTURED remedy that each
front end words itself. Q17a: the fixed 0.7 stays, but is labelled in confidence_parts as a
fixed prior, and a warning is emitted when it drives the status. D11a: a low_confidence
status always comes with a warning that says why."""
from pathlib import Path

import pytest

from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat

EX = Path(__file__).resolve().parents[2] / "examples"
STRUCTURED = ("cli_flag", "label", "example_value")


def _run(name, **cfg):
    from cryosweep_core.analyzers.dispatch import analyze_file
    from cryosweep_core.registry import build_default_registry
    return analyze_file(load_dat(EX / name), RunConfig.load(**cfg), build_default_registry())


# ---- D11a: never a silent low_confidence ---------------------------------------------

def test_hall_file_analysed_as_resistivity_says_why_it_is_low_confidence():
    """The reproduced case: low_confidence, confidence 0.4, warnings []."""
    r = _run("hall_field_sweeps.dat", probe_override="resistivity")
    assert r.status == "low_confidence"
    assert r.warnings, "low_confidence with no warning saying why"
    assert any("confidence_min" in w for w in r.warnings)


@pytest.mark.parametrize("name", sorted(p.name for p in EX.glob("*.dat")))
def test_every_example_low_confidence_carries_a_warning(name):
    r = _run(name, confidence_min=0.99)
    if r.status == "low_confidence":
        assert r.warnings, f"{name}: low_confidence with empty warnings[]"


# ---- D11b / Q17a: the fixed prior is labelled, and warned about when it binds ----------

@pytest.mark.parametrize("name", ["ac_susceptibility.dat", "thermal_transport.dat"])
def test_fixed_prior_is_labelled_in_confidence_parts(name):
    r = _run(name)
    assert r.confidence == 0.7
    assert r.confidence_parts.get("fixed_prior") == 0.7
    assert r.status == "ok"
    assert not any("fixed prior" in w for w in r.warnings)   # it does not bind at 0.5


@pytest.mark.parametrize("name", ["ac_susceptibility.dat", "thermal_transport.dat"])
def test_fixed_prior_driving_the_status_is_warned(name):
    r = _run(name, confidence_min=0.8)
    assert r.status == "low_confidence"
    assert any("fixed prior" in w for w in r.warnings), r.warnings


def test_resistivity_without_a_fit_labels_its_set_value():
    r = _run("hall_field_sweeps.dat", probe_override="resistivity")
    assert r.confidence_parts.get("fixed_prior") == r.confidence
    assert any("fixed prior" in w for w in r.warnings)


# ---- Q18a: every core gate carries a structured remedy --------------------------------

def _assert_structured(g):
    for k in STRUCTURED:
        assert g.remedy.get(k), f"gate {g.need!r} remedy lacks {k!r}: {g.remedy}"
    assert not g.remedy["label"].startswith("-")
    assert not g.remedy["example_value"].startswith("-")
    # legacy keys kept (additive change): flag + the CLI example
    assert g.remedy["flag"] == g.remedy["cli_flag"]
    assert g.remedy["example"].startswith(g.remedy["cli_flag"])


def test_hall_channel_gate_is_structured():
    r = _run("hall_field_sweeps.dat", probe_override="hall")
    gates = [g for g in r.gate if g.need == "hall_channel"]
    if not gates:
        pytest.skip("example declares its Hall channel")
    _assert_structured(gates[0])
    assert gates[0].remedy["label"] == "Hall channel"


def test_hall_thickness_gate_is_structured_and_carries_its_unit():
    from cryosweep_core.analyzers.hall import HallAnalyzer
    r = HallAnalyzer().analyze(load_dat(EX / "hall_field_sweeps.dat"),
                               RunConfig.load(hall={"hall_channel": 2}))
    g = next(g for g in r.gate if g.need == "thickness_mm")
    _assert_structured(g)
    assert g.remedy["label"] == "Thickness" and g.remedy["unit"] == "mm"


def test_invalid_input_gates_are_structured_and_reason_carries_no_bare_flag():
    from cryosweep_core.io.header import invalid_input_gates
    from cryosweep_core.remedy import strip_cli_hints
    cfg = RunConfig.load(hall={"thickness_mm": -1.0})
    gates = invalid_input_gates(cfg, molar_mass=-2.0, mass_mg=0.0)
    assert {g.need for g in gates} >= {"sample_thickness", "molar_mass", "sample_mass"}
    for g in gates:
        _assert_structured(g)
        assert "--" not in strip_cli_hints(g.reason), g.reason
        assert g.remedy["cli_flag"] in g.reason           # the CLI form is still named


# ---- D13: core text names the CLI form, in a hint a front end can drop ----------------

def test_resistivity_messages_name_the_cli_not_a_gui_tab():
    from cryosweep_core.analyzers import resistivity as rz
    from cryosweep_core.remedy import strip_cli_hints
    msg = rz._routing_reason(2, "detected", (2, 0.9))
    assert "Hall tab" not in msg and "cryosweep hall" in msg and "--hall-channel 2" in msg
    assert "--" not in strip_cli_hints(msg) and "cryosweep" not in strip_cli_hints(msg)


def test_unknown_probe_message_names_the_cli_override():
    from cryosweep_core.analyzers.dispatch import _no_analyzer_message
    msg = _no_analyzer_message(None, 0.0)
    assert "'None'" not in msg and "--probe" in msg


# ---- VERIFY-O6F defect: the warning must name what actually set the confidence ---------

def test_warning_does_not_blame_a_part_whose_value_is_not_the_confidence():
    from cryosweep_core.remedy import low_confidence_warning
    w = low_confidence_warning(0.493, 0.5, {"detector": 1.0, "segmentation": 1.0, "fit": 0.987})
    assert "lowest confidence part is fit" not in w
    assert "0.493" in w


def test_window_sensitive_cw_fit_names_the_penalty_not_r2():
    from types import SimpleNamespace as NS
    from cryosweep_core.analyzers.mag import _cw_confidence, _cw_confidence_cause
    fit = NS(r2=0.987, quality_flags=["window_sensitive"])
    conf = _cw_confidence(fit)
    cause = _cw_confidence_cause(fit)
    assert conf == pytest.approx(0.4935)
    assert "window_sensitive" in cause and "0.5" in cause and "0.987" in cause


@pytest.mark.parametrize("name", sorted(p.name for p in EX.glob("*.dat")))
def test_low_confidence_warning_names_a_value_equal_to_the_confidence(name):
    import re
    r = _run(name)
    if r.status != "low_confidence":
        return
    ws = [w for w in r.warnings if "below confidence_min" in w]
    if not ws:
        return                         # explained by a probe-specific warning instead
    shown = f"{r.confidence:.3g}"
    tail = ws[0].split(":", 1)[1]
    # the explanation must state the reported confidence itself (as the bound part, the
    # fixed prior, or the product that produced it), not some other part's value
    assert shown in tail, (name, ws[0])
