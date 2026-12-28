"""GUI review D10 / D11: the empty-plot text and the banner must say what is true for the
state on screen, and must not point at inputs the active tab does not have."""
import os; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from types import SimpleNamespace as NS


def _gated(field="Thickness", remedy_extra=None):
    remedy = {"field": field} if field else {}
    remedy.update(remedy_extra or {})
    return NS(status="gated", confidence=None, confidence_parts={}, data={"probe": "x"},
              gate=[NS(need="thickness", reason="header lacks thickness", remedy=remedy)],
              warnings=[], errors=[])


def test_nothing_loaded_is_not_captioned_no_plots_selected(qapp):
    from cryosweep_gui.output_panel import _empty_message, OutputPanel
    assert "no plots selected" not in _empty_message(None).lower()
    assert "load" in _empty_message(None).lower()
    assert "no plots selected" not in OutputPanel()._empty.text().lower()


def test_error_result_points_at_the_banner(qapp):
    from cryosweep_gui.output_panel import _empty_message
    res = NS(status="error", gate=[], errors=["boom"])
    msg = _empty_message(res)
    assert "no plots selected" not in msg.lower()
    assert "error" in msg.lower() or "failed" in msg.lower()


def test_wrong_tab_gate_does_not_name_a_missing_input_box(qapp):
    from cryosweep_gui.output_panel import _empty_message
    msg = _empty_message(_gated("Thickness"), labels={"molar mass"})
    assert "panel at left" not in msg
    assert "no input" in msg.lower()
    ok = _empty_message(_gated("Thickness"), labels={"thickness"})
    assert "panel at left" in ok


def test_capability_hint_drops_remedy_when_panel_has_no_inputs(qapp):
    from cryosweep_gui.output_panel import _capability_hint
    # Repinned O6f (D12): the clause rides on the core's structured capability remedy.
    from cryosweep_core.remedy import remedy_for
    data = {"probe": "x", "capabilities": [{"name": "r_h", "applicable": False, "reason": "no thickness",
                                            "remedy": remedy_for("hall_thickness")}]}
    assert "panel at left" in _capability_hint(data)
    assert "panel at left" not in _capability_hint(data, labels=set())


def test_banner_has_no_dangling_arrow_or_empty_parens(qapp):
    from cryosweep_gui.status_banner import StatusBanner
    b = StatusBanner()
    b.show_result(_gated(field=None))
    t = b.text()
    assert not t.rstrip().endswith("→") and "→ |" not in t
    b.show_result(_gated(field="Thickness"))
    assert "()" not in b.text()


def test_banner_does_not_send_user_to_a_missing_input(qapp):
    from cryosweep_gui.status_banner import StatusBanner
    b = StatusBanner()
    b.show_result(_gated(field="Thickness"), input_labels={"molar mass"})
    assert "panel at left" not in b.text()
    b.show_result(_gated(field="Thickness"), input_labels={"thickness"})
    assert "panel at left" in b.text()


def test_probe_tab_hands_panel_labels_to_output(qapp):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    vsm = None
    for i in range(win.tabs.count()):
        t = win.tabs.widget(i)
        if t.probe == "vsm":
            vsm = t
    assert vsm is not None
    assert "molar mass" in vsm.output.input_labels
