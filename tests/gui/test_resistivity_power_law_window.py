"""rho(T) power-law fit window in the resistivity tab (figure request 1c).

Same form as the Curie-Weiss window on the VSM tab: two boxes, empty = the automatic
window, the values reach cfg.resistivity, and the state round-trips.
"""
import os; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from cryosweep_gui.inputs.resistivity import ResistivityInputPanel


def test_empty_window_contributes_nothing(qapp):
    assert "resistivity" not in ResistivityInputPanel().build_overrides()


def test_window_reaches_the_config(qapp):
    p = ResistivityInputPanel()
    p.pl_min.setText("10"); p.pl_max.setText("30")
    assert p.build_overrides()["resistivity"] == {"power_law_fit_min_k": 10.0,
                                                  "power_law_fit_max_k": 30.0}
    q = ResistivityInputPanel()
    q.pl_max.setText("abc")                                  # non-numeric -> omitted
    assert "resistivity" not in q.build_overrides()


def test_window_state_round_trips(qapp):
    p = ResistivityInputPanel()
    p.pl_min.setText("12"); p.pl_max.setText("40")
    q = ResistivityInputPanel(); q.set_state(p.get_state())
    assert q.get_state() == p.get_state()
    ResistivityInputPanel().set_state({"width": "1"})        # older saved state
