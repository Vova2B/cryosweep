"""GUI review 2026-11-14, D6: stored axis limits must be visible in their boxes. They are
persisted in the per-probe last-used layout and restored into a fresh AxisStrip, which used
to show empty boxes while still clamping the plot -- and typing one box then re-read all
four, silently clearing the hidden limit."""
import os; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pathlib

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _strip(spec):
    from cryosweep_gui.plot_controls import AxisStrip
    from cryosweep_gui.output_panel import _KIND_MAP
    return AxisStrip([], spec, _KIND_MAP["cp_vs_t"])


def test_stored_limits_are_shown_in_their_boxes(qapp):
    from cryosweep_core.plotting.spec import PlotSpec
    s = _strip(PlotSpec(xmax=50.0, ymin=-1.5e-5))
    assert s._xmax.text() != "" and float(s._xmax.text()) == 50.0
    assert float(s._ymin.text()) == -1.5e-5
    assert s._xmin.text() == "" and s._ymax.text() == ""


def test_editing_one_box_keeps_the_other_stored_limits(qapp):
    from cryosweep_core.plotting.spec import PlotSpec
    spec = PlotSpec(xmax=50.0)
    s = _strip(spec)
    s._ymin.setText("0")
    s._commit_axes()
    assert spec.xmax == 50.0 and spec.ymin == 0.0


def test_controls_show_limits_restored_from_last_used(qapp):
    """End to end: a limit stored in last_used (as after a previous session) shows up in
    the card's controls when a file is analysed on that tab."""
    from cryosweep_gui.main_window import MainWindow
    from cryosweep_core.plotting.spec import PlotLayout, PlotEntry, PlotSpec
    win = MainWindow()
    win.load_path(EX / "magnetization_vsm.dat")
    tab = win.tabs.currentWidget()
    kind = tab._layout_state.plots[0].kind
    layout = PlotLayout(plots=[PlotEntry(kind=kind, spec=PlotSpec(xmax=50.0))],
                        known=tab._layout_state.known)
    win.preset_store.last_used[tab.probe] = layout
    win._reanalyze_active()
    card = next(c for c in tab.output._cards if c.entry.kind == kind)
    strip = card.strip
    assert float(strip._xmax.text()) == 50.0
