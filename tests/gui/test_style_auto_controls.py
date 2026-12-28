"""O6i G4 (2026-11-15): the marker-size spin shows "auto" (None = the style role sizes the
markers), a fill combo offers auto/open/filled, and "connect points" is three-state
(partial = auto). Owner B3a: a set size is one absolute size for every series."""
from PySide6.QtCore import Qt

from cryosweep_core.plotting.presets import PresetStore, load_store, save_store
from cryosweep_core.plotting.spec import GlobalStyle


def _panel(qapp):
    from cryosweep_gui.plot_controls import PlotControlsPanel
    from cryosweep_core.registry import build_default_registry
    return PlotControlsPanel(build_default_registry())


def test_defaults_show_auto(qapp):
    p = _panel(qapp)
    assert p._msize.value() == 0.0 and p._msize.text() == "auto"
    assert p._mfill.currentText() == "auto"
    assert p._connect_lines.checkState() == Qt.PartiallyChecked


def test_widgets_write_none_or_a_value(qapp):
    p = _panel(qapp)
    p._msize.setValue(6.0); assert p.style.marker_size == 6.0
    p._msize.setValue(0.0); assert p.style.marker_size is None
    p._mfill.setCurrentText("filled"); assert p.style.marker_fill == "filled"
    p._mfill.setCurrentText("auto"); assert p.style.marker_fill is None
    p._connect_lines.setCheckState(Qt.Checked); assert p.style.connect_lines is True
    p._connect_lines.setCheckState(Qt.Unchecked); assert p.style.connect_lines is False
    p._connect_lines.setCheckState(Qt.PartiallyChecked); assert p.style.connect_lines is None


def test_store_round_trip_keeps_auto_in_the_widgets(qapp, tmp_path):
    """The G1 path: close (save) + relaunch (load) must not pin the old 3.0 / True."""
    save_store(PresetStore(), tmp_path / "p.json")
    st = load_store(tmp_path / "p.json").global_style
    p = _panel(qapp); p.set_style(st)
    assert p._msize.text() == "auto" and p._mfill.currentText() == "auto"
    assert p._connect_lines.checkState() == Qt.PartiallyChecked
    assert p.style.marker_size is None and p.style.connect_lines is None


def test_connect_box_names_its_state_and_sits_with_marker_controls(qapp):
    """Verifier UX note: 'auto' was only in the tooltip and the box hid in the collapsed
    Journal frame. It now says its state and sits in Styling beside size/fill."""
    p = _panel(qapp)
    assert p._connect_lines.text() == "connect points: auto"
    p._connect_lines.setCheckState(Qt.Checked); assert p._connect_lines.text() == "connect points: on"
    p._connect_lines.setCheckState(Qt.Unchecked); assert p._connect_lines.text() == "connect points: off"
    w = p._connect_lines
    while w is not None and w is not p._journal_content:
        w = w.parentWidget()
    assert w is None                                     # not inside the collapsed Journal frame
    assert p._connect_lines.parentWidget() is p._mfill.parentWidget()


def test_set_style_shows_explicit_values(qapp):
    p = _panel(qapp)
    p.set_style(GlobalStyle(marker_size=4.5, marker_fill="open", connect_lines=False))
    assert p._msize.value() == 4.5 and p._mfill.currentText() == "open"
    assert p._connect_lines.checkState() == Qt.Unchecked
