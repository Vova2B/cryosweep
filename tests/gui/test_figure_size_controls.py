"""Figure request 5: the "Figure size" preset combo and the "equal panel size" checkbox; a preset
saved, the app restarted, the same figure."""
import hashlib
import pathlib

from cryosweep_core.plotting.presets import PresetStore, load_store, save_store
from cryosweep_core.plotting.spec import GlobalStyle

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _panel(qapp):
    from cryosweep_gui.plot_controls import PlotControlsPanel
    from cryosweep_core.registry import build_default_registry
    return PlotControlsPanel(build_default_registry())


def test_defaults_are_custom_canvas(qapp):
    p = _panel(qapp)
    assert p._size_preset.currentText() == "custom"
    assert not p._equal_panel.isChecked() and p._equal_panel.isEnabled()
    assert not p._w_mm.isReadOnly() and p._font.isEnabled()


def test_preset_sets_style_and_locks_size_widgets(qapp):
    p = _panel(qapp)
    got = []
    p.style_changed.connect(lambda s: got.append(s.size_preset))
    p._size_preset.setCurrentText("slide")
    assert got and got[-1] == "slide"
    assert p.style.size_preset == "slide" and p.style.font_pt == 16.0
    assert p._font.value() == 16.0 and not p._font.isEnabled()
    assert p._equal_panel.isChecked() and not p._equal_panel.isEnabled()
    assert p._w_mm.isReadOnly() and p._h_mm.isReadOnly()
    p._size_preset.setCurrentText("custom")
    assert p._equal_panel.isEnabled() and not p._w_mm.isReadOnly()


def test_equal_panel_checkbox_sets_size_mode(qapp):
    p = _panel(qapp)
    p._equal_panel.setChecked(True)
    assert p.style.size_mode == "panel" and p._w_mm.isReadOnly()
    p._equal_panel.setChecked(False)
    assert p.style.size_mode == "canvas" and not p._w_mm.isReadOnly()


def test_set_style_syncs_the_size_widgets(qapp):
    p = _panel(qapp)
    p.set_style(GlobalStyle(size_preset="paper-1col"))
    assert p._size_preset.currentText() == "paper-1col" and p._equal_panel.isChecked()
    p._reset_styling()
    assert p._size_preset.currentText() == "custom" and not p._equal_panel.isChecked()


def _png_md5(style, tmp_path, name):
    from cryosweep_core.analyzers.dispatch import analyze_file
    from cryosweep_core.config import RunConfig
    from cryosweep_core.io.loader import load_dat
    from cryosweep_core.plotting.export import save_figure
    from cryosweep_core.plotting.render import render_kind
    from cryosweep_core.plotting.spec import PlotSpec
    from cryosweep_core.registry import build_default_registry
    res = analyze_file(load_dat(EX / "magnetization_vsm_multifield.dat"), RunConfig.load(),
                       build_default_registry())
    fig = render_kind(res, "vsm_mh", PlotSpec(), style)
    out = save_figure(fig, tmp_path / name, style)
    return hashlib.md5(out.read_bytes()).hexdigest()


def test_preset_survives_a_restart_and_draws_the_same_figure(qapp, tmp_path):
    from cryosweep_gui.main_window import MainWindow
    path = tmp_path / "presets.json"
    win = MainWindow(preset_path=path)
    win.tabs.widget(0).controls._size_preset.setCurrentText("paper-1col")   # emits -> store
    assert win.preset_store.global_style.size_preset == "paper-1col"
    before = win.preset_store.global_style
    win.close()                                                          # writes the store
    win2 = MainWindow(preset_path=path)                                  # "restart"
    win2.load_path(str(EX / "magnetization_vsm_multifield.dat")); win2.select_probe("vsm")
    win2._reanalyze_active()                                             # style applied on show
    after = win2.preset_store.global_style
    assert after == before
    assert win2.tabs.currentWidget().controls._size_preset.currentText() == "paper-1col"
    assert _png_md5(before, tmp_path, "a.png") == _png_md5(after, tmp_path, "b.png")
    win2.close()
