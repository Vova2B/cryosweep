"""D1: the "Style preset" combo (GlobalStyle.style_preset); default stays "default"."""
from cryosweep_core.plotting.presets import PresetStore, load_store, save_store
from cryosweep_core.plotting.spec import GlobalStyle


def _panel(qapp):
    from cryosweep_gui.plot_controls import PlotControlsPanel
    from cryosweep_core.registry import build_default_registry
    return PlotControlsPanel(build_default_registry())


def test_default_is_default(qapp):
    p = _panel(qapp)
    assert p._style_preset.currentText() == "default"
    assert p.style.style_preset == "default"


def test_combo_sets_style_and_emits(qapp):
    p = _panel(qapp)
    got = []
    p.style_changed.connect(lambda s: got.append(s.style_preset))
    p._style_preset.setCurrentText("project")
    assert got and got[-1] == "project" and p.style.style_preset == "project"


def test_store_round_trip(tmp_path):
    path = tmp_path / "store.json"
    save_store(PresetStore(global_style=GlobalStyle(style_preset="project")), path)
    assert load_store(path).global_style.style_preset == "project"
