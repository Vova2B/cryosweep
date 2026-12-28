"""GUI review D14: a preset import that fails must say so."""
import os; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_failed_import_is_reported(qapp, tmp_path, monkeypatch):
    from cryosweep_gui.main_window import MainWindow
    from cryosweep_gui import preset_bar as pb
    win = MainWindow(preset_path=tmp_path / "presets.json")
    tab = win.tabs.currentWidget()
    bad = tmp_path / "broken_preset.json"
    bad.write_text("{ not json", encoding="utf-8")
    monkeypatch.setattr(pb.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(bad), "")))
    monkeypatch.setattr(pb.QInputDialog, "getText", staticmethod(lambda *a, **k: ("imp", True)))
    before = len(win.preset_store.presets)
    tab.preset_bar._on_import()
    assert len(win.preset_store.presets) == before
    assert "broken_preset.json" in win.banner.text()
    assert "#b71c1c" in win.banner.styleSheet()
