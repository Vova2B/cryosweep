"""S1: the schema-4 store is a NEW file, seeded once from the schema-3 file, which is never
written again (one-way, like the pre-rename legacy file). HOME is a tmp dir in every test:
the real files in the user's home directory are never read or written."""
import json
import pathlib

import cryosweep_gui.presets_io as pio


def _home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: home))
    # undo the suite-wide isolation for these path functions: they now resolve inside `home`
    monkeypatch.setattr(pio, "default_store_path",
                        lambda: home / ".cryosweep_plot_presets.v4.json")
    monkeypatch.setattr(pio, "previous_store_path",
                        lambda: home / ".cryosweep_plot_presets.json")
    monkeypatch.setattr(pio, "legacy_store_path", lambda: home / ".ppms_v2_plot_presets.json")
    return home


def test_path_names(tmp_path, monkeypatch):
    home = tmp_path / "h"
    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: home))
    import importlib
    fresh = importlib.reload(pio)
    try:
        assert fresh.default_store_path() == home / ".cryosweep_plot_presets.v4.json"
        assert fresh.previous_store_path() == home / ".cryosweep_plot_presets.json"
    finally:
        importlib.reload(pio)


def test_seeded_from_schema3_file_which_is_never_written(qapp, tmp_path, monkeypatch):
    from cryosweep_gui.main_window import MainWindow
    from cryosweep_core.plotting.presets import save_store
    home = _home(tmp_path, monkeypatch)
    old = home / ".cryosweep_plot_presets.json"
    old.write_text(json.dumps({"version": 3, "global_style": {"field_unit": "T"},
                               "presets": [{"name": "p", "probe": "resistivity", "layout": {
                                   "plots": [{"kind": "resistivity_mr_pct",
                                              "spec": {"title": "t"}}]}}]}), encoding="utf-8")
    before = old.read_bytes()
    win = MainWindow()
    assert win.preset_path == home / ".cryosweep_plot_presets.v4.json"
    assert win.preset_store.global_style.field_unit == "T"
    assert [p.name for p in win.preset_store.presets] == ["p"]
    save_store(win.preset_store, win.preset_path)
    win.close()
    assert (home / ".cryosweep_plot_presets.v4.json").exists()
    assert old.read_bytes() == before, "the schema-3 file must never be written"


def test_v4_present_means_older_files_never_consulted(qapp, tmp_path, monkeypatch):
    from cryosweep_gui.main_window import MainWindow
    home = _home(tmp_path, monkeypatch)
    (home / ".cryosweep_plot_presets.v4.json").write_text(
        json.dumps({"version": 4, "global_style": {"field_unit": "Oe"}}), encoding="utf-8")

    def _boom():
        raise AssertionError("an older store consulted although the v4 file exists")
    monkeypatch.setattr(pio, "previous_store_path", _boom)
    monkeypatch.setattr(pio, "legacy_store_path", _boom)
    win = MainWindow()
    assert win.preset_store.global_style.field_unit == "Oe"


def test_store_warning_is_shown(qapp, tmp_path, monkeypatch):
    from cryosweep_gui.main_window import MainWindow
    home = _home(tmp_path, monkeypatch)
    (home / ".cryosweep_plot_presets.json").write_text(json.dumps(
        {"version": 3, "presets": [{"name": "odd one", "probe": 3, "layout": 1}]}),
        encoding="utf-8")
    win = MainWindow()
    assert "odd one" not in [p.name for p in win.preset_store.presets]
    assert win.preset_store.unreadable
    assert "unreadable" in win.banner.notice.text()


def test_import_failure_names_the_reason(qapp, tmp_path, monkeypatch):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow(preset_path=tmp_path / "presets.json")
    bar = win.tabs.currentWidget().preset_bar
    bad = tmp_path / "bad_layout.json"
    bad.write_text(json.dumps({"plots": [{"kind": 5}]}), encoding="utf-8")
    assert bar.import_from(str(bad), "x") is False
    assert "bad_layout.json" in win.banner.text() and "kind" in win.banner.text()


def test_corrupt_v4_store_is_backed_up_and_shown_in_the_banner(qapp, tmp_path, monkeypatch):
    """Verify round 1 (S3): a corrupt v4 file is copied aside before the autosave can replace
    it, and the banner says so."""
    from cryosweep_gui.main_window import MainWindow
    home = _home(tmp_path, monkeypatch)
    v4 = home / ".cryosweep_plot_presets.v4.json"
    v4.write_text('{"version": 4, "presets": [', encoding="utf-8")
    win = MainWindow()
    backups = list(home.glob(".cryosweep_plot_presets.v4.corrupt-*.json"))
    assert len(backups) == 1
    assert backups[0].read_text(encoding="utf-8") == '{"version": 4, "presets": ['
    note = win.banner.notice.text()
    assert "unreadable" in note and backups[0].name in note, note
    win._on_save_timer()                              # the autosave may now replace v4 ...
    win.close()
    assert backups[0].read_text(encoding="utf-8") == '{"version": 4, "presets": ['
