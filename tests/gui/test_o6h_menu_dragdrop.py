"""GUI review U4b: a File/Help menu bar (Open, Open Recent persisted via QSettings, export
actions that reuse the tab's own handlers, Quit), drag-and-drop of a .dat onto the window,
and Ctrl+R / Ctrl+G shortcuts. U4c lives in test_o6h_u4c_controls_expanded.py."""
import shutil
from PySide6.QtCore import QMimeData, QUrl, QPointF, Qt
from PySide6.QtGui import QDropEvent, QDragEnterEvent, QKeySequence
from cryosweep_gui.main_window import MainWindow


def _actions(menu):
    return {a.text().replace("&", ""): a for a in menu.actions() if not a.isSeparator()}


def _file_menu(win):
    return win.file_menu


def test_menu_bar_has_file_and_help_with_shortcuts(qapp):
    win = MainWindow()
    titles = [a.text().replace("&", "") for a in win.menuBar().actions()]
    assert "File" in titles and "Help" in titles
    acts = _actions(win.file_menu)
    for name in ("Open…", "Export CSV…", "Save report…", "Export plots…", "Quit"):
        assert name in acts, name
    assert acts["Open…"].shortcut() == QKeySequence("Ctrl+O")
    assert acts["Quit"].shortcut() == QKeySequence("Ctrl+Q")
    assert win.recent_menu.title().replace("&", "") == "Open Recent"
    assert win.analyze_action.shortcut() == QKeySequence("Ctrl+R")
    assert win.view_toggle_action.shortcut() == QKeySequence("Ctrl+G")
    help_acts = _actions(win.help_menu)
    assert any(t.startswith("About") for t in help_acts)


def test_about_text_names_version_and_readme(qapp):
    from cryosweep_core import __version__
    win = MainWindow()
    txt = win._about_text()
    assert __version__ in txt and "README" in txt


def test_successful_load_is_recorded_in_recents_newest_first(qapp, vsm_path, hall_path):
    win = MainWindow()
    win.load_path(str(vsm_path)); win.load_path(str(hall_path)); win.load_path(str(vsm_path))
    assert win.recent_files() == [str(vsm_path), str(hall_path)]
    win2 = MainWindow()                                      # persisted via QSettings
    assert win2.recent_files() == [str(vsm_path), str(hall_path)]


def test_failed_load_is_not_recorded(qapp, tmp_path):
    win = MainWindow()
    assert win.load_path(str(tmp_path / "absent.dat")) is False
    assert win.recent_files() == []


def test_recents_capped_at_eight(qapp, vsm_path, tmp_path):
    win = MainWindow()
    paths = []
    for i in range(10):
        p = tmp_path / f"f{i}.dat"; shutil.copy(vsm_path, p); paths.append(str(p))
        win.load_path(str(p))
    assert win.recent_files() == list(reversed(paths))[:8]


def test_recent_menu_greys_missing_files_and_loads_on_trigger(qapp, vsm_path, tmp_path):
    gone = tmp_path / "gone.dat"; shutil.copy(vsm_path, gone)
    win = MainWindow()
    win.load_path(str(gone)); win.load_path(str(vsm_path))
    gone.unlink()
    win._rebuild_recent_menu()
    entries = [a for a in win.recent_menu.actions() if a.data()]
    assert [a.data() for a in entries] == [str(vsm_path), str(gone)]
    assert entries[0].isEnabled() and not entries[1].isEnabled()
    assert "missing" in entries[1].text()
    win2 = MainWindow(); win2._rebuild_recent_menu()
    first = next(a for a in win2.recent_menu.actions() if a.data())
    first.trigger()
    assert win2._loaded_path == str(vsm_path)


def test_clear_recent(qapp, vsm_path):
    win = MainWindow(); win.load_path(str(vsm_path))
    win._rebuild_recent_menu()
    clear = next(a for a in win.recent_menu.actions() if a.text().startswith("Clear"))
    clear.trigger()
    assert win.recent_files() == []


def test_export_actions_reuse_tab_handlers_and_follow_button_state(qapp, vsm_path, monkeypatch):
    win = MainWindow()
    win._update_file_actions()
    assert not win.export_csv_action.isEnabled()             # nothing loaded yet
    win.load_path(str(vsm_path)); win.select_probe("vsm")
    tab = win.tabs.currentWidget()
    calls = []
    monkeypatch.setattr(tab, "_on_export", lambda: calls.append("csv"))
    monkeypatch.setattr(tab, "_on_report", lambda: calls.append("report"))
    monkeypatch.setattr(tab, "_on_export_plots", lambda: calls.append("plots"))
    win._update_file_actions()
    assert win.export_csv_action.isEnabled()
    win.export_csv_action.trigger(); win.report_action.trigger(); win.export_plots_action.trigger()
    assert calls == ["csv", "report", "plots"]


def test_analyze_and_view_toggle_shortcut_targets(qapp, vsm_path, monkeypatch):
    win = MainWindow(); win.load_path(str(vsm_path)); win.select_probe("vsm")
    tab = win.tabs.currentWidget()
    seen = []
    monkeypatch.setattr(tab, "request_analysis", lambda *a, **k: seen.append("analyze"))
    win.analyze_action.trigger()
    assert seen == ["analyze"]
    assert tab.output._mode == "grid"
    win.view_toggle_action.trigger()
    assert tab.output._mode == "focus"
    win.view_toggle_action.trigger()
    assert tab.output._mode == "grid"


def _drop(win, paths):
    md = QMimeData(); md.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
    enter = QDragEnterEvent(win.rect().center(), Qt.DropAction.CopyAction, md,
                            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    win.dragEnterEvent(enter)
    accepted = enter.isAccepted()
    drop = QDropEvent(QPointF(win.rect().center()), Qt.DropAction.CopyAction, md,
                      Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    win.dropEvent(drop)
    return accepted


def test_window_accepts_drops(qapp):
    assert MainWindow().acceptDrops()


def test_dropping_a_dat_loads_it(qapp, vsm_path):
    win = MainWindow()
    assert _drop(win, [vsm_path])
    assert win._loaded_path == str(vsm_path)


def test_dropping_a_non_dat_is_rejected_with_a_banner(qapp, vsm_path, tmp_path):
    other = tmp_path / "notes.txt"; other.write_text("x")
    win = MainWindow(); win.load_path(str(vsm_path))
    _drop(win, [other])
    assert win._loaded_path == str(vsm_path)                 # previous file untouched
    assert win.banner.notice.isVisibleTo(win)
    assert "notes.txt" in win.banner.notice.text() and ".dat" in win.banner.notice.text()
