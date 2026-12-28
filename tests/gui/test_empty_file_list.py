"""GUI review 2026-11-14, D7: unticking or removing every file must clear the tab, not
leave stale plots, a permanent "analyzing…" and dead buttons."""
import os; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pathlib
from PySide6.QtCore import Qt

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _join(tab, qapp):
    for _ in range(4):
        w = getattr(tab, "_batch_worker", None)
        if w is not None:
            w.wait(30000)
        qapp.processEvents()


def _compare_tab(qapp):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    win.load_path(EX / "heat_capacity.dat")
    tab = win.tabs.currentWidget()
    tab.add_overlay_path(str(EX / "heat_capacity_multifield.dat"))
    _join(tab, qapp)
    assert len(tab.output._cards) > 0
    return win, tab


def _assert_cleared(win, tab):
    assert "analyzing" not in win.banner.text()
    assert "no file" in win.banner.text().lower()
    assert tab.output._cards == []
    assert tab._last_result is None
    assert tab.analyze_btn.isEnabled()
    for b in (tab.export_btn, tab.report_btn, tab.saveplot_btn, tab.exportplots_btn):
        assert not b.isEnabled()


def test_untick_every_file_clears_tab(qapp):
    win, tab = _compare_tab(qapp)
    lst = tab.file_manager.list
    lst.item(0).setCheckState(Qt.CheckState.Unchecked)   # starts a refit
    lst.item(1).setCheckState(Qt.CheckState.Unchecked)   # arrives mid-flight
    _join(tab, qapp)
    _assert_cleared(win, tab)


def test_remove_every_file_clears_tab(qapp):
    win, tab = _compare_tab(qapp)
    fm = tab.file_manager
    while fm.list.count():
        fm.list.setCurrentRow(0)
        fm.remove_current()
        _join(tab, qapp)
    _assert_cleared(win, tab)
