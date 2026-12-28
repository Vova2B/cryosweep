"""GUI review U2d / U3b / U3c: gated results do not export empty files; busy is visible and
blocks refit buttons; exports confirm on their own line without replacing the status."""
import os; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pathlib
from types import SimpleNamespace as NS
from PySide6.QtCore import Qt

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _hc(qapp):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    win.load_path(EX / "heat_capacity.dat")
    tab = win.tabs.currentWidget()
    tab.analyze_and_render()
    return win, tab


def test_busy_shows_wait_cursor_and_disables_refit_buttons(qapp):
    win, tab = _hc(qapp)
    assert tab.panel.refit_lowt_btn.isEnabled() and tab.panel.run_full_btn.isEnabled()
    tab._set_busy(True)
    assert tab.cursor().shape() == Qt.CursorShape.WaitCursor
    assert not tab.panel.refit_lowt_btn.isEnabled()
    assert not tab.panel.run_full_btn.isEnabled()
    tab._set_busy(False)
    assert tab.cursor().shape() != Qt.CursorShape.WaitCursor
    assert tab.panel.refit_lowt_btn.isEnabled() and tab.panel.run_full_btn.isEnabled()


def test_gated_export_csv_writes_nothing_and_says_why(qapp, tmp_path, monkeypatch):
    from cryosweep_gui import probe_tab as pt
    win, tab = _hc(qapp)
    tab._last_result = NS(status="gated", gate=[], data={"probe": "heatcapacity"})
    called = []
    monkeypatch.setattr(pt, "export_result", lambda *a, **k: called.append(a))
    monkeypatch.setattr(pt.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(tmp_path / "o"), "")))
    tab._on_export()
    assert not called
    assert "gated" in win.banner.notice.text().lower()


def test_export_confirms_on_its_own_line_and_keeps_status(qapp, tmp_path, monkeypatch):
    from cryosweep_gui import probe_tab as pt
    win, tab = _hc(qapp)
    status = win.banner.text()
    assert "status:" in status
    monkeypatch.setattr(pt.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(tmp_path / "out"), "")))
    tab._on_export()
    assert win.banner.text() == status
    assert "Exported" in win.banner.notice.text()


def test_export_plots_message_does_not_replace_status(qapp, tmp_path, monkeypatch):
    from cryosweep_gui import probe_tab as pt
    win, tab = _hc(qapp)
    status = win.banner.text()

    class _Dlg:
        def __init__(self, *a, **k): pass
        def exec(self): return True
        def assemble(self):
            return {"formats": ["png"], "dpi": 100, "out_dir": str(tmp_path), "prefix": "p",
                    "kinds": None, "tight": False}
    monkeypatch.setattr(pt, "ExportPlotsDialog", _Dlg)
    monkeypatch.setattr(pt, "export_plots", lambda *a, **k: ["a.png", "b.png"])
    tab._on_export_plots()
    assert win.banner.text() == status
    assert "Exported 2 file(s)" in win.banner.notice.text()
