"""GUI review 2026-11-14, D2: in compare mode the highlighted file row is the export target.
Owner decision: Export plots / Export CSV / Save report write the SELECTED file only, under
its own name; the result table and banner follow the selection too. (Exporting file A's
data under file B's name was the defect.)"""
import os; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pathlib

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"
A = EX / "heat_capacity.dat"
B = EX / "heat_capacity_multifield.dat"


def _join(tab, qapp):
    for _ in range(4):
        w = getattr(tab, "_batch_worker", None)
        if w is not None:
            w.wait(30000)
        qapp.processEvents()


def _compare_tab(qapp):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    win.load_path(A)
    tab = win.tabs.currentWidget()
    tab.add_overlay_path(str(B))
    _join(tab, qapp)
    assert tab._is_overlay()
    tab.file_manager.list.setCurrentRow(1)             # the user clicks file B's row
    return win, tab


def _src(result):
    return pathlib.Path(result.provenance.file).name


def test_export_plots_writes_selected_file_under_its_name(qapp, monkeypatch, tmp_path):
    import cryosweep_gui.probe_tab as pt
    win, tab = _compare_tab(qapp)
    seen = {}

    class FakeDialog:
        def __init__(self, entries, style, default_dir, prefix, parent=None):
            seen["prefix"] = prefix
        def exec(self): return True
        def assemble(self):
            return {"formats": ["svg"], "dpi": 300, "out_dir": tmp_path,
                    "prefix": seen["prefix"], "kinds": None, "tight": True}

    def fake_export(result, layout, style, out_dir, prefix, **kw):
        seen["result"] = result
        return []

    monkeypatch.setattr(pt, "ExportPlotsDialog", FakeDialog)
    monkeypatch.setattr(pt, "export_plots", fake_export)
    tab._on_export_plots()
    assert seen["prefix"] == B.stem[:25]
    assert _src(seen["result"]) == B.name


def test_export_csv_and_report_follow_selection(qapp, monkeypatch, tmp_path):
    import cryosweep_gui.probe_tab as pt
    win, tab = _compare_tab(qapp)
    seen = {}
    monkeypatch.setattr(pt.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(tmp_path / "out"), "")))
    monkeypatch.setattr(pt, "export_result",
                        lambda result, stem, fmt="csv": seen.setdefault("csv", result))
    monkeypatch.setattr(pt, "build_report",
                        lambda result: seen.setdefault("report", result) and {"markdown": ""})
    tab._on_export()
    tab._on_report()
    assert _src(seen["csv"]) == B.name
    assert _src(seen["report"]) == B.name


def test_table_and_banner_follow_selection(qapp):
    from cryosweep_gui.output_panel import flatten_rows
    win, tab = _compare_tab(qapp)
    res_b = tab._files[1].result
    rows = flatten_rows(res_b.data or {})
    shown = [(tab.output.table.item(i, 0).text(), tab.output.table.item(i, 1).text())
             for i in range(tab.output.table.rowCount())]
    assert shown == rows
    assert res_b.warnings                               # else the banner check is vacuous
    for w in res_b.warnings:
        assert w in win.banner.text()
    # back to file A: everything follows again
    tab.file_manager.list.setCurrentRow(0)
    assert _src(tab._last_result) == A.name
