"""GUI batch 2, D9: the result table is read-only, and selected cells copy as TSV through
Ctrl+C and a context menu."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QAbstractItemView, QTableWidgetSelectionRange


def _panel_with_rows(qapp):
    from cryosweep_gui.output_panel import OutputPanel

    class R:
        status = "ok"; data = {"a": 1, "b": "two", "c": None}; gate = []; diagnostics = []
    p = OutputPanel()
    p.show_table(R())
    return p


def test_table_cells_are_not_editable(qapp):
    p = _panel_with_rows(qapp)
    assert p.table.editTriggers() == QAbstractItemView.EditTrigger.NoEditTriggers
    for r in range(p.table.rowCount()):
        for c in range(2):
            assert not (p.table.item(r, c).flags() & Qt.ItemFlag.ItemIsEditable)


def test_ctrl_c_copies_selection_as_tsv(qapp):
    p = _panel_with_rows(qapp)
    p.table.setRangeSelected(QTableWidgetSelectionRange(0, 0, 1, 1), True)
    QGuiApplication.clipboard().clear()
    QTest.keyClick(p.table, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
    assert QGuiApplication.clipboard().text() == "a\t1\nb\ttwo"


def test_context_menu_has_copy_that_copies(qapp):
    p = _panel_with_rows(qapp)
    p.table.setRangeSelected(QTableWidgetSelectionRange(1, 1, 2, 1), True)
    menu = p.table.build_context_menu()
    copy = next(a for a in menu.actions() if a.text().replace("&", "").startswith("Copy"))
    QGuiApplication.clipboard().clear()
    copy.trigger()
    assert QGuiApplication.clipboard().text() == "two\n—"
