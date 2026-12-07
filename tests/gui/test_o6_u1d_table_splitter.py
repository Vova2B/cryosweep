"""GUI batch 2, U1d: plots and the result table share a draggable splitter (the table used to
take a fixed slice under the plots); an empty table is hidden instead of filling the empty
window with a blank grid."""
from PySide6.QtWidgets import QSplitter


def test_plots_and_table_share_a_splitter(qapp, vsm_path):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow(); win.resize(1400, 900); win.show()
    win.load_path(str(vsm_path)); qapp.processEvents()
    out = win.tabs.currentWidget().output
    sp = out._split
    assert isinstance(sp, QSplitter)
    assert sp.indexOf(out.table) == 1 and sp.widget(0).isAncestorOf(out._scroll)
    assert out.table.isVisible()
    top, bottom = sp.sizes()
    assert top >= 2.5 * bottom > 0          # plots get ~3/4 until the user drags
    win.close()


def test_empty_table_is_hidden(qapp):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow(); win.show(); qapp.processEvents()
    assert not win.tabs.currentWidget().output.table.isVisible()
    win.close()
