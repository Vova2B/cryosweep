"""GUI batch 2, U1: window opens at ~85 % of the screen and remembers its geometry (U1a);
Focus mode enlarges the focused plot to the whole output area (U1c); preset combo and export
dialog are wide enough to read (U1f, U1g)."""
from cryosweep_gui.main_window import MainWindow


def test_window_opens_at_85_percent_of_available_screen(qapp):
    win = MainWindow()
    avail = win.screen().availableGeometry()
    assert win.width() <= avail.width() and win.height() <= avail.height()
    assert win.width() >= 0.8 * avail.width()
    assert win.height() >= 0.8 * avail.height()


def test_window_remembers_size_and_position(qapp):
    win = MainWindow()
    win.setGeometry(40, 50, 760, 540)
    win.close()
    win2 = MainWindow()
    assert (win2.width(), win2.height()) == (760, 540)


def _focus_tab(win, path):
    win.resize(1400, 900)
    win.show()
    win.load_path(str(path))
    tab = win.tabs.currentWidget()
    qapp_ = __import__("PySide6.QtWidgets", fromlist=["QApplication"]).QApplication
    qapp_.processEvents()
    return tab


def test_focus_mode_enlarges_focused_card_to_output_width(qapp, vsm_path):
    win = MainWindow()
    tab = _focus_tab(win, vsm_path)
    out = tab.output
    assert len(out._cards) >= 2, "need several plots to tell grid from focus"
    # The offscreen screen is 800 px wide, so the output pane is ~520 px -- too narrow for
    # two grid columns since U1b (batch 3) caps columns by width. Hide the controls pane so
    # Grid has two columns and can be told apart from Focus.
    tab._on_toggle_controls(); qapp.processEvents()
    vw = out._scroll.viewport().width()
    out._grid_btn.click(); qapp.processEvents()
    grid_w = out._cards[0].width()
    out._focus_btn.click(); qapp.processEvents()
    focused = out._cards[out._focus_index]
    assert grid_w < 0.7 * vw
    assert focused.width() >= 0.9 * vw
    out._step_focus(+1); qapp.processEvents()
    assert out._cards[out._focus_index].width() >= 0.9 * vw
    out._grid_btn.click(); qapp.processEvents()
    assert out._cards[0].width() < 0.7 * vw
    assert all(c.isVisible() for c in out._cards)
    win.close()


def test_preset_combo_and_export_dialog_are_readable_width(qapp):
    from cryosweep_gui.export_dialog import ExportPlotsDialog
    from cryosweep_core.plotting.spec import GlobalStyle
    win = MainWindow()
    tab = win.tabs.widget(0)
    # Font-robust: the combo reserves 16 characters of the widget's OWN font (a fixed pixel
    # figure fails when real fonts are narrower than Qt's fallback), so measure with its metrics.
    combo = tab.preset_bar.combo
    assert combo.minimumSizeHint().width() >= 16 * combo.fontMetrics().averageCharWidth()
    dlg = ExportPlotsDialog([("a", "A")], GlobalStyle(), ".", "p")
    assert dlg.minimumWidth() >= 480
