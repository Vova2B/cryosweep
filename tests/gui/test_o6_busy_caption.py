"""GUI batch 2 (verifier notes on batch 1): busy restores each refit button's PRIOR enabled
state; the plot-area caption is legible (normal size, theme colour, not #777)."""
from cryosweep_gui.main_window import MainWindow


def test_busy_restores_prior_refit_button_state(qapp):
    win = MainWindow()
    tab = next(win.tabs.widget(i) for i in range(win.tabs.count())
               if hasattr(win.tabs.widget(i).panel, "refit_buttons"))
    a, b = tab.panel.refit_buttons()
    a.setEnabled(False); b.setEnabled(True)
    tab._set_busy(True)
    assert not a.isEnabled() and not b.isEnabled()
    tab._set_busy(False)
    assert not a.isEnabled() and b.isEnabled()


def test_empty_caption_is_legible(qapp):
    from cryosweep_gui.output_panel import OutputPanel
    p = OutputPanel()
    ss = p._empty.styleSheet()
    assert "#777" not in ss and "#999" not in ss
    assert p._empty.font().pointSizeF() >= qapp.font().pointSizeF()
    assert p._empty.wordWrap()
