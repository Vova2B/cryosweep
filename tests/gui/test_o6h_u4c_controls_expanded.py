"""GUI review U4c: a per-plot "controls" expander the user opened stays open when the cards
are rebuilt (refit, tab switch back), and one they closed stays closed, within a session."""
from cryosweep_gui.main_window import MainWindow


def _card(tab, kind=None):
    cards = tab.output._cards
    return cards[0] if kind is None else next(c for c in cards if c.entry.kind == kind)


def test_expanded_state_survives_a_rebuild(qapp, vsm_path):
    win = MainWindow(); win.load_path(str(vsm_path)); win.select_probe("vsm")
    tab = win.tabs.currentWidget()
    kinds = [c.entry.kind for c in tab.output._cards]
    assert len(kinds) >= 2
    first = _card(tab, kinds[0])
    assert not first.strip.is_expanded()
    first.strip._toggle.click()                              # user opens it
    assert first.strip.is_expanded()
    tab.show_result(tab._last_result)                        # rebuild (refit path)
    assert _card(tab, kinds[0]).strip.is_expanded()
    assert not _card(tab, kinds[1]).strip.is_expanded()      # others untouched
    _card(tab, kinds[0]).strip._toggle.click()               # user closes it again
    tab.show_result(tab._last_result)
    assert not _card(tab, kinds[0]).strip.is_expanded()


def test_expanded_state_survives_a_tab_switch(qapp, hall_path):
    win = MainWindow(); win.load_path(str(hall_path))
    tab = win.tabs.currentWidget()
    kind = _card(tab).entry.kind
    _card(tab).strip._toggle.click()
    other = next(i for i in range(win.tabs.count()) if win.tabs.widget(i) is not tab)
    win.tabs.setCurrentIndex(other)
    win.tabs.setCurrentWidget(tab)
    tab.show_result(tab._last_result)
    assert _card(tab, kind).strip.is_expanded()
