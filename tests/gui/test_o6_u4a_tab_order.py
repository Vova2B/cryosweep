"""GUI batch 2, U4a: tabs in a fixed explicit order (not the registry's alphabetical one, which
opened the window on AC Susceptibility); loading a file lands on its tab; the empty state says
what to do."""
from cryosweep_gui.main_window import MainWindow, _TAB_ORDER


def test_tabs_follow_fixed_order(qapp):
    win = MainWindow()
    probes = [win.tabs.widget(i).probe for i in range(win.tabs.count())]
    known = [p for p in _TAB_ORDER if p in probes]
    assert probes[:len(known)] == known
    assert probes[0] == "vsm"
    assert win.tabs.currentIndex() == 0


def test_load_opens_on_loaded_files_tab(qapp, hall_path):
    win = MainWindow()
    win.load_path(str(hall_path))
    assert win.tabs.currentWidget().probe == "resistivity"


def test_empty_state_gives_direction(qapp):
    win = MainWindow()
    msg = win.tabs.currentWidget().output._empty.text()
    assert msg.startswith("Load a .dat file")
    assert "Load .dat" in msg
