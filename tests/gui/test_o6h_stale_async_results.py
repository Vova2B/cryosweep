"""A late async result for a PREVIOUS file or PREVIOUS inputs is dropped -- it never reaches
the plots or the shared status banner.

Found while screenshotting U4b: load a resistivity file, then a magnetization file before the
first analysis returned. The magnetization tab showed its fit, but the banner said
"error: no populated resistivity bridge found": the resistivity tab re-ran on the NEW table
(its result was stale, so it re-queued for the current inputs) and delivered it to the
window while hidden. Drag-and-drop and Open Recent make that sequence a two-click one.
"""
import os; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pathlib
import time

import pytest

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"
RHO = EX / "resistivity_superconductor.dat"
VSM = EX / "magnetization_vsm.dat"
HC = EX / "heat_capacity.dat"


@pytest.fixture
def async_win(qapp, monkeypatch):
    from cryosweep_gui.main_window import MainWindow
    monkeypatch.setattr(MainWindow, "async_reanalyze", True)   # the shipped behaviour
    win = MainWindow()
    yield win
    for i in range(win.tabs.count()):
        win.tabs.widget(i).stop_worker()


def _idle(win, qapp, timeout_s=30):
    """Until no tab has a worker running or anything queued (results are queued deliveries)."""
    t0 = time.monotonic()
    quiet = 0
    while time.monotonic() - t0 < timeout_s:
        qapp.processEvents()
        busy = False
        for i in range(win.tabs.count()):
            t = win.tabs.widget(i)
            busy |= any(w is not None and w.isRunning() for w in (t._worker, t._batch_worker))
            busy |= bool(t._pending_rerun) or getattr(t, "_pending_reanalyze", None) is not None
        quiet = 0 if busy else quiet + 1
        if quiet > 20:
            return
        time.sleep(0.005)
    raise AssertionError("analysis did not settle")


def _tab(win, probe):
    return next(win.tabs.widget(i) for i in range(win.tabs.count())
                if win.tabs.widget(i).probe == probe)


def test_a_quick_second_load_never_shows_the_first_files_result(async_win, qapp):
    win = async_win
    win.load_path(str(RHO))                      # resistivity analysis starts on its worker
    win.load_path(str(VSM))                      # ... and is superseded before it returns
    _idle(win, qapp)
    vsm = win.tabs.currentWidget()
    assert vsm.probe == "vsm"
    assert vsm._last_result is not None and vsm._last_result.status != "error"
    banner = win.banner.text()
    assert "resistivity" not in banner, banner
    assert "status: error" not in banner, banner
    # the hidden resistivity tab neither re-ran on the magnetization table nor rendered it
    rho = _tab(win, "resistivity")
    res = rho._last_result
    assert res is None or str(getattr(res.provenance, "file", "")) != str(VSM)


def test_analyze_result_for_a_replaced_file_is_dropped(async_win, qapp):
    win = async_win
    win.load_path(str(HC)); _idle(win, qapp)
    hc = win.tabs.currentWidget()
    assert hc.probe == "heatcapacity"
    before = hc._last_result
    hc.request_analysis()                         # Analyze on the heat-capacity file ...
    win.load_path(str(VSM))                       # ... which is replaced before it returns
    _idle(win, qapp)
    assert hc._last_result is before              # the late result was not rendered
    assert "status: error" not in win.banner.text()


def test_two_quick_input_edits_land_only_the_last_result(async_win, qapp):
    win = async_win
    win.load_path(str(HC)); _idle(win, qapp)
    tab = win.tabs.currentWidget()
    rendered = []
    orig = tab.output.show_result
    tab.output.show_result = lambda *a, **k: (rendered.append(tab.panel.n_atoms_edit.text()),
                                              orig(*a, **k))[1]
    tab.panel.n_atoms_edit.setText("4"); tab.request_analyze_and_render()
    tab.panel.n_atoms_edit.setText("5"); tab.request_analyze_and_render()   # coalesced
    _idle(win, qapp)
    assert rendered == ["5"], rendered            # the superseded "4" result never landed
    foc = tab._files[tab._focus]
    assert foc.result is not None
