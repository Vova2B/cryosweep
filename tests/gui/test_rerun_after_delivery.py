"""A re-run coalesced while a worker was busy must start once that worker has delivered.

A worker emits its result as the last statement of run(), so for a short time after the
queued result is processed on the GUI thread the QThread still reports isRunning(). A
result handler that drains a coalesced request in that gap saw "a worker is running",
parked the request again and returned; no later delivery ever drained it. The screen
then kept a result for inputs that no longer matched, with nothing running.

The gap is a few instructions long in practice. These tests widen it by making each
worker linger after its emit, which turns the intermittent failure into a deterministic
one: before the fix every test here stalls with a request parked and no worker running.
"""
import os; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pathlib
import time

import pytest

HC = pathlib.Path(__file__).resolve().parents[2] / "examples" / "heat_capacity.dat"
LINGER_S = 0.5                                   # time a worker stays alive after its emit


@pytest.fixture
def lingering_workers(monkeypatch):
    from cryosweep_gui import worker as wk
    for cls in (wk.AnalyzeWorker, wk.BatchAnalyzeWorker):
        orig = cls.run

        def run(self, _orig=orig):
            _orig(self)
            time.sleep(LINGER_S)                 # result already queued, thread still running
        monkeypatch.setattr(cls, "run", run)


@pytest.fixture
def async_win(qapp, monkeypatch, lingering_workers):
    from cryosweep_gui.main_window import MainWindow
    monkeypatch.setattr(MainWindow, "async_reanalyze", True)
    win = MainWindow()
    yield win
    for i in range(win.tabs.count()):
        win.tabs.widget(i).stop_worker()


def _running(tab):
    return any(w is not None and w.isRunning() for w in (tab._worker, tab._batch_worker))


def _settle(tab, qapp, timeout_s=8.0):
    """Process events until no worker runs and nothing is parked; fail fast on a stall."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        qapp.processEvents()
        idle = not _running(tab)
        if idle and not tab._pending_rerun and tab._pending_reanalyze is None:
            qapp.processEvents()
            if not _running(tab) and not tab._pending_rerun and tab._pending_reanalyze is None:
                return
        time.sleep(0.002)
    raise AssertionError(
        f"stalled: pending_rerun={tab._pending_rerun} "
        f"pending_reanalyze={tab._pending_reanalyze is not None} worker running={_running(tab)}")


def _index_of(win, probe):
    return next(i for i in range(win.tabs.count()) if win.tabs.widget(i).probe == probe)


def _loaded_hc(win, qapp):
    win.load_path(str(HC))
    tab = win.tabs.currentWidget()
    assert tab.probe == "heatcapacity"
    _settle(tab, qapp)
    assert tab._last_result is not None
    return tab


def test_tab_switch_rerun_for_changed_inputs_is_not_lost(async_win, qapp):
    """Inputs change while the tab-switch analysis runs: on delivery the tab must re-run
    for the current inputs and show that result."""
    win = async_win
    tab = _loaded_hc(win, qapp)
    win.tabs.setCurrentIndex(_index_of(win, "vsm"))
    _settle(win.tabs.currentWidget(), qapp)
    tab.panel.n_atoms_edit.setText("7")
    win.tabs.setCurrentIndex(_index_of(win, "heatcapacity"))
    assert tab._worker is not None and tab._worker.isRunning()
    tab.panel.n_atoms_edit.setText("9")          # superseded before delivery
    _settle(tab, qapp)
    current = tab._result_cache.get(tab._input_key())
    assert current is not None, "no analysis ran for the current inputs"
    assert tab._last_result is current


def test_refit_requested_during_a_refit_is_not_lost(async_win, qapp):
    """A refit request arriving while a refit runs is coalesced; the delivery of the
    running refit must start it."""
    win = async_win
    tab = _loaded_hc(win, qapp)
    tab.panel.n_atoms_edit.setText("4")
    tab.request_analyze_and_render()
    first = tab._batch_worker
    assert first is not None and first.isRunning()
    tab.panel.n_atoms_edit.setText("6")
    tab.request_analyze_and_render()             # coalesced
    assert tab._pending_rerun is True
    _settle(tab, qapp)
    assert tab._batch_worker is not first, "the coalesced refit never started"


def test_refit_requested_during_an_analyze_is_not_lost(async_win, qapp):
    """Same for a refit arriving while the Analyze button's analysis runs."""
    win = async_win
    tab = _loaded_hc(win, qapp)
    tab.set_files([str(HC)])
    _settle(tab, qapp)
    batch_before = tab._batch_worker
    # rendering the Analyze result can outlast the widened gap; the display is not under test
    tab.show_result = lambda *a, **k: None
    tab.absorb_result = lambda *a, **k: None
    tab.request_analysis()
    assert tab._worker is not None and tab._worker.isRunning()
    tab.request_analyze_and_render()             # coalesced
    assert tab._pending_rerun is True
    _settle(tab, qapp)
    assert tab._batch_worker is not batch_before, "the coalesced refit never started"
