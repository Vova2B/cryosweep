"""GUI review U3a + U3e.

U3a: switching tabs froze the window -- MainWindow._reanalyze_active ran the full analysis
synchronously on the GUI thread. It now runs on the tab's AnalyzeWorker, and results are
cached per tab keyed on the FULL analysis input (the loaded table, the header patch and the
RunConfig the analysis would get), so switching back to an unchanged tab is instant and a
changed input can never be answered with an old result.

U3e (owner decision Q7a): every input refits when the user leaves the field, through one
mechanism on every panel; a field left unchanged does not refit, and several commits in one
event-loop turn coalesce into one refit. Analyze stays the explicit button.
"""
import os; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pathlib
import time

import pytest

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"
HC = EX / "heat_capacity.dat"


@pytest.fixture
def async_win(qapp, monkeypatch):
    from cryosweep_gui.main_window import MainWindow
    monkeypatch.setattr(MainWindow, "async_reanalyze", True)   # the shipped behaviour
    win = MainWindow()
    yield win
    for i in range(win.tabs.count()):
        win.tabs.widget(i).stop_worker()


# The timeout only guards against a hang; no test here asserts how fast an analysis is. One
# join can cover two heat-capacity analyses back to back (the superseded run, then the re-run
# for the current inputs), each with the full-range Debye-Einstein fit, and on a loaded machine
# (the full suite in parallel with other work) that pair has outlasted the former, six times
# shorter limit. The longer one keeps a real hang failing while leaving a slow machine room.
def _join(tab, qapp, timeout_s=120):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        busy = any(w is not None and w.isRunning() for w in (tab._worker, tab._batch_worker))
        qapp.processEvents()
        if not busy and not tab._pending_rerun and getattr(tab, "_pending_reanalyze", None) is None:
            qapp.processEvents()
            if not any(w is not None and w.isRunning() for w in (tab._worker, tab._batch_worker)):
                return
        time.sleep(0.002)
    raise AssertionError(f"analysis did not finish within {timeout_s} s")


def _index_of(win, probe):
    return next(i for i in range(win.tabs.count()) if win.tabs.widget(i).probe == probe)


def _loaded_hc(win, qapp):
    win.load_path(str(HC))                       # lands on the heat-capacity tab
    tab = win.tabs.currentWidget()
    assert tab.probe == "heatcapacity"
    _join(tab, qapp)
    assert tab._last_result is not None
    return tab


# ---------------- U3a ----------------

def test_tab_switch_analyses_off_the_gui_thread(async_win, qapp):
    """The switch returns before the analysis finishes: the result arrives later, from the
    worker. On the old wiring the switch itself contained the whole analysis."""
    win = async_win
    win.load_path(str(HC))
    tab = win.tabs.currentWidget()
    assert tab._worker is not None, "tab switch did not start a worker"
    _join(tab, qapp)
    assert tab._last_result is not None and tab._last_result.status != "error"


def test_switching_back_to_an_unchanged_tab_is_a_cache_hit(async_win, qapp):
    win = async_win
    tab = _loaded_hc(win, qapp)
    shown = tab._last_result
    other = _index_of(win, "vsm")
    win.tabs.setCurrentIndex(other)
    _join(win.tabs.currentWidget(), qapp)
    worker_before = tab._worker
    win.tabs.setCurrentIndex(_index_of(win, "heatcapacity"))
    # instant: no new worker, and the shown result is already there (no event-loop turn)
    assert tab._worker is worker_before, "switch-back re-ran the analysis"
    assert tab._last_result is shown


def test_a_changed_input_is_a_cache_miss(async_win, qapp):
    win = async_win
    tab = _loaded_hc(win, qapp)
    shown = tab._last_result
    win.tabs.setCurrentIndex(_index_of(win, "vsm"))
    _join(win.tabs.currentWidget(), qapp)
    tab.panel.n_atoms_edit.setText("7")          # an input changed while the tab was hidden
    worker_before = tab._worker
    win.tabs.setCurrentIndex(_index_of(win, "heatcapacity"))
    assert tab._worker is not worker_before, "a changed input was answered from the cache"
    _join(tab, qapp)
    assert tab._last_result is not shown


def test_a_result_for_superseded_inputs_is_never_shown(async_win, qapp):
    """Inputs change while the tab-switch analysis is in flight: on delivery the (now stale)
    result must not be displayed; the tab re-runs for the current inputs instead."""
    win = async_win
    tab = _loaded_hc(win, qapp)
    win.tabs.setCurrentIndex(_index_of(win, "vsm"))
    _join(win.tabs.currentWidget(), qapp)
    tab.panel.n_atoms_edit.setText("7")
    win.tabs.setCurrentIndex(_index_of(win, "heatcapacity"))   # worker in flight for "7"
    assert tab._worker is not None and tab._worker.isRunning()
    stale_key = tab._input_key()
    tab.panel.n_atoms_edit.setText("9")          # superseded before delivery
    shown = []
    orig = tab.show_result
    tab.show_result = lambda r, *a, **k: (shown.append(r), orig(r, *a, **k))[1]
    _join(tab, qapp)
    stale = tab._result_cache.get(stale_key)
    assert stale is not None, "the stale result should still be cached under ITS inputs"
    assert all(r is not stale for r in shown), "a result for superseded inputs was displayed"
    assert tab._last_result is tab._result_cache.get(tab._input_key())


def test_reloading_a_file_invalidates_the_cache(async_win, qapp):
    win = async_win
    tab = _loaded_hc(win, qapp)
    shown = tab._last_result
    win.load_path(str(HC))                        # same path, new table object
    assert tab._worker is not None and tab._worker.isRunning()
    _join(tab, qapp)
    assert tab._last_result is not shown


# ---------------- U3e ----------------

def _panel_widgets(tab):
    return tab.panel.auto_refit_widgets()


def _commit_change(w):
    """Change *w* the way a user would and leave it (the user-only commit signal)."""
    from PySide6.QtWidgets import QLineEdit, QComboBox, QCheckBox, QAbstractSpinBox
    if isinstance(w, QLineEdit):
        w.setText((w.text() or "") + "1"); w.editingFinished.emit()
    elif isinstance(w, QComboBox):
        i = (w.currentIndex() + 1) % w.count(); w.setCurrentIndex(i); w.activated.emit(i)
    elif isinstance(w, QCheckBox):
        w.click()                                # toggles AND emits clicked, as a user click does
    elif isinstance(w, QAbstractSpinBox):
        w.stepUp(); w.editingFinished.emit()
    else:
        raise AssertionError(type(w))


def _commit_unchanged(w):
    from PySide6.QtWidgets import QLineEdit, QComboBox, QCheckBox, QAbstractSpinBox
    if isinstance(w, (QLineEdit, QAbstractSpinBox)):
        w.editingFinished.emit()
    elif isinstance(w, QComboBox):
        w.activated.emit(w.currentIndex())
    elif isinstance(w, QCheckBox):
        w.clicked.emit()


def _counting_tab(win, probe, monkeypatch):
    tab = win.tabs.widget(_index_of(win, probe))
    tab.set_files([str(HC)])                     # something to analyse (analysis is stubbed)
    calls = []
    monkeypatch.setattr(tab, "request_analyze_and_render", lambda: calls.append(1))
    tab.panel.snapshot_inputs()
    return tab, calls


PROBES = ["vsm", "acms", "tto", "resistivity", "heatcapacity", "hall", "hall_tdep"]


@pytest.mark.parametrize("probe", PROBES)
def test_every_panel_input_refits_when_left_changed(qapp, monkeypatch, probe):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    if not any(win.tabs.widget(i).probe == probe for i in range(win.tabs.count())):
        pytest.skip(f"no {probe} tab")
    tab, calls = _counting_tab(win, probe, monkeypatch)
    ws = _panel_widgets(tab)
    if probe == "tto":                            # by design no user inputs (header geometry)
        assert ws == []
        return
    assert ws, f"{probe}: no input is wired to refit on leave"
    for w in ws:
        if not w.isEnabled():
            w.setEnabled(True)
        before = len(calls)
        _commit_change(w)
        qapp.processEvents()
        assert len(calls) == before + 1, f"{probe}: leaving {w.objectName() or type(w).__name__} did not refit"
        tab.panel.snapshot_inputs()              # the refit's completion takes the new baseline


@pytest.mark.parametrize("probe", PROBES)
def test_leaving_an_unchanged_field_does_not_refit(qapp, monkeypatch, probe):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    if not any(win.tabs.widget(i).probe == probe for i in range(win.tabs.count())):
        pytest.skip(f"no {probe} tab")
    tab, calls = _counting_tab(win, probe, monkeypatch)
    for w in _panel_widgets(tab):
        _commit_unchanged(w)
    qapp.processEvents()
    assert calls == []


def test_commits_in_one_turn_coalesce_into_one_refit(qapp, monkeypatch):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    tab, calls = _counting_tab(win, "hall", monkeypatch)
    _commit_change(tab.panel.thickness_edit)
    _commit_change(tab.panel.width_edit)
    _commit_change(tab.panel.geometry_sign)
    qapp.processEvents()
    assert calls == [1]


def test_no_refit_without_an_included_file(qapp, monkeypatch):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    tab, calls = _counting_tab(win, "vsm", monkeypatch)
    tab.set_files([])
    _commit_change(tab.panel.molar_mass_edit)
    qapp.processEvents()
    assert calls == []


def test_hc_model_parameter_boxes_do_not_refit(qapp, monkeypatch):
    """2(b): a hand-edited Debye-Einstein parameter draws a MODEL curve; leaving the box
    must not replace it with a fit (Run full-range fit is the explicit refit)."""
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    tab, calls = _counting_tab(win, "heatcapacity", monkeypatch)
    ws = set(map(id, _panel_widgets(tab)))
    for k, sb in tab.panel._val.items():
        assert id(sb) not in ws, f"model parameter {k} is wired to refit"
        sb.stepUp(); sb.editingFinished.emit()
    qapp.processEvents()
    assert calls == []


def test_programmatic_restore_does_not_refit(qapp, monkeypatch):
    """set_state (overlay prep, focus switch) writes the widgets; that is not a user commit."""
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    tab, calls = _counting_tab(win, "hall", monkeypatch)
    tab.panel.set_state({"geometry_sign": "-1", "thickness": "0.3"})
    tab.panel.ahe_enable.setChecked(True)
    qapp.processEvents()
    assert calls == []


# ---------------- follow-ups (VERIFY-O6E) ----------------

def test_busy_marks_the_previous_result_as_outdated(async_win, qapp):
    """A: while a refit runs, the old plots/table must not read as current. A dimming
    'recalculating…' cue covers the output; it lifts when the new result lands."""
    win = async_win
    win.resize(1400, 900); win.show()               # real visibility, offscreen
    tab = _loaded_hc(win, qapp)
    assert not tab._stale_cue.isVisible()
    tab.panel.n_atoms_edit.setText("4")
    tab.request_analyze_and_render()
    assert tab._stale_cue.isVisible(), "previous result shown as current during the refit"
    assert "recalculating" in tab._stale_cue.text().lower()
    assert tab._stale_cue.geometry() == tab.output.rect()
    _join(tab, qapp)
    assert not tab._stale_cue.isVisible()


def test_the_outdated_cue_lifts_on_an_error_result(async_win, qapp):
    win = async_win
    win.resize(1400, 900); win.show()               # real visibility, offscreen
    tab = _loaded_hc(win, qapp)
    tab._set_busy(True)
    assert tab._stale_cue.isVisible()
    from cryosweep_gui.worker import _error_result
    tab._reanalyze_job = (tab._input_key(), win._deliver_reanalysis)
    tab._on_reanalyzed(_error_result("boom", probe="heatcapacity"))
    assert not tab._stale_cue.isVisible()


def test_hand_set_model_values_never_become_a_fit_on_tab_switch(async_win, qapp):
    """B: editing the Debye-Einstein start values draws a MODEL curve. Switching tabs and
    back must not run an analysis on that edit alone (it would replace the hand-set model
    by a fit); only 'Run full-range fit' does."""
    win = async_win
    tab = _loaded_hc(win, qapp)
    sb = tab.panel._val["theta_D"]
    hand = round(sb.value() + 37.0, 6)
    sb.setValue(hand)                             # the user edits -> manual model curve
    tab.panel._fix["gamma"].setChecked(not tab.panel._fix["gamma"].isChecked())
    sb.editingFinished.emit()
    qapp.processEvents()
    assert tab.output.has_manual_curves()
    shown = tab._last_result
    win.tabs.setCurrentIndex(_index_of(win, "vsm"))
    _join(win.tabs.currentWidget(), qapp)
    worker_before = tab._worker
    win.tabs.setCurrentIndex(_index_of(win, "heatcapacity"))
    _join(tab, qapp)
    assert tab._worker is worker_before, "a hand-set start value triggered an analysis"
    assert tab._last_result is shown
    assert tab.panel._val["theta_D"].value() == pytest.approx(hand)
    assert tab.output.has_manual_curves(), "the hand-set model curve was dropped"
    # the explicit button still fits
    tab.panel.run_full_btn.click()
    assert tab._batch_worker is not None
    _join(tab, qapp)
    assert tab._last_result is not shown


def test_after_an_explicit_fit_switch_back_shows_that_fit(async_win, qapp):
    """B corollary: start values are outside the cache key, so a cached result from
    BEFORE an explicit fit must never come back on a later tab switch."""
    win = async_win
    tab = _loaded_hc(win, qapp)
    before = tab._last_result
    tab.panel.run_full_btn.click()
    _join(tab, qapp)
    fitted = tab._last_result
    assert fitted is not before
    win.tabs.setCurrentIndex(_index_of(win, "vsm"))
    _join(win.tabs.currentWidget(), qapp)
    win.tabs.setCurrentIndex(_index_of(win, "heatcapacity"))
    _join(tab, qapp)
    assert tab._last_result is not before


def test_overlay_switch_back_unchanged_is_not_reanalysed(async_win, qapp):
    """C: compare mode on tab switch -- unchanged entries re-render from their own
    results; a changed entry input re-runs the batch."""
    win = async_win
    tab = _loaded_hc(win, qapp)
    tab.add_overlay_path(str(HC))                 # 2 files -> compare mode, async batch
    _join(tab, qapp)
    assert tab._is_overlay()
    results = [e.result for e in tab._files]
    assert all(r is not None for r in results)
    win.tabs.setCurrentIndex(_index_of(win, "vsm"))
    _join(win.tabs.currentWidget(), qapp)
    batch_before = tab._batch_worker
    win.tabs.setCurrentIndex(_index_of(win, "heatcapacity"))
    _join(tab, qapp)
    assert tab._batch_worker is batch_before, "unchanged overlay was re-analysed"
    assert [e.result for e in tab._files] == results
    # a changed input on the focused entry -> the batch re-runs
    win.tabs.setCurrentIndex(_index_of(win, "vsm"))
    _join(win.tabs.currentWidget(), qapp)
    tab.panel.n_atoms_edit.setText("6")
    win.tabs.setCurrentIndex(_index_of(win, "heatcapacity"))
    assert tab._batch_worker is not batch_before
    _join(tab, qapp)
    assert all(a is not b for a, b in zip([e.result for e in tab._files], results))


def test_async_reroute_moves_a_dc_mode_file_to_magnetization(async_win, qapp):
    """C: _maybe_reroute runs on the worker's delivery, not only on the sync seam."""
    win = async_win
    dconly = pathlib.Path(__file__).resolve().parent.parent / "core" / "fixtures" / "acms_dconly_synth.dat"
    win.load_path(str(dconly))
    for _ in range(3):                            # acms worker -> reroute -> vsm worker
        _join(win.tabs.currentWidget(), qapp)
    tab = win.tabs.currentWidget()
    assert tab.probe == "vsm"
    assert "→" in win.chip.text()
    assert tab._last_result is not None
    assert (tab._last_result.data or {}).get("probe") == "vsm"


def test_a_raising_analysis_still_delivers_and_lifts_the_busy_cover(async_win, qapp, monkeypatch):
    """Round-2 verify: if run_analysis itself raises, AnalyzeWorker.run must still emit (an
    error Result), or the busy cover, the disabled Analyze button and 'analyzing…' stay
    forever. Same 'never raises -> always a Result' contract as BatchAnalyzeWorker."""
    win = async_win
    win.resize(1400, 900); win.show()
    tab = _loaded_hc(win, qapp)
    import cryosweep_gui.worker as wk

    def boom(*_a, **_k):
        raise RuntimeError("injected")
    monkeypatch.setattr(wk, "run_analysis", boom)
    tab.panel.n_atoms_edit.setText("4")
    tab.request_analysis()                        # the Analyze button path (AnalyzeWorker)
    assert tab._stale_cue.isVisible()
    _join(tab, qapp)
    assert not tab._stale_cue.isVisible(), "busy cover stuck after a raising analysis"
    assert tab.analyze_btn.isEnabled()
    assert "injected" in win.banner.text()
    # and the tab-switch path (same worker class)
    win.tabs.setCurrentIndex(_index_of(win, "vsm"))
    _join(win.tabs.currentWidget(), qapp)
    tab.panel.n_atoms_edit.setText("5")
    win.tabs.setCurrentIndex(_index_of(win, "heatcapacity"))
    _join(tab, qapp)
    assert not tab._stale_cue.isVisible() and tab.analyze_btn.isEnabled()
