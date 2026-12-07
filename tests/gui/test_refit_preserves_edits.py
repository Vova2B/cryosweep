"""GUI review 2026-11-14, D4: anything typed while a refit runs must survive the refit's
completion (it used to be overwritten by the pre-refit snapshot)."""
import os; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pathlib

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _join(tab, qapp):
    for _ in range(4):
        w = getattr(tab, "_batch_worker", None)
        if w is not None:
            w.wait(30000)
        qapp.processEvents()


def test_edits_during_hc_refit_survive(qapp):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    win.load_path(EX / "heat_capacity.dat")
    tab = win.tabs.currentWidget()
    assert tab.probe == "heatcapacity"
    tab.analyze_and_render()
    tab.panel.refit_requested.emit()                   # refit in flight
    assert tab._batch_worker is not None and tab._batch_jobs is not None
    tab.panel.n_atoms_edit.setText("3")                # typed while it runs
    tab.panel.lowt_max.setText("12")
    _join(tab, qapp)
    assert tab.panel.n_atoms_edit.text() == "3"
    assert tab.panel.lowt_max.text() == "12"
    st = tab._files[tab._focus].state
    assert st["n_atoms"] == "3" and st["lowt_max"] == "12"


def test_hc_param_box_edit_during_refit_survives_fit_absorb(qapp):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    win.load_path(EX / "heat_capacity.dat")
    tab = win.tabs.currentWidget()
    tab.analyze_and_render()
    tab.panel.refit_requested.emit()
    tab.panel.set_value("theta_E2", 321.5)             # the user's own starting guess
    _join(tab, qapp)
    assert tab.panel._val["theta_E2"].value() == 321.5


def test_edits_during_hall_refit_survive(qapp):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    win.load_path(EX / "hall_field_sweeps.dat")
    win.select_probe("hall")
    tab = win.tabs.currentWidget()
    assert tab.probe == "hall"
    tab.panel.thickness_edit.setText("0.5")
    tab.panel.refit_requested.emit()
    assert tab._batch_worker is not None and tab._batch_jobs is not None
    tab.panel.width_edit.setText("2")
    tab.panel.long_channel_edit.setText("")
    _join(tab, qapp)
    assert tab.panel.width_edit.text() == "2"
    assert tab.panel.long_channel_edit.text() == ""
    assert tab.panel.thickness_edit.text() == "0.5"
