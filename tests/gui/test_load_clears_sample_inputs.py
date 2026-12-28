"""GUI review 2026-11-14, D1: sample inputs typed for one file must not silently apply to
the next file loaded. Owner decision: a new primary load clears every sample-specific box,
so the new file is analysed from its own header (or gates)."""
import os; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pathlib
from cryosweep_core.io.loader import load_dat
from cryosweep_core.config import RunConfig
from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.registry import build_default_registry

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _tab(win, probe):
    return next(win.tabs.widget(i) for i in range(win.tabs.count())
                if win.tabs.widget(i).probe == probe)


def test_magnetization_inputs_do_not_override_next_header(qapp):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    win.load_path(EX / "magnetization_mpms.dat")
    tab = win.tabs.currentWidget()
    assert tab.probe == "vsm"
    tab.panel.molar_mass_edit.setText("200")
    tab.panel.mass_mg_edit.setText("10")
    assert tab.analyze().status == "ok"

    win.load_path(EX / "magnetization_vsm.dat")          # header: 200 g/mol, 5 mg
    tab = win.tabs.currentWidget()
    assert tab.panel.molar_mass_edit.text() == ""
    assert tab.panel.mass_mg_edit.text() == ""
    gui = tab.analyze()
    rt = load_dat(str(EX / "magnetization_vsm.dat"))
    direct = analyze_file(rt, RunConfig.load(unit_system="CGS", probe_override="vsm"),
                          build_default_registry())
    assert gui.model_dump_json() == direct.model_dump_json()


def test_geometry_and_hc_inputs_cleared_on_load(qapp):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    win.load_path(EX / "hall_field_sweeps.dat")
    for probe in ("hall", "hall_tdep"):
        p = _tab(win, probe).panel
        p.thickness_edit.setText("0.5"); p.width_edit.setText("2")
        p.geometry_sign.setCurrentText("-1"); p.skip_rows_edit.setText("3")
        p.set_longitudinal_file(str(EX / "resistivity_semiconductor.dat"))
    r = _tab(win, "resistivity").panel
    r.width_edit.setText("1"); r.thickness_edit.setText("0.2"); r.length_edit.setText("3")
    hc = _tab(win, "heatcapacity").panel
    hc.n_atoms_edit.setText("5"); hc.lowt_min.setText("2"); hc.lowt_max.setText("9")
    vsm = _tab(win, "vsm").panel
    vsm.molar_mass_edit.setText("123")
    acms = _tab(win, "acms").panel
    acms.mass_mg_edit.setText("7")

    win.load_path(EX / "resistivity_semiconductor.dat")

    for probe in ("hall", "hall_tdep"):
        p = _tab(win, probe).panel
        assert p.thickness_edit.text() == "" and p.width_edit.text() == ""
        assert p.geometry_sign.currentText() == "+1"
        assert p.skip_rows_edit.text() == "auto"
        assert p._long_file is None
    assert (r.width_edit.text(), r.thickness_edit.text(), r.length_edit.text()) == ("", "", "")
    assert (hc.n_atoms_edit.text(), hc.lowt_min.text(), hc.lowt_max.text()) == ("", "", "")
    assert vsm.molar_mass_edit.text() == "" and acms.mass_mg_edit.text() == ""
    res = win.tabs.currentWidget().analyze()
    assert (res.data or {}).get("rho_source") != "geometry"
