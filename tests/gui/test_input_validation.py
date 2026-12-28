"""GUI review 2026-11-14, D5: numeric inputs are validated instead of being accepted when
unphysical or silently dropped when unparseable.

Owner decisions: mass, molar mass, thickness, width, length and N atoms must be > 0 (a sign
flip goes through the Geometry sign box, never a negative thickness); a decimal comma is
accepted ("0,5" == 0.5); unparseable text is an error, never "blank". An invalid box is
marked, the banner names it, nothing is analysed and nothing can be exported."""
import os; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pathlib
import pytest

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _tab(win, probe):
    return next(win.tabs.widget(i) for i in range(win.tabs.count())
                if win.tabs.widget(i).probe == probe)


def _join(tab, qapp):
    for _ in range(4):
        w = getattr(tab, "_batch_worker", None)
        if w is not None:
            w.wait(30000)
        w = getattr(tab, "_worker", None)
        if w is not None:
            w.wait(30000)
        qapp.processEvents()


# ---- the parser ----

def test_parse_number_accepts_decimal_comma_and_rejects_garbage():
    from cryosweep_gui.inputs.base import parse_number
    assert parse_number("0,5") == 0.5
    assert parse_number(" 1.25 ") == 1.25
    assert parse_number("") is None
    for bad in ("abc", "1,2,3", "1.2,3", "--1"):
        with pytest.raises(ValueError):
            parse_number(bad)


# ---- panel-level validation ----

@pytest.mark.parametrize("probe,attr,text", [
    ("vsm", "molar_mass_edit", "-200"),
    ("vsm", "mass_mg_edit", "0"),
    ("vsm", "mass_mg_edit", "abc"),
    ("acms", "molar_mass_edit", "-1"),
    ("hall", "thickness_edit", "-0.5"),
    ("hall", "thickness_edit", "abc"),
    ("hall", "width_edit", "0"),
    ("hall", "hall_channel_edit", "1.7"),
    ("hall", "hall_channel_edit", "0"),
    ("hall", "long_channel_edit", "x"),
    ("hall", "skip_rows_edit", "banana"),
    ("hall", "skip_rows_edit", "-2"),
    ("resistivity", "width_edit", "-1"),
    ("resistivity", "length_edit", "abc"),
    ("heatcapacity", "n_atoms_edit", "0"),
    ("heatcapacity", "lowt_min", "abc"),
    ("heatcapacity", "full_curve_max", "-5"),
])
def test_invalid_box_is_reported_and_marked(qapp, probe, attr, text):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    panel = _tab(win, probe).panel
    edit = getattr(panel, attr)
    edit.setText(text)
    errs = panel.validate()
    assert errs, f"{attr}={text!r} passed validation"
    assert any(w is edit for w, _msg in errs)
    edit.setText("")
    panel.validate()


def test_reversed_lowt_window_is_an_error(qapp):
    from cryosweep_gui.inputs.hc import HCInputPanel
    p = HCInputPanel()
    p.lowt_min.setText("10"); p.lowt_max.setText("2")
    msgs = [m for _w, m in p.validate()]
    assert any("below" in m for m in msgs), msgs


@pytest.mark.parametrize("probe,attr", [
    ("vsm", "molar_mass_edit"), ("hall", "thickness_edit"),
    ("resistivity", "thickness_edit"), ("heatcapacity", "lowt_max")])
def test_decimal_comma_reaches_the_config(qapp, probe, attr):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    panel = _tab(win, probe).panel
    getattr(panel, attr).setText("0,5")
    assert panel.validate() == []
    ov, patch = panel.build_overrides(), panel.build_header_patch()
    flat = repr(ov) + repr(patch)
    assert "0.5" in flat, flat


# ---- tab-level behaviour ----

def test_negative_thickness_blocks_hall_analysis(qapp):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    win.load_path(EX / "hall_field_sweeps.dat")
    win.select_probe("hall")
    tab = win.tabs.currentWidget()
    tab.panel.thickness_edit.setText("-0.5")
    tab.panel.thickness_edit.editingFinished.emit()      # the user leaves the box -> refit
    _join(tab, qapp)
    text = win.banner.text()
    assert "Thickness" in text and "> 0" in text, text
    assert "#b71c1c" in win.banner.styleSheet()
    assert tab.panel.thickness_edit.property("invalid") is True
    assert tab._last_result is None
    for b in (tab.export_btn, tab.report_btn, tab.saveplot_btn, tab.exportplots_btn):
        assert not b.isEnabled()
    # fixing it clears the mark and analyses again
    tab.panel.thickness_edit.setText("0,5")
    tab.panel.thickness_edit.editingFinished.emit()
    _join(tab, qapp)
    assert tab.panel.thickness_edit.property("invalid") is not True
    assert tab._last_result is not None and tab._last_result.status in ("ok", "low_confidence")


def test_negative_molar_mass_blocks_analyze_button(qapp):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    win.load_path(EX / "magnetization_mpms.dat")
    tab = win.tabs.currentWidget()
    tab.panel.molar_mass_edit.setText("-200"); tab.panel.mass_mg_edit.setText("10")
    tab.analyze_btn.click()
    _join(tab, qapp)
    assert "Molar mass" in win.banner.text()
    assert tab._last_result is None
    assert tab.analyze() is None                          # the sync seam refuses too


def test_invalid_input_clears_the_hc_comparison_line(qapp):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    win.load_path(EX / "heat_capacity.dat")
    tab = win.tabs.currentWidget()
    assert tab.panel.comparison_label.text() != ""        # a fit summary is showing
    tab.panel.n_atoms_edit.setText("0")
    assert tab.analyze() is None
    assert tab.panel.comparison_label.text() == ""


# ---- plot-control axis boxes ----

def test_axis_box_marks_garbage_and_accepts_comma(qapp):
    from cryosweep_gui.plot_controls import AxisStrip
    from cryosweep_gui.output_panel import _KIND_MAP
    from cryosweep_core.plotting.spec import PlotSpec
    spec = PlotSpec()
    s = AxisStrip([], spec, _KIND_MAP["cp_vs_t"])
    s._xmin.setText("abc"); s._xmax.setText("0,5")
    s._commit_axes()
    assert s._xmin.property("invalid") is True
    assert spec.xmin is None and spec.xmax == 0.5
