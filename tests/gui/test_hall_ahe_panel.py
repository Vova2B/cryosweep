"""The Hall panel's branch-resolved AHE inputs (HallCfg.ahe_*), the GUI side of --ahe-branch.

Off by default and emitting nothing while off, so every existing override dict is unchanged
and settings typed into a disabled group never reach the analysis (the CLI warns about such
no-op settings; the GUI simply does not send them). Temp-Dep Hall ignores AHE settings, so
its panel does not show the group."""
import pytest

import tests.core.fixtures.make_hall_ahe as mk


def _panel(probe="hall"):
    import cryosweep_gui.inputs.hall   # noqa: F401
    from cryosweep_gui.inputs.base import build_panel
    return build_panel(probe)


def test_group_is_off_and_emits_nothing_by_default(qapp):
    p = _panel()
    assert not p.ahe_enable.isChecked()
    p.ahe_hc_edit.setText("150:0.2")                 # typed, but the group is off
    p.ahe_bmin_edit.setText("2")
    assert p.build_overrides() == {"hall": {"geometry_sign": 1, "skip_rows": "auto"}}


def test_enabled_group_emits_the_hallcfg_keys(qapp):
    p = _panel()
    p.ahe_enable.setChecked(True)
    assert p.build_overrides()["hall"]["ahe_branch"] is True
    p.ahe_bmin_edit.setText("1,5")                   # decimal comma, as everywhere in the GUI
    p.ahe_margin_edit.setText("0.3")
    p.ahe_hc_edit.setText("150:0.2; 200:0,25")
    p.ahe_drift.setChecked(False)
    p.ahe_keep_first.setChecked(True)
    h = p.build_overrides()["hall"]
    assert h["ahe_b_min_T"] == 1.5 and h["ahe_hc_margin_T"] == 0.3
    assert h["ahe_coercive_field_T"] == {150.0: 0.2, 200.0: 0.25}
    assert h["ahe_drift"] is False and h["ahe_drop_first"] is False
    from cryosweep_core.config import RunConfig
    RunConfig(hall=h)                                # the dict is a valid HallCfg


def test_cli_style_hc_list_is_accepted(qapp):
    p = _panel()
    p.ahe_enable.setChecked(True)
    p.ahe_hc_edit.setText("150:0.1,100:0.95")
    assert p.build_overrides()["hall"]["ahe_coercive_field_T"] == {150.0: 0.1, 100.0: 0.95}


@pytest.mark.parametrize("bad", ["abc", "150", "150:-0.2", "150:0.2;;x:1"])
def test_bad_hc_text_is_refused_not_blanked(qapp, bad):
    p = _panel()
    p.ahe_enable.setChecked(True)
    p.ahe_hc_edit.setText(bad)
    errs = p.validate()
    assert any(e is p.ahe_hc_edit for e, _ in errs)


def test_state_round_trips_and_old_state_restores_off(qapp):
    p = _panel()
    p.ahe_enable.setChecked(True); p.ahe_hc_edit.setText("150:0.2")
    p.ahe_drift.setChecked(False)
    q = _panel(); q.set_state(p.get_state())
    assert q.build_overrides() == p.build_overrides()
    r = _panel(); r.set_state({"hall_channel": "1"})   # a preset saved before AHE existed
    assert not r.ahe_enable.isChecked() and r.ahe_drift.isChecked()


def test_new_file_clears_the_sample_specific_ahe_inputs(qapp):
    p = _panel()
    p.ahe_enable.setChecked(True)
    p.ahe_hc_edit.setText("150:0.2"); p.ahe_bmin_edit.setText("2")
    p.clear_sample_inputs()
    assert p.ahe_hc_edit.text() == "" and p.ahe_bmin_edit.text() == ""
    assert p.ahe_enable.isChecked()                  # an analysis choice, not a sample input


def test_temp_dep_hall_panel_has_no_ahe_group(qapp):
    p = _panel("hall_tdep")
    assert p.ahe_group is None
    assert "ahe_branch" not in p.build_overrides()["hall"]


def test_enabling_ahe_in_the_hall_tab_offers_the_ahe_plots(qapp, tmp_path):
    from cryosweep_gui.main_window import MainWindow
    f = tmp_path / "ahe_loop.dat"
    mk.write_hall_ahe(f, protocol="loop")
    win = MainWindow(); win.load_path(str(f))
    win.select_probe("hall")
    tab = win.tabs.currentWidget()
    tab.panel.hall_channel_edit.setText("1")
    tab.panel.thickness_edit.setText(str(mk.THICK_M * 1e3))
    tab.show_result(tab.analyze())
    assert "hall_ahe_t" not in tab.controls.enabled_kinds()
    tab.panel.ahe_enable.setChecked(True)
    tab.show_result(tab.analyze())
    labels = {k: cb.text() for k, cb in tab.controls._boxes.items()}
    for k in ("hall_ahe_loop", "hall_ahe_t", "hall_ahe_hc_t"):
        assert k in labels
