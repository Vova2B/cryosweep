"""GUI batch 3: U2a rest (R² legible, human labels with stated units), D13/U4d (presets and
the export dialog list only kinds the loaded result can draw), U1b (column count follows the
available width), U1e (Analyze / export buttons never scroll out of reach)."""
import pathlib

from cryosweep_gui.output_panel import _grid_dims, flatten_rows

FIX = pathlib.Path(__file__).resolve().parents[1] / "core" / "fixtures"


# ---- U2a: R² and labels ---------------------------------------------------------------------

def _vsm_like():
    return {"probe": "vsm", "inv_chi_unit": "mol*Oe/emu",
            "theta_spread_k": 0.02019915205151257, "mu_eff_spread": 7.7149e-05,
            "mystery_key": 3.0,
            "fit": {"params": {"C": 0.4999877936375179, "theta": -9.9974592489,
                               "mu_eff": 1.99958, "nounit": 2.0},
                    "sigma": {"C": 6.5e-06, "theta": 0.00238, "mu_eff": 1.3e-05},
                    "r2": 0.9999999494192344,
                    "units": {"C": "emu*K/(mol*Oe)", "theta": "K", "mu_eff": "mu_B"}},
            "sample_inputs": {"molar_mass": {"value": 200.0, "source": "header"},
                              "mass_mg": {"value": 5.0, "source": "header"}}}


def test_r2_shown_as_misfit_not_seventeen_digits():
    d = dict(flatten_rows(_vsm_like()))
    assert d["fit R²"] == "1 − R² = 5.06e-08"
    assert not any("0.99999" in v for v in d.values())


def test_r2_exactly_one_and_poor_fit():
    base = _vsm_like()
    base["fit"]["r2"] = 1.0
    assert dict(flatten_rows(base))["fit R²"] == "1 − R² = 0"
    base["fit"]["r2"] = 0.339
    assert dict(flatten_rows(base))["fit R²"] == "1 − R² = 0.661"


def test_human_labels_with_units_the_core_states():
    d = dict(flatten_rows(_vsm_like()))
    assert d["θ window spread (K)"] == "0.0201992"
    assert d["μ_eff window spread (μ_B)"] == "7.7149e-05"
    assert d["1/χ unit"] == "mol*Oe/emu"
    # fit parameter units come from the fit's own `units` map, never guessed
    assert d["fit C (emu·K/(mol·Oe))"].startswith("0.499988 ± ")
    assert d["fit θ (K)"].startswith("-9.99746 ± ")
    assert d["fit μ_eff (μ_B)"].startswith("1.99958 ± ")
    assert d["fit nounit"] == "2"                       # no unit stated -> none shown
    assert d["molar mass (g/mol)"].startswith("200.0 (from the file header")
    assert d["sample mass (mg)"].startswith("5.0 (from the file header")


def test_unknown_keys_keep_their_raw_name():
    keys = [k for k, _ in flatten_rows(_vsm_like())]
    assert "mystery_key" in keys
    assert not any(k.startswith("fit.") for k in keys)


# ---- U1b: width-aware column count ----------------------------------------------------------

def test_grid_dims_respects_width():
    assert _grid_dims(6) == 3                 # no width known: the old spec
    assert _grid_dims(6, 2000) == 3
    assert _grid_dims(6, 800) == 2
    assert _grid_dims(6, 400) == 1
    assert _grid_dims(1, 2000) == 1


def test_panel_reflows_columns_when_narrowed(qapp):
    from cryosweep_core.analyzers.dispatch import analyze_file
    from cryosweep_core.config import RunConfig
    from cryosweep_core.io.loader import load_dat
    from cryosweep_core.registry import build_default_registry
    from cryosweep_core.plotting.spec import PlotEntry, PlotLayout
    from cryosweep_gui.output_panel import OutputPanel
    res = analyze_file(load_dat(str(FIX / "tto_synth.dat")), RunConfig.load(probe_override="tto"),
                       build_default_registry())
    kinds = ["tto_summary_t", "tto_kappa_t", "tto_seebeck_t", "tto_zt_t", "tto_wf_t", "tto_lorenz_t"]
    p = OutputPanel()
    p.resize(2000, 900); p.show(); qapp.processEvents()
    p.show_result(res, PlotLayout(plots=[PlotEntry(kind=k) for k in kinds])); qapp.processEvents()

    def ncols():
        return len({p._grid.getItemPosition(p._grid.indexOf(c))[1] for c in p._cards})
    assert ncols() == 3
    p.resize(700, 900); qapp.processEvents()
    assert ncols() < 3
    p.close()


# ---- D13 / U4d: presets and export list only drawable kinds ---------------------------------

def _loaded(qapp, name):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    win.load_path(str(FIX / name)); qapp.processEvents()
    return win, win.tabs.currentWidget()


def test_all_plots_and_journal_show_only_drawable_kinds(qapp):
    win, tab = _loaded(qapp, "hc_synth.dat")
    backed = tab._backed_kinds([tab._last_result])
    pb = tab.preset_bar
    labels = [pb.combo.itemText(i) for i in range(pb.combo.count())]
    pb.load(next(t for t in labels if t.endswith("All plots"))); qapp.processEvents()
    assert [c.entry.kind for c in tab.output._cards] == backed
    pb.load(next(t for t in labels if t.endswith("Journal"))); qapp.processEvents()
    kinds = [c.entry.kind for c in tab.output._cards]
    assert "hc_entropy_vs_t" not in kinds            # entropy is off by default: no empty card
    assert kinds and set(kinds) <= set(backed)
    win.close()


def test_export_dialog_lists_only_drawable_kinds(qapp):
    from cryosweep_core.plotting.spec import PlotEntry, PlotLayout
    win, tab = _loaded(qapp, "hc_synth.dat")
    tab._layout_state = PlotLayout(plots=[PlotEntry(kind="cp_vs_t"),
                                          PlotEntry(kind="hc_tc_vs_field")])
    assert [k for k, _ in tab._export_entries()] == ["cp_vs_t"]
    win.close()


def test_acms_tab_offers_builtin_presets(qapp):
    win, tab = _loaded(qapp, "acms_peak_synth.dat")
    assert tab.probe == "acms"
    labels = [tab.preset_bar.combo.itemText(i) for i in range(tab.preset_bar.combo.count())]
    assert any(t.endswith("Journal") for t in labels) and any(t.endswith("All plots") for t in labels)
    win.close()


# ---- U1e: action buttons stay reachable ----------------------------------------------------

def test_hc_action_buttons_outside_the_scrolling_inputs(qapp):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow()
    tab = next(win.tabs.widget(i) for i in range(win.tabs.count())
               if win.tabs.widget(i).probe == "heatcapacity")
    win.tabs.setCurrentWidget(tab)
    win.resize(1100, 650); win.show(); qapp.processEvents()
    inner = tab._left_scroll.widget()
    for b in (tab.analyze_btn, tab.export_btn, tab.report_btn, tab.saveplot_btn,
              tab.exportplots_btn):
        assert not inner.isAncestorOf(b), b.text()
        bottom = b.mapTo(tab, b.rect().bottomLeft()).y()
        assert b.isVisible() and bottom <= tab.height(), (b.text(), bottom, tab.height())
    win.close()
