import pathlib
import matplotlib.image as mpimg
FIX = pathlib.Path(__file__).resolve().parents[1] / "core" / "fixtures"

def _win(qapp, tmp_path):
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow(preset_path=tmp_path / "p.json"); win.resize(1180, 720)
    win.load_path(str(FIX / "vsm_synth.dat")); win.select_probe("vsm")
    tab = win.tabs.currentWidget()
    tab.panel.molar_mass_edit.setText("200"); tab.panel.mass_mg_edit.setText("5")
    win._reanalyze_active(); win.show(); qapp.processEvents()
    return win, tab

def test_embedded_canvas_labels_not_clipped(qapp, tmp_path):
    win, tab = _win(qapp, tmp_path)
    fig = tab.output._cards[0].figure
    assert fig.dpi == 100                                  # screen dpi, not the 300 export dpi
    fig.canvas.draw()
    fw, fh = fig.canvas.get_width_height(); ax = fig.axes[0]
    for art in (ax.xaxis.label, ax.yaxis.label):
        bb = art.get_window_extent()
        assert bb.x0 >= 0 and bb.y0 >= 0 and bb.x1 <= fw and bb.y1 <= fh, \
            f"clipped: ({bb.x0:.0f},{bb.y0:.0f},{bb.x1:.0f},{bb.y1:.0f}) fig=({fw}x{fh})"

def test_save_plot_exports_at_export_dpi(qapp, tmp_path):
    win, tab = _win(qapp, tmp_path)
    out = tmp_path / "e.png"
    tab._save_plot_to(str(out))
    assert out.exists()
    w = mpimg.imread(str(out)).shape[1]
    assert w > 1000          # exported at GlobalStyle.dpi (300), not the 100 screen dpi


def test_save_plot_keeps_the_requested_size_with_a_dense_legend(qapp, tmp_path):
    # 18 MR curves = an ordered (temperature) family: one colourbar instead of an 18-entry
    # legend, and the export is exactly width_mm -- the canvas never grows for a key
    # (owner decision 2026-11-16; it used to grow by the legend's width).
    from cryosweep_core.result import Result, Provenance
    from cryosweep_gui.main_window import MainWindow
    win = MainWindow(preset_path=tmp_path / "p.json"); win.resize(1180, 720)
    win.select_probe("resistivity")
    tab = win.tabs.currentWidget()
    curves = [{"held_temp_k": 2.0 + 10 * k, "direction": 1,
               "field": [-1.0, 0.0, 1.0], "rho": [1.0, 0.9, 1.0],
               "rho_zero_field": 0.9} for k in range(18)]
    data = {"probe": "resistivity", "rho_source": "instrument_column",
            "bridges": [{"channel": 1, "rho_source": "instrument_column",
                         "classification": "metallic",
                         "rho_t_curves": [], "rho_h_curves": curves}],
            "capabilities": []}
    res = Result(status="ok", data=data,
                 provenance=Provenance(file="x", sha256="ab", app_version=None))
    tab.show_result(res)
    win.show(); qapp.processEvents()
    # export the MR card's figure (dense legend)
    # last_figure is a derived property since KNOWN-ISSUES #22 (focused card in Focus
    # mode): focus the dense-legend card instead of assigning the snapshot directly.
    idx, dense = next((i, c.figure) for i, c in enumerate(tab.output._cards)
                      if getattr(c.figure, "_cryosweep_cbar", None) is not None)
    tab.output._on_focus_mode(); tab.output._focus_index = idx; tab.output._apply_mode()
    assert tab.output.last_figure is dense
    out = tmp_path / "dense.png"
    tab._save_plot_to(str(out))
    style = tab.controls.style
    w = mpimg.imread(str(out)).shape[1]
    assert w == round(style.width_mm / 25.4 * style.dpi)   # exactly the requested width


def test_grid_cards_keep_a_legible_canvas_width(qapp, tmp_path):
    # GUI batch 2 gave the result table a splitter share and the plots pane got narrower: a
    # two-column grid squeezed each card to ~150 px, constrained layout collapsed and the
    # axis labels were pushed off the canvas. A card keeps a floor width; the grid scrolls.
    win, tab = _win(qapp, tmp_path)
    for card in tab.output._cards:
        assert card.canvas.width() >= 240, card.canvas.width()
