"""Consolidation stage C, D4 in the GUI: a figure option set on a card that its figure did not
act on is named on the card (one grey line, the reasons in its tooltip) -- in the single view
and in the compare view alike; nothing is shown when every set option acted.
"""
import pathlib

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.catalog import OverlayFile
from cryosweep_core.plotting.spec import GlobalStyle, PlotEntry, PlotSpec
from cryosweep_core.registry import build_default_registry

FIX = pathlib.Path(__file__).resolve().parents[1] / "core" / "fixtures"


def _mr():
    return analyze_file(load_dat(str(FIX / "rho_mr_fm_synth.dat")), RunConfig.load(),
                        build_default_registry())


def test_compare_view_names_the_ignored_display(qapp):
    from cryosweep_gui.output_panel import PlotCard
    r = _mr()
    ov = [OverlayFile(0, "A"), OverlayFile(1, "B")]
    entry = PlotEntry(kind="resistivity_mr_pct", spec=PlotSpec(mr_display="half"))
    card = PlotCard([r, r], entry, GlobalStyle(), overlay=ov)
    assert card._noeffect is not None
    assert "mr_display" in card._noeffect.text()
    assert "resistivity_mr_pct" in card._noeffect.toolTip()


def test_single_view_shows_nothing_when_every_option_acted(qapp):
    from cryosweep_gui.output_panel import PlotCard
    entry = PlotEntry(kind="resistivity_mr_pct", spec=PlotSpec(mr_display="half"))
    card = PlotCard([_mr()], entry, GlobalStyle())
    assert card._noeffect is None


def test_single_view_names_an_option_with_nothing_to_act_on(qapp):
    from cryosweep_gui.output_panel import PlotCard
    entry = PlotEntry(kind="resistivity_mr_pct_t", spec=PlotSpec(mr_layout="stacked"))
    card = PlotCard([_mr()], entry, GlobalStyle())
    assert card._noeffect is not None and "mr_layout" in card._noeffect.text()


EX = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _vsm():
    return analyze_file(load_dat(str(EX / "magnetization_vsm.dat")), RunConfig.load(),
                        build_default_registry())


def test_style_level_option_is_named_on_the_card(qapp):
    """Verify round 1 (N3): style options (fit_color, bin_segments, ...) count too."""
    from cryosweep_gui.output_panel import PlotCard
    st = GlobalStyle(fit_color="black")
    card = PlotCard([_vsm()], PlotEntry(kind="vsm_moment_t"), st)   # no fit line on M(T)
    assert card._noeffect is not None and "fit_color" in card._noeffect.text()
    card = PlotCard([_vsm()], PlotEntry(kind="inverse_chi"), st)    # the CW fit takes it
    assert card._noeffect is None


def test_coarse_bins_and_empty_split_side_warn_on_the_card(qapp):
    """Verify round 1 (S1, S4): the option warnings reach the card, not only the CLI."""
    from cryosweep_gui.output_panel import PlotCard
    st = GlobalStyle()
    st = st.model_copy(update={"tdep": st.tdep.model_copy(
        update={"bin_segments": [(2.0, 300.0, 10.0)]})})
    card = PlotCard([_vsm()], PlotEntry(kind="vsm_moment_t"), st)
    assert card._noeffect is not None and "too coarse" in card._noeffect.text()
    hall = analyze_file(load_dat(str(EX / "hall_field_sweeps.dat")), RunConfig.load(),
                        build_default_registry())
    card = PlotCard([hall], PlotEntry(kind="resistivity_mr_pct",
                                      spec=PlotSpec(split_t_K=500.0)), GlobalStyle())
    assert card._noeffect is not None and "drew one panel" in card._noeffect.text()
